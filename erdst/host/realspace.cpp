// -*- C++ -*-
// ERmod - Energy Representation Module
// Copyright (C) 2000- The ERmod authors
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation; either version 2
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

#include "realspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "erf_single.hpp"
#include "host_isa.hpp"
#if ERMOD_HOST_ISA
#include <immintrin.h>
#endif

namespace ermod {

namespace {

const real_t PI = static_cast<real_t>(3.1415926535897932);
const real_t cuboid_thres = static_cast<real_t>(1e-8);
const real_t cutoff_thres = static_cast<real_t>(1e-4);

// x to a non-negative integer power by repeated squaring (what the
// Fortran ** operator does for an integer exponent)
real_t ipow(real_t x, int n) {
  real_t y = (n % 2) ? x : real_t(1);
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return y;
}

// element (a, b), 1-based, of a 3x3 matrix stored by columns
real_t& at(real_t* m, const int a, const int b) { return m[(a - 1) + 3 * (b - 1)]; }
real_t at(const real_t* m, const int a, const int b) { return m[(a - 1) + 3 * (b - 1)]; }

real_t dot_col(const real_t* a, const int ca, const real_t* b, const int cb) {
  return (at(a, 1, ca) * at(b, 1, cb) + at(a, 2, ca) * at(b, 2, cb)) + at(a, 3, ca) * at(b, 3, cb);
}

// Rotate cell and coordinates so that the cell is upper triangular
// (first axis along x, second axis in the xy plane). Returns true if a
// rotation was needed.
bool make_cell_uppertriangular(const real_t cell[9], const int natom, const real_t* sitepos,
                               NormalCell& nc, real_t* sitepos_normal) {
  if (at(cell, 2, 1) == real_t(0) && at(cell, 3, 1) == real_t(0) && at(cell, 3, 2) == real_t(0)) {
    // already upper triangular: what every current MD program writes.
    // The coordinates stay where they are; the caller reads them from
    // sitepos.
    std::copy(cell, cell + 9, nc.cell);
    return false;
  }

  // modified Gram-Schmidt: cell = Q R
  real_t q[9] = {}, r[9] = {}, temp[9];
  std::copy(cell, cell + 9, temp);
  for (int i = 1; i <= 3; ++i) {
    // NOTE: the Fortran source takes the length of column 1 here for
    // every i ("temp(:, 1)"), where column i is meant. Kept as it is;
    // Q is orthonormal only when the three orthogonalized vectors have
    // the same length.
    const real_t axis_len = std::sqrt(dot_col(temp, 1, temp, 1));
    for (int a = 1; a <= 3; ++a) at(q, a, i) = at(temp, a, i) / axis_len;
    at(r, i, i) = axis_len;
    for (int j = i + 1; j <= 3; ++j) {
      at(r, i, j) = dot_col(q, i, temp, j);
      for (int a = 1; a <= 3; ++a) at(temp, a, j) = at(temp, a, j) - at(r, i, j) * at(q, a, i);
    }
  }
  std::copy(r, r + 9, nc.cell);

  // coordinates: Q^T x
  for (std::ptrdiff_t n = 0; n < natom; ++n) {
    const real_t* x = sitepos + 3 * n;
    for (int j = 1; j <= 3; ++j)
      sitepos_normal[3 * n + (j - 1)] =
          ((real_t(0) + at(q, 1, j) * x[0]) + at(q, 2, j) * x[1]) + at(q, 3, j) * x[2];
  }
  return true;
}

}  // namespace

// Every site into the box spanned by the diagonal of the cell, one
// cell vector at a time: z, then y, then x. Each shift is taken from
// the coordinate before that step changes it. Site by site, as the
// Fortran source did it.
void wrap_sites_by_site(const NormalCell& nc, const std::ptrdiff_t natom, real_t* pos) {
  for (std::ptrdiff_t n = 0; n < natom; ++n) {
    real_t* x = pos + 3 * n;
    for (int c = 3; c >= 1; --c) {
      const real_t shift = std::floor(nc.invcell[c - 1] * x[c - 1]);
      for (int a = 1; a <= 3; ++a) x[a - 1] = x[a - 1] - at(nc.cell, a, c) * shift;
    }
  }
}

namespace {

// The same for a few hundred sites at a time, the three coordinates
// in arrays of their own, each step for all the sites before the next:
// the operations on a site are those of wrap_sites_by_site in the same
// order (also where an element of the cell is zero), so the values are
// the same to the last bit. This is made for all the sites of every
// configuration; compiled for the instructions every processor has and
// again for AVX2 and AVX-512 (host_isa.hpp).
// from and to may be the same array.
ERMOD_ALWAYS_INLINE void wrap_sites_body(const NormalCell& nc, const std::ptrdiff_t natom, const real_t* from,
                                         real_t* to) {
  const real_t c11 = nc.cell[0], c21 = nc.cell[1], c31 = nc.cell[2];
  const real_t c12 = nc.cell[3], c22 = nc.cell[4], c32 = nc.cell[5];
  const real_t c13 = nc.cell[6], c23 = nc.cell[7], c33 = nc.cell[8];
  const real_t i1 = nc.invcell[0], i2 = nc.invcell[1], i3 = nc.invcell[2];
  constexpr std::ptrdiff_t block = 256;
  real_t x[block], y[block], z[block];
  for (std::ptrdiff_t first = 0; first < natom; first += block) {
    const std::ptrdiff_t count = (natom - first < block) ? natom - first : block;
    const real_t* const q = from + 3 * first;
    real_t* const p = to + 3 * first;
    for (std::ptrdiff_t i = 0; i < count; ++i) {
      x[i] = q[3 * i];
      y[i] = q[3 * i + 1];
      z[i] = q[3 * i + 2];
    }
    for (std::ptrdiff_t i = 0; i < count; ++i) {
      const real_t shift = floor_of(i3 * z[i]);
      x[i] = x[i] - c13 * shift;
      y[i] = y[i] - c23 * shift;
      z[i] = z[i] - c33 * shift;
    }
    for (std::ptrdiff_t i = 0; i < count; ++i) {
      const real_t shift = floor_of(i2 * y[i]);
      x[i] = x[i] - c12 * shift;
      y[i] = y[i] - c22 * shift;
      z[i] = z[i] - c32 * shift;
    }
    for (std::ptrdiff_t i = 0; i < count; ++i) {
      const real_t shift = floor_of(i1 * x[i]);
      x[i] = x[i] - c11 * shift;
      y[i] = y[i] - c21 * shift;
      z[i] = z[i] - c31 * shift;
    }
    for (std::ptrdiff_t i = 0; i < count; ++i) {
      p[3 * i] = x[i];
      p[3 * i + 1] = y[i];
      p[3 * i + 2] = z[i];
    }
  }
}

void wrap_sites_plain(const NormalCell& nc, const std::ptrdiff_t natom, const real_t* from, real_t* to) {
  wrap_sites_body(nc, natom, from, to);
}
#if ERMOD_HOST_ISA
ERMOD_TARGET_AVX2 void wrap_sites_avx2(const NormalCell& nc, const std::ptrdiff_t natom, const real_t* from,
                                       real_t* to) {
  wrap_sites_body(nc, natom, from, to);
}
ERMOD_TARGET_AVX512 void wrap_sites_avx512(const NormalCell& nc, const std::ptrdiff_t natom, const real_t* from,
                                           real_t* to) {
  wrap_sites_body(nc, natom, from, to);
}
#endif

void wrap_sites(const NormalCell& nc, const std::ptrdiff_t natom, const real_t* from, real_t* to) {
#if ERMOD_HOST_ISA
  switch (host_isa()) {
    case HostIsa::avx512: wrap_sites_avx512(nc, natom, from, to); return;
    case HostIsa::avx2: wrap_sites_avx2(nc, natom, from, to); return;
    default: break;
  }
#endif
  wrap_sites_plain(nc, natom, from, to);
}

}  // namespace

NormalizeReport normalize_periodic(const real_t cell[9], const int natom, const real_t* sitepos,
                                   const real_t elecut, const real_t upljcut, NormalCell& nc,
                                   real_t* sitepos_normal) {
  NormalizeReport report;
  report.rotated = make_cell_uppertriangular(cell, natom, sitepos, nc, sitepos_normal) ? 1 : 0;

  // ---- normalize the cell vectors: invert them, or add integer
  // multiples of the others
  //
  // NOTE: the Fortran source tests cell_normal(1, 1) for every i, where
  // cell_normal(i, i) is probably meant. Kept as it is.
  for (int i = 1; i <= 3; ++i)
    if (at(nc.cell, 1, 1) < real_t(0))
      for (int a = 1; a <= 3; ++a) at(nc.cell, a, i) = -at(nc.cell, a, i);

  // A cell vector tilted by more than half of another axis is brought
  // back by a whole multiple of that axis: the third vector against
  // the second, then against the first, and the second against the
  // first. In that order each step leaves the earlier ones as they are
  // (the second vector has no third component, the first only a
  // first), so that afterwards no vector is tilted by more than half.
  //
  // The energies do not need this to be right. They bring a vector
  // between two sites back one cell vector at a time, the third first:
  // in an upper triangular cell that ends at the one image inside the
  // box of the three diagonal lengths, whatever the tilts are, and
  // with a cutoff of at most half of each diagonal length (tested
  // below) an image within the cutoff is that one. What the reduction
  // does is keep the numbers of that search small, and so its rounding.
  //
  // The Fortran source brought the second vector back first and the
  // third against the second last, which can tilt the third against
  // the first again; and it took the whole multiple from the inverse
  // lengths of the cell of the previous call, since those of this
  // cell are set further down (on the first call from memory that had
  // not been set). The last digits of the energies then depended on
  // the configuration read before. Corrected here: the normal cell is
  // a function of the given cell alone. A cell that is not tilted by
  // more than half is not touched, then as now.
  auto wrap_back = [&nc, &report](const int col, const int by, const int row) {
    if (std::abs(at(nc.cell, row, col)) >
        static_cast<real_t>(0.5) * at(nc.cell, row, row) + cutoff_thres) {
      ++report.tilt_wrapped;
      const real_t inverse = real_t(1) / std::abs(at(nc.cell, row, row));
      const real_t n = std::round(at(nc.cell, row, col) * inverse);
      for (int a = 1; a <= 3; ++a) at(nc.cell, a, col) = at(nc.cell, a, col) - at(nc.cell, a, by) * n;
    }
  };
  wrap_back(3, 2, 2);
  wrap_back(3, 1, 1);
  wrap_back(2, 1, 1);

  const real_t cutoff = std::min(elecut, upljcut);
  for (int i = 1; i <= 3; ++i)
    if (cutoff > at(nc.cell, i, i) * static_cast<real_t>(0.5)) {
      report.cell_too_small = true;
      if (report.rotated == 0) std::copy(sitepos, sitepos + 3 * static_cast<std::ptrdiff_t>(natom), sitepos_normal);
      return report;
    }

  // ---- lengths, and whether the cell is rectangular
  for (int i = 1; i <= 3; ++i) nc.cell_len[i - 1] = std::abs(at(nc.cell, i, i));
  for (int i = 0; i < 3; ++i) nc.invcell[i] = real_t(1) / nc.cell_len[i];
  nc.is_cuboid = !(std::abs(at(cell, 1, 2)) > cuboid_thres || std::abs(at(cell, 1, 3)) > cuboid_thres ||
                   std::abs(at(cell, 2, 3)) > cuboid_thres);

  // ---- move every site into the box spanned by the diagonal of the
  // cell
  wrap_sites(nc, natom, report.rotated != 0 ? sitepos_normal : sitepos, sitepos_normal);
  return report;
}

void gmx_switching_force_params(const int pow, const real_t lwljcut, const real_t upljcut,
                                real_t& coeffA, real_t& coeffB, real_t& coeffC) {
  const real_t dfljcut = upljcut - lwljcut;
  const real_t p = static_cast<real_t>(pow);
  const real_t df2 = ipow(dfljcut, 2), df3 = ipow(dfljcut, 3), df4 = ipow(dfljcut, 4);
  coeffA = -(p * (static_cast<real_t>(pow + 4) * upljcut - static_cast<real_t>(pow + 1) * lwljcut) /
             (ipow(upljcut, pow + 2) * df2) / real_t(3));
  coeffB = p * (static_cast<real_t>(pow + 3) * upljcut - static_cast<real_t>(pow + 1) * lwljcut) /
           (ipow(upljcut, pow + 2) * df3) / real_t(4);
  coeffC = (real_t(1) / ipow(upljcut, pow) - coeffA * df3) - coeffB * df4;
}

PairParams make_pair_params(const int boxshp, const real_t elecut, const real_t lwljcut,
                            const real_t upljcut, const real_t screen, const int ljswitch,
                            const bool bare, const NormalCell& nc) {
  PairParams p{};
  p.upljcut = upljcut;
  p.lwljcut = lwljcut;
  p.ljswitch = ljswitch;

  // no cutoff of the Coulomb interaction in a non-periodic system
  if (boxshp == SYS_NONPERIODIC) p.reelcut = std::numeric_limits<real_t>::max();
  if (boxshp == SYS_PERIODIC) {
    p.reelcut = elecut;
    for (int i = 0; i < 3; ++i) p.half_cell[i] = static_cast<real_t>(0.5) * nc.cell_len[i];
  }
  p.periodic = (boxshp == SYS_PERIODIC) ? 1 : 0;
  p.is_cuboid = nc.is_cuboid ? 1 : 0;
  for (int i = 0; i < 9; ++i) p.cell_normal[i] = nc.cell[i];
  for (int i = 0; i < 3; ++i) p.invcell_normal[i] = nc.invcell[i];

  // With screen = 0 the factor (1 - erf(screen * r)) is exactly 1, which
  // turns the screened Coulomb term into the bare one.
  p.screen = bare ? real_t(0) : screen;

  if (ljswitch == LJSWT_FRC_CHM) {
    p.lwljcut3 = ipow(lwljcut, 3);
    p.upljcut3 = ipow(upljcut, 3);
    p.lwljcut6 = p.lwljcut3 * p.lwljcut3;
    p.upljcut6 = p.upljcut3 * p.upljcut3;
  }
  if (ljswitch == LJSWT_FRC_GMX) {
    gmx_switching_force_params(12, lwljcut, upljcut, p.repA, p.repB, p.repC);
    gmx_switching_force_params(6, lwljcut, upljcut, p.attA, p.attB, p.attC);
  }
  return p;
}

namespace {

// The vector between two sites to its image in the box of the cell
// lengths, and the length of that.
ERMOD_ALWAYS_INLINE real_t image_distance(const NormalCell& nc, const real_t* half_cell, real_t x1, real_t x2,
                                          real_t x3) {
  if (nc.is_cuboid) {
    x1 = half_cell[0] - abs_of(half_cell[0] - abs_of(x1));
    x2 = half_cell[1] - abs_of(half_cell[1] - abs_of(x2));
    x3 = half_cell[2] - abs_of(half_cell[2] - abs_of(x3));
  } else {
    // the cell is upper triangular: one cell vector at a time,
    // last one first (cell vectors are the columns of nc.cell)
    real_t xst[3] = {x1, x2, x3};
    for (int c = 2; c >= 0; --c) {
      const real_t n = round_of(xst[c] * nc.invcell[c]);
      for (int a = 0; a < 3; ++a) xst[a] = xst[a] - nc.cell[a + 3 * c] * n;
    }
    x1 = xst[0];
    x2 = xst[1];
    x3 = xst[2];
  }
  const real_t dis2 = (x1 * x1 + x2 * x2) + x3 * x3;
  return sqrt_of(dis2);
}

// Pair by pair, as the Fortran source did it; own_erf: with
// ermod::erf_single in place of the error function of the C library
// (single precision only).
real_t self_energy_by_pairs(const NormalCell& nc, const real_t screen, const int nsite, const real_t* charge,
                            const real_t* pos, const bool own_erf) {
  real_t half_cell[3];
  for (int i = 0; i < 3; ++i) half_cell[i] = static_cast<real_t>(0.5) * nc.cell_len[i];
  const real_t sqrt_pi = std::sqrt(PI);

  real_t pairep = 0;
  for (int is = 0; is < nsite; ++is) {
    // the site with itself
    pairep = pairep + (-(charge[is] * charge[is] * screen / sqrt_pi));

    for (int js = is + 1; js < nsite; ++js) {
      const real_t rst = image_distance(nc, half_cell, pos[3 * is] - pos[3 * js], pos[3 * is + 1] - pos[3 * js + 1],
                                        pos[3 * is + 2] - pos[3 * js + 2]);
      // two different sites
#ifndef ERMOD_DOUBLE_PRECISION
      const real_t erfval = own_erf ? erf_single(screen * rst) : std::erf(screen * rst);
#else
      (void)own_erf;
      const real_t erfval = std::erf(screen * rst);
#endif
      pairep = pairep + (-(charge[is] * charge[js] * erfval / rst));
    }
  }
  return pairep;
}

#ifndef ERMOD_DOUBLE_PRECISION
// out[j] = ermod::erf_single(arg[j]), bit for bit: the polynomial of
// the interval of each argument alone (erf_single(x) works all four
// out and picks one), four arguments side by side, since one
// evaluation is a chain of 12 steps that each wait for the one before.
// The polynomial of the first interval has one coefficient less; with
// 0 in its place its first step, 0 * t + coef[0][11], gives
// coef[0][11] exactly.
void erf_single_each(const int n, const float* arg, float* out) {
  using erf_single_detail::coef;
  static const struct ByDegree {
    double c[13][4];
    ByDegree() {
      for (int d = 0; d < 13; ++d)
        for (int k = 0; k < 4; ++k) c[d][k] = (k == 0 && d == 12) ? 0.0 : coef[k][d];
    }
  } table;
  const int lanes = 4;
  for (int j = 0; j < n; j += lanes) {
    double x[lanes], t[lanes], v[lanes];
    int k[lanes];
    const int m = (n - j < lanes) ? n - j : lanes;
    for (int i = 0; i < lanes; ++i) {
      x[i] = (i < m) ? arg[j + i] : 0.0f;
      // the number of the interval, 0 .. 3 (3 from 4 on)
      k[i] = (x[i] >= 1.0) + (x[i] >= 2.0) + (x[i] >= 3.0);
      // the variable of the polynomial, in -1 .. 1 on the interval
      const double t_first = 2.0 * (x[i] * x[i]) - 1.0;
      const double t_other = 2.0 * (x[i] - static_cast<double>(k[i])) - 1.0;
      t[i] = (k[i] == 0) ? t_first : t_other;
      v[i] = table.c[12][k[i]];
    }
    for (int d = 11; d >= 0; --d) {
      v[0] = v[0] * t[0] + table.c[d][k[0]];
      v[1] = v[1] * t[1] + table.c[d][k[1]];
      v[2] = v[2] * t[2] + table.c[d][k[2]];
      v[3] = v[3] * t[3] + table.c[d][k[3]];
    }
    for (int i = 0; i < m; ++i) {
      double r = (k[i] == 0) ? v[i] * x[i] : v[i];
      r = !(x[i] >= 4.0) ? r : 1.0;  // 1 from 4 on; "not a number" stays one
      out[j + i] = static_cast<float>(r);
    }
  }
}
#endif

#if ERMOD_HOST_ISA && !defined(ERMOD_DOUBLE_PRECISION)
// The same values again, 8 or 4 arguments at once, for a processor
// with AVX-512 or AVX2 (host_isa.hpp): the operations of
// erf_single_each on all the arguments together, each with the
// coefficients of its own interval, which are picked from a row of the
// table by the number of the interval. (The like of this is in
// erf_single.hpp for a source file compiled for these instructions as
// a whole; here the functions carry the instructions themselves.)
struct ErfRows {
  alignas(64) double c[13][8];
  alignas(64) double number[8];
  ErfRows() {
    for (int d = 0; d < 13; ++d)
      for (int k = 0; k < 8; ++k) c[d][k] = erf_single_detail::coef[k % 4][d];
    for (int k = 0; k < 8; ++k) number[k] = static_cast<double>(k % 4);
  }
};
const ErfRows erf_rows;

ERMOD_TARGET_AVX512 inline void erf_lanes_avx512(const float* arg, float* out) {
  const __m512d one = _mm512_set1_pd(1.0), two = _mm512_set1_pd(2.0);
  const __m512d x = _mm512_cvtps_pd(_mm256_loadu_ps(arg));
  // the number of the interval, 0 .. 3 (3 from 4 on)
  const __m512i unit = _mm512_set1_epi64(1);
  __m512i k = _mm512_setzero_si512();
  k = _mm512_mask_add_epi64(k, _mm512_cmp_pd_mask(x, one, _CMP_GE_OQ), k, unit);
  k = _mm512_mask_add_epi64(k, _mm512_cmp_pd_mask(x, two, _CMP_GE_OQ), k, unit);
  k = _mm512_mask_add_epi64(k, _mm512_cmp_pd_mask(x, _mm512_set1_pd(3.0), _CMP_GE_OQ), k, unit);
  const __m512d kd = _mm512_permutexvar_pd(k, _mm512_load_pd(erf_rows.number));
  // the variable of the polynomial, in -1 .. 1 on the interval
  const __mmask8 first = _mm512_cmp_pd_mask(x, one, _CMP_LT_OQ);
  const __m512d t_first = _mm512_sub_pd(_mm512_mul_pd(two, _mm512_mul_pd(x, x)), one);
  const __m512d t_other = _mm512_sub_pd(_mm512_mul_pd(two, _mm512_sub_pd(x, kd)), one);
  const __m512d t = _mm512_mask_blend_pd(first, t_other, t_first);
  __m512d v = _mm512_permutexvar_pd(k, _mm512_load_pd(erf_rows.c[12]));
  for (int d = 11; d >= 0; --d)
    v = _mm512_add_pd(_mm512_mul_pd(v, t), _mm512_permutexvar_pd(k, _mm512_load_pd(erf_rows.c[d])));
  v = _mm512_mask_blend_pd(first, v, _mm512_mul_pd(v, x));
  // 1 from 4 on; "not a number" is not >= 4 and stays one
  v = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x, _mm512_set1_pd(4.0), _CMP_GE_OQ), v, one);
  _mm256_storeu_ps(out, _mm512_cvtpd_ps(v));
}

ERMOD_TARGET_AVX2 inline void erf_lanes_avx2(const float* arg, float* out) {
  const __m256d one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);
  const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(arg));
  // minus the number of the interval: a comparison that holds is -1
  const __m256i below = _mm256_add_epi64(
      _mm256_add_epi64(_mm256_castpd_si256(_mm256_cmp_pd(x, one, _CMP_GE_OQ)),
                       _mm256_castpd_si256(_mm256_cmp_pd(x, two, _CMP_GE_OQ))),
      _mm256_castpd_si256(_mm256_cmp_pd(x, _mm256_set1_pd(3.0), _CMP_GE_OQ)));
  const __m256i k = _mm256_sub_epi64(_mm256_setzero_si256(), below);
  // element k of a row of the table for each argument: the numbers of
  // its two halves
  const __m256i kk = _mm256_add_epi64(k, k);
  const __m256i pairs = _mm256_or_si256(kk, _mm256_slli_epi64(_mm256_add_epi64(kk, _mm256_set1_epi64x(1)), 32));
  const auto picked = [pairs](const double* row) ERMOD_TARGET_AVX2 {
    return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_load_pd(row)), pairs));
  };
  const __m256d kd = picked(erf_rows.number);
  const __m256d first = _mm256_cmp_pd(x, one, _CMP_LT_OQ);
  const __m256d t_first = _mm256_sub_pd(_mm256_mul_pd(two, _mm256_mul_pd(x, x)), one);
  const __m256d t_other = _mm256_sub_pd(_mm256_mul_pd(two, _mm256_sub_pd(x, kd)), one);
  const __m256d t = _mm256_blendv_pd(t_other, t_first, first);
  __m256d v = picked(erf_rows.c[12]);
  for (int d = 11; d >= 0; --d) v = _mm256_add_pd(_mm256_mul_pd(v, t), picked(erf_rows.c[d]));
  v = _mm256_blendv_pd(v, _mm256_mul_pd(v, x), first);
  v = _mm256_blendv_pd(v, one, _mm256_cmp_pd(x, _mm256_set1_pd(4.0), _CMP_GE_OQ));
  _mm_storeu_ps(out, _mm256_cvtpd_ps(v));
}

// out[j] = ermod::erf_single(arg[j]) for j < n; the rest of the last
// group is filled up with zeros and worked out the same way
ERMOD_TARGET_AVX512 void erf_single_avx512(const int n, const float* arg, float* out) {
  int j = 0;
  for (; j + 8 <= n; j += 8) erf_lanes_avx512(arg + j, out + j);
  if (j < n) {
    float a[8] = {}, o[8];
    for (int i = 0; j + i < n; ++i) a[i] = arg[j + i];
    erf_lanes_avx512(a, o);
    for (int i = 0; j + i < n; ++i) out[j + i] = o[i];
  }
}
ERMOD_TARGET_AVX2 void erf_single_avx2(const int n, const float* arg, float* out) {
  int j = 0;
  for (; j + 4 <= n; j += 4) erf_lanes_avx2(arg + j, out + j);
  if (j < n) {
    float a[4] = {}, o[4];
    for (int i = 0; j + i < n; ++i) a[i] = arg[j + i];
    erf_lanes_avx2(a, o);
    for (int i = 0; j + i < n; ++i) out[j + i] = o[i];
  }
}
#endif

// The same sum, row by row of the pairs: the distances of a site to
// all the sites after it, the error function of all of them, the
// terms, and the terms added in the order of the pairs. Every term
// and the order of the sum are those of self_energy_by_pairs, so that
// the value is the same to the last bit. This is the form in use: in a
// solution run the sum is made for every configuration, and for a
// solute of 272 sites (36856 pairs) pair by pair with the C library
// it took a fifth of the time of the run on a GPU; row by row 1.4
// times less, and with ermod::erf_single 2.6 times less.
//
// The body is compiled for the instructions every processor has and
// again for AVX2 and AVX-512 (host_isa.hpp); isa says which of them it
// is in, for the error function.
ERMOD_ALWAYS_INLINE real_t self_energy_rows_body(const NormalCell& nc, const real_t screen, const int nsite,
                                                 const real_t* charge, const real_t* pos, const bool own_erf,
                                                 const int isa, real_t* const rst, real_t* const arg,
                                                 real_t* const term) {
  real_t half_cell[3];
  for (int i = 0; i < 3; ++i) half_cell[i] = static_cast<real_t>(0.5) * nc.cell_len[i];
  const real_t sqrt_pi = sqrt_of(PI);

  real_t pairep = 0;
  for (int is = 0; is < nsite; ++is) {
    // the site with itself
    pairep = pairep + (-(charge[is] * charge[is] * screen / sqrt_pi));

    const int n = nsite - is - 1;
    const real_t* const pj = pos + 3 * (is + 1);
    const real_t x0 = pos[3 * is], y0 = pos[3 * is + 1], z0 = pos[3 * is + 2];
    for (int j = 0; j < n; ++j) {
      rst[j] = image_distance(nc, half_cell, x0 - pj[3 * j], y0 - pj[3 * j + 1], z0 - pj[3 * j + 2]);
      arg[j] = screen * rst[j];
    }
#ifndef ERMOD_DOUBLE_PRECISION
    if (own_erf) {
#if ERMOD_HOST_ISA
      if (isa == 2)
        erf_single_avx512(n, arg, term);
      else if (isa == 1)
        erf_single_avx2(n, arg, term);
      else
#endif
        erf_single_each(n, arg, term);
    } else
#endif
    {
      (void)own_erf;
      (void)isa;
      for (int j = 0; j < n; ++j) term[j] = std::erf(arg[j]);
    }
    const real_t qi = charge[is];
    const real_t* const qj = charge + is + 1;
    for (int j = 0; j < n; ++j) term[j] = -(qi * qj[j] * term[j] / rst[j]);
    for (int j = 0; j < n; ++j) pairep = pairep + term[j];
  }
  return pairep;
}

real_t self_energy_rows_plain(const NormalCell& nc, const real_t screen, const int nsite, const real_t* charge,
                              const real_t* pos, const bool own_erf, real_t* rst, real_t* arg, real_t* term) {
  return self_energy_rows_body(nc, screen, nsite, charge, pos, own_erf, 0, rst, arg, term);
}
#if ERMOD_HOST_ISA
ERMOD_TARGET_AVX2 real_t self_energy_rows_avx2(const NormalCell& nc, const real_t screen, const int nsite,
                                               const real_t* charge, const real_t* pos, const bool own_erf,
                                               real_t* rst, real_t* arg, real_t* term) {
  return self_energy_rows_body(nc, screen, nsite, charge, pos, own_erf, 1, rst, arg, term);
}
ERMOD_TARGET_AVX512 real_t self_energy_rows_avx512(const NormalCell& nc, const real_t screen, const int nsite,
                                                   const real_t* charge, const real_t* pos, const bool own_erf,
                                                   real_t* rst, real_t* arg, real_t* term) {
  return self_energy_rows_body(nc, screen, nsite, charge, pos, own_erf, 2, rst, arg, term);
}
#endif

real_t self_energy_by_rows(const NormalCell& nc, const real_t screen, const int nsite, const real_t* charge,
                           const real_t* pos, const bool own_erf) {
  static std::vector<real_t> work;
  work.resize(static_cast<std::size_t>(3) * static_cast<std::size_t>(nsite > 0 ? nsite : 1));
  real_t* const rst = work.data();
  real_t* const arg = rst + nsite;
  real_t* const term = arg + nsite;
#if ERMOD_HOST_ISA
  switch (host_isa()) {
    case HostIsa::avx512: return self_energy_rows_avx512(nc, screen, nsite, charge, pos, own_erf, rst, arg, term);
    case HostIsa::avx2: return self_energy_rows_avx2(nc, screen, nsite, charge, pos, own_erf, rst, arg, term);
    default: break;
  }
#endif
  return self_energy_rows_plain(nc, screen, nsite, charge, pos, own_erf, rst, arg, term);
}

// Which error function: ermod::erf_single (0), or that of the C
// library (1) when the environment variable ERMOD_LIBM_ERF is set to
// anything but 0, as for the pair energies of the real-space part
// (kokkos/realcal.cpp), and always in double precision. The two differ
// by one step for about two arguments in a hundred; the sum then
// differs in its last digits (3e-5 kcal/mol was seen for a solute of
// 272 sites, with a rounding error of the sum itself of some 1e-3).
int self_erf_setting = -1;
bool self_erf_own() {
#ifdef ERMOD_DOUBLE_PRECISION
  return false;
#else
  if (self_erf_setting < 0) {
    const char* env = std::getenv("ERMOD_LIBM_ERF");
    const bool set = env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
    self_erf_setting = set ? 1 : 0;
  }
  return self_erf_setting == 0;
#endif
}

}  // namespace

void real_self_energy_libm(const int use) { self_erf_setting = (use < 0) ? -1 : (use != 0 ? 1 : 0); }

real_t real_self_energy(const NormalCell& nc, const real_t screen, const int nsite, const real_t* charge,
                        const real_t* pos) {
  return self_energy_by_rows(nc, screen, nsite, charge, pos, self_erf_own());
}

real_t real_self_energy_by_pairs(const NormalCell& nc, const real_t screen, const int nsite, const real_t* charge,
                                 const real_t* pos) {
  return self_energy_by_pairs(nc, screen, nsite, charge, pos, self_erf_own());
}

}  // namespace ermod
