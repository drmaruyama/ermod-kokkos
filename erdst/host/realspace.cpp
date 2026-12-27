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
#include <limits>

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
    // already upper triangular: what every current MD program writes
    std::copy(cell, cell + 9, nc.cell);
    std::copy(sitepos, sitepos + 3 * static_cast<std::ptrdiff_t>(natom), sitepos_normal);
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
      return report;
    }

  // ---- lengths, and whether the cell is rectangular
  for (int i = 1; i <= 3; ++i) nc.cell_len[i - 1] = std::abs(at(nc.cell, i, i));
  for (int i = 0; i < 3; ++i) nc.invcell[i] = real_t(1) / nc.cell_len[i];
  nc.is_cuboid = !(std::abs(at(cell, 1, 2)) > cuboid_thres || std::abs(at(cell, 1, 3)) > cuboid_thres ||
                   std::abs(at(cell, 2, 3)) > cuboid_thres);

  // ---- move every site into the box spanned by the diagonal of the
  // cell, one cell vector at a time: z, then y, then x. Each shift is
  // taken from the coordinate before that step changes it.
  for (std::ptrdiff_t n = 0; n < natom; ++n) {
    real_t* x = sitepos_normal + 3 * n;
    for (int c = 3; c >= 1; --c) {
      const real_t shift = std::floor(nc.invcell[c - 1] * x[c - 1]);
      for (int a = 1; a <= 3; ++a) x[a - 1] = x[a - 1] - at(nc.cell, a, c) * shift;
    }
  }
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

real_t real_self_energy(const NormalCell& nc, const real_t screen, const int nsite,
                        const real_t* charge, const real_t* pos) {
  real_t half_cell[3];
  for (int i = 0; i < 3; ++i) half_cell[i] = static_cast<real_t>(0.5) * nc.cell_len[i];
  const real_t sqrt_pi = std::sqrt(PI);

  real_t pairep = 0;
  for (int is = 0; is < nsite; ++is) {
    // the site with itself
    pairep = pairep + (-(charge[is] * charge[is] * screen / sqrt_pi));

    for (int js = is + 1; js < nsite; ++js) {
      real_t xst[3];
      for (int a = 0; a < 3; ++a) xst[a] = pos[3 * is + a] - pos[3 * js + a];
      if (nc.is_cuboid) {
        for (int a = 0; a < 3; ++a) xst[a] = half_cell[a] - std::abs(half_cell[a] - std::abs(xst[a]));
      } else {
        // the cell is upper triangular: one cell vector at a time,
        // last one first
        for (int c = 3; c >= 1; --c) {
          const real_t n = std::round(xst[c - 1] * nc.invcell[c - 1]);
          for (int a = 1; a <= 3; ++a) xst[a - 1] = xst[a - 1] - at(nc.cell, a, c) * n;
        }
      }
      const real_t dis2 = (xst[0] * xst[0] + xst[1] * xst[1]) + xst[2] * xst[2];
      const real_t rst = std::sqrt(dis2);
      // two different sites
      pairep = pairep + (-(charge[is] * charge[js] * std::erf(screen * rst) / rst));
    }
  }
  return pairep;
}

}  // namespace ermod
