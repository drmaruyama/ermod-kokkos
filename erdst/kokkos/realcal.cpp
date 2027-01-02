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

// Real-space solute-solvent energies (the GPU kernels of realcal.F90).
//
// realcal.F90 had four kernels -- realcal_soln, realcal_refs,
// realcal_bare and realcal_bare_refs -- that repeat one loop nest and
// differ only in which molecules a (cnt, k) element of uvengy refers to.
// Here the loop nest exists once (real_space_energy); the entry points
// at the end of the file only say how the molecules are picked.
//
// All arrays are resident on the device: the caller passes their device
// addresses, and they are used in place, with no copy. The callers are
// in realspace.cpp, which owns the coordinates; the other arrays are
// those of the main program (ermod_dev_ptr). Indices stored in the arrays
// (molecule numbers, site numbers, LJ types) are 1-based.
//
//   mol_begin_index (nummol + 1)          first site of each molecule
//   numsite         (nummol)              number of sites of each molecule
//   ljtype          (numatm)              LJ type of each site
//   charge          (numatm)              charge of each site
//   sitepos         (3, numatm_ext)       coordinates in the normal system
//   ljene_mat, ljlensq_mat (ljtype_max, ljtype_max)
//   uvengy          (slvmax, number of solute configurations), updated

#include "ermod_kokkos.hpp"
#include "erf_float.hpp"
#include "erf_single.hpp"
#include "pair_energy.hpp"

// The solvent molecules and the sites of the solute within reach of
// each other can be picked 16 at a time with AVX-512 and 8 at a time
// with AVX2 (near_molecules_lanes and pick_sites_lanes below). Not
// where the source goes through the CUDA compiler: the kernels of a
// device do not use them.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && !defined(ERMOD_NO_PICK_LANES)
#if defined(__AVX512F__)
#define ERMOD_PICK_LANES 16
#elif defined(__AVX2__)
#define ERMOD_PICK_LANES 8
#endif
#endif
#if defined(ERMOD_PICK_LANES)
#include <immintrin.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ermod::real_t;
using ermod::ResidentView;

// ---------------------------------------------------------------------
// Molecules too far apart to interact
//
// Most solvent molecules are farther from the solute than the cutoffs,
// and every pair of their sites then gives exactly zero. Whether that
// is so is decided for the two molecules as a whole, before any pair
// of sites is looked at:
//
//   each molecule gets a sphere that holds all its sites (if the
//   molecule lies across the edge of the cell, the sphere is that of
//   the molecule made whole again);
//   if the shortest distance between the centres, over all periodic
//   images, exceeds the two radii plus the longest cutoff, no pair of
//   sites can be within a cutoff.
//
// For a solvent molecule that passes, the same is asked of every site
// of the solute: if its shortest distance to the centre of the solvent
// molecule exceeds that molecule's radius plus the longest cutoff, the
// site is passed over. With a solute of hundreds of sites this is most
// of them.
//
// The test only ever errs on the side of doing the pair loops: the
// distance the pair energy works with is the length of some image of
// the pair, hence not below the shortest one, and that is not below
// the shortest distance of the centres less the two radii. So the
// energies are the same with and without the test, to the last bit.

// 1: test on (default); 0: off; 2: on, and count the pairs of
// molecules left out. 0 and 2 are for the tests.
int& pretest_mode() {
  static int mode = 1;
  return mode;
}
std::int64_t& pretest_skipped() {
  static std::int64_t n = 0;
  return n;
}

// Spheres of the molecules of one call: centre (rows 0-2) and radius
// (row 3). Kept between calls; they only grow.
struct Spheres {
  ermod::DeviceView<real_t**> solute, solvent;
  // of every site of the solute configurations: its place relative to
  // the first site of its molecule (rows 0-2), work
  ermod::DeviceView<real_t**> offset;
  static void grow(ermod::DeviceView<real_t**>& v, const char* name, const std::size_t n, const int rows = 4) {
    if (v.extent(1) >= n) return;
    v = ermod::DeviceView<real_t**>();
    v = ermod::DeviceView<real_t**>(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), rows,
                                    n + n / 2);
  }
};
Spheres& spheres() {
  static Spheres s;
  return s;
}

// (x1, x2, x3) to one of its periodic images close to the origin
KOKKOS_INLINE_FUNCTION void nearby_image(const ermod::PairParams& p, real_t& x1, real_t& x2, real_t& x3) {
  if (p.periodic == 0) return;
  if (p.is_cuboid != 0) {
    const real_t l1 = p.half_cell[0] + p.half_cell[0];
    const real_t l2 = p.half_cell[1] + p.half_cell[1];
    const real_t l3 = p.half_cell[2] + p.half_cell[2];
    x1 = x1 - l1 * Kokkos::round(x1 / l1);
    x2 = x2 - l2 * Kokkos::round(x2 / l2);
    x3 = x3 - l3 * Kokkos::round(x3 / l3);
  } else {
    real_t sh = Kokkos::round(x3 * p.invcell_normal[2]);
    x1 = x1 - p.cell_normal[6] * sh;
    x2 = x2 - p.cell_normal[7] * sh;
    x3 = x3 - p.cell_normal[8] * sh;
    sh = Kokkos::round(x2 * p.invcell_normal[1]);
    x1 = x1 - p.cell_normal[3] * sh;
    x2 = x2 - p.cell_normal[4] * sh;
    x3 = x3 - p.cell_normal[5] * sh;
    sh = Kokkos::round(x1 * p.invcell_normal[0]);
    x1 = x1 - p.cell_normal[0] * sh;
    x2 = x2 - p.cell_normal[1] * sh;
    x3 = x3 - p.cell_normal[2] * sh;
  }
}

// A lower bound of the squared length of the shortest periodic image
// of (x1, x2, x3).
KOKKOS_INLINE_FUNCTION real_t shortest_image_bound2(const ermod::PairParams& p, real_t x1, real_t x2,
                                                    real_t x3) {
  if (p.periodic == 0 || p.is_cuboid != 0) {
    // rectangular cell: the nearest image along every axis is the
    // shortest image
    nearby_image(p, x1, x2, x3);
    return x1 * x1 + x2 * x2 + x3 * x3;
  }
  // Cell vectors a = (a1, 0, 0), b = (b1, b2, 0), c = (c1, c2, c3); an
  // image is x - n1 a - n2 b - n3 c. Its third component depends on n3
  // only and its second on n2 and n3 only. So n3 is tried within one
  // of the nearest value -- any other leaves a third component of at
  // least 1.5 |c3| -- and for each n3 likewise n2, with 1.5 |b2|; n1
  // is then the nearest value.
  if (p.cell_normal[1] != 0 || p.cell_normal[2] != 0 || p.cell_normal[5] != 0) return 0;  // not that shape
  const real_t a1 = p.cell_normal[0];
  const real_t b1 = p.cell_normal[3], b2 = p.cell_normal[4];
  const real_t c1 = p.cell_normal[6], c2 = p.cell_normal[7], c3 = p.cell_normal[8];
  const real_t far = real_t(1.5);
  real_t best = (far * c3) * (far * c3);
  const real_t other = (far * b2) * (far * b2);
  if (other < best) best = other;
  const real_t t3 = Kokkos::round(x3 * p.invcell_normal[2]);
  for (int d3 = -1; d3 <= 1; ++d3) {
    const real_t n3 = t3 + static_cast<real_t>(d3);
    const real_t y1 = x1 - c1 * n3, y2 = x2 - c2 * n3, y3 = x3 - c3 * n3;
    const real_t t2 = Kokkos::round(y2 * p.invcell_normal[1]);
    for (int d2 = -1; d2 <= 1; ++d2) {
      const real_t n2 = t2 + static_cast<real_t>(d2);
      real_t z1 = y1 - b1 * n2;
      const real_t z2 = y2 - b2 * n2;
      z1 = z1 - a1 * Kokkos::round(z1 * p.invcell_normal[0]);
      const real_t len2 = z1 * z1 + z2 * z2 + y3 * y3;
      if (len2 < best) best = len2;
    }
  }
  return best;
}

// The same bound, made for the many calls of the test of single sites:
// in a rectangular cell, as long as the vector is not longer than one
// and a half cell lengths along an axis (it never is when the sites
// lie in the cell), its nearest image is found without rounding.
KOKKOS_INLINE_FUNCTION real_t shortest_image_bound2_quick(const ermod::PairParams& p, real_t x1, real_t x2,
                                                          real_t x3) {
  if (p.periodic == 0) return x1 * x1 + x2 * x2 + x3 * x3;
  if (p.is_cuboid == 0) return shortest_image_bound2(p, x1, x2, x3);
  real_t sum = 0;
  for (int d = 0; d < 3; ++d) {
    const real_t half = p.half_cell[d];
    const real_t len = half + half;
    real_t t = Kokkos::fabs(d == 0 ? x1 : (d == 1 ? x2 : x3));
    if (t > half) {
      if (t <= len + half)
        t = len - t;  // the image one cell away, of either sign
      else
        t = t - len * Kokkos::round(t / len);
    }
    sum += t * t;
  }
  return sum;
}

// Sphere of the molecule whose n sites start at column "first" of
// sitepos. The sites are taken relative to the first one, each at an
// image close to it, which makes a molecule lying across the edge of
// the cell whole.
template <class Positions, class Sphere>
KOKKOS_INLINE_FUNCTION void molecule_sphere(const ermod::PairParams& p, const Positions& sitepos,
                                            const int first, const int n, const Sphere& sphere,
                                            const int column) {
  if (n <= 0) {
    for (int d = 0; d < 4; ++d) sphere(d, column) = 0;
    return;
  }
  const real_t o1 = sitepos(0, first), o2 = sitepos(1, first), o3 = sitepos(2, first);
  real_t m1 = 0, m2 = 0, m3 = 0;
  for (int s = 0; s < n; ++s) {
    real_t u1 = sitepos(0, first + s) - o1, u2 = sitepos(1, first + s) - o2, u3 = sitepos(2, first + s) - o3;
    nearby_image(p, u1, u2, u3);
    m1 += u1;
    m2 += u2;
    m3 += u3;
  }
  m1 /= static_cast<real_t>(n);
  m2 /= static_cast<real_t>(n);
  m3 /= static_cast<real_t>(n);
  real_t r2 = 0;
  for (int s = 0; s < n; ++s) {
    real_t u1 = sitepos(0, first + s) - o1, u2 = sitepos(1, first + s) - o2, u3 = sitepos(2, first + s) - o3;
    nearby_image(p, u1, u2, u3);
    u1 -= m1;
    u2 -= m2;
    u3 -= m3;
    const real_t d2 = u1 * u1 + u2 * u2 + u3 * u3;
    if (d2 > r2) r2 = d2;
  }
  sphere(0, column) = o1 + m1;
  sphere(1, column) = o2 + m2;
  sphere(2, column) = o3 + m3;
  sphere(3, column) = Kokkos::sqrt(r2);
}

// Are the two spheres farther apart than "reach"? The margin covers
// the rounding of everything that went into the spheres.
template <class Sphere>
KOKKOS_INLINE_FUNCTION bool out_of_reach(const ermod::PairParams& p, const Sphere& a, const int ia,
                                         const Sphere& b, const int ib, const real_t reach) {
  const real_t dist2 = shortest_image_bound2(p, a(0, ia) - b(0, ib), a(1, ia) - b(1, ib), a(2, ia) - b(2, ib));
  const real_t limit = (a(3, ia) + b(3, ib) + reach) * real_t(1.001);
  return dist2 > limit * limit;  // false if anything is not a number
}

// Sizes of the per-system arrays.
struct SystemSize {
  int nummol, numatm, numatm_ext, ljtype_max;
};

// How element (k, cnt) of uvengy maps to a pair of molecules.
struct PairLayout {
  // Solute molecule: sltlist(cnt) if sltlist is given, otherwise tagslt.
  const int* sltlist;
  int tagslt;
  // Solvent molecule: tagpt(k) if tagpt is given (the pair is skipped
  // when it is the solute itself), otherwise molecule k.
  const int* tagpt;
  // Reference solvent: the coordinates of the cnt-th inserted solute
  // are stored ismax * (cnt - 1) sites after those of the first one.
  bool shifted_solute;
  // Columns of uvengy to update: cnt_begin <= cnt < cnt_end (0-based).
  int cnt_begin, cnt_end;
};

#if defined(KOKKOS_ENABLE_SERIAL)
// ---------------------------------------------------------------------
// The pair energies for a single thread on the host (Kokkos Serial)
//
// ermod::pair_energy works out one pair after the other, and a
// compiler cannot do several of them at once because of the call of
// the error function in the middle. Here the pairs of a solvent
// molecule with the sites of the solute are collected first, and then
//   - distance, Lennard-Jones term and the argument of the error
//     function are worked out for all of them by one loop without
//     calls or branches, which the compiler turns into vector
//     instructions;
//   - the error function is worked out: ermod::erf_single, or
//     ermod::erf_float if asked for, for all the pairs, several at
//     once (single precision, see erf_single.hpp and erf_float.hpp),
//     or the function of the C library for the pairs within the cutoff
//     of the Coulomb term, one by one (see erf_choice);
//   - the Coulomb term is finished, again for all pairs at once.
// Every pair goes through the operations of ermod::pair_energy, so
// with the error function of the C library the energies are the same
// to the last bit; they are then added in the order of the kernel
// below. A pair in the switching range of the
// Lennard-Jones term is handed to ermod::pair_energy itself.
//
// For the potential-switch forms of the Lennard-Jones term and a
// rectangular cell (or none); otherwise the kernel does the work.

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#define ERMOD_RESTRICT __restrict
#else
#define ERMOD_RESTRICT
#endif

// Which error function the batches use (single precision only; in
// double precision always that of the C library):
//   0  ermod::erf_single: worked out in double precision and rounded,
//      for several pairs at once where the processor has the
//      instructions. The default.
//   1  that of the C library, pair by pair, as ermod::pair_energy
//      uses it: the results are then those of the kernel below to the
//      last bit. Environment variable ERMOD_LIBM_ERF (anything but 0).
//   2  ermod::erf_float: worked out in single precision throughout,
//      a quarter of the work of the first. Environment variable
//      ERMOD_FAST_ERF (anything but 0).
// The three differ in the last place of single precision: 0 is the
// nearest number in nearly all cases, 1 for 98 arguments in a hundred,
// 2 for three in four.
int& erf_choice() {
  static int choice = [] {
    if (!std::is_same_v<real_t, float>) return 1;
    const auto set = [](const char* name) {
      const char* env = std::getenv(name);
      return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
    };
    return set("ERMOD_LIBM_ERF") ? 1 : set("ERMOD_FAST_ERF") ? 2 : 0;
  }();
  return choice;
}

// The arrays of the picked sites are filled up to a multiple of this
// (see site_lanes): with AVX the number of single-precision elements
// the compiler takes at once. Without, filling up was measured to gain
// nothing.
#if defined(__AVX__)
constexpr int fill_unit = 8;
#else
constexpr int fill_unit = 1;
#endif

// out[j] = ermod::erf_single(arg[j]), or ermod::erf_float(arg[j]) if
// that is the choice, for j < n, the arrays holding
// "whole" elements, n rounded up to a multiple of fill_unit:
// several arguments at once over all of them where the processor has
// the instructions, else one by one for those that count. Single
// precision only (see erf_choice); the second form is there for the
// code to compile in double precision.
[[maybe_unused]] inline void erf_of_all(const int n, const int whole, const float* ERMOD_RESTRICT arg,
                                        float* ERMOD_RESTRICT out) {
  static_assert(fill_unit % ermod::erf_single_lanes() == 0, "the arrays are filled up to multiples of fill_unit");
  static_assert(16 % ermod::erf_float_lanes() == 0, "the arrays have room for 16 elements more");
  if (erf_choice() == 2) {
    // (up to 15 elements beyond "whole" are read and written: the
    // arrays have that room, see real_space_energy_one_thread)
    if (ermod::erf_float_lanes() > 1) {
      ermod::erf_float_padded(whole, arg, out);
    } else {
      for (int j = 0; j < n; ++j) out[j] = ermod::erf_float(arg[j]);
      for (int j = n; j < whole; ++j) out[j] = 0;
    }
  } else if (ermod::erf_single_lanes() > 1) {
    ermod::erf_single_padded(whole, arg, out);
  } else {
    for (int j = 0; j < n; ++j) out[j] = ermod::erf_single(arg[j]);
    for (int j = n; j < whole; ++j) out[j] = 0;
  }
}
[[maybe_unused]] inline void erf_of_all(const int n, const int whole, const double* ERMOD_RESTRICT arg,
                                        double* ERMOD_RESTRICT out) {
  for (int j = 0; j < n; ++j) out[j] = static_cast<double>(ermod::erf_single(static_cast<float>(arg[j])));
  for (int j = n; j < whole; ++j) out[j] = 0;
}

// lj and cl of the pairs of n sites of the solute with one site of a
// solvent molecule. Of the solute sites: coordinates (cx, cy, cz),
// charge (cq) and the Lennard-Jones parameters with the type of the
// solvent site (ce, cs); of the solvent site: coordinates (xj, yj, zj)
// and charge (qj). rst and arg are work space.
//
// The arrays hold "whole" elements, n rounded up to a multiple of
// fill_unit, those from n on being copies of a site (see the caller):
// the loops that the compiler turns into vector instructions run over
// all of them, so that no elements are left over to be done one by
// one, which costs more than the few pairs worked out in vain. What lj
// and cl hold from n on is of no meaning.
void site_lanes(const ermod::PairParams& p, const int n, const int whole, const real_t* ERMOD_RESTRICT cx,
                const real_t* ERMOD_RESTRICT cy, const real_t* ERMOD_RESTRICT cz,
                const real_t* ERMOD_RESTRICT cq, const real_t* ERMOD_RESTRICT ce,
                const real_t* ERMOD_RESTRICT cs, const real_t xj, const real_t yj, const real_t zj,
                const real_t qj, real_t* ERMOD_RESTRICT lj, real_t* ERMOD_RESTRICT cl,
                real_t* ERMOD_RESTRICT rst, real_t* ERMOD_RESTRICT arg) {
  const real_t one = 1, four = 4;
  const real_t screen = p.screen;
  if (p.periodic != 0) {
    const real_t h1 = p.half_cell[0], h2 = p.half_cell[1], h3 = p.half_cell[2];
    for (int j = 0; j < whole; ++j) {
      const real_t x1 = cx[j] - xj, x2 = cy[j] - yj, x3 = cz[j] - zj;
      const real_t a1 = h1 - std::fabs(h1 - std::fabs(x1));
      const real_t a2 = h2 - std::fabs(h2 - std::fabs(x2));
      const real_t a3 = h3 - std::fabs(h3 - std::fabs(x3));
      const real_t dis2 = a1 * a1 + a2 * a2 + a3 * a3;
      const real_t r = std::sqrt(dis2);
      const real_t invr2 = cs[j] / dis2;
      const real_t invr6 = invr2 * invr2 * invr2;
      lj[j] = four * ce[j] * invr6 * (invr6 - one);
      rst[j] = r;
      arg[j] = screen * r;
    }
  } else {
    for (int j = 0; j < whole; ++j) {
      const real_t a1 = cx[j] - xj, a2 = cy[j] - yj, a3 = cz[j] - zj;
      const real_t dis2 = a1 * a1 + a2 * a2 + a3 * a3;
      const real_t r = std::sqrt(dis2);
      const real_t invr2 = cs[j] / dis2;
      const real_t invr6 = invr2 * invr2 * invr2;
      lj[j] = four * ce[j] * invr6 * (invr6 - one);
      rst[j] = r;
      arg[j] = screen * r;
    }
  }

  const real_t upljcut = p.upljcut, lwljcut = p.lwljcut, reelcut = p.reelcut;
  if (erf_choice() == 1) {
    // that of the C library, for the pairs within the cutoff only
    for (int j = 0; j < n; ++j) cl[j] = (rst[j] >= reelcut) ? real_t(0) : std::erf(arg[j]);
    for (int j = n; j < whole; ++j) cl[j] = 0;
  } else {
    // for all pairs: cheaper than picking those within the cutoff
    erf_of_all(n, whole, arg, cl);
  }
  // The Coulomb term of every pair, then the cutoffs in a loop of
  // their own. In one loop the compiler moves the division to the pairs
  // within the cutoff, as the only ones that use it, and a loop with an
  // operation that is done for some elements only is turned into
  // vector instructions with AVX-512 alone.
  for (int j = 0; j < whole; ++j) {
    const real_t qq = cq[j] * qj;
    cl[j] = qq * (one - cl[j]) / rst[j];
  }
  for (int j = 0; j < whole; ++j) {
    const real_t r = rst[j];
    cl[j] = (r >= reelcut) ? real_t(0) : cl[j];
    lj[j] = (r > upljcut) ? real_t(0) : lj[j];
  }
  // a pair in the switching range of the Lennard-Jones term
  if (lwljcut < upljcut) {
    for (int j = 0; j < n; ++j) {
      const real_t r = rst[j];
      if (!(r > upljcut) && r > lwljcut)
        lj[j] = ermod::pair_energy(p, cx[j] - xj, cy[j] - yj, cz[j] - zj, ce[j], cs[j], cq[j] * qj).lj;
    }
  }
}

// How the sites of the solute within reach of a solvent molecule are
// picked: 0 = as suits the build, 1 = one by one (the loops in
// real_space_energy_one_thread). For the tests.
int& pick_method() {
  static int method = 0;
  return method;
}

#if defined(ERMOD_PICK_LANES)
// What near_molecules_lanes and pick_sites_lanes need of the vector
// instructions, for 16 single-precision numbers at a time (AVX-512)
// or 8 (AVX2). A mask is an unsigned number with one bit per element.
// The arithmetic itself is written with the operators of the vector
// types.
namespace lanes {
constexpr int width = ERMOD_PICK_LANES;
#if ERMOD_PICK_LANES == 16
typedef __m512 reals;
inline reals all(const float x) { return _mm512_set1_ps(x); }
inline reals load(const float* p) { return _mm512_loadu_ps(p); }
inline reals abs(const reals x) { return _mm512_abs_ps(x); }
// the smaller; y where they are equal or not numbers
inline reals smaller(const reals x, const reals y) { return _mm512_min_ps(x, y); }
inline reals nearest_whole(const reals x) {
  return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline unsigned greater(const reals x, const reals y) { return _mm512_cmp_ps_mask(x, y, _CMP_GT_OQ); }
inline unsigned not_greater(const reals x, const reals y) { return _mm512_cmp_ps_mask(x, y, _CMP_NGT_UQ); }
// the elements of x chosen by the mask, one after the other from dst
// on (16 elements are written)
inline void write_chosen(float* dst, const unsigned mask, const reals x) {
  _mm512_storeu_ps(dst, _mm512_maskz_compress_ps(static_cast<__mmask16>(mask), x));
}
// the same of the numbers first, first + 1, ...
inline void write_chosen_numbers(int* dst, const unsigned mask, const int first) {
  const __m512i numbers =
      _mm512_add_epi32(_mm512_set1_epi32(first), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
  _mm512_storeu_si512(dst, _mm512_maskz_compress_epi32(static_cast<__mmask16>(mask), numbers));
}
#else
typedef __m256 reals;
inline reals all(const float x) { return _mm256_set1_ps(x); }
inline reals load(const float* p) { return _mm256_loadu_ps(p); }
inline reals abs(const reals x) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x); }
inline reals smaller(const reals x, const reals y) { return _mm256_min_ps(x, y); }
inline reals nearest_whole(const reals x) {
  return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline unsigned greater(const reals x, const reals y) {
  return static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(x, y, _CMP_GT_OQ)));
}
inline unsigned not_greater(const reals x, const reals y) {
  return static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(x, y, _CMP_NGT_UQ)));
}
// AVX2 has no instruction that moves the chosen elements to the front:
// a table gives, for each of the 256 masks, where they are
struct Fronts {
  alignas(32) std::int32_t from[256][8];
};
constexpr Fronts fronts_table() {
  Fronts t{};
  for (int mask = 0; mask < 256; ++mask) {
    int n = 0;
    for (int j = 0; j < 8; ++j)
      if ((mask >> j) & 1) t.from[mask][n++] = j;
    for (; n < 8; ++n) t.from[mask][n] = 0;
  }
  return t;
}
inline constexpr Fronts fronts = fronts_table();
inline void write_chosen(float* dst, const unsigned mask, const reals x) {
  const __m256i from = _mm256_load_si256(reinterpret_cast<const __m256i*>(fronts.from[mask]));
  _mm256_storeu_ps(dst, _mm256_permutevar8x32_ps(x, from));
}
inline void write_chosen_numbers(int* dst, const unsigned mask, const int first) {
  const __m256i from = _mm256_load_si256(reinterpret_cast<const __m256i*>(fronts.from[mask]));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(_mm256_set1_epi32(first), from));
}
#endif
// the mask of the first "left" elements (all of them if left >= width)
inline unsigned first_elements(const int left) { return (left >= width) ? ((1u << width) - 1u) : ((1u << left) - 1u); }
}  // namespace lanes

// The sites of the solute within reach of a solvent molecule, several
// at a time (single precision): the test of the loops in
// real_space_energy_one_thread, and for the sites that pass it their
// numbers, coordinates and charges written one after the other, in
// order, into picked, cx, cy, cz and cq, which is what those loops and
// the copies after them produce. Moving the elements chosen by a mask
// to the front of a register does both the list and the copies.
//
// sx, sy, sz, sq: the sites of the solute, readable up to ismax
// rounded up to a multiple of 16. (c1, c2, c3): the centre of the
// solvent molecule. l, f: the cell lengths, and one and a half of them
// (see the caller). The outputs have room for 16 elements more than
// are picked.
//
// Returns the number of sites picked, or -1 if a site is so far
// outside the cell that the caller has to use the careful test.
//
// The squared distance may differ from that of the loops in the last
// place (the compiler is free to fuse products and sums in either), so
// a site just at the limit may be picked by one and not by the other.
// That limit is beyond the cutoffs by a margin, where the pair
// energies are zero either way.
inline int pick_sites_lanes(const bool periodic, const int ismax, const float* ERMOD_RESTRICT sx,
                            const float* ERMOD_RESTRICT sy, const float* ERMOD_RESTRICT sz,
                            const float* ERMOD_RESTRICT sq, const float c1, const float c2, const float c3,
                            const float* l, const float* f, const float limit2, int* ERMOD_RESTRICT picked,
                            float* ERMOD_RESTRICT cx, float* ERMOD_RESTRICT cy, float* ERMOD_RESTRICT cz,
                            float* ERMOD_RESTRICT cq) {
  const lanes::reals vc1 = lanes::all(c1), vc2 = lanes::all(c2), vc3 = lanes::all(c3);
  const lanes::reals vl1 = lanes::all(l[0]), vl2 = lanes::all(l[1]), vl3 = lanes::all(l[2]);
  const lanes::reals vf1 = lanes::all(f[0]), vf2 = lanes::all(f[1]), vf3 = lanes::all(f[2]);
  const lanes::reals vlimit = lanes::all(limit2);
  int n = 0;
  unsigned odd = 0;
  for (int is = 0; is < ismax; is += lanes::width) {
    const unsigned valid = lanes::first_elements(ismax - is);
    const lanes::reals x = lanes::load(sx + is), y = lanes::load(sy + is), z = lanes::load(sz + is);
    lanes::reals t1 = x - vc1, t2 = y - vc2, t3 = z - vc3;
    if (periodic) {
      t1 = lanes::abs(t1);
      t2 = lanes::abs(t2);
      t3 = lanes::abs(t3);
      odd |= valid & (lanes::greater(t1, vf1) | lanes::greater(t2, vf2) | lanes::greater(t3, vf3));
      // the nearer of the image in the cell and the next one
      t1 = lanes::smaller(lanes::abs(vl1 - t1), t1);
      t2 = lanes::smaller(lanes::abs(vl2 - t2), t2);
      t3 = lanes::smaller(lanes::abs(vl3 - t3), t3);
    }
    const lanes::reals dist2 = t1 * t1 + t2 * t2 + t3 * t3;
    // within reach: not (dist2 > limit2), as in the loops
    const unsigned near = valid & lanes::not_greater(dist2, vlimit);
    if (near != 0) {
      lanes::write_chosen_numbers(picked + n, near, is);
      lanes::write_chosen(cx + n, near, x);
      lanes::write_chosen(cy + n, near, y);
      lanes::write_chosen(cz + n, near, z);
      lanes::write_chosen(cq + n, near, lanes::load(sq + is));
      n += __builtin_popcount(near);
    }
  }
  return (odd != 0) ? -1 : n;
}

// The solvent molecules that may be within reach of a solute
// configuration, several at a time: the test of the two molecules as
// a whole, for all the solvent molecules, with the numbers k of those
// that pass it written into "passed", in order. wx, wy, wz, wr: the
// spheres of the solvent molecules, readable up to slvmax rounded up
// to a multiple of 16; (c1, c2, c3) and reach_slt: the centre of the
// solute and its radius plus the reach of the interactions; l and
// invl: the cell lengths and their inverses. "passed" has room for 16
// elements more than slvmax. Returns their number.
//
// The nearest image is found by rounding as in shortest_image_bound2;
// the squared distance may differ from the one there in the last
// place, which matters as little as in pick_sites_lanes.
inline int near_molecules_lanes(const bool periodic, const int slvmax, const float* ERMOD_RESTRICT wx,
                                const float* ERMOD_RESTRICT wy, const float* ERMOD_RESTRICT wz,
                                const float* ERMOD_RESTRICT wr, const float c1, const float c2, const float c3,
                                const float reach_slt, const float* l, const float* invl,
                                int* ERMOD_RESTRICT passed) {
  const lanes::reals vc1 = lanes::all(c1), vc2 = lanes::all(c2), vc3 = lanes::all(c3);
  const lanes::reals vl1 = lanes::all(l[0]), vl2 = lanes::all(l[1]), vl3 = lanes::all(l[2]);
  const lanes::reals vi1 = lanes::all(invl[0]), vi2 = lanes::all(invl[1]), vi3 = lanes::all(invl[2]);
  const lanes::reals vreach = lanes::all(reach_slt), margin = lanes::all(1.001f);
  int n = 0;
  for (int k = 0; k < slvmax; k += lanes::width) {
    const unsigned valid = lanes::first_elements(slvmax - k);
    lanes::reals t1 = vc1 - lanes::load(wx + k), t2 = vc2 - lanes::load(wy + k), t3 = vc3 - lanes::load(wz + k);
    if (periodic) {
      t1 = t1 - vl1 * lanes::nearest_whole(t1 * vi1);
      t2 = t2 - vl2 * lanes::nearest_whole(t2 * vi2);
      t3 = t3 - vl3 * lanes::nearest_whole(t3 * vi3);
    }
    const lanes::reals dist2 = t1 * t1 + t2 * t2 + t3 * t3;
    const lanes::reals limit = (vreach + lanes::load(wr + k)) * margin;
    const unsigned near = valid & lanes::not_greater(dist2, limit * limit);
    lanes::write_chosen_numbers(passed + n, near, k);
    n += __builtin_popcount(near);
  }
  return n;
}

// for the code to compile in double precision, where these are not used
[[maybe_unused]] inline int pick_sites_lanes(bool, int, const double*, const double*, const double*,
                                             const double*, double, double, double, const double*, const double*,
                                             double, int*, double*, double*, double*, double*) {
  return -1;
}
[[maybe_unused]] inline int near_molecules_lanes(bool, int, const double*, const double*, const double*,
                                                 const double*, double, double, double, double, const double*,
                                                 const double*, int*) {
  return -1;
}
#endif

// The work of the kernel below, pair of molecules by pair of
// molecules. sphere_slt (4, ncnt) and sphere_slv (4, slvmax) are the
// spheres of the molecules.
//
// For a solvent molecule, the sites of the solute within its reach are
// picked first and what the pair energies need of them is copied side
// by side: coordinates, charge, and the Lennard-Jones parameters with
// each type of site the molecule has. The sites of the solvent
// molecule are then taken one after the other, each with all the
// picked sites of the solute at once (site_lanes). The sum of a site
// of the solute over the sites of the molecule, and the sum of these
// over the sites of the solute, are formed in the order of the kernel.
bool real_space_energy_one_thread(const ermod::PairParams& p, const PairLayout& layout, const SystemSize& size,
                                  const int slvmax, const int ismax, const int* mol_begin_index,
                                  const int* numsite, const int* ljtype, const real_t* charge,
                                  const real_t* sitepos, const real_t* ljene_mat, const real_t* ljlensq_mat,
                                  const real_t* sphere_slt, const real_t* sphere_slv, const real_t reach,
                                  real_t* uvengy) {
  if (p.ljswitch != ermod::LJSWT_POT_CHM && p.ljswitch != ermod::LJSWT_POT_GMX) return false;
  if (p.periodic != 0 && p.is_cuboid == 0) return false;
  const bool use_tagpt = (layout.tagpt != nullptr);
  const int ntype = size.ljtype_max;
  const std::size_t nslv = static_cast<std::size_t>(slvmax);

  // Of the solute configuration: one array per coordinate and one for
  // the charges, so that the test of the sites is a loop over plain
  // arrays, which the compiler turns into vector instructions; "near"
  // (which sites are within reach of the solvent molecule at hand) is
  // read eight sites at a time. type_eps and type_sg2 (site, type):
  // the Lennard-Jones parameters of every site with every type.
  static std::vector<real_t> sx, sy, sz, sq, type_eps, type_sg2;
  static std::vector<unsigned char> near;
  // of the sites picked for a solvent molecule
  static std::vector<int> picked;
  static std::vector<real_t> cx, cy, cz, cq, ce, cs, lj, cl, rst, arg, pe;
  // room: the sites in whole blocks of 16, and 16 elements more for
  // the lists, which are written a block at a time
  const std::size_t nsite_padded = (static_cast<std::size_t>(ismax) + 15) / 16 * 16;
  for (std::vector<real_t>* v : {&sx, &sy, &sz, &sq, &cx, &cy, &cz, &cq, &ce, &cs, &lj, &cl, &rst, &arg, &pe})
    v->resize(nsite_padded + 16);
  type_eps.resize(nsite_padded * ntype);
  type_sg2.resize(nsite_padded * ntype);
  picked.resize(nsite_padded + 16);
  near.assign(nsite_padded, 0);
  // Of the solvent molecules: one array per coordinate of the centre
  // of the sphere and one for the radius, and the list of those that
  // pass the test of the molecules as a whole (near_molecules_lanes)
  static std::vector<real_t> wx, wy, wz, wr;
  static std::vector<int> passed;
  bool molecules_by_lanes = false;
#if defined(ERMOD_PICK_LANES)
  molecules_by_lanes = std::is_same_v<real_t, float> && pick_method() == 0 && ismax > 0 && slvmax > 0;
  if (molecules_by_lanes) {
    const std::size_t nslv_padded = (nslv + 15) / 16 * 16;
    for (std::vector<real_t>* v : {&wx, &wy, &wz, &wr}) v->resize(nslv_padded);
    passed.resize(nslv_padded + 16);
    for (std::size_t k = 0; k < nslv; ++k) {
      wx[k] = sphere_slv[4 * k];
      wy[k] = sphere_slv[4 * k + 1];
      wz[k] = sphere_slv[4 * k + 2];
      wr[k] = sphere_slv[4 * k + 3];
    }
  }
#endif
  const bool periodic = (p.periodic != 0);
  const real_t h1 = p.half_cell[0], h2 = p.half_cell[1], h3 = p.half_cell[2];
  const real_t l1 = h1 + h1, l2 = h2 + h2, l3 = h3 + h3;
  const real_t f1 = l1 + h1, f2 = l2 + h2, f3 = l3 + h3;  // beyond: not the nearest image by one step
  int tables_of = -1;  // the solute molecule type_eps and type_sg2 were made for

  for (int cnt = layout.cnt_begin; cnt < layout.cnt_end; ++cnt) {
    const int c = cnt - layout.cnt_begin;
    const int tagslt = (layout.sltlist != nullptr) ? layout.sltlist[cnt] : layout.tagslt;
    const int ati0 = mol_begin_index[tagslt - 1] - 1;
    const int pos0 = layout.shifted_solute ? ati0 + cnt * ismax : ati0;
    const real_t* const csph = sphere_slt + 4 * static_cast<std::size_t>(c);
    real_t* const uvcol = uvengy + nslv * cnt;
    for (int is = 0; is < ismax; ++is) {
      const real_t* const xs = sitepos + 3 * static_cast<std::size_t>(pos0 + is);
      sx[is] = xs[0];
      sy[is] = xs[1];
      sz[is] = xs[2];
    }
    if (tables_of != tagslt) {
      for (int is = 0; is < ismax; ++is) {
        const int ti = ljtype[ati0 + is] - 1;
        sq[is] = charge[ati0 + is];
        for (int t = 0; t < ntype; ++t) {
          type_eps[nsite_padded * t + is] = ljene_mat[ti + ntype * t];
          type_sg2[nsite_padded * t + is] = ljlensq_mat[ti + ntype * t];
        }
      }
      tables_of = tagslt;
    }

    // The solvent molecules to go through: all of them, or with
    // near_molecules_lanes those that pass the test of the molecules
    // as a whole. The others get what that test gives them below, zero
    // added; a molecule on the list gets it too, which changes nothing
    // (and a molecule without sites, which the test below lets
    // through, gets just that either way).
    int nloop = slvmax;
#if defined(ERMOD_PICK_LANES)
    if (molecules_by_lanes) {
      const real_t ls[3] = {l1, l2, l3};
      const real_t invl[3] = {real_t(1) / l1, real_t(1) / l2, real_t(1) / l3};
      nloop = near_molecules_lanes(periodic, slvmax, wx.data(), wy.data(), wz.data(), wr.data(), csph[0], csph[1],
                                   csph[2], csph[3] + reach, ls, invl, passed.data());
      if (use_tagpt) {
        for (int k = 0; k < slvmax; ++k)
          if (layout.tagpt[k] != tagslt) uvcol[k] = uvcol[k] + real_t(0);
      } else {
        for (int k = 0; k < slvmax; ++k) uvcol[k] = uvcol[k] + real_t(0);
      }
    }
#endif
    for (int at = 0; at < nloop; ++at) {
      const int k = molecules_by_lanes ? passed[at] : at;
      const int i = use_tagpt ? layout.tagpt[k] : k + 1;
      if (use_tagpt && i == tagslt) continue;
      const int atj0 = mol_begin_index[i - 1] - 1;
      const int jsmax = numsite[i - 1];
      const real_t* const ck = sphere_slv + 4 * static_cast<std::size_t>(k);

      // the two molecules as a whole
      if (!molecules_by_lanes && ismax > 0 && jsmax > 0) {
        const real_t dist2 = shortest_image_bound2(p, csph[0] - ck[0], csph[1] - ck[1], csph[2] - ck[2]);
        const real_t limit = (csph[3] + ck[3] + reach) * real_t(1.001);
        if (dist2 > limit * limit) {
          uvcol[k] = uvcol[k] + real_t(0);
          continue;
        }
      }
      if (ismax <= 0) continue;
      // The sites out of reach, or all of them if the molecule has no
      // sites, add zero each; adding it once, at any place among the
      // other sites, comes to the same.
      real_t uv = uvcol[k] + real_t(0);
      if (jsmax <= 0) {
        uvcol[k] = uv;
        continue;
      }
      const real_t site_limit = (ck[3] + reach) * real_t(1.001);
      const real_t site_limit2 = site_limit * site_limit;

      // ---- the sites of the solute within reach of this molecule:
      // their numbers in picked, in order, and their coordinates and
      // charges side by side in cx, cy, cz and cq
      int n = -1;
#if defined(ERMOD_PICK_LANES)
      if (std::is_same_v<real_t, float> && pick_method() == 0) {
        const real_t ls[3] = {l1, l2, l3}, fs[3] = {f1, f2, f3};
        n = pick_sites_lanes(periodic, ismax, sx.data(), sy.data(), sz.data(), sq.data(), ck[0], ck[1], ck[2], ls, fs,
                             site_limit2, picked.data(), cx.data(), cy.data(), cz.data(), cq.data());
      }
#endif
      if (n < 0) {
        // one by one (also when a site is far outside the cell)
        {
          const real_t c1 = ck[0], c2 = ck[1], c3 = ck[2];
          const real_t* ERMOD_RESTRICT px = sx.data();
          const real_t* ERMOD_RESTRICT py = sy.data();
          const real_t* ERMOD_RESTRICT pz = sz.data();
          unsigned char* ERMOD_RESTRICT pn = near.data();
          if (periodic) {
            int odd = 0;
            for (int is = 0; is < ismax; ++is) {
              real_t t1 = std::fabs(px[is] - c1), t2 = std::fabs(py[is] - c2), t3 = std::fabs(pz[is] - c3);
              odd |= (t1 > f1) | (t2 > f2) | (t3 > f3);
              // the nearer of the image in the cell and the next one:
              // the smaller of t and |l - t|, which is |l - t| exactly
              // when t > h (l = h + h). Both are worked out for every
              // site and one is chosen, for the reason given in
              // site_lanes.
              const real_t u1 = std::fabs(l1 - t1), u2 = std::fabs(l2 - t2), u3 = std::fabs(l3 - t3);
              t1 = (u1 < t1) ? u1 : t1;
              t2 = (u2 < t2) ? u2 : t2;
              t3 = (u3 < t3) ? u3 : t3;
              pn[is] = (t1 * t1 + t2 * t2 + t3 * t3 > site_limit2) ? 0 : 1;
            }
            if (odd != 0)  // sites far outside the cell: the careful way
              for (int is = 0; is < ismax; ++is)
                pn[is] = (shortest_image_bound2_quick(p, px[is] - c1, py[is] - c2, pz[is] - c3) > site_limit2) ? 0 : 1;
          } else {
            for (int is = 0; is < ismax; ++is) {
              const real_t t1 = px[is] - c1, t2 = py[is] - c2, t3 = pz[is] - c3;
              pn[is] = (t1 * t1 + t2 * t2 + t3 * t3 > site_limit2) ? 0 : 1;
            }
          }
        }
        // their numbers, in order
        n = 0;
        for (std::size_t first = 0; first < nsite_padded; first += 8) {
          std::uint64_t eight;
          std::memcpy(&eight, near.data() + first, 8);
          if (eight == 0) continue;
          for (int is = static_cast<int>(first); is < static_cast<int>(first) + 8; ++is) {
            picked[n] = is;
            n += near[is];
          }
        }
        for (int m = 0; m < n; ++m) {
          const int is = picked[m];
          cx[m] = sx[is];
          cy[m] = sy[is];
          cz[m] = sz[is];
          cq[m] = sq[is];
        }
      }
      if (n == 0) {
        uvcol[k] = uv;
        continue;
      }
      // filled up to a multiple of fill_unit with the last of them
      // (see site_lanes); the energies of these copies are not used
      const int whole = (n + fill_unit - 1) / fill_unit * fill_unit;
      for (int m = n; m < whole; ++m) {
        picked[m] = picked[n - 1];
        cx[m] = cx[n - 1];
        cy[m] = cy[n - 1];
        cz[m] = cz[n - 1];
        cq[m] = cq[n - 1];
      }
      for (int m = 0; m < whole; ++m) pe[m] = 0;

      // ---- the sites of the solvent molecule, each with all of them
      int tj_copied = -1;
      for (int js = 0; js < jsmax; ++js) {
        const int atj = atj0 + js;
        const int tj = ljtype[atj] - 1;
        if (tj != tj_copied) {
          const real_t* const row_eps = type_eps.data() + nsite_padded * tj;
          const real_t* const row_sg2 = type_sg2.data() + nsite_padded * tj;
          for (int m = 0; m < whole; ++m) {
            ce[m] = row_eps[picked[m]];
            cs[m] = row_sg2[picked[m]];
          }
          tj_copied = tj;
        }
        const real_t* const xj = sitepos + 3 * static_cast<std::size_t>(atj);
        site_lanes(p, n, whole, cx.data(), cy.data(), cz.data(), cq.data(), ce.data(), cs.data(), xj[0], xj[1], xj[2],
                   charge[atj], lj.data(), cl.data(), rst.data(), arg.data());
        const real_t* ERMOD_RESTRICT plj = lj.data();
        const real_t* ERMOD_RESTRICT pcl = cl.data();
        real_t* ERMOD_RESTRICT ppe = pe.data();
        for (int m = 0; m < whole; ++m) ppe[m] = ppe[m] + plj[m] + pcl[m];
      }
      for (int m = 0; m < n; ++m) uv = uv + pe[m];
      uvcol[k] = uv;
    }
  }
  return true;
}
#endif

// ---------------------------------------------------------------------
// The pair energies for a device with many threads: the pairs within
// reach put into a list first
//
// The kernel at the end of this file gives a thread to every pair of a
// solute configuration and a solvent molecule. Most threads end at the
// test of the spheres, and a thread that goes on shares its group of
// 32 (a warp of a GPU) with threads that have ended, or that pass over
// the site it is working on: the group takes as long as its busiest
// thread while most of it idles. Here the work is put into lists
// first, so that threads next to each other have the same to do:
//
//   pairs of molecules   those that pass the test of the spheres, each
//                        pair tested by a thread of its own; then one
//                        thread per listed pair does what the kernel
//                        does for that pair;
//   sites (on request)   for every listed pair, the sites of the
//                        solute that pass the test against the sphere
//                        of the solvent molecule. One thread per
//                        listed site then works out the sum over the
//                        sites of the solvent molecule, and one thread
//                        per listed pair adds these sums in the order
//                        of the sites.
//
// With a solute of 272 sites in 10000 water molecules, a quarter of
// the pairs of molecules are listed, and 43 sites for each of them. On
// a GPU the list of pairs made the real-space part 2.7 times faster,
// and the list of sites 3.5 times. The first needs 6 bytes of device
// memory per pair of a solute configuration and a solvent molecule (as
// much again as the energies themselves, and half more), the second in
// addition 12 bytes per listed site, a few hundred megabytes in that
// example. The list of sites is made unless the environment variable
// ERMOD_SITE_LIST is 0, and never beyond site_limit() listed sites in
// one call: a call with more is done with the list of pairs alone. It
// was first made on request only; on three devices (GeForce RTX 4080
// SUPER, H100, MI300A) no run was slower with it, and those with a
// solute of 34 or of 272 sites were 6 to 13 % faster.
//
// Sorting the solvent molecules into cells first, so that only the
// cells near a solute configuration are looked at, was tried and
// brought nothing: testing every pair is a small part of the time.
//
// The energies are those of the kernel bit for bit: the same terms,
// added in the same order, each element written by a single thread.
// The places in the lists are handed out by counters that the threads
// advance; in which order they do so decides where an entry lies, not
// what is added to what.

// What is listed: 0 = nothing (the kernel over all pairs), 1 = the
// pairs of molecules, 2 = the sites too, 3 = the pairs of molecules,
// with one thread for every site of the solute in a listed pair.
// Negative: as the program decides, that is, for a device with many
// threads, 3 when the listed pairs are few (short_pair_list) and
// otherwise 2 or, with ERMOD_SITE_LIST=0, 1; and the batches of a
// single thread for Kokkos Serial. Other than negative for the tests
// only; there 4 = the lists, with the choice of the program among
// them.
int& list_forced() {
  static int way = -1;
  return way;
}
// Listed pairs times sites of the solute up to which every such site
// gets a thread of its own (way 3). That form keeps one number per
// thread, 4 or 8 bytes: 16 MB at most in single precision.
//
// A thread per listed pair goes through all the sites of the solute
// one after the other. With few listed pairs (a solution system: one
// solute molecule, some thousand solvent molecules within reach) the
// device then waits for a few long threads: 2579 threads of 272 sites
// took 0.25 ms, where the 5.2e5 threads of 200 insertions took 2.9 ms.
std::int64_t& short_pair_list() {
  static std::int64_t n = 4 * 1000 * 1000;
  return n;
}
bool site_list_wanted() {
  static const bool on = [] {
    // made unless ERMOD_SITE_LIST is 0
    const char* env = std::getenv("ERMOD_SITE_LIST");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return on;
}
// Measurement, for developers: with the environment variable
// ERMOD_REAL_TIMING set, every step of the lists waits for the device
// before the clock is read, and the sums are printed at the end of the
// run, with the numbers of pairs and sites listed.
//
// What it showed on a GPU (solute of 272 sites in 10000 water
// molecules, 200 configurations a call, 100 calls; 52 million pairs of
// molecules listed, 43.5 sites within reach for each):
//
//                                list of pairs   list of sites
//   spheres of the molecules         0.015           0.015
//   list of the pairs                0.006           0.006
//   sites within reach counted         -             0.031
//   list of the sites                  -             0.070
//   energies                         0.290           0.068
//   sums of the listed sites           -             0.035
//
// Tried and given up: with the list of pairs alone, a thread has a site
// to work on in one step out of six. To give every thread a site in
// every step without a list of sites, the sites within reach were
// noted as the bits of a mask for every listed pair, the pairs put in
// the order of their number of such sites, and one thread per pair
// went through its bits. The energies then took 0.37 s, and 0.35 s
// with that order kept within each solute configuration: more than
// with the list of pairs, for a sixth of the steps. So what the list
// of sites gains is not that no thread idles. What it has and the
// others lack is that the threads next to each other read the same
// memory (consecutive sites of one solute configuration against one
// solvent molecule); with the pairs in order, every thread of a group
// reads the coordinates of another site, and of another molecule.
// That reading fits the measurements; it was not checked further.
bool env_set(const char* name) {
  const char* env = std::getenv(name);
  return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
}
bool real_timing() {
  static const bool on = env_set("ERMOD_REAL_TIMING");
  return on;
}
struct RealTimes {
  enum Step { spheres, solvent_spheres, list, count, fill, energy, sum, nstep };
  double seconds[nstep] = {0, 0, 0, 0, 0, 0, 0};
  // the preparation (realspace.cpp): coordinates into the cell on the
  // host, and to the device
  double prepare[2] = {0, 0};
  long prepared = 0;
  long calls = 0, with_sites = 0, by_site = 0;
  double pairs = 0, listed = 0, sites = 0;
};
RealTimes& real_times() {
  static RealTimes t;
  return t;
}
void real_times_print() {
  RealTimes& t = real_times();
  if (real_timing() && t.prepared > 0)
    std::fprintf(stderr,
                 "\nReal space, coordinates (ERMOD_REAL_TIMING): %ld times, seconds\n"
                 "   %-38s %8.3f\n   %-38s %8.3f\n",
                 t.prepared, "sites into the cell (host)", t.prepare[0], "coordinates to the device", t.prepare[1]);
  if (real_timing() && t.calls > 0) {
    static const char* const names[RealTimes::nstep] = {
        "spheres of the solute",      "spheres of the solvent", "list of the pairs of molecules",
        "sites within reach counted", "list of the sites",      "energies",
        "sums over the sites"};
    double total = 0;
    for (int i = 0; i < RealTimes::nstep; ++i) total += t.seconds[i];
    std::fprintf(stderr,
                 "\nReal space (ERMOD_REAL_TIMING): %ld calls (%ld with the list of sites, %ld with a thread per "
                 "site of the solute)\n"
                 "   pairs of molecules %.4g, listed %.4g (%.1f %%)",
                 t.calls, t.with_sites, t.by_site, t.pairs, t.listed,
                 t.pairs > 0 ? 100.0 * t.listed / t.pairs : 0.0);
    if (t.sites > 0) std::fprintf(stderr, ", sites within reach %.4g (%.1f a listed pair)", t.sites, t.sites / t.listed);
    std::fprintf(stderr, "\n   seconds\n");
    for (int i = 0; i < RealTimes::nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], t.seconds[i],
                   total > 0 ? 100.0 * t.seconds[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }
  t = RealTimes();
}

// the most sites listed in one call (8 bytes each, and room to grow)
std::int64_t& site_limit() {
  static std::int64_t n = 96 * 1000 * 1000;
  return n;
}

struct Lists {
  ermod::DeviceView<int*> counter;                 // 0: listed pairs, 1: listed sites
  ermod::DeviceView<int*> pair;                    // listed pairs: configuration * slvmax + molecule
  ermod::DeviceView<int*> site_first, site_count;  // of each listed pair
  ermod::DeviceView<int*> entry;                   // listed sites: pair in the list * ismax + site
  ermod::DeviceView<real_t*> value;                // their sums
  ermod::DeviceView<real_t*> by_site;              // way 3: the sum of every site of the solute, per listed pair
  std::int64_t last_pairs = 0, last_sites = 0;     // of the last call, for the tests
  int last_way = 0;                                // 1, 2 or 3: what the last call did
  template <class V>
  static void grow(V& v, const char* name, const std::size_t n) {
    if (v.extent(0) >= n) return;
    v = V();
    v = V(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), n + n / 2);
  }
};
Lists& lists() {
  static Lists l;
  return l;
}

// way: 1 = a thread per listed pair, 2 = the sites listed too, 3 = a
// thread per site of the solute in a listed pair; -1 = 3 if the listed
// pairs are few, else 1; -2 = 3 if few, else 2.
bool real_space_energy_listed(const int way, const ermod::PairParams& p, const PairLayout& layout,
                              const SystemSize& size, const int slvmax, const int ismax,
                              const int* mol_begin_index_p, const int* numsite_p, const int* ljtype_p,
                              const real_t* charge_p, const real_t* sitepos_p, const real_t* ljene_mat_p,
                              const real_t* ljlensq_mat_p, real_t* uvengy_p,
                              const ermod::DeviceView<real_t**>& solute_sphere,
                              const ermod::DeviceView<real_t**>& solvent_sphere, const real_t reach) {
  using Range = Kokkos::RangePolicy<ermod::ExecSpace>;
  const int cnt_begin = layout.cnt_begin;
  const int ncnt = layout.cnt_end - layout.cnt_begin;
  if (ismax <= 0) return false;  // nothing to list

  const bool use_sltlist = (layout.sltlist != nullptr);
  const bool use_tagpt = (layout.tagpt != nullptr);
  const bool shifted_solute = layout.shifted_solute;
  const int tagslt_fixed = layout.tagslt;

  const ResidentView<const int*> sltlist(layout.sltlist, use_sltlist ? layout.cnt_end : 0);
  const ResidentView<const int*> tagpt(layout.tagpt, use_tagpt ? slvmax : 0);
  const ResidentView<const int*> mol_begin_index(mol_begin_index_p, size.nummol + 1);
  const ResidentView<const int*> numsite(numsite_p, size.nummol);
  const ResidentView<const int*> ljtype(ljtype_p, size.numatm);
  const ResidentView<const real_t*> charge(charge_p, size.numatm);
  const ResidentView<const real_t**> sitepos(sitepos_p, 3, size.numatm_ext);
  const ResidentView<const real_t**> ljene_mat(ljene_mat_p, size.ljtype_max, size.ljtype_max);
  const ResidentView<const real_t**> ljlensq_mat(ljlensq_mat_p, size.ljtype_max, size.ljtype_max);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, layout.cnt_end);

  // for ERMOD_REAL_TIMING: the time since the last lap goes to a step
  const bool timing = real_timing();
  RealTimes& times = real_times();
  Kokkos::Timer timer;
  const auto lap = [&](const RealTimes::Step step) {
    if (!timing) return;
    Kokkos::fence("ermod::realcal::timing");
    times.seconds[step] += timer.seconds();
    timer.reset();
  };

  Lists& L = lists();
  if (L.counter.extent(0) == 0) L.counter = ermod::DeviceView<int*>("ermod::realcal::list_counters", 2);
  Kokkos::deep_copy(L.counter, 0);
  Lists::grow(L.pair, "ermod::realcal::listed_pairs", static_cast<std::size_t>(ncnt) * slvmax);
  const ermod::DeviceView<int*> counter = L.counter, pair = L.pair;

  // ---- the list of the pairs of molecules
  Kokkos::parallel_for(
      "ermod::realcal::list_pairs", Range(0, ncnt * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int c = idx / slvmax;
        const int k = idx - c * slvmax;
        const int cnt = cnt_begin + c;
        const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
        const int i = use_tagpt ? tagpt(k) : k + 1;
        if (use_tagpt && i == tagslt) return;
        if (numsite(i - 1) > 0 && !out_of_reach(p, solute_sphere, c, solvent_sphere, k, reach))
          pair(Kokkos::atomic_fetch_add(&counter(0), 1)) = idx;
        else
          uvengy(k, cnt) = uvengy(k, cnt) + real_t(0);  // as the kernel does
      });
  int npairs = 0;
  Kokkos::deep_copy(npairs, Kokkos::subview(counter, 0));
  L.last_pairs = npairs;
  L.last_sites = 0;
  lap(RealTimes::list);
  if (timing) {
    ++times.calls;
    times.pairs += static_cast<double>(ncnt) * slvmax;
    times.listed += npairs;
  }
  L.last_way = 1;
  if (npairs <= 0) return true;

  // ---- few listed pairs: one thread for every site of the solute in
  // a listed pair, which does what the thread of the pair does for
  // that site and keeps the sum; then one thread per listed pair adds
  // the sums in the order of the sites. The same additions in the
  // same order as with a thread per pair.
  const std::int64_t all_sites = static_cast<std::int64_t>(npairs) * ismax;
  const bool by_site = (way == 3 || (way < 0 && all_sites <= short_pair_list())) &&
                       all_sites <= std::numeric_limits<int>::max();
  if (by_site) {
    L.last_way = 3;
    Lists::grow(L.by_site, "ermod::realcal::sums_by_site", static_cast<std::size_t>(all_sites));
    const ermod::DeviceView<real_t*> value = L.by_site;
    Kokkos::parallel_for(
        "ermod::realcal::listed_pairs_by_site", Range(0, static_cast<int>(all_sites)),
        KOKKOS_LAMBDA(const int t) {
          const int e = t / ismax;
          const int is = t - e * ismax;
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int i = use_tagpt ? tagpt(k) : k + 1;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          const int atj0 = mol_begin_index(i - 1) - 1;
          const int jsmax = numsite(i - 1);

          const real_t ck1 = solvent_sphere(0, k), ck2 = solvent_sphere(1, k), ck3 = solvent_sphere(2, k);
          const real_t limit = (solvent_sphere(3, k) + reach) * real_t(1.001);
          const real_t site_limit2 = limit * limit;

          const int ati = ati0 + is;
          const real_t xi = sitepos(0, pos0 + is);
          const real_t yi = sitepos(1, pos0 + is);
          const real_t zi = sitepos(2, pos0 + is);
          if (shortest_image_bound2_quick(p, xi - ck1, yi - ck2, zi - ck3) > site_limit2) {
            value(t) = real_t(0);  // the thread of the pair adds zero for this site
            return;
          }
          const int ti = ljtype(ati) - 1;
          const real_t qi = charge(ati);

          real_t pairep = 0;
          for (int js = 0; js < jsmax; ++js) {
            const int atj = atj0 + js;
            const int tj = ljtype(atj) - 1;
            const ermod::PairEnergy en = ermod::pair_energy(
                p, xi - sitepos(0, atj), yi - sitepos(1, atj),
                zi - sitepos(2, atj), ljene_mat(ti, tj), ljlensq_mat(ti, tj),
                qi * charge(atj));
            pairep = pairep + en.lj + en.cl;
          }
          value(t) = pairep;
        });
    lap(RealTimes::energy);
    Kokkos::parallel_for(
        "ermod::realcal::sum_by_site", Range(0, npairs),
        KOKKOS_LAMBDA(const int e) {
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          real_t uv = uvengy(k, cnt);
          const int first = e * ismax;
          for (int is = 0; is < ismax; ++is) uv = uv + value(first + is);
          uvengy(k, cnt) = uv;
        });
    lap(RealTimes::sum);
    if (timing) ++times.by_site;
    return true;
  }

  // ---- the list of the sites, if asked for and if it is not too long
  const bool sites_wanted = (way == 2 || way == -2);
  bool with_sites = sites_wanted && static_cast<std::int64_t>(npairs) * ismax <= std::numeric_limits<int>::max();
  int nentry = 0;
  if (with_sites) {
    Lists::grow(L.site_first, "ermod::realcal::site_first", npairs);
    Lists::grow(L.site_count, "ermod::realcal::site_count", npairs);
    const ermod::DeviceView<int*> site_first = L.site_first, site_count = L.site_count;
    Kokkos::parallel_for(
        "ermod::realcal::count_sites", Range(0, npairs),
        KOKKOS_LAMBDA(const int e) {
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          const real_t ck1 = solvent_sphere(0, k), ck2 = solvent_sphere(1, k), ck3 = solvent_sphere(2, k);
          const real_t limit = (solvent_sphere(3, k) + reach) * real_t(1.001);
          const real_t site_limit2 = limit * limit;
          int n = 0;
          for (int is = 0; is < ismax; ++is)
            if (!(shortest_image_bound2_quick(p, sitepos(0, pos0 + is) - ck1, sitepos(1, pos0 + is) - ck2,
                                              sitepos(2, pos0 + is) - ck3) > site_limit2))
              ++n;
          site_count(e) = n;
          site_first(e) = Kokkos::atomic_fetch_add(&counter(1), n);
        });
    Kokkos::deep_copy(nentry, Kokkos::subview(counter, 1));
    lap(RealTimes::count);
    if (nentry > site_limit()) with_sites = false;
  }

  if (with_sites) {
    L.last_way = 2;
    L.last_sites = nentry;
    Lists::grow(L.entry, "ermod::realcal::listed_sites", nentry);
    Lists::grow(L.value, "ermod::realcal::site_sums", nentry);
    const ermod::DeviceView<int*> site_first = L.site_first, site_count = L.site_count, entry = L.entry;
    const ermod::DeviceView<real_t*> value = L.value;
    Kokkos::parallel_for(
        "ermod::realcal::list_sites", Range(0, npairs),
        KOKKOS_LAMBDA(const int e) {
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          const real_t ck1 = solvent_sphere(0, k), ck2 = solvent_sphere(1, k), ck3 = solvent_sphere(2, k);
          const real_t limit = (solvent_sphere(3, k) + reach) * real_t(1.001);
          const real_t site_limit2 = limit * limit;
          int at = site_first(e);
          for (int is = 0; is < ismax; ++is)
            if (!(shortest_image_bound2_quick(p, sitepos(0, pos0 + is) - ck1, sitepos(1, pos0 + is) - ck2,
                                              sitepos(2, pos0 + is) - ck3) > site_limit2))
              entry(at++) = e * ismax + is;
        });
    lap(RealTimes::fill);

    // one thread per listed site: the sum over the sites of the
    // solvent molecule, as in the kernel
    Kokkos::parallel_for(
        "ermod::realcal::listed_sites", Range(0, nentry),
        KOKKOS_LAMBDA(const int t) {
          const int code = entry(t);
          const int e = code / ismax;
          const int is = code - e * ismax;
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int i = use_tagpt ? tagpt(k) : k + 1;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          const int atj0 = mol_begin_index(i - 1) - 1;
          const int jsmax = numsite(i - 1);

          const int ati = ati0 + is;
          const real_t xi = sitepos(0, pos0 + is);
          const real_t yi = sitepos(1, pos0 + is);
          const real_t zi = sitepos(2, pos0 + is);
          const int ti = ljtype(ati) - 1;
          const real_t qi = charge(ati);

          real_t pairep = 0;
          for (int js = 0; js < jsmax; ++js) {
            const int atj = atj0 + js;
            const int tj = ljtype(atj) - 1;
            const ermod::PairEnergy en = ermod::pair_energy(
                p, xi - sitepos(0, atj), yi - sitepos(1, atj),
                zi - sitepos(2, atj), ljene_mat(ti, tj), ljlensq_mat(ti, tj),
                qi * charge(atj));
            pairep = pairep + en.lj + en.cl;
          }
          value(t) = pairep;
        });
    lap(RealTimes::energy);

    // one thread per listed pair: the sums in the order of the sites.
    // (The kernel adds zero for a site it passes over; that changes
    // nothing once zero has been added here.)
    Kokkos::parallel_for(
        "ermod::realcal::sum_listed_sites", Range(0, npairs),
        KOKKOS_LAMBDA(const int e) {
          const int idx = pair(e);
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int cnt = cnt_begin + c;
          real_t uv = uvengy(k, cnt) + real_t(0);
          const int first = site_first(e), last = first + site_count(e);
          for (int t = first; t < last; ++t) uv = uv + value(t);
          uvengy(k, cnt) = uv;
        });
    lap(RealTimes::sum);
    if (timing) {
      ++times.with_sites;
      times.sites += nentry;
    }
    return true;
  }

  // ---- one thread per listed pair, which does what the kernel does
  // for the pair
  Kokkos::parallel_for(
      "ermod::realcal::listed_pairs", Range(0, npairs),
      KOKKOS_LAMBDA(const int e) {
        const int idx = pair(e);
        const int c = idx / slvmax;
        const int k = idx - c * slvmax;
        const int cnt = cnt_begin + c;
        const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
        const int i = use_tagpt ? tagpt(k) : k + 1;
        const int ati0 = mol_begin_index(tagslt - 1) - 1;
        const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
        const int atj0 = mol_begin_index(i - 1) - 1;
        const int jsmax = numsite(i - 1);

        const real_t ck1 = solvent_sphere(0, k), ck2 = solvent_sphere(1, k), ck3 = solvent_sphere(2, k);
        const real_t limit = (solvent_sphere(3, k) + reach) * real_t(1.001);
        const real_t site_limit2 = limit * limit;

        real_t uv = uvengy(k, cnt);
        for (int is = 0; is < ismax; ++is) {
          const int ati = ati0 + is;
          const real_t xi = sitepos(0, pos0 + is);
          const real_t yi = sitepos(1, pos0 + is);
          const real_t zi = sitepos(2, pos0 + is);
          if (shortest_image_bound2_quick(p, xi - ck1, yi - ck2, zi - ck3) > site_limit2) {
            uv = uv + real_t(0);
            continue;
          }
          const int ti = ljtype(ati) - 1;
          const real_t qi = charge(ati);

          real_t pairep = 0;
          for (int js = 0; js < jsmax; ++js) {
            const int atj = atj0 + js;
            const int tj = ljtype(atj) - 1;
            const ermod::PairEnergy en = ermod::pair_energy(
                p, xi - sitepos(0, atj), yi - sitepos(1, atj),
                zi - sitepos(2, atj), ljene_mat(ti, tj), ljlensq_mat(ti, tj),
                qi * charge(atj));
            pairep = pairep + en.lj + en.cl;
          }
          uv = uv + pairep;
        }
        uvengy(k, cnt) = uv;
      });
  lap(RealTimes::energy);
  return true;
}

void real_space_energy(const char* label, const ermod::PairParams& params,
                       const PairLayout& layout, const SystemSize& size,
                       const int slvmax, const int ismax,
                       const int* mol_begin_index_p, const int* numsite_p,
                       const int* ljtype_p, const real_t* charge_p,
                       const real_t* sitepos_p, const real_t* ljene_mat_p,
                       const real_t* ljlensq_mat_p, real_t* uvengy_p) {
  const ermod::PairParams p = params;
  if (p.ljswitch < ermod::LJSWT_POT_CHM || p.ljswitch > ermod::LJSWT_FRC_GMX)
    Kokkos::abort("ermod realcal: unknown ljswitch");

  const int cnt_begin = layout.cnt_begin;
  const int ncnt = layout.cnt_end - layout.cnt_begin;
  if (ncnt <= 0 || slvmax <= 0) return;
  if (static_cast<std::int64_t>(ncnt) * slvmax >
      std::numeric_limits<int>::max())
    Kokkos::abort("ermod realcal: too many solute-solvent pairs for one kernel");

  const bool use_sltlist = (layout.sltlist != nullptr);
  const bool use_tagpt = (layout.tagpt != nullptr);
  const bool shifted_solute = layout.shifted_solute;
  const int tagslt_fixed = layout.tagslt;

  const ResidentView<const int*> sltlist(layout.sltlist,
                                         use_sltlist ? layout.cnt_end : 0);
  const ResidentView<const int*> tagpt(layout.tagpt, use_tagpt ? slvmax : 0);
  const ResidentView<const int*> mol_begin_index(mol_begin_index_p,
                                                 size.nummol + 1);
  const ResidentView<const int*> numsite(numsite_p, size.nummol);
  const ResidentView<const int*> ljtype(ljtype_p, size.numatm);
  const ResidentView<const real_t*> charge(charge_p, size.numatm);
  const ResidentView<const real_t**> sitepos(sitepos_p, 3, size.numatm_ext);
  const ResidentView<const real_t**> ljene_mat(ljene_mat_p, size.ljtype_max,
                                               size.ljtype_max);
  const ResidentView<const real_t**> ljlensq_mat(ljlensq_mat_p,
                                                 size.ljtype_max,
                                                 size.ljtype_max);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, layout.cnt_end);

  // ---- the spheres of the solute configurations and of the solvent
  // molecules (see the top of the file)
  const int mode = pretest_mode();
  const bool pretest = (mode != 0);
  const real_t reach = (p.upljcut > p.reelcut) ? p.upljcut : p.reelcut;
  Spheres& sph = spheres();
  Kokkos::Timer sphere_timer;  // for ERMOD_REAL_TIMING
  if (pretest) {
    Spheres::grow(sph.solute, "ermod::realcal::solute_spheres", ncnt);
    Spheres::grow(sph.solvent, "ermod::realcal::solvent_spheres", slvmax);
  }
  const ermod::DeviceView<real_t**> solute_sphere = sph.solute, solvent_sphere = sph.solvent;
  if (pretest) {
    // The sphere of a solute configuration in two steps, with the
    // values of molecule_sphere. One thread per configuration going
    // through all the sites twice, each time with the divisions that
    // bring a site next to the first one, is a long thread, and with
    // one solute molecule the only one: so first one thread per site
    // for its place relative to the first site, then one thread per
    // configuration for the sums over them, in the order of the sites.
    const std::int64_t nsite_all = static_cast<std::int64_t>(ncnt) * (ismax > 0 ? ismax : 0);
    if (nsite_all > std::numeric_limits<int>::max()) Kokkos::abort("ermod realcal: too many sites of the solute");
    Spheres::grow(sph.offset, "ermod::realcal::solute_offsets", static_cast<std::size_t>(nsite_all), 3);
    const ermod::DeviceView<real_t**> offset = sph.offset;
    Kokkos::parallel_for(
        "ermod::realcal::solute_offsets", Kokkos::RangePolicy<ermod::ExecSpace>(0, static_cast<int>(nsite_all)),
        KOKKOS_LAMBDA(const int t) {
          const int c = t / ismax;
          const int is = t - c * ismax;
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          real_t u1 = sitepos(0, pos0 + is) - sitepos(0, pos0);
          real_t u2 = sitepos(1, pos0 + is) - sitepos(1, pos0);
          real_t u3 = sitepos(2, pos0 + is) - sitepos(2, pos0);
          nearby_image(p, u1, u2, u3);
          offset(0, t) = u1;
          offset(1, t) = u2;
          offset(2, t) = u3;
        });
    Kokkos::parallel_for(
        "ermod::realcal::solute_spheres", Kokkos::RangePolicy<ermod::ExecSpace>(0, ncnt),
        KOKKOS_LAMBDA(const int c) {
          if (ismax <= 0) {
            for (int d = 0; d < 4; ++d) solute_sphere(d, c) = 0;
            return;
          }
          const int cnt = cnt_begin + c;
          const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
          const int t0 = c * ismax;
          real_t m1 = 0, m2 = 0, m3 = 0;
          for (int is = 0; is < ismax; ++is) {
            m1 += offset(0, t0 + is);
            m2 += offset(1, t0 + is);
            m3 += offset(2, t0 + is);
          }
          m1 /= static_cast<real_t>(ismax);
          m2 /= static_cast<real_t>(ismax);
          m3 /= static_cast<real_t>(ismax);
          real_t r2 = 0;
          for (int is = 0; is < ismax; ++is) {
            const real_t u1 = offset(0, t0 + is) - m1, u2 = offset(1, t0 + is) - m2, u3 = offset(2, t0 + is) - m3;
            const real_t d2 = u1 * u1 + u2 * u2 + u3 * u3;
            if (d2 > r2) r2 = d2;
          }
          solute_sphere(0, c) = sitepos(0, pos0) + m1;
          solute_sphere(1, c) = sitepos(1, pos0) + m2;
          solute_sphere(2, c) = sitepos(2, pos0) + m3;
          solute_sphere(3, c) = Kokkos::sqrt(r2);
        });
    if (real_timing()) {
      Kokkos::fence("ermod::realcal::timing");
      real_times().seconds[RealTimes::spheres] += sphere_timer.seconds();
      sphere_timer.reset();
    }
    // In a solution system the solvent molecules of the call include
    // the solute molecules themselves (their pairs with themselves are
    // left out later). The sphere of such a molecule has just been
    // made, from the same sites: it is taken from there, since made
    // here it is one thread going through all the sites of the solute
    // twice, which the other threads then wait for (0.09 ms a call for
    // a solute of 272 sites, against 0.01 ms for 10000 water molecules
    // alone).
    const bool solute_among_solvent = use_sltlist && use_tagpt && !shifted_solute && ncnt <= 8;
    Kokkos::parallel_for(
        "ermod::realcal::solvent_spheres", Kokkos::RangePolicy<ermod::ExecSpace>(0, slvmax),
        KOKKOS_LAMBDA(const int k) {
          const int i = use_tagpt ? tagpt(k) : k + 1;
          if (solute_among_solvent)
            for (int c = 0; c < ncnt; ++c)
              if (sltlist(cnt_begin + c) == i) {
                for (int d = 0; d < 4; ++d) solvent_sphere(d, k) = solute_sphere(d, c);
                return;
              }
          molecule_sphere(p, sitepos, mol_begin_index(i - 1) - 1, numsite(i - 1), solvent_sphere, k);
        });
  }

  if (real_timing() && pretest) {
    Kokkos::fence("ermod::realcal::timing");
    real_times().seconds[RealTimes::solvent_spheres] += sphere_timer.seconds();
  }

  // ---- which form: the batches of a single thread on the host, the
  // lists for a device with many threads (or what a test asks for)
  bool done = false;
  bool one_thread = false;
#if defined(KOKKOS_ENABLE_SERIAL)
  one_thread = std::is_same_v<ermod::ExecSpace, Kokkos::Serial> && !ermod::many_thread_paths();
#endif
  int listed = list_forced();
  if (listed < 0) listed = one_thread ? 0 : 4;
  // 4: the lists, with the choice of the program among them
  if (listed == 4) listed = site_list_wanted() ? -2 : -1;
  if (pretest && listed != 0)
    done = real_space_energy_listed(listed, p, layout, size, slvmax, ismax, mol_begin_index_p, numsite_p,
                                    ljtype_p, charge_p, sitepos_p, ljene_mat_p, ljlensq_mat_p, uvengy_p,
                                    solute_sphere, solvent_sphere, reach);
#if defined(KOKKOS_ENABLE_SERIAL)
  if (!done && pretest && one_thread && list_forced() < 0)
    done = real_space_energy_one_thread(p, layout, size, slvmax, ismax, mol_begin_index_p, numsite_p, ljtype_p,
                                        charge_p, sitepos_p, ljene_mat_p, ljlensq_mat_p, sph.solute.data(),
                                        sph.solvent.data(), reach, uvengy_p);
#endif

  // What is left: without the test of the spheres (in the tests), and
  // where nothing was listed.
  // One thread per (solute configuration, solvent molecule). The site
  // loops run inside the thread, so each uvengy element has a single
  // writer: no atomic update is needed and the result does not depend
  // on how the threads are scheduled.
  if (!done)
    Kokkos::parallel_for(
      label, Kokkos::RangePolicy<ermod::ExecSpace>(0, ncnt * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int c = idx / slvmax;
        const int k = idx - c * slvmax;
        const int cnt = cnt_begin + c;

        const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
        const int i = use_tagpt ? tagpt(k) : k + 1;
        if (use_tagpt && i == tagslt) return;

        // sites of the solute: charge and LJ type are those of the
        // molecule; the coordinates may belong to an inserted copy
        const int ati0 = mol_begin_index(tagslt - 1) - 1;
        const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
        const int atj0 = mol_begin_index(i - 1) - 1;
        const int jsmax = numsite(i - 1);

        if (pretest && ismax > 0 && jsmax > 0 &&
            out_of_reach(p, solute_sphere, c, solvent_sphere, k, reach)) {
          // what the loops below come to when every pair gives zero
          uvengy(k, cnt) = uvengy(k, cnt) + real_t(0);
          return;
        }

        // the sphere of the solvent molecule, for the test of the
        // single sites of the solute
        const bool site_test = pretest && jsmax > 0;
        real_t ck1 = 0, ck2 = 0, ck3 = 0, site_limit2 = 0;
        if (site_test) {
          ck1 = solvent_sphere(0, k);
          ck2 = solvent_sphere(1, k);
          ck3 = solvent_sphere(2, k);
          const real_t limit = (solvent_sphere(3, k) + reach) * real_t(1.001);
          site_limit2 = limit * limit;
        }

        real_t uv = uvengy(k, cnt);
        for (int is = 0; is < ismax; ++is) {
          const int ati = ati0 + is;
          const real_t xi = sitepos(0, pos0 + is);
          const real_t yi = sitepos(1, pos0 + is);
          const real_t zi = sitepos(2, pos0 + is);
          if (site_test && shortest_image_bound2_quick(p, xi - ck1, yi - ck2, zi - ck3) > site_limit2) {
            // every pair of this site gives zero: its sum is zero
            uv = uv + real_t(0);
            continue;
          }
          const int ti = ljtype(ati) - 1;
          const real_t qi = charge(ati);

          real_t pairep = 0;
          for (int js = 0; js < jsmax; ++js) {
            const int atj = atj0 + js;
            const int tj = ljtype(atj) - 1;
            const ermod::PairEnergy e = ermod::pair_energy(
                p, xi - sitepos(0, atj), yi - sitepos(1, atj),
                zi - sitepos(2, atj), ljene_mat(ti, tj), ljlensq_mat(ti, tj),
                qi * charge(atj));
            pairep = pairep + e.lj + e.cl;
          }
          uv = uv + pairep;
        }
        uvengy(k, cnt) = uv;
      });

  // the caller expects the result when the call returns: wait until
  // the kernel has finished
  Kokkos::fence(label);

  if (mode == 2) {
    std::int64_t skipped = 0;
    Kokkos::parallel_reduce(
        "ermod::realcal::count_skipped", Kokkos::RangePolicy<ermod::ExecSpace>(0, ncnt * slvmax),
        KOKKOS_LAMBDA(const int idx, std::int64_t& n) {
          const int c = idx / slvmax;
          const int k = idx - c * slvmax;
          const int tagslt = use_sltlist ? sltlist(cnt_begin + c) : tagslt_fixed;
          const int i = use_tagpt ? tagpt(k) : k + 1;
          if (use_tagpt && i == tagslt) return;
          if (ismax > 0 && numsite(i - 1) > 0 && out_of_reach(p, solute_sphere, c, solvent_sphere, k, reach)) ++n;
        },
        skipped);
    pretest_skipped() = skipped;
  }
}

}  // namespace

namespace ermod {
void realcal_release() {
  spheres() = Spheres();
  lists() = Lists();
  real_times_print();
}

}  // namespace ermod

extern "C" {

// For the tests: the error function of the batches of a single thread,
// 0 = ermod::erf_single, 1 = that of the C library, 2 =
// ermod::erf_float (see erf_choice).
void ermod_realcal_set_erf(int choice) {
#if defined(KOKKOS_ENABLE_SERIAL)
  if (std::is_same_v<ermod::real_t, float>) erf_choice() = choice;
#else
  (void)choice;
#endif
}

// For the tests: 1 = leave out molecules too far apart (the default),
// 0 = look at every pair of sites, 2 = as 1 and count the pairs of
// molecules left out by the next kernel (ermod_realcal_skipped).
void ermod_realcal_set_pretest(int mode) { pretest_mode() = mode; }

// For the tests: how the batches of a single thread pick the sites of
// the solute within reach of a solvent molecule, 0 = as suits the
// build, 1 = one by one (see pick_method).
void ermod_realcal_set_pick(int method) {
#if defined(KOKKOS_ENABLE_SERIAL)
  pick_method() = method;
#else
  (void)method;
#endif
}
std::int64_t ermod_realcal_skipped() { return pretest_skipped(); }

// For the tests: what is put into lists before the energies are worked
// out (see list_forced), 0 = nothing, 1 = the pairs of molecules, 2 =
// the sites too, negative = as the program decides; and the numbers of
// pairs and of sites the last call listed.
void ermod_realcal_set_list(int way) { list_forced() = (way >= 0 && way <= 4) ? way : -1; }
// For the tests: what the last call with lists did (1, 2 or 3, see
// list_forced), and the number of listed pairs times sites of the
// solute up to which the program takes way 3 (0: the default again).
int ermod_realcal_last_way() { return lists().last_way; }
void ermod_realcal_set_short_pair_list(std::int64_t n) { short_pair_list() = (n > 0) ? n : 4 * 1000 * 1000; }

// For ERMOD_REAL_TIMING: whether it is set, and the seconds of a
// preparation (realspace.cpp) on the host (step 0) and on the way to
// the device (step 1).
int ermod_realcal_timing() { return real_timing() ? 1 : 0; }
void ermod_realcal_prepare_time(int step, double seconds) {
  if (step == 0 || step == 1) real_times().prepare[step] += seconds;
  if (step == 1) ++real_times().prepared;
}
// For the tests: the most sites listed in one call (0: as it was).
void ermod_realcal_set_site_limit(std::int64_t n) {
  static const std::int64_t usual = site_limit();
  site_limit() = (n > 0) ? n : usual;
}
std::int64_t ermod_realcal_listed() { return lists().last_pairs; }
std::int64_t ermod_realcal_listed_sites() { return lists().last_sites; }

}  // extern "C"

extern "C" {

// realcal_soln: solute molecule sltlist(cnt), cnt = 1..maxdst, against
// solvent molecule tagpt(k), k = 1..slvmax; adds to uvengy(k, cnt).
void ermod_realcal_soln(const ermod::PairParams* params, int maxdst,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max, const int* sltlist,
                        const int* tagpt, const int* mol_begin_index,
                        const int* numsite, const int* ljtype,
                        const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{sltlist, 0, tagpt, false, 0, maxdst};
  real_space_energy("ermod::realcal_soln", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

// realcal_refs and realcal_bare_refs: the cnt-th inserted configuration
// of solute molecule tagslt, cnt = 1..maxdst, against solvent molecule
// i = 1..slvmax; adds to uvengy(i, cnt). For the bare-Coulomb variant
// the caller sets params->screen to zero.
void ermod_realcal_refs(const ermod::PairParams* params, int tagslt,
                        int maxdst, int slvmax, int ismax, int nummol,
                        int numatm, int numatm_ext, int ljtype_max,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{nullptr, tagslt, nullptr, true, 0, maxdst};
  real_space_energy("ermod::realcal_refs", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

// realcal_bare: solute molecule tagslt against solvent molecule
// tagpt(k), k = 1..slvmax; adds to column cnt (1-based) of uvengy only.
// The caller sets params->screen to zero.
void ermod_realcal_bare(const ermod::PairParams* params, int tagslt, int cnt,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max, const int* tagpt,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{nullptr, tagslt, tagpt, false, cnt - 1, cnt};
  real_space_energy("ermod::realcal_bare", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

}  // extern "C"
