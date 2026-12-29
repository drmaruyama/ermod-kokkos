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

// See pme.hpp. The arithmetic follows recpcal.F90 operation by
// operation, in the same order, so that both give the same numbers.

#include "pme.hpp"

#include "host_isa.hpp"

#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>

namespace ermod {

namespace {

const real_t PI = static_cast<real_t>(3.1415926535897932);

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

// wave-vector index folded into -n/2 .. n/2
real_t folded(const int rc, const int n) {
  return (rc <= n / 2) ? static_cast<real_t>(rc) : static_cast<real_t>(rc - n);
}

}  // namespace

void site_spline(const BSpline& spline, const real_t invcl[9], const int ms[3], const real_t x[3],
                 real_t* weights, int grid[3]) {
  const int order = spline.order();
  real_t inm[3];
  for (int k = 0; k < 3; ++k) {
    // fractional coordinate along cell vector k, folded into [0, 1)
    real_t factor = (invcl[k + 3 * 0] * x[0] + invcl[k + 3 * 1] * x[1]) + invcl[k + 3 * 2] * x[2];
    factor = factor - std::floor(factor);
    inm[k] = factor;
  }
  for (int m = 0; m < 3; ++m) {
    const real_t factor = inm[m] * static_cast<real_t>(ms[m]);
    const int rci = static_cast<int>(factor);
    const real_t u = factor - static_cast<real_t>(rci);
    spline.values_all(u, weights + order * m);
    grid[m] = rci;
  }
}

namespace {

// site_splines for a block of sites. "values(u, w)" writes the weights
// for the offset u. Each loop does to all sites what site_spline does
// to one, operation for operation.
template <class Values>
inline void site_splines_block(const int order, const real_t invcl[9], const int ms[3], const std::size_t n,
                               const real_t* x, real_t* weights, int* grid, const Values& values) {
  const real_t a0 = invcl[0], a1 = invcl[3], a2 = invcl[6];
  const real_t b0 = invcl[1], b1 = invcl[4], b2 = invcl[7];
  const real_t c0 = invcl[2], c1 = invcl[5], c2 = invcl[8];
  const real_t m0 = static_cast<real_t>(ms[0]), m1 = static_cast<real_t>(ms[1]), m2 = static_cast<real_t>(ms[2]);
  constexpr std::size_t block = 256;
  real_t u[3 * block];
  for (std::size_t first = 0; first < n; first += block) {
    const std::size_t count = (n - first < block) ? n - first : block;
    const real_t* const xs = x + 3 * first;
    int* const gs = grid + 3 * first;
    real_t* const ws = weights + 3 * first * static_cast<std::size_t>(order);
    // fractional coordinates along the cell vectors
    for (std::size_t i = 0; i < count; ++i) {
      const real_t x0 = xs[3 * i], x1 = xs[3 * i + 1], x2 = xs[3 * i + 2];
      u[3 * i] = (a0 * x0 + a1 * x1) + a2 * x2;
      u[3 * i + 1] = (b0 * x0 + b1 * x1) + b2 * x2;
      u[3 * i + 2] = (c0 * x0 + c1 * x1) + c2 * x2;
    }
    // folded into [0, 1)
    for (std::size_t q = 0; q < 3 * count; ++q) u[q] = u[q] - std::floor(u[q]);
    // in grid steps
    for (std::size_t i = 0; i < count; ++i) {
      u[3 * i] = u[3 * i] * m0;
      u[3 * i + 1] = u[3 * i + 1] * m1;
      u[3 * i + 2] = u[3 * i + 2] * m2;
    }
    // the grid point below, and the offset from it
    for (std::size_t q = 0; q < 3 * count; ++q) {
      const int rci = static_cast<int>(u[q]);
      gs[q] = rci;
      u[q] = u[q] - static_cast<real_t>(rci);
    }
    for (std::size_t q = 0; q < 3 * count; ++q) values(u[q], ws + q * static_cast<std::size_t>(order));
  }
}

// BSpline::values_fixed for "count" offsets. Left to the compiler, the
// loop over values_fixed becomes vector instructions with Clang, and
// with GCC for orders 2 to 4 and 8 but not for 5 to 7; with order 6,
// which most MD programs have by default, the spline weights of the
// solvent were a third of a solution run on a GPU. For those orders
// and GCC the offsets are taken a vector register full at a time, one
// offset per lane: the operations of values_fixed in its order in
// every lane, hence its values.
template <int Order>
ERMOD_ALWAYS_INLINE void spline_values(const real_t* u, const std::size_t count, real_t* values) {
  std::size_t q = 0;
#if defined(__GNUC__) && !defined(__clang__)
  if (Order >= 5 && Order <= 7) {
    constexpr int width = 64 / static_cast<int>(sizeof(real_t));
    typedef real_t lanes __attribute__((vector_size(64)));
    for (; q + width <= count; q += width) {
      lanes uu;
      std::memcpy(&uu, u + q, sizeof(lanes));
      lanes data[Order];
      for (int k = 0; k < Order; ++k) data[k] = uu - uu;
      data[1] = uu;
      data[0] = real_t(1) - uu;
      for (int k = 3; k <= Order; ++k) {
        const real_t div = real_t(1) / static_cast<real_t>(k - 1);
        data[k - 1] = div * uu * data[k - 2];
        for (int l = 1; l <= k - 2; ++l)
          data[k - l - 1] = div * ((uu + static_cast<real_t>(l)) * data[k - l - 2] +
                                   (static_cast<real_t>(k - l) - uu) * data[k - l - 1]);
        data[0] = div * (real_t(1) - uu) * data[0];
      }
      real_t* const out = values + q * static_cast<std::size_t>(Order);
      for (int b = 0; b < width; ++b)
        for (int k = 0; k < Order; ++k) out[b * Order + k] = data[Order - 1 - k][b];
    }
  }
#endif
  for (; q < count; ++q) BSpline::values_fixed<Order>(u[q], values + q * static_cast<std::size_t>(Order));
}

// The same for an order the compiler knows, as a body that the
// functions below are compiled around (host_isa.hpp).
template <int Order>
ERMOD_ALWAYS_INLINE void site_splines_body(const real_t invcl[9], const int ms[3], const std::size_t n,
                                           const real_t* x, real_t* weights, int* grid) {
  const real_t a0 = invcl[0], a1 = invcl[3], a2 = invcl[6];
  const real_t b0 = invcl[1], b1 = invcl[4], b2 = invcl[7];
  const real_t c0 = invcl[2], c1 = invcl[5], c2 = invcl[8];
  const real_t m0 = static_cast<real_t>(ms[0]), m1 = static_cast<real_t>(ms[1]), m2 = static_cast<real_t>(ms[2]);
  constexpr std::size_t block = 256;
  real_t u[3 * block];
  for (std::size_t first = 0; first < n; first += block) {
    const std::size_t count = (n - first < block) ? n - first : block;
    const real_t* const xs = x + 3 * first;
    int* const gs = grid + 3 * first;
    real_t* const ws = weights + 3 * first * static_cast<std::size_t>(Order);
    // fractional coordinates along the cell vectors
    for (std::size_t i = 0; i < count; ++i) {
      const real_t x0 = xs[3 * i], x1 = xs[3 * i + 1], x2 = xs[3 * i + 2];
      u[3 * i] = (a0 * x0 + a1 * x1) + a2 * x2;
      u[3 * i + 1] = (b0 * x0 + b1 * x1) + b2 * x2;
      u[3 * i + 2] = (c0 * x0 + c1 * x1) + c2 * x2;
    }
    // folded into [0, 1)
    for (std::size_t q = 0; q < 3 * count; ++q) u[q] = u[q] - floor_of(u[q]);
    // in grid steps
    for (std::size_t i = 0; i < count; ++i) {
      u[3 * i] = u[3 * i] * m0;
      u[3 * i + 1] = u[3 * i + 1] * m1;
      u[3 * i + 2] = u[3 * i + 2] * m2;
    }
    // the grid point below, and the offset from it
    for (std::size_t q = 0; q < 3 * count; ++q) {
      const int rci = static_cast<int>(u[q]);
      gs[q] = rci;
      u[q] = u[q] - static_cast<real_t>(rci);
    }
    spline_values<Order>(u, 3 * count, ws);
  }
}

template <int Order>
void site_splines_plain(const real_t invcl[9], const int ms[3], const std::size_t n, const real_t* x,
                        real_t* weights, int* grid) {
  site_splines_body<Order>(invcl, ms, n, x, weights, grid);
}
#if ERMOD_HOST_ISA
template <int Order>
ERMOD_TARGET_AVX2 void site_splines_avx2(const real_t invcl[9], const int ms[3], const std::size_t n, const real_t* x,
                                         real_t* weights, int* grid) {
  site_splines_body<Order>(invcl, ms, n, x, weights, grid);
}
template <int Order>
ERMOD_TARGET_AVX512 void site_splines_avx512(const real_t invcl[9], const int ms[3], const std::size_t n,
                                             const real_t* x, real_t* weights, int* grid) {
  site_splines_body<Order>(invcl, ms, n, x, weights, grid);
}
#endif

template <int Order>
void site_splines_fixed(const real_t invcl[9], const int ms[3], const std::size_t n, const real_t* x,
                        real_t* weights, int* grid) {
#if ERMOD_HOST_ISA
  switch (host_isa()) {
    case HostIsa::avx512: site_splines_avx512<Order>(invcl, ms, n, x, weights, grid); return;
    case HostIsa::avx2: site_splines_avx2<Order>(invcl, ms, n, x, weights, grid); return;
    default: break;
  }
#endif
  site_splines_plain<Order>(invcl, ms, n, x, weights, grid);
}

}  // namespace

void site_splines(const BSpline& spline, const real_t invcl[9], const int ms[3], const std::size_t n,
                  const real_t* x, real_t* weights, int* grid) {
  switch (spline.order()) {
    case 2: site_splines_fixed<2>(invcl, ms, n, x, weights, grid); break;
    case 3: site_splines_fixed<3>(invcl, ms, n, x, weights, grid); break;
    case 4: site_splines_fixed<4>(invcl, ms, n, x, weights, grid); break;
    case 5: site_splines_fixed<5>(invcl, ms, n, x, weights, grid); break;
    case 6: site_splines_fixed<6>(invcl, ms, n, x, weights, grid); break;
    case 7: site_splines_fixed<7>(invcl, ms, n, x, weights, grid); break;
    case 8: site_splines_fixed<8>(invcl, ms, n, x, weights, grid); break;
    default:
      site_splines_block(spline.order(), invcl, ms, n, x, weights, grid,
                         [&spline](const real_t u, real_t* w) { spline.values_all(u, w); });
  }
}

void spline_axis_factor(const BSpline& spline, const int n, real_t* splfc) {
  const int order = spline.order();
  for (int rci = 0; rci < n; ++rci) {
    real_t re = 0, im = 0;
    for (int spi = 0; spi <= order - 2; ++spi) {
      const real_t chr = spline.value(static_cast<real_t>(spi + 1));
      const real_t rtp2 =
          real_t(2) * PI * static_cast<real_t>(spi * rci) / static_cast<real_t>(n);
      re = re + chr * std::cos(rtp2);
      im = im + chr * std::sin(rtp2);
    }
    splfc[rci] = re * re + im * im;
  }
}

void pme_greens_function_by_points(const int order, const int ms[3], const real_t invcl[9],
                                   const real_t volume, const real_t screen, const real_t* splfc1,
                                   const real_t* splfc2, const real_t* splfc3, real_t* engfac) {
  const int cc = ms[0] / 2 + 1;
  for (int rc3 = 0; rc3 < ms[2]; ++rc3)
    for (int rc2 = 0; rc2 < ms[1]; ++rc2)
      for (int rc1 = 0; rc1 < cc; ++rc1) {
        // (the element for the zero wave vector is set after the loop)
        if (rc1 == 0 && rc2 == 0 && rc3 == 0) continue;
        const int rc[3] = {rc1, rc2, rc3};
        real_t factor = 0;
        real_t inm[3] = {0, 0, 0};
        bool at_nyquist = false;
        for (int m = 0; m < 3; ++m) {
          // an odd-order spline has no component at the Nyquist
          // frequency: leave the factor at zero there
          if (order % 2 == 1 && 2 * rc[m] == ms[m]) {
            at_nyquist = true;
            break;
          }
          inm[m] = folded(rc[m], ms[m]);
        }
        if (!at_nyquist) {
          real_t xst[3];
          for (int m = 0; m < 3; ++m)
            xst[m] = (invcl[0 + 3 * m] * inm[0] + invcl[1 + 3 * m] * inm[1]) + invcl[2 + 3 * m] * inm[2];
          real_t rtp2 = (xst[0] * xst[0] + xst[1] * xst[1]) + xst[2] * xst[2];
          const real_t chr = (PI * PI) * rtp2 / (screen * screen);
          factor = std::exp(-chr) / rtp2 / PI / volume;
          rtp2 = splfc1[rc1] * splfc2[rc2] * splfc3[rc3];
          factor = factor / rtp2;
        }
        engfac[rc1 + cc * (rc2 + ms[1] * rc3)] = factor;
      }
  engfac[0] = 0;
}

// Green's function a row of the first index at a time: the squared
// length of the wave vector of every point of the row, the exponential
// of all of them, and the divisions. Every operation is that of
// pme_greens_function_by_points for the same point, so that the values
// are the same to the last bit; the loops other than that of the
// exponential are ones the compiler turns into vector instructions.
// At constant pressure the function is made anew for every
// configuration: for a grid of 42^3 this form takes 0.12 ms where the
// other took 0.28 ms.
// (Not compiled again for AVX2 and AVX-512 as site_splines is: the
// exponential, a call of the C library for every point, is most of
// the time; AVX2 gained nothing and AVX-512 lost a third.)
void pme_greens_function(const int order, const int ms[3], const real_t invcl[9],
                         const real_t volume, const real_t screen, const real_t* splfc1,
                         const real_t* splfc2, const real_t* splfc3, real_t* engfac) {
  const int cc = ms[0] / 2 + 1;
  std::vector<real_t> in1(cc), rtp2(cc), e(cc);
  for (int rc1 = 0; rc1 < cc; ++rc1) in1[rc1] = folded(rc1, ms[0]);
  const bool odd = (order % 2 == 1);
  const real_t pp = PI * PI, ss = screen * screen;
  for (int rc3 = 0; rc3 < ms[2]; ++rc3)
    for (int rc2 = 0; rc2 < ms[1]; ++rc2) {
      real_t* const out = engfac + static_cast<std::size_t>(cc) * (rc2 + static_cast<std::size_t>(ms[1]) * rc3);
      // an odd-order spline has no component at the Nyquist
      // frequency: the factor is zero there
      if (odd && (2 * rc2 == ms[1] || 2 * rc3 == ms[2])) {
        for (int rc1 = 0; rc1 < cc; ++rc1) out[rc1] = 0;
        continue;
      }
      const real_t in2 = folded(rc2, ms[1]), in3 = folded(rc3, ms[2]);
      for (int rc1 = 0; rc1 < cc; ++rc1) {
        const real_t x0 = (invcl[0] * in1[rc1] + invcl[1] * in2) + invcl[2] * in3;
        const real_t x1 = (invcl[3] * in1[rc1] + invcl[4] * in2) + invcl[5] * in3;
        const real_t x2 = (invcl[6] * in1[rc1] + invcl[7] * in2) + invcl[8] * in3;
        rtp2[rc1] = (x0 * x0 + x1 * x1) + x2 * x2;
      }
      // the zero wave vector is set after the loop; a length of 1 in
      // the meantime keeps the division below defined
      if (rc2 == 0 && rc3 == 0) rtp2[0] = 1;
      for (int rc1 = 0; rc1 < cc; ++rc1) {
        const real_t chr = pp * rtp2[rc1] / ss;
        e[rc1] = std::exp(-chr);
      }
      const real_t f2 = splfc2[rc2], f3 = splfc3[rc3];
      for (int rc1 = 0; rc1 < cc; ++rc1) {
        real_t factor = e[rc1] / rtp2[rc1] / PI / volume;
        const real_t spl = splfc1[rc1] * f2 * f3;
        factor = factor / spl;
        out[rc1] = factor;
      }
      if (odd && 2 * (cc - 1) == ms[0]) out[cc - 1] = 0;
    }
  engfac[0] = 0;
}

void pppm_denominator_coefficients(const int order, real_t* gf_b) {
  for (int i = 0; i < order; ++i) gf_b[i] = 0;
  gf_b[0] = 1;
  for (int m = 1; m <= order - 1; ++m) {
    // gf_b is indexed from 1 in the recursion, as in Hockney & Eastwood
    for (int l = m; l >= 1; --l)
      gf_b[l] = real_t(4) * (gf_b[l] * static_cast<real_t>(l - m) *
                                 static_cast<real_t>(static_cast<float>(l - m) - 0.5f) -
                             gf_b[l - 1] * static_cast<real_t>(l - m - 1) *
                                 static_cast<real_t>(l - m - 1));
    // the Fortran loop leaves l at 0
    gf_b[0] = real_t(4) * (gf_b[0] * static_cast<real_t>(-m) *
                           static_cast<real_t>(static_cast<float>(-m) - 0.5f));
  }
  std::int64_t fact = 1;
  for (std::int64_t i = 1; i <= 2 * order - 1; ++i) fact = fact * i;
  // formed in single precision in the Fortran code, whatever the
  // working precision
  const real_t gaminv = static_cast<real_t>(1.0f / static_cast<float>(fact));
  for (int m = 0; m < order; ++m) gf_b[m] = gf_b[m] * gaminv;
}

int pppm_greens_function(const int order, const int ms[3], const real_t invcl[9],
                         const real_t cell[9], const real_t volume, const real_t screen,
                         const real_t* gf_b, real_t* engfac) {
  const real_t EPS_HOC = static_cast<real_t>(0.0000001);  // the value LAMMPS uses
  const int cc = ms[0] / 2 + 1;

  // range of the aliasing sum
  real_t m_max[3];
  for (int i = 0; i < 3; ++i)
    m_max[i] = screen / (PI * static_cast<real_t>(ms[i])) *
               std::pow(-std::log(EPS_HOC), static_cast<real_t>(0.25));
  int mmax[3];
  for (int i = 0; i < 3; ++i)
    mmax[i] = static_cast<int>((cell[0 + 3 * i] * m_max[0] + cell[1 + 3 * i] * m_max[1]) +
                               cell[2 + 3 * i] * m_max[2]);
  if (mmax[0] < 0 || mmax[1] < 0 || mmax[2] < 0) return 1;
  if (order % 2 == 1) return 2;

  auto dot_col = [&invcl](const int i, const real_t v[3]) {
    return (invcl[0 + 3 * i] * v[0] + invcl[1 + 3 * i] * v[1]) + invcl[2 + 3 * i] * v[2];
  };
  auto dot3 = [](const real_t a[3], const real_t b[3]) {
    return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
  };
  // (sin(t) / t)^(2 order), 1 at t = 0
  auto sinc_power = [order](const real_t t) {
    return (t == real_t(0)) ? real_t(1) : ipow(std::sin(t) / t, 2 * order);
  };
  auto square_of_sine = [](const real_t in, const int n) {
    const real_t s = std::sin(PI * in / static_cast<real_t>(n));
    return s * s;
  };

  for (int rc3 = 0; rc3 < ms[2]; ++rc3) {
    real_t inm[3], sin2kh2[3];
    inm[2] = folded(rc3, ms[2]);
    sin2kh2[2] = square_of_sine(inm[2], ms[2]);
    for (int rc2 = 0; rc2 < ms[1]; ++rc2) {
      inm[1] = folded(rc2, ms[1]);
      sin2kh2[1] = square_of_sine(inm[1], ms[1]);
      for (int rc1 = 0; rc1 < cc; ++rc1) {
        inm[0] = folded(rc1, ms[0]);
        sin2kh2[0] = square_of_sine(inm[0], ms[0]);

        real_t factor = 0;
        if (rc1 == 0 && rc2 == 0 && rc3 == 0) continue;
        real_t k[3];
        for (int i = 0; i < 3; ++i) k[i] = real_t(2) * PI * dot_col(i, inm);
        const real_t k2 = dot3(k, k);

        if (k2 > real_t(0)) {
          real_t sum_dru2 = 0;
          real_t ukm[3], mN[3];
          for (int mx = -mmax[0]; mx <= mmax[0]; ++mx) {
            ukm[0] = sinc_power(PI * (inm[0] / static_cast<real_t>(ms[0]) + static_cast<real_t>(mx)));
            mN[0] = static_cast<real_t>(mx * ms[0]);
            for (int my = -mmax[1]; my <= mmax[1]; ++my) {
              ukm[1] = sinc_power(PI * (inm[1] / static_cast<real_t>(ms[1]) + static_cast<real_t>(my)));
              mN[1] = static_cast<real_t>(my * ms[1]);
              for (int mz = -mmax[2]; mz <= mmax[2]; ++mz) {
                ukm[2] = sinc_power(PI * (inm[2] / static_cast<real_t>(ms[2]) + static_cast<real_t>(mz)));
                // NOTE: recpcal.F90 of ERmod has "mN(3) = mz*ms2max"
                // here, a slip for ms3max (reported upstream). This
                // is the corrected form; the two differ only when the
                // second and third grid sizes differ.
                mN[2] = static_cast<real_t>(mz * ms[2]);

                real_t km[3], gam[3];
                for (int i = 0; i < 3; ++i) {
                  const real_t kmk = real_t(2) * PI * dot_col(i, mN);
                  km[i] = k[i] + kmk;
                  const real_t t = km[i] / screen;
                  gam[i] = std::exp(-(static_cast<real_t>(0.25) * (t * t)));
                }
                sum_dru2 = sum_dru2 + dot3(k, km) * ((gam[0] * gam[1]) * gam[2]) *
                                          ((ukm[0] * ukm[1]) * ukm[2]) / dot3(km, km);
              }
            }
          }
          // denominator: (product over the axes of a polynomial in
          // sin^2(k h / 2))^2
          real_t s[3] = {0, 0, 0};
          for (int l = order - 1; l >= 0; --l)
            for (int i = 0; i < 3; ++i) s[i] = gf_b[l] + s[i] * sin2kh2[i];
          const real_t p = (s[0] * s[1]) * s[2];
          const real_t denom = p * p;
          factor = sum_dru2 * real_t(4) * PI / (k2 * denom) / volume;
        }
        engfac[rc1 + cc * (rc2 + ms[1] * rc3)] = factor;
      }
    }
  }
  engfac[0] = 0;
  return 0;
}

}  // namespace ermod
