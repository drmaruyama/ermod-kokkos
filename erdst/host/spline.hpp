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

// Cardinal B-splines of a given order, as used by smooth particle-mesh
// Ewald. C++ version of the Fortran module spline.

#ifndef ERMOD_HOST_SPLINE_HPP
#define ERMOD_HOST_SPLINE_HPP

#include <stdexcept>
#include <vector>

#include "host_isa.hpp"
#include "real.hpp"

namespace ermod {

class BSpline {
 public:
  static constexpr int max_order = 32;

  BSpline() = default;
  explicit BSpline(const int order) { init(order); }

  // Set the order (the number of grid points a charge is spread over
  // along each axis).
  void init(const int order) {
    if (order < 2 || order > max_order)
      throw std::invalid_argument("BSpline: order must be between 2 and 32");
    order_ = order;
    coeff_.assign(order + 1, real_t(0));
    for (int i = 0; i <= order; ++i) {
      real_t factor = 1;
      for (int k = 1; k <= i; ++k) factor = factor * static_cast<real_t>(k);
      for (int k = 1; k <= order - i; ++k) factor = factor * static_cast<real_t>(k);
      factor = static_cast<real_t>(order) / factor;
      if (i % 2 == 1) factor = -factor;
      coeff_[i] = factor;
    }
  }

  int order() const { return order_; }

  // Value of the spline at rst; non-zero for 0 < rst < order. Closed
  // form (a sum of truncated powers), O(order) per call.
  real_t value(const real_t rst) const {
    real_t f = 0;
    if (rst > real_t(0) && rst < static_cast<real_t>(order_)) {
      const int k = static_cast<int>(rst);
      for (int i = 0; i <= k; ++i)
        f = f + coeff_[i] * ipow(rst - static_cast<real_t>(i), order_ - 1);
    }
    return f;
  }

  // The "order" non-zero weights for a fractional offset u, 0 <= u < 1,
  // in one O(order) pass by the Cox-de Boor recursion:
  // values[spi] = value(u + spi) for spi = 0 .. order-1.
  // values must have room for order elements.
  void values_all(const real_t u, real_t* values) const {
    real_t data[max_order];
    const int order = order_;
    for (int k = 0; k < order; ++k) data[k] = 0;
    data[1] = u;
    data[0] = real_t(1) - u;
    for (int k = 3; k <= order; ++k) {
      const real_t div = real_t(1) / static_cast<real_t>(k - 1);
      data[k - 1] = div * u * data[k - 2];
      for (int l = 1; l <= k - 2; ++l)
        data[k - l - 1] = div * ((u + static_cast<real_t>(l)) * data[k - l - 2] +
                                 (static_cast<real_t>(k - l) - u) * data[k - l - 1]);
      data[0] = div * (real_t(1) - u) * data[0];
    }
    // the recursion fills data "back to front" relative to spi
    for (int k = 0; k < order; ++k) values[k] = data[order - 1 - k];
  }

  // values_all for an order the compiler knows: the same operations in
  // the same order, hence the same values, with the loops laid out
  // flat so that the numbers stay in registers and several offsets can
  // be worked out side by side (site_splines in pme.cpp).
  // Always put into its caller: site_splines compiles its loop for
  // several sets of instructions (host_isa.hpp), and this is the loop.
  template <int Order>
  static ERMOD_ALWAYS_INLINE void values_fixed(const real_t u, real_t* values) {
    real_t data[Order];
    for (int k = 0; k < Order; ++k) data[k] = 0;
    data[1] = u;
    data[0] = real_t(1) - u;
#if defined(__GNUC__) && !defined(__CUDACC__)
#pragma GCC unroll 32
#endif
    for (int k = 3; k <= Order; ++k) {
      const real_t div = real_t(1) / static_cast<real_t>(k - 1);
      data[k - 1] = div * u * data[k - 2];
#if defined(__GNUC__) && !defined(__CUDACC__)
#pragma GCC unroll 32
#endif
      for (int l = 1; l <= k - 2; ++l)
        data[k - l - 1] = div * ((u + static_cast<real_t>(l)) * data[k - l - 2] +
                                 (static_cast<real_t>(k - l) - u) * data[k - l - 1]);
      data[0] = div * (real_t(1) - u) * data[0];
    }
    for (int k = 0; k < Order; ++k) values[k] = data[Order - 1 - k];
  }

 private:
  // x to a non-negative integer power by repeated squaring
  static real_t ipow(real_t x, int n) {
    real_t y = (n % 2) ? x : real_t(1);
    while (n >>= 1) {
      x = x * x;
      if (n % 2) y = y * x;
    }
    return y;
  }

  int order_ = 0;
  std::vector<real_t> coeff_;
};

}  // namespace ermod

#endif  // ERMOD_HOST_SPLINE_HPP
