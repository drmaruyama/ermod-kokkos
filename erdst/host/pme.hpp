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

// Host-side arithmetic of the PME / PPPM reciprocal-space part: the
// B-spline weights of a site, and the tables of the Green's function.
// C++ version of the corresponding routines of the Fortran module
// reciprocal (recpcal.F90). The grids themselves, and everything that
// runs on the device, are in kokkos/.
//
// Matrices are 3 x 3 column-major, m[i + 3 * j] = m(i+1, j+1) in
// Fortran. Reciprocal-space tables have n1/2 + 1 points along the first
// axis and are stored in Fortran order, t[k1 + (n1/2 + 1) * (k2 + n2 * k3)].

#ifndef ERMOD_HOST_PME_HPP
#define ERMOD_HOST_PME_HPP

#include <vector>

#include <cstddef>

#include "real.hpp"
#include "spline.hpp"

namespace ermod {

// Grid point and spline weights of one site along the three axes.
//   invcl  : inverse cell matrix
//   ms     : grid points along each axis
//   x      : position of the site
//   weights: (order, 3) array, weights[spi + order * m]
//   grid   : grid[m], the grid point at or below the site
void site_spline(const BSpline& spline, const real_t invcl[9], const int ms[3], const real_t x[3],
                 real_t* weights, int grid[3]);

// The same for n sites one after the other in memory, with the same
// values, several times faster: the sites are taken a few hundred at a
// time, one step of the calculation for all of them before the next,
// in loops that the compiler turns into vector instructions.
//   x      : (3, n)
//   weights: (order, 3, n)
//   grid   : (3, n)
void site_splines(const BSpline& spline, const real_t invcl[9], const int ms[3], std::size_t n, const real_t* x,
                  real_t* weights, int* grid);

// |Fourier coefficient of the spline|^2 along one axis of n grid
// points; splfc has n elements.
void spline_axis_factor(const BSpline& spline, int n, real_t* splfc);

// Green's function of smooth PME (Essmann et al. 1995), the factor that
// multiplies the transformed charge grid. engfac has (ms[0]/2 + 1) *
// ms[1] * ms[2] elements; splfc1..3 come from spline_axis_factor.
void pme_greens_function(int order, const int ms[3], const real_t invcl[9], real_t volume,
                         real_t screen, const real_t* splfc1, const real_t* splfc2,
                         const real_t* splfc3, real_t* engfac);

// For the tests: the same values, to the last bit, point by point as
// the Fortran source wrote it (pme_greens_function takes a row of the
// first index at a time).
void pme_greens_function_by_points(int order, const int ms[3], const real_t invcl[9], real_t volume,
                                   real_t screen, const real_t* splfc1, const real_t* splfc2,
                                   const real_t* splfc3, real_t* engfac);

// Coefficients of the denominator of the PPPM influence function;
// gf_b has order elements.
void pppm_denominator_coefficients(int order, real_t* gf_b);

// Optimal influence function of PPPM (Hockney & Eastwood), same layout
// as pme_greens_function. Returns 0 on success, 1 if the range of the
// aliasing sum cannot be set, 2 if the order is odd (not supported).
int pppm_greens_function(int order, const int ms[3], const real_t invcl[9], const real_t cell[9],
                         real_t volume, real_t screen, const real_t* gf_b, real_t* engfac);

}  // namespace ermod

#endif  // ERMOD_HOST_PME_HPP
