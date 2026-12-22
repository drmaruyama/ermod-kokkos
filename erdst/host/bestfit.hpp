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

// Rigid-body fitting: centre of mass, rotation by a unit quaternion,
// and the least-squares rotation between two sets of points (Horn's
// closed-form solution). C++ version of the Fortran modules quaternion
// and bestfit.
//
//   Horn B. K. P. "Closed-form solution of absolute orientation using
//     unit quaternions." J. Opt. Soc. Am. A, 4(4), 629 (1987).
//   Theobald D. L. "Rapid calculation of RMSDs" Acta Cryst., A61, 478
//     (2005).
//
// Coordinates are arrays of n points stored as x0 y0 z0 x1 y1 z1 ...,
// i.e. a Fortran array (3, n). Quaternions are (w, x, y, z).

#ifndef ERMOD_HOST_BESTFIT_HPP
#define ERMOD_HOST_BESTFIT_HPP

#include <stdexcept>

#include "real.hpp"

namespace ermod {

// Thrown when the masses of a set of points sum to zero.
struct ZeroMassError : std::runtime_error {
  ZeroMassError() : std::runtime_error("sum of masses is zero") {}
};

// Thrown when the eigenvalue iteration of the fit does not converge.
struct FitConvergenceError : std::runtime_error {
  FitConvergenceError() : std::runtime_error("best fit: Jacobi iteration did not converge") {}
};

// center = mass-weighted mean of the points.
void center_of_mass(int n, const real_t* points, const real_t* masses, real_t center[3]);

// Move the points so that their centre of mass is the origin; center
// receives where it was.
void com_shift(int n, real_t* points, const real_t* masses, real_t center[3]);

// points = points + center.
void com_unshift(int n, real_t* points, const real_t center[3]);

// res = r q r*, the vector q rotated by the unit quaternion r.
void rotate(const real_t q[3], const real_t r[4], real_t res[3]);

// Rotate n points in place.
void rotate_inplace(int n, real_t* coord, const real_t rot_quaternion[4]);

// Eigenvalues and eigenvectors of a symmetric n x n matrix by Jacobi
// rotations. a is column-major (a[i + n * j]) and only its upper
// triangle is read; on return its columns are the eigenvectors and e
// the eigenvalues, in increasing order. Returns false
// if the iteration did not converge.
bool jacobi(int n, double* a, double* e);

// Unit quaternion of the rotation that best maps movedPt onto refPt
// (both centred on their centres of mass), in the mass-weighted
// least-squares sense.
void find_rotation_quaternion(int n, const real_t* refPt, const real_t* movedPt,
                              const real_t* masses, real_t rotation[4]);

// Find the rigid motion that best fits a onto refa, and apply it to b.
void fit_a_rotate_b(int na, const real_t* refa, const real_t* a, const real_t* massa, int nb,
                    const real_t* b, real_t* bout);

// Best fit of coord onto refcoord.
void fit(int n, const real_t* refcoord, const real_t* coord, const real_t* masses, real_t* outcoord);

// Mass-weighted RMSD between two sets of points as they are.
real_t rmsd_nofit(int n, const real_t* crdA, const real_t* crdB, const real_t* masses);

// Mass-weighted RMSD after the best fit of coord onto refcoord.
real_t rmsd_bestfit(int n, const real_t* refcoord, const real_t* coord, const real_t* masses);

}  // namespace ermod

#endif  // ERMOD_HOST_BESTFIT_HPP
