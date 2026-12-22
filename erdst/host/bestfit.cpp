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

// See bestfit.hpp. The arithmetic follows bestfit.F90 operation by
// operation, in the same order, so that both give the same numbers.

#include "bestfit.hpp"

#include <cmath>
#include <vector>

namespace ermod {

namespace {

// Hamilton product p = q1 q2
void prod(const real_t q1[4], const real_t q2[4], real_t p[4]) {
  p[0] = q1[0] * q2[0] - ((q1[1] * q2[1] + q1[2] * q2[2]) + q1[3] * q2[3]);
  const real_t cross[3] = {q1[2] * q2[3] - q1[3] * q2[2], q1[3] * q2[1] - q1[1] * q2[3],
                           q1[1] * q2[2] - q1[2] * q2[1]};
  for (int i = 0; i < 3; ++i) p[i + 1] = cross[i] + q1[0] * q2[i + 1] + q2[0] * q1[i + 1];
}

real_t sum_of(const int n, const real_t* x) {
  real_t s = 0;
  for (int i = 0; i < n; ++i) s = s + x[i];
  return s;
}

// c = a b for n x n column-major matrices
void matmul(const int n, const double* a, const double* b, double* c) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      double s = 0;
      for (int k = 0; k < n; ++k) s = s + a[i + n * k] * b[k + n * j];
      c[i + n * j] = s;
    }
}

}  // namespace

void center_of_mass(const int n, const real_t* points, const real_t* masses, real_t center[3]) {
  const real_t sumOfMasses = sum_of(n, masses);
  if (sumOfMasses == real_t(0)) throw ZeroMassError();
  for (int d = 0; d < 3; ++d) {
    real_t dot = 0;
    for (int i = 0; i < n; ++i) dot = dot + points[d + 3 * i] * masses[i];
    center[d] = dot / sumOfMasses;
  }
}

void com_shift(const int n, real_t* points, const real_t* masses, real_t center[3]) {
  real_t com[3];
  center_of_mass(n, points, masses, com);
  for (int i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) points[d + 3 * i] = points[d + 3 * i] - com[d];
  for (int d = 0; d < 3; ++d) center[d] = com[d];
}

void com_unshift(const int n, real_t* points, const real_t center[3]) {
  for (int i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) points[d + 3 * i] = points[d + 3 * i] + center[d];
}

void rotate(const real_t q[3], const real_t r[4], real_t res[3]) {
  const real_t q2[4] = {0, q[0], q[1], q[2]};
  const real_t cj[4] = {r[0], -r[1], -r[2], -r[3]};
  real_t t[4], res2[4];
  prod(r, q2, t);
  prod(t, cj, res2);
  for (int d = 0; d < 3; ++d) res[d] = res2[d + 1];
}

void rotate_inplace(const int n, real_t* coord, const real_t rot_quaternion[4]) {
  for (int i = 0; i < n; ++i) {
    real_t temp[3];
    rotate(coord + 3 * i, rot_quaternion, temp);
    for (int d = 0; d < 3; ++d) coord[d + 3 * i] = temp[d];
  }
}

bool jacobi(const int n, double* a, double* e) {
  const int max_iter = 100;
  const double tol = 1.0e-10;
  std::vector<double> r(n * n), rt(n * n), v(n * n, 0.0), tmp(n * n), tmp2(n * n);

  // only the upper triangle is given
  for (int j = 1; j < n; ++j)
    for (int i = 0; i < j; ++i) a[j + n * i] = a[i + n * j];

  for (int i = 0; i < n; ++i) v[i + n * i] = 1.0;

  bool converged = false;
  for (int iter = 0; iter < max_iter; ++iter) {
    double amax = 0.0;
    for (int j = 1; j < n; ++j)
      for (int i = 0; i < j; ++i)
        if (std::fabs(a[i + n * j]) > amax) amax = std::fabs(a[i + n * j]);
    if (amax < tol) {
      converged = true;
      break;
    }

    for (int j = 1; j < n; ++j)
      for (int i = 0; i < j; ++i) {
        // NOTE: the Fortran code of ermod-gpu leaves the whole rest of
        // the column here ("exit"). An element that is zero then keeps
        // the ones below it from ever being rotated away, and the
        // iteration does not converge: so for a structure fitted onto
        // an unrotated copy of itself, whose matrix has a zero first
        // row. Only this element is passed over.
        if (std::fabs(a[i + n * j]) < tol) continue;

        const double theta = 0.5 * std::atan2(2.0 * a[i + n * j], a[i + n * i] - a[j + n * j]);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        for (int q = 0; q < n * n; ++q) r[q] = 0.0;
        for (int k = 0; k < n; ++k) r[k + n * k] = 1.0;
        r[i + n * i] = c;
        r[j + n * j] = c;
        r[i + n * j] = -s;
        r[j + n * i] = s;
        for (int q = 0; q < n; ++q)
          for (int p = 0; p < n; ++p) rt[p + n * q] = r[q + n * p];

        matmul(n, rt.data(), a, tmp.data());
        matmul(n, tmp.data(), r.data(), tmp2.data());
        for (int q = 0; q < n * n; ++q) a[q] = tmp2[q];
        matmul(n, v.data(), r.data(), tmp.data());
        v = tmp;
      }
  }
  if (!converged) return false;

  for (int i = 0; i < n; ++i) e[i] = a[i + n * i];
  for (int q = 0; q < n * n; ++q) a[q] = v[q];
  // order by increasing eigenvalue
  // NOTE: the Fortran code of ermod-gpu orders by the absolute value.
  // The caller takes the last eigenvector as that of the largest
  // eigenvalue, which gives the best fit; the matrix has trace zero,
  // and for sites in a plane (any three sites) its lowest eigenvalue
  // is minus the largest, so that the order by absolute value picks
  // either of the two, the worst fit as often as the best. ERmod
  // itself uses LAPACK (dsyev), which orders by the value.
  for (int i = 0; i < n - 1; ++i) {
    int k = i;
    for (int j = i + 1; j < n; ++j)
      if (e[j] < e[k]) k = j;
    if (k != i) {
      const double t = e[i];
      e[i] = e[k];
      e[k] = t;
    }
    for (int j = 0; j < n; ++j) {
      const double t = a[j + n * i];
      a[j + n * i] = a[j + n * k];
      a[j + n * k] = t;
    }
  }
  return true;
}

void find_rotation_quaternion(const int n, const real_t* refPt, const real_t* movedPt,
                              const real_t* masses, real_t rotation[4]) {
  // ip[j][i] = sum over points of ref_i * moved_j * mass
  real_t ip[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      real_t s = 0;
      for (int p = 0; p < n; ++p) s = s + refPt[i + 3 * p] * movedPt[j + 3 * p] * masses[p];
      ip[j][i] = s;
    }

  // The 4 x 4 matrix of p. 635 of Horn's paper, upper triangle only.
  // Its entries are formed in working precision and then widened.
  double m[16];
  auto M = [&m](const int i, const int j) -> double& { return m[(i - 1) + 4 * (j - 1)]; };
  for (double& x : m) x = 0.0;
  M(1, 1) = +ip[0][0] + ip[1][1] + ip[2][2];
  M(2, 2) = +ip[0][0] - ip[1][1] - ip[2][2];
  M(3, 3) = -ip[0][0] + ip[1][1] - ip[2][2];
  M(4, 4) = -ip[0][0] - ip[1][1] + ip[2][2];
  M(1, 2) = +ip[1][2] - ip[2][1];
  M(1, 3) = +ip[2][0] - ip[0][2];
  M(1, 4) = +ip[0][1] - ip[1][0];
  M(2, 3) = +ip[0][1] + ip[1][0];
  M(3, 4) = +ip[1][2] + ip[2][1];
  M(2, 4) = +ip[2][0] + ip[0][2];

  double eigenvalue[4];
  if (!jacobi(4, m, eigenvalue)) throw FitConvergenceError();

  // the eigenvector of the largest eigenvalue is the rotation
  for (int i = 0; i < 4; ++i) rotation[i] = static_cast<real_t>(m[i + 4 * 3]);
}

void fit_a_rotate_b(const int na, const real_t* refa, const real_t* a, const real_t* massa,
                    const int nb, const real_t* b, real_t* bout) {
  std::vector<real_t> workref(refa, refa + 3 * na), work(a, a + 3 * na);
  real_t com_refa[3], com_a[3], rotation[4];

  com_shift(na, workref.data(), massa, com_refa);
  com_shift(na, work.data(), massa, com_a);
  find_rotation_quaternion(na, workref.data(), work.data(), massa, rotation);

  for (int i = 0; i < nb; ++i) {
    const real_t bcrd[3] = {b[0 + 3 * i] - com_a[0], b[1 + 3 * i] - com_a[1],
                            b[2 + 3 * i] - com_a[2]};
    real_t bcrdr[3];
    rotate(bcrd, rotation, bcrdr);
    for (int d = 0; d < 3; ++d) bout[d + 3 * i] = bcrdr[d] + com_refa[d];
  }
}

void fit(const int n, const real_t* refcoord, const real_t* coord, const real_t* masses,
         real_t* outcoord) {
  fit_a_rotate_b(n, refcoord, coord, masses, n, coord, outcoord);
}

real_t rmsd_nofit(const int n, const real_t* crdA, const real_t* crdB, const real_t* masses) {
  const real_t sumOfMasses = sum_of(n, masses);
  if (sumOfMasses == real_t(0)) throw ZeroMassError();
  real_t disp = 0;
  for (int i = 0; i < n; ++i) {
    const real_t dx = crdB[0 + 3 * i] - crdA[0 + 3 * i];
    const real_t dy = crdB[1 + 3 * i] - crdA[1 + 3 * i];
    const real_t dz = crdB[2 + 3 * i] - crdA[2 + 3 * i];
    disp = disp + masses[i] * ((dx * dx + dy * dy) + dz * dz);
  }
  return std::sqrt(disp / sumOfMasses);
}

real_t rmsd_bestfit(const int n, const real_t* refcoord, const real_t* coord,
                    const real_t* masses) {
  std::vector<real_t> fitted(3 * n);
  fit(n, refcoord, coord, masses, fitted.data());
  return rmsd_nofit(n, refcoord, fitted.data(), masses);
}

}  // namespace ermod
