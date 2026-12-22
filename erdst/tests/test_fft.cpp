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

// Check of the FFT interface (kokkos/fft.cpp) on a grid whose three
// sizes all differ, so that a wrong axis order cannot go unnoticed:
//  - the forward transform against the defining sum, evaluated directly
//    in double precision on the host;
//  - the backward transform by transforming back, which must return the
//    input times n1 n2 n3 (neither direction is normalized).

#include <Kokkos_Core.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ermod_kokkos.hpp"

using R = ermod::real_t;
using C = Kokkos::complex<R>;

extern "C" {
void* ermod_fft_plan_r2c(int n1, int n2, int n3);
void* ermod_fft_plan_c2r(int n1, int n2, int n3);
void ermod_fft_r2c(void* handle, R* in, void* out);
void ermod_fft_c2r(void* handle, void* in, R* out);
void ermod_fft_destroy(void* handle);
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  {
    const int n1 = 12, n2 = 10, n3 = 8, m1 = n1 / 2 + 1;
    const double pi = std::acos(-1.0);
    std::mt19937 rng(2468);
    std::uniform_real_distribution<double> U(-1, 1);

    std::vector<R> in(n1 * n2 * n3);
    for (auto& v : in) v = R(U(rng));

    // forward transform by its definition; Fortran (column-major) order
    std::vector<std::complex<double>> ref(m1 * n2 * n3);
    for (int k3 = 0; k3 < n3; ++k3)
      for (int k2 = 0; k2 < n2; ++k2)
        for (int k1 = 0; k1 < m1; ++k1) {
          std::complex<double> sum = 0;
          for (int j3 = 0; j3 < n3; ++j3)
            for (int j2 = 0; j2 < n2; ++j2)
              for (int j1 = 0; j1 < n1; ++j1) {
                const double ph = -2 * pi * (double(j1 * k1) / n1 + double(j2 * k2) / n2 + double(j3 * k3) / n3);
                sum += double(in[j1 + n1 * (j2 + n2 * j3)]) * std::complex<double>(std::cos(ph), std::sin(ph));
              }
          ref[k1 + m1 * (k2 + n2 * k3)] = sum;
        }

    // The interface expects addresses in the memory of the execution
    // space. Two real grids in one array, as cnvslt(:,:,:,cnt) is in
    // recpcal.F90: the transform is applied to the second one, so the
    // first must stay untouched.
    ermod::DeviceView<R****> d_real("real grids", n1, n2, n3, 2);
    ermod::DeviceView<C***> d_cplx("complex grid", m1, n2, n3);
    ermod::DeviceView<R***> d_back("back", n1, n2, n3);
    const R marker = R(-7.5);
    Kokkos::deep_copy(d_real, marker);
    auto d_in = Kokkos::subview(d_real, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, 1);
    Kokkos::deep_copy(d_in, ermod::FortranView<const R***>(in.data(), n1, n2, n3));

    void* r2c = ermod_fft_plan_r2c(n1, n2, n3);
    void* c2r = ermod_fft_plan_c2r(n1, n2, n3);

    ermod_fft_r2c(r2c, d_in.data(), d_cplx.data());
    auto h_cplx = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cplx);
    double maxref = 0, maxdiff = 0;
    for (int k3 = 0; k3 < n3; ++k3)
      for (int k2 = 0; k2 < n2; ++k2)
        for (int k1 = 0; k1 < m1; ++k1) {
          const std::complex<double> got(h_cplx(k1, k2, k3).real(), h_cplx(k1, k2, k3).imag());
          const std::complex<double> want = ref[k1 + m1 * (k2 + n2 * k3)];
          maxref = std::max(maxref, std::abs(want));
          maxdiff = std::max(maxdiff, std::abs(got - want));
        }
    const double tol = (sizeof(R) == 8 ? 1e-12 : 1e-5) * maxref;
    bool ok = std::isfinite(maxdiff) && maxdiff < tol;
    if (!ok) ++nfail;
    std::printf("forward   %dx%dx%d  max|F|=%.3e  max diff=%.3e  %s\n", n1, n2, n3, maxref, maxdiff, ok ? "ok" : "FAIL");

    ermod_fft_c2r(c2r, d_cplx.data(), d_back.data());
    auto h_back = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_back);
    const double scale = double(n1) * n2 * n3;
    double maxback = 0;
    for (int j3 = 0; j3 < n3; ++j3)
      for (int j2 = 0; j2 < n2; ++j2)
        for (int j1 = 0; j1 < n1; ++j1)
          maxback = std::max(maxback, std::fabs(double(h_back(j1, j2, j3)) - scale * double(in[j1 + n1 * (j2 + n2 * j3)])));
    ok = std::isfinite(maxback) && maxback < (sizeof(R) == 8 ? 1e-12 : 1e-5) * scale;
    if (!ok) ++nfail;
    std::printf("backward  round trip / (n1 n2 n3)  max diff=%.3e  %s\n", maxback / scale, ok ? "ok" : "FAIL");

    // the neighbouring grid and the input of the forward transform
    auto h_real = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_real);
    bool intact = true;
    for (int j3 = 0; j3 < n3; ++j3)
      for (int j2 = 0; j2 < n2; ++j2)
        for (int j1 = 0; j1 < n1; ++j1) {
          if (h_real(j1, j2, j3, 0) != marker) intact = false;
          if (h_real(j1, j2, j3, 1) != in[j1 + n1 * (j2 + n2 * j3)]) intact = false;
        }
    if (!intact) ++nfail;
    std::printf("forward input and neighbouring grid unchanged  %s\n", intact ? "ok" : "FAIL");

    ermod_fft_destroy(r2c);
    // c2r is left alive on purpose: fft_destroy_all must release it
    ermod::fft_destroy_all();
  }
  Kokkos::finalize();
  std::printf(nfail ? "FAILED (%d)\n" : "ALL OK\n", nfail);
  return nfail;
}
