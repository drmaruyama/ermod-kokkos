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

// 3D FFT for the reciprocal-space part of PME (fft_iface.F90), through
// Kokkos-FFT: cuFFT on NVIDIA GPUs, hipFFT on AMD GPUs, FFTW on CPUs,
// from this one source.
//
// The transforms are those the cuFFT calls in fft_iface.F90 performed,
// on Fortran arrays in Fortran order:
//
//   real    in (n1, n2, n3)          <->   complex out(n1/2 + 1, n2, n3)
//
// forward  (real to complex):
//   out(k1,k2,k3) = sum in(j1,j2,j3) exp(-2 pi i (j1 k1/n1 + j2 k2/n2 + j3 k3/n3))
// backward (complex to real): the inverse sum, with exp(+...), and
//   without the 1/(n1 n2 n3) factor.
//
// Neither direction is normalized. The backward transform may overwrite
// its input, as the cuFFT one could.

#include "ermod_kokkos.hpp"

#include <KokkosFFT.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

using ermod::real_t;
using complex_t = Kokkos::complex<real_t>;
using RealGrid = ermod::ResidentView<real_t***>;
using ComplexGrid = ermod::ResidentView<complex_t***>;
using PlanR2C = KokkosFFT::Plan<ermod::ExecSpace, RealGrid, ComplexGrid, 3>;
using PlanC2R = KokkosFFT::Plan<ermod::ExecSpace, ComplexGrid, RealGrid, 3>;

// For a LayoutLeft view these axes mean "transform all three
// dimensions; the first one is the half-length one of the complex
// array", and need no reordering of the data inside Kokkos-FFT.
const KokkosFFT::axis_type<3> fft_axes{2, 1, 0};

struct Fft3d {
  int n1, n2, n3;
  std::unique_ptr<PlanR2C> r2c;  // exactly one of the two is set
  std::unique_ptr<PlanC2R> c2r;
};

// Every live plan. Plans hold device resources, so whatever Fortran did
// not release is released in ermod::fft_destroy_all, before Kokkos
// itself shuts down.
std::vector<std::unique_ptr<Fft3d>>& registry() {
  static std::vector<std::unique_ptr<Fft3d>> plans;
  return plans;
}

// Errors must not travel through the Fortran caller as C++ exceptions.
[[noreturn]] void fail(const char* where, const std::exception& e) {
  const std::string msg = std::string("ermod FFT error in ") + where + ": " + e.what();
  Kokkos::abort(msg.c_str());
}

void* make_plan(const char* where, int n1, int n2, int n3, bool forward) {
  try {
    auto fft = std::make_unique<Fft3d>();
    fft->n1 = n1;
    fft->n2 = n2;
    fft->n3 = n3;
    // The plan only needs views of the right type and shape; scratch
    // arrays serve, and the real arrays are given at execution time.
    ermod::DeviceView<real_t***> r_scratch(
        Kokkos::view_alloc(std::string("ermod::fft::r_scratch"), Kokkos::WithoutInitializing),
        n1, n2, n3);
    ermod::DeviceView<complex_t***> c_scratch(
        Kokkos::view_alloc(std::string("ermod::fft::c_scratch"), Kokkos::WithoutInitializing),
        n1 / 2 + 1, n2, n3);
    const RealGrid r(r_scratch);
    const ComplexGrid c(c_scratch);
    if (forward) {
      fft->r2c = std::make_unique<PlanR2C>(ermod::ExecSpace(), r, c,
                                           KokkosFFT::Direction::forward, fft_axes);
    } else {
      fft->c2r = std::make_unique<PlanC2R>(ermod::ExecSpace(), c, r,
                                           KokkosFFT::Direction::backward, fft_axes);
    }
    Kokkos::fence("ermod::fft::make_plan");
    void* handle = fft.get();
    registry().push_back(std::move(fft));
    return handle;
  } catch (const std::exception& e) {
    fail(where, e);
  }
}

// ---- the same transforms for several grids at once: one more index,
// the last one, counts the grids (the slowest one in memory, so the
// grids lie one after the other as they do in cnvslt)
using RealBatch = ermod::ResidentView<real_t****>;
using ComplexBatch = ermod::ResidentView<complex_t****>;
using PlanBatchR2C = KokkosFFT::Plan<ermod::ExecSpace, RealBatch, ComplexBatch, 3>;
using PlanBatchC2R = KokkosFFT::Plan<ermod::ExecSpace, ComplexBatch, RealBatch, 3>;

struct FftBatch {
  int n1, n2, n3, nbatch;
  std::unique_ptr<PlanBatchR2C> r2c;
  std::unique_ptr<PlanBatchC2R> c2r;
};

std::vector<std::unique_ptr<FftBatch>>& batch_registry() {
  static std::vector<std::unique_ptr<FftBatch>> plans;
  return plans;
}

}  // namespace

namespace ermod {

void fft_destroy_all() {
  registry().clear();
  batch_registry().clear();
}

}  // namespace ermod

extern "C" {

// Plan for the real-to-complex transform of an (n1, n2, n3) grid.
void* ermod_fft_plan_r2c(int n1, int n2, int n3) {
  return make_plan("ermod_fft_plan_r2c", n1, n2, n3, true);
}

// Plan for the complex-to-real transform back to an (n1, n2, n3) grid.
void* ermod_fft_plan_c2r(int n1, int n2, int n3) {
  return make_plan("ermod_fft_plan_c2r", n1, n2, n3, false);
}

// in (n1, n2, n3) real -> out (n1/2 + 1, n2, n3) complex. Both are
// addresses in the memory of the execution space.
void ermod_fft_r2c(void* handle, ermod::real_t* in, void* out) {
  try {
    const Fft3d& fft = *static_cast<Fft3d*>(handle);
    const RealGrid r(in, fft.n1, fft.n2, fft.n3);
    const ComplexGrid c(static_cast<complex_t*>(out), fft.n1 / 2 + 1, fft.n2, fft.n3);
    KokkosFFT::execute(*fft.r2c, r, c, KokkosFFT::Normalization::none);
    // the caller expects the result when the call returns
    Kokkos::fence("ermod::fft_r2c");
  } catch (const std::exception& e) {
    fail("ermod_fft_r2c", e);
  }
}

// in (n1/2 + 1, n2, n3) complex -> out (n1, n2, n3) real, not normalized.
void ermod_fft_c2r(void* handle, void* in, ermod::real_t* out) {
  try {
    const Fft3d& fft = *static_cast<Fft3d*>(handle);
    const ComplexGrid c(static_cast<complex_t*>(in), fft.n1 / 2 + 1, fft.n2, fft.n3);
    const RealGrid r(out, fft.n1, fft.n2, fft.n3);
    KokkosFFT::execute(*fft.c2r, c, r, KokkosFFT::Normalization::none);
    Kokkos::fence("ermod::fft_c2r");
  } catch (const std::exception& e) {
    fail("ermod_fft_c2r", e);
  }
}

// Plans for both directions for nbatch grids of (n1, n2, n3) at once.
// "real_grids" (n1, n2, n3, nbatch) and "complex_grids"
// (n1/2 + 1, n2, n3, nbatch) are arrays of that shape in the memory of
// the execution space, such as those the transforms will be given; the
// plans are made for them, their contents do not matter. The same
// plans are returned when asked for again.
void* ermod_fft_batch_plan(int n1, int n2, int n3, int nbatch, ermod::real_t* real_grids,
                           void* complex_grids) {
  for (const auto& b : batch_registry())
    if (b->n1 == n1 && b->n2 == n2 && b->n3 == n3 && b->nbatch == nbatch) return b.get();
  try {
    auto fft = std::make_unique<FftBatch>();
    fft->n1 = n1;
    fft->n2 = n2;
    fft->n3 = n3;
    fft->nbatch = nbatch;
    const RealBatch r(real_grids, n1, n2, n3, nbatch);
    const ComplexBatch c(static_cast<complex_t*>(complex_grids), n1 / 2 + 1, n2, n3, nbatch);
    fft->r2c = std::make_unique<PlanBatchR2C>(ermod::ExecSpace(), r, c, KokkosFFT::Direction::forward, fft_axes);
    fft->c2r = std::make_unique<PlanBatchC2R>(ermod::ExecSpace(), c, r, KokkosFFT::Direction::backward, fft_axes);
    Kokkos::fence("ermod::fft::batch_plan");
    void* handle = fft.get();
    batch_registry().push_back(std::move(fft));
    return handle;
  } catch (const std::exception& e) {
    fail("ermod_fft_batch_plan", e);
  }
}

// in (n1, n2, n3, nbatch) real -> out (n1/2 + 1, n2, n3, nbatch) complex
void ermod_fft_batch_r2c(void* handle, ermod::real_t* in, void* out) {
  try {
    const FftBatch& fft = *static_cast<FftBatch*>(handle);
    const RealBatch r(in, fft.n1, fft.n2, fft.n3, fft.nbatch);
    const ComplexBatch c(static_cast<complex_t*>(out), fft.n1 / 2 + 1, fft.n2, fft.n3, fft.nbatch);
    KokkosFFT::execute(*fft.r2c, r, c, KokkosFFT::Normalization::none);
    Kokkos::fence("ermod::fft_batch_r2c");
  } catch (const std::exception& e) {
    fail("ermod_fft_batch_r2c", e);
  }
}

// in (n1/2 + 1, n2, n3, nbatch) complex -> out (n1, n2, n3, nbatch)
// real, not normalized. The input may be overwritten.
void ermod_fft_batch_c2r(void* handle, void* in, ermod::real_t* out) {
  try {
    const FftBatch& fft = *static_cast<FftBatch*>(handle);
    const ComplexBatch c(static_cast<complex_t*>(in), fft.n1 / 2 + 1, fft.n2, fft.n3, fft.nbatch);
    const RealBatch r(out, fft.n1, fft.n2, fft.n3, fft.nbatch);
    KokkosFFT::execute(*fft.c2r, c, r, KokkosFFT::Normalization::none);
    Kokkos::fence("ermod::fft_batch_c2r");
  } catch (const std::exception& e) {
    fail("ermod_fft_batch_c2r", e);
  }
}

// Release one plan. Unknown or null handles are ignored.
void ermod_fft_destroy(void* handle) {
  auto& plans = registry();
  plans.erase(std::remove_if(plans.begin(), plans.end(),
                             [handle](const std::unique_ptr<Fft3d>& p) {
                               return p.get() == handle;
                             }),
              plans.end());
}

}  // extern "C"
