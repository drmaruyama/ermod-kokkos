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

// Start-up and shut-down of Kokkos for erdst.

#include "ermod_kokkos.hpp"

#include "host_isa.hpp"

#include <cstdlib>
#include <type_traits>
#include <cstdint>
#include <iostream>

namespace ermod {

bool many_thread_paths() {
  static const int choice = [] {
    const char* env = std::getenv("ERMOD_DEVICE_PATHS");
    if (env != nullptr && env[0] != '\0') return (env[0] == '0' && env[1] == '\0') ? 0 : 1;
#if defined(KOKKOS_ENABLE_SERIAL)
    if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial>) return 0;
#endif
    return 1;
  }();
  return choice != 0;
}

}  // namespace ermod

extern "C" {

// Start Kokkos.
//
//   device_id : GPU to run on, taken modulo the number of GPUs Kokkos
//               sees; negative lets Kokkos choose. erdst passes the rank
//               of the process within its node (mpiproc.F90), so that
//               the processes of a node spread over its GPUs.
//   verbose   : non-zero prints a one-line summary (rank 0 only).
//
// Must be called after MPI_Init. Safe to call more than once.
void ermod_kokkos_initialize(int device_id, int verbose) {
  if (Kokkos::is_initialized()) return;

  Kokkos::InitializationSettings settings;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || \
    defined(KOKKOS_ENABLE_SYCL)
  const int ndev = Kokkos::num_devices();
  if (device_id >= 0 && ndev > 0) settings.set_device_id(device_id % ndev);
#else
  (void)device_id;
#endif
  Kokkos::initialize(settings);

  if (verbose != 0) {
    std::cout << " Kokkos " << KOKKOS_VERSION_MAJOR << "."
              << KOKKOS_VERSION_MINOR << "." << KOKKOS_VERSION_PATCH
              << ", execution space: " << ermod::ExecSpace::name()
              << ", device: " << Kokkos::device_id() << ", real: "
              << 8 * sizeof(ermod::real_t) << " bit, host loops: "
              << ermod::host_isa_name(ermod::host_isa()) << std::endl;
  }
}

// 1 if the forms of the algorithms for many threads are in use
// (ermod::many_thread_paths)
int ermod_many_thread_paths() { return ermod::many_thread_paths() ? 1 : 0; }

// Must be called before MPI_Finalize, after every view has been freed.
void ermod_kokkos_finalize() {
  if (Kokkos::is_initialized() && !Kokkos::is_finalized()) {
    ermod::reciprocal_release();
    ermod::realspace_release();
    ermod::realcal_release();
    ermod::recpcal_release();
    ermod::engproc_release();
    ermod::fft_destroy_all();
    ermod::device_data_release();
    Kokkos::finalize();
  }
}

// Run one small kernel in the default execution space and check the
// result. Returns 0 on success. Confirms that the Fortran/C++ link and
// the selected backend actually work before any real kernel is ported.
int ermod_kokkos_selftest() {
  if (!Kokkos::is_initialized()) return 2;

  const std::int64_t n = 100000;
  ermod::DeviceView<ermod::real_t*> x("ermod::selftest::x", n);
  Kokkos::parallel_for(
      "ermod::selftest::fill", Kokkos::RangePolicy<ermod::ExecSpace>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i) { x(i) = static_cast<ermod::real_t>(1); });

  std::int64_t count = 0;
  Kokkos::parallel_reduce(
      "ermod::selftest::sum", Kokkos::RangePolicy<ermod::ExecSpace>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i, std::int64_t& acc) {
        acc += static_cast<std::int64_t>(x(i)) * (i + 1);
      },
      count);

  return (count == n * (n + 1) / 2) ? 0 : 1;
}

// Size in bytes of the working real type on the C++ side. The Fortran
// side compares it with storage_size(1.0_wp) to catch a build in which
// the two languages disagree on the precision.
int ermod_kokkos_real_size() { return static_cast<int>(sizeof(ermod::real_t)); }

}  // extern "C"
