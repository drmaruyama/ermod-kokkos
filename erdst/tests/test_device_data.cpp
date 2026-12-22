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

// Check of the device copies of host arrays (kokkos/device_data.cpp):
// creation, transfers in both directions, addresses inside an array,
// several arrays at once, and re-creation with a different size.

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <cstdio>
#include <vector>

#include "ermod_kokkos.hpp"

extern "C" {
void ermod_dev_create(void* host, std::int64_t bytes);
void ermod_dev_delete(void* host);
void ermod_dev_to_device(void* host);
void ermod_dev_to_host(void* host);
void* ermod_dev_ptr(void* host);
}

namespace {
int nfail = 0;
void expect(bool ok, const char* what) {
  if (!ok) ++nfail;
  std::printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
}
}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    const bool device_is_host =
        Kokkos::SpaceAccessibility<Kokkos::HostSpace, ermod::MemSpace>::accessible;
    std::printf("device memory is %s\n", device_is_host ? "the host memory" : "separate from the host");

    const int n = 1000, m = 37;
    std::vector<double> a(n), a0(n);
    std::vector<int> b(m);
    for (int i = 0; i < n; ++i) a[i] = a0[i] = 0.5 * i;
    for (int i = 0; i < m; ++i) b[i] = 3 * i;

    ermod_dev_create(a.data(), n * sizeof(double));
    ermod_dev_create(b.data(), m * sizeof(int));
    ermod_dev_to_device(a.data());
    ermod_dev_to_device(b.data());

    auto* da = static_cast<double*>(ermod_dev_ptr(a.data()));
    auto* db = static_cast<int*>(ermod_dev_ptr(b.data()));
    expect(device_is_host ? (da == a.data()) : (da != a.data()), "device address is what the backend calls for");
    expect(ermod_dev_ptr(&a[123]) == static_cast<void*>(da + 123), "address inside an array maps with its offset");

    // a(i) = 2 a(i) + b(i mod m), on the device
    const ermod::ResidentView<double*> va(da, n);
    const ermod::ResidentView<const int*> vb(db, m);
    Kokkos::parallel_for(
        "test::device_data", Kokkos::RangePolicy<ermod::ExecSpace>(0, n),
        KOKKOS_LAMBDA(const int i) { va(i) = 2.0 * va(i) + vb(i % m); });
    Kokkos::fence();

    if (!device_is_host) {
      bool untouched = true;
      for (int i = 0; i < n; ++i) untouched = untouched && (a[i] == a0[i]);
      expect(untouched, "host copy unchanged until it is fetched");
    }
    ermod_dev_to_host(a.data());
    bool right = true;
    for (int i = 0; i < n; ++i) right = right && (a[i] == 2.0 * a0[i] + b[i % m]);
    expect(right, "kernel result arrives on the host");

    // the same array registered again with another size
    ermod_dev_create(a.data(), (n / 2) * sizeof(double));
    for (int i = 0; i < n / 2; ++i) a[i] = -1.0 * i;
    ermod_dev_to_device(a.data());
    if (!device_is_host) {
      // wipe the host copy; the device copy must bring the values back
      for (int i = 0; i < n / 2; ++i) a[i] = 0.0;
    }
    ermod_dev_to_host(a.data());
    right = true;
    for (int i = 0; i < n / 2; ++i) right = right && (a[i] == -1.0 * i);
    expect(right, "re-created array transfers with its new size");

    ermod_dev_delete(b.data());
    // a is left registered on purpose: device_data_release must free it
    ermod::device_data_release();
  }
  Kokkos::finalize();
  std::printf(nfail ? "FAILED (%d)\n" : "ALL OK\n", nfail);
  return nfail;
}
