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

// Common definitions for the Kokkos side of erdst.
//
// Every kernel should include this header and use
// the aliases below, so that precision and array layout are decided in
// one place only.

#ifndef ERMOD_KOKKOS_HPP
#define ERMOD_KOKKOS_HPP

#include <Kokkos_Core.hpp>

#include <string>
#include <type_traits>

#include "real.hpp"  // ermod::real_t, the working precision (host/)

namespace ermod {

using ExecSpace = Kokkos::DefaultExecutionSpace;
using MemSpace  = ExecSpace::memory_space;
using HostSpace = Kokkos::HostSpace;

// Fortran arrays are column-major, so every view that mirrors a Fortran
// array is LayoutLeft, on the host and on the device alike: a(i, j) in
// Fortran is then a(i - 1, j - 1) here with no reordering of the data.
template <class DataType>
using DeviceView = Kokkos::View<DataType, Kokkos::LayoutLeft, MemSpace>;

// Host copy of an array that the host fills and the device reads,
// again and again (coordinates, Green's function, spline tables: once
// per configuration of the trajectory). Where the device works in the
// memory of the host this is the array itself, as a mirror view, and
// nothing is copied. Elsewhere it is an array in the memory the
// device reads fastest (page-locked on a GPU): 1.8 MB of spline tables
// went to an NVIDIA GPU in 0.09 ms from there and in 0.15 ms from
// ordinary memory. Kokkos::deep_copy(device, copy) sends it.
inline constexpr bool device_in_host_memory =
    Kokkos::SpaceAccessibility<Kokkos::DefaultHostExecutionSpace, MemSpace>::accessible;
template <class DataType>
using HostCopy =
    std::conditional_t<device_in_host_memory, typename DeviceView<DataType>::host_mirror_type,
                       Kokkos::View<DataType, Kokkos::LayoutLeft, Kokkos::SharedHostPinnedSpace>>;
template <class View>
HostCopy<typename View::data_type> host_copy_of(const std::string& label, const View& device) {
  if constexpr (device_in_host_memory)
    return Kokkos::create_mirror_view(device);
  else
    return HostCopy<typename View::data_type>(label, device.layout());
}

// Non-owning view of memory that belongs to Fortran. Build one from the
// pointer and the extents passed through a bind(C) interface, then
// Kokkos::deep_copy it to or from a DeviceView.
template <class DataType>
using FortranView = Kokkos::View<DataType, Kokkos::LayoutLeft, HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Non-owning view of a Fortran array's counterpart in the memory of
// the default execution space (device_data.cpp). Fortran passes its
// address (dev_ptr) and the kernels work on it in place. In a CPU-only
// build that address is the Fortran array itself.
template <class DataType>
using ResidentView = Kokkos::View<DataType, Kokkos::LayoutLeft, MemSpace,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

// Release every FFT plan that is still alive (fft.cpp). Called before
// Kokkos is finalized.
void fft_destroy_all();

// Release the device scratch arrays of the reciprocal-space kernels
// (recpcal.cpp) and the reciprocal-space object with its grids
// (reciprocal.cpp). Called before Kokkos is finalized.
void recpcal_release();
void reciprocal_release();

// Release the device scratch arrays of the correlation histogram
// (engproc.cpp). Called before Kokkos is finalized.
void engproc_release();

// Several steps exist in two forms that give the same result: one for
// a single thread on the host and one for a device with many threads
// (see engproc.cpp, reciprocal.cpp and the binning of the energies).
// True if the forms for many threads are to be used: everywhere but
// with Kokkos Serial. The environment variable ERMOD_DEVICE_PATHS
// overrides this (0: never, anything else: always), so that the forms
// meant for a GPU can be run, and tested, without one.
bool many_thread_paths();

// Release the device scratch arrays of the real-space kernels
// (realcal.cpp). Called before Kokkos is finalized.
void realcal_release();

// Release the real-space object with its coordinates (realspace.cpp).
// Called before Kokkos is finalized.
void realspace_release();

// Release the device copies of the Fortran arrays (device_data.cpp).
// Called before Kokkos is finalized.
void device_data_release();

}  // namespace ermod

// Entry points for the main program. The kernels are declared next to
// their definitions (realcal.cpp, ...).
extern "C" {
void ermod_kokkos_initialize(int device_id, int verbose);
void ermod_kokkos_finalize();
int ermod_kokkos_selftest();
int ermod_kokkos_real_size();
}

#endif  // ERMOD_KOKKOS_HPP
