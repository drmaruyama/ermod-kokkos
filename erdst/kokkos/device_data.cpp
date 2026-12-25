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

// Device copies of the arrays that live on the host (the main program,
// driver/erdst.cpp, holds them).
//
// An array on the host has one counterpart in the memory of the
// execution space, found through the host address:
//
//   ermod_dev_create     makes the counterpart
//   ermod_dev_to_device  copies the host array to it
//   ermod_dev_to_host    copies it back to the host array
//   ermod_dev_to_host_part  copies a part of it back
//   ermod_dev_ptr        its address, to pass to a kernel
//
// With a CPU backend the counterpart is the array itself: nothing is
// allocated or copied, and ermod_dev_ptr returns the host address. The
// table is still kept, so that a missing ermod_dev_create is reported on
// a CPU as it would be on a GPU.
//
// An array that becomes a Kokkos::View owned by the part that uses it
// needs no entry here; that change is left for the work on performance.

#include "ermod_kokkos.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace {

// true when the host can use the memory of the execution space directly
constexpr bool device_is_host =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, ermod::MemSpace>::accessible;

struct Block {
  std::size_t bytes;
  char* device;  // same as the host address when device_is_host
};

// host address of the first byte -> block
std::map<std::uintptr_t, Block>& table() {
  static std::map<std::uintptr_t, Block> blocks;
  return blocks;
}

[[noreturn]] void fail(const char* what, const void* host) {
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "ermod device data: %s (host address %p). "
                "Is a call to dev_create missing for this array?",
                what, host);
  Kokkos::abort(msg);
}

// Block that contains the host address, and the offset into it.
Block& find(const void* host, std::size_t& offset, const char* what) {
  auto& blocks = table();
  const auto addr = reinterpret_cast<std::uintptr_t>(host);
  auto it = blocks.upper_bound(addr);
  if (it == blocks.begin()) fail(what, host);
  --it;
  offset = addr - it->first;
  // a zero-size block contains only its own address
  if (offset > it->second.bytes || (offset == it->second.bytes && offset != 0))
    fail(what, host);
  return it->second;
}

void release(Block& b) {
  if (!device_is_host && b.device != nullptr)
    Kokkos::kokkos_free<ermod::MemSpace>(b.device);
  b.device = nullptr;
}

void copy(const Block& b, void* host, const bool to_device) {
  if (device_is_host || b.bytes == 0) return;
  using HostBytes = Kokkos::View<char*, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using DeviceBytes = Kokkos::View<char*, ermod::MemSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const HostBytes h(static_cast<char*>(host), b.bytes);
  const DeviceBytes d(b.device, b.bytes);
  // deep_copy without an execution space argument returns only when the
  // copy, and everything submitted before it, has finished
  if (to_device)
    Kokkos::deep_copy(d, h);
  else
    Kokkos::deep_copy(h, d);
}

}  // namespace

namespace ermod {

void device_data_release() {
  for (auto& entry : table()) release(entry.second);
  table().clear();
}

}  // namespace ermod

extern "C" {

// Give the host array at [host, host + bytes) a counterpart on the
// device, with undefined contents. Doing so again for the same array
// and size changes nothing.
void ermod_dev_create(void* host, std::int64_t bytes) {
  if (host == nullptr || bytes < 0) fail("invalid array in dev_create", host);
  auto& blocks = table();
  const auto addr = reinterpret_cast<std::uintptr_t>(host);
  const auto found = blocks.find(addr);
  if (found != blocks.end()) {
    if (found->second.bytes == static_cast<std::size_t>(bytes)) return;
    release(found->second);
    blocks.erase(found);
  }
  Block b;
  b.bytes = static_cast<std::size_t>(bytes);
  if (device_is_host || bytes == 0) {
    b.device = static_cast<char*>(host);
  } else {
    b.device = static_cast<char*>(Kokkos::kokkos_malloc<ermod::MemSpace>(
        std::string("ermod::device_data"), b.bytes));
    if (b.device == nullptr) fail("device allocation failed", host);
  }
  blocks[addr] = b;
}

// Drop the counterpart of a host array (before the array is freed).
void ermod_dev_delete(void* host) {
  auto& blocks = table();
  const auto found = blocks.find(reinterpret_cast<std::uintptr_t>(host));
  if (found == blocks.end()) return;
  release(found->second);
  blocks.erase(found);
}

// Copy the whole array host -> device. host must be the address given
// to ermod_dev_create.
void ermod_dev_to_device(void* host) {
  std::size_t offset = 0;
  const Block& b = find(host, offset, "array not on the device in dev_to_device");
  if (offset != 0) fail("dev_to_device needs the start of the array", host);
  copy(b, host, true);
}

// Copy the whole array device -> host.
void ermod_dev_to_host(void* host) {
  std::size_t offset = 0;
  const Block& b = find(host, offset, "array not on the device in dev_to_host");
  if (offset != 0) fail("dev_to_host needs the start of the array", host);
  copy(b, host, false);
}

// Copy a part of an array device -> host: the bytes from host on, which
// may point anywhere inside a registered array.
void ermod_dev_to_host_part(void* host, std::int64_t bytes) {
  std::size_t offset = 0;
  const Block& b = find(host, offset, "array not on the device in dev_to_host_part");
  if (bytes < 0 || offset + static_cast<std::size_t>(bytes) > b.bytes) fail("dev_to_host_part beyond the array", host);
  if (device_is_host || bytes == 0) return;
  using HostBytes = Kokkos::View<char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using DeviceBytes = Kokkos::View<char*, ermod::MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Kokkos::deep_copy(HostBytes(static_cast<char*>(host), static_cast<std::size_t>(bytes)),
                    DeviceBytes(b.device + offset, static_cast<std::size_t>(bytes)));
}

// Device address that corresponds to a host address, which may point
// anywhere inside a registered array.
void* ermod_dev_ptr(void* host) {
  std::size_t offset = 0;
  const Block& b = find(host, offset, "array not on the device");
  return b.device + offset;
}

}  // extern "C"
