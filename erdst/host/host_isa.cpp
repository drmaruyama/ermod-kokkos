// SPDX-License-Identifier: GPL-2.0-or-later

#include "host_isa.hpp"

#include <cstdlib>
#include <cstring>

namespace ermod {

namespace {

HostIsa detect() {
#if ERMOD_HOST_ISA
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2")) return HostIsa::avx512;
  if (__builtin_cpu_supports("avx2")) return HostIsa::avx2;
#endif
  return HostIsa::generic;
}

HostIsa from_environment() {
  const HostIsa widest = detect();
  const char* env = std::getenv("ERMOD_HOST_ISA");
  if (env == nullptr) return widest;
  HostIsa asked = widest;
  if (std::strcmp(env, "generic") == 0) asked = HostIsa::generic;
  if (std::strcmp(env, "avx2") == 0) asked = HostIsa::avx2;
  if (std::strcmp(env, "avx512") == 0) asked = HostIsa::avx512;
  return (static_cast<int>(asked) < static_cast<int>(widest)) ? asked : widest;
}

int setting = -1;

}  // namespace

HostIsa host_isa_available() {
  static const HostIsa widest = detect();
  return widest;
}

HostIsa host_isa() {
  if (setting < 0) setting = static_cast<int>(from_environment());
  return static_cast<HostIsa>(setting);
}

void host_isa_set(const int isa) {
  if (isa < 0) {
    setting = -1;
    return;
  }
  const int widest = static_cast<int>(host_isa_available());
  setting = (isa < widest) ? isa : widest;
}

const char* host_isa_name(const HostIsa isa) {
  return isa == HostIsa::avx512 ? "AVX-512" : isa == HostIsa::avx2 ? "AVX2" : "generic";
}

}  // namespace ermod
