// SPDX-License-Identifier: GPL-2.0-or-later
//
// Loops of the host side compiled more than once in one source file,
// for the instructions every x86-64 processor has and again for AVX2
// and AVX-512, with the one to run picked when the program starts,
// from what the processor it runs on has.
//
// The host side is compiled without the options Kokkos brings along,
// so that a build for a GPU, and one whose Kokkos is built for no
// processor in particular, has its host loops in the instructions of
// 2003. This is the way to the wider ones without a build per machine.
//
// How a routine is written for it:
//   - its body is a function marked ERMOD_ALWAYS_INLINE, and so is
//     everything the body calls that should be compiled along;
//   - three small functions call the body: a plain one, one marked
//     ERMOD_TARGET_AVX2 and one marked ERMOD_TARGET_AVX512. The
//     compiler puts the body into each and compiles it for the
//     instructions of that function;
//   - the routine calls the one host_isa() names.
// The three give the same values to the last bit: the operations are
// the same, each of them is rounded as the standard says whatever the
// width of the registers, and the host side is compiled without the
// fusing of a product and a sum (-ffp-contract=off).
//
// Not where the source goes through the CUDA compiler, nor with
// compilers other than GCC and Clang, nor on other processors: there
// only the plain form exists and ERMOD_HOST_ISA is 0.

#ifndef ERMOD_HOST_ISA_HPP
#define ERMOD_HOST_ISA_HPP

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__INTEL_COMPILER) && \
    !defined(__NVCOMPILER) && !defined(__PGI) && !defined(__CUDACC__) && !defined(ERMOD_NO_HOST_ISA)
#define ERMOD_HOST_ISA 1
#define ERMOD_TARGET_AVX2 __attribute__((target("avx2")))
#define ERMOD_TARGET_AVX512 __attribute__((target("avx512f")))
#else
#define ERMOD_HOST_ISA 0
#endif

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define ERMOD_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define ERMOD_ALWAYS_INLINE inline
#endif

#include <cmath>

namespace ermod {

// std::floor, std::abs, std::sqrt and std::round as calls the compiler
// is sure to take into a loop compiled for other instructions
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
ERMOD_ALWAYS_INLINE float floor_of(const float v) { return __builtin_floorf(v); }
ERMOD_ALWAYS_INLINE double floor_of(const double v) { return __builtin_floor(v); }
ERMOD_ALWAYS_INLINE float abs_of(const float v) { return __builtin_fabsf(v); }
ERMOD_ALWAYS_INLINE double abs_of(const double v) { return __builtin_fabs(v); }
ERMOD_ALWAYS_INLINE float sqrt_of(const float v) { return __builtin_sqrtf(v); }
ERMOD_ALWAYS_INLINE double sqrt_of(const double v) { return __builtin_sqrt(v); }
ERMOD_ALWAYS_INLINE float round_of(const float v) { return __builtin_roundf(v); }
ERMOD_ALWAYS_INLINE double round_of(const double v) { return __builtin_round(v); }
#else
inline float floor_of(const float v) { return std::floor(v); }
inline double floor_of(const double v) { return std::floor(v); }
inline float abs_of(const float v) { return std::abs(v); }
inline double abs_of(const double v) { return std::abs(v); }
inline float sqrt_of(const float v) { return std::sqrt(v); }
inline double sqrt_of(const double v) { return std::sqrt(v); }
inline float round_of(const float v) { return std::round(v); }
inline double round_of(const double v) { return std::round(v); }
#endif

enum class HostIsa { generic = 0, avx2 = 1, avx512 = 2 };

// The instructions the host loops use: the widest the processor (and
// the operating system) has. The environment variable ERMOD_HOST_ISA
// (generic, avx2 or avx512) asks for less, for comparisons; it cannot
// ask for more than the processor has.
HostIsa host_isa();

// "generic", "AVX2" or "AVX-512"
const char* host_isa_name(HostIsa isa);

// For the tests: the widest the processor has, whatever the
// environment says; and a choice (taken down to that if it is more),
// negative for the default again.
HostIsa host_isa_available();
void host_isa_set(int isa);

}  // namespace ermod

#endif
