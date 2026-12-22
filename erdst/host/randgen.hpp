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

// xoshiro256** 1.0 pseudo-random number generator (Blackman & Vigna,
// public domain), seeded through splitmix64. C++ version of
// randgen.F90, which was itself a bit-exact port of the reference C
// code: the same seed gives the same sequence in all three.

#ifndef ERMOD_HOST_RANDGEN_HPP
#define ERMOD_HOST_RANDGEN_HPP

#include <cstdint>

namespace ermod {

class Xoshiro256ss {
 public:
  // The four state words; all zero is not a valid state (seed first).
  std::uint64_t s[4] = {0, 0, 0, 0};

  // Expand one 64-bit seed into the state with splitmix64, then discard
  // four outputs.
  void seed(std::uint64_t seed_value) {
    std::uint64_t x = seed_value;
    for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    for (int i = 0; i < 4; ++i) next();
  }

  // Next 64-bit output.
  std::uint64_t next() {
    const std::uint64_t result = rotl(s[1] * 5, 7) * 9;
    const std::uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
  }

  // Uniform in [0, 1), with 53 random bits.
  double next_double() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

  // Uniform integer, 0 <= x < 2^31.
  std::int32_t next_int31() { return static_cast<std::int32_t>(next() & 0x7FFFFFFFu); }

  // Equivalent to 2^128 calls of next(): 2^128 non-overlapping
  // subsequences for parallel computations.
  void jump() {
    static constexpr std::uint64_t poly[4] = {0x180EC6D33CFD0ABAull, 0xD5A61266F0C9392Cull,
                                              0xA9582618E03FC9AAull, 0x39ABDC4529B1661Cull};
    jump_with(poly);
  }

  // Equivalent to 2^192 calls of next(): 2^64 starting points, from
  // each of which jump() gives 2^64 non-overlapping subsequences. erdst
  // calls it once per MPI rank.
  void long_jump() {
    static constexpr std::uint64_t poly[4] = {0x76E15D3EFEFDCBBFull, 0xC5004E441C522FB3ull,
                                              0x77710069854EE241ull, 0x39109BB02ACBE635ull};
    jump_with(poly);
  }

  // One step of splitmix64: advances x and returns the output.
  static std::uint64_t splitmix64(std::uint64_t& x) {
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

 private:
  static std::uint64_t rotl(const std::uint64_t x, const int k) {
    return (x << k) | (x >> (64 - k));
  }

  void jump_with(const std::uint64_t poly[4]) {
    std::uint64_t t[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i)
      for (int b = 0; b < 64; ++b) {
        if (poly[i] & (std::uint64_t{1} << b))
          for (int w = 0; w < 4; ++w) t[w] ^= s[w];
        next();
      }
    for (int w = 0; w < 4; ++w) s[w] = t[w];
  }
};

}  // namespace ermod

#endif  // ERMOD_HOST_RANDGEN_HPP
