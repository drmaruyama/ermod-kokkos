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

// Reciprocal-space part of PME (the GPU kernels of recpcal.F90).
//
// For each solute configuration ("slot" cnt: a solute molecule in the
// solution system, an insertion trial in the reference solvent):
//
//   1. spread the solute charges onto the grid cnvslt(:,:,:,cnt)
//   2. FFT to reciprocal space (rcpslt)
//   3. sum the solute's reciprocal self-energy
//   4. multiply by the Green's function engfac
//   5. FFT back: cnvslt(:,:,:,cnt) now holds the potential of the solute
//
// (ermod_recpcal_solute_grid), and afterwards the potential is gathered
// at the solvent sites to give the energies (ermod_recpcal_energy_*).
//
// As in realcal.cpp, the arrays are the Fortran arrays resident on the
// device, used in place. Grid indices are 0-based on both sides, since
// the Fortran arrays are declared with lower bound 0.
//
//   cnvslt (ms1, ms2, ms3, number of slots)    charge / potential grids
//   rcpslt (ms1/2 + 1, ms2, ms3)  complex      one grid in reciprocal space
//   engfac (ms1/2 + 1, ms2, ms3)               Green's function
//   splslv (splodr, 3, sites)                  spline weights of the solvent
//   grdslv (3, sites)                          grid point of each solvent site
//   slvtag (nummol)   first entry of a molecule in splslv/grdslv (1-based)

#include "ermod_kokkos.hpp"

#include <algorithm>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ermod::real_t;
using ermod::ResidentView;
using complex_t = Kokkos::complex<real_t>;

// x modulo m, in 0 .. m-1 also for negative x (Fortran's modulo)
KOKKOS_INLINE_FUNCTION int wrap(const int x, const int m) {
  const int r = x % m;
  return r < 0 ? r + m : r;
}

// The same for the loops of a single thread on the host. x is the
// index of a grid point minus less than the spline order: within one
// cell length of 0 .. m-1 in practice, where no division is needed.
// The division, done for every grid point a site touches, took longer
// there than the arithmetic done with that point. Not for the kernels:
// on a GPU the kernels were slower with this form than with the
// division.
inline int wrap_near(const int x, const int m) {
  const int y = (x < 0) ? x + m : x;
  if (y >= 0 && y < m) return y;
  return wrap(x, m);
}

// Spreading of the solute charges with many threads.
//
// Several sites add to the same grid point. With one thread per site
// the additions to a point come in whatever order the threads happen
// to run, and since the sum of three or more numbers depends on the
// order, the last bits of the grid would differ from run to run. So
// the threads are given planes of the grid instead: the thread of
// plane rc3 goes through all the sites, in order, and adds what falls
// on its plane. Every grid point has one writer, and receives its
// terms in the order of the sites -- the order of a single thread
// going through the sites one after the other.
//
// "grid" (ms1, ms2, ms3), "splval" (splodr, 3, sites) and "grdval"
// (3, sites) are anything that can be called with these indices.
template <class Grid, class Spline, class Point, class Charge>
KOKKOS_INLINE_FUNCTION void spread_on_plane(const Grid& grid, const int plane, const int stmax, const int splodr,
                                            const int ms1, const int ms2, const int ms3, const Spline& splval,
                                            const Point& grdval, const Charge& charge, const int ati0) {
  for (int sid = 0; sid < stmax; ++sid) {
    const int g3 = grdval(2, sid);
    for (int cg3 = 0; cg3 < splodr; ++cg3) {
      if (wrap(g3 - cg3, ms3) != plane) continue;
      const real_t chr = charge(ati0 + sid);
      for (int cg2 = 0; cg2 < splodr; ++cg2)
        for (int cg1 = 0; cg1 < splodr; ++cg1) {
          const int rc1 = wrap(grdval(0, sid) - cg1, ms1);
          const int rc2 = wrap(grdval(1, sid) - cg2, ms2);
          const real_t factor = chr * splval(cg1, 0, sid) * splval(cg2, 1, sid) * splval(cg3, 2, sid);
          grid(rc1, rc2, plane) += factor;
        }
    }
  }
}

// slot b of arrays with one more index
template <class View>
struct SlotOf {
  View view;
  int b;
  template <class... I>
  KOKKOS_INLINE_FUNCTION decltype(auto) operator()(const I... i) const { return view(i..., b); }
};

#if defined(KOKKOS_ENABLE_SERIAL) && (defined(__GNUC__) || defined(__clang__))
#define ERMOD_RECP_SPREAD_LOOP 1
// Spreading of the solute charges by a single thread on the host: the
// sites one after the other, and for a site its grid points in the
// order of the kernels, so that every grid point receives its terms in
// the same order.
//
// The term is a product of four numbers, and it must be added as a
// number of its own: where the processor has a fused multiply-add the
// compiler would otherwise merge the last multiplication into the
// addition, which changes the last bit of the grid (the kernels do not
// have it merged). Hence the request to the compiler, for this
// function alone, not to fuse. The kernel that did this before asked
// for an atomic addition instead, which kept the product apart as well
// but took several times as long as the addition itself.
//
// grid (ms1, ms2, ms3); splval (splodr, 3, site) and grdval (3, site)
// of the stmax sites; charge from the first site of the solute on.
#if defined(__clang__)
void spread_one_thread(
#else
__attribute__((optimize("fp-contract=off"), noinline)) void spread_one_thread(
#endif
    const int stmax, const int splodr, const int ms1, const int ms2, const int ms3, const real_t* splval,
    const int* grdval, const real_t* charge, real_t* grid) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr int most = 32;  // of the spline order, for the indices worked out beforehand
  int at1[most], at2[most], at3[most];
  for (int sid = 0; sid < stmax; ++sid) {
    const real_t* const spl = splval + static_cast<std::size_t>(splodr) * 3 * sid;
    const int* const grd = grdval + 3 * sid;
    const real_t chr = charge[sid];
    if (splodr <= most) {
      for (int cg = 0; cg < splodr; ++cg) {
        at1[cg] = wrap_near(grd[0] - cg, ms1);
        at2[cg] = wrap_near(grd[1] - cg, ms2);
        at3[cg] = wrap_near(grd[2] - cg, ms3);
      }
    }
    for (int cg3 = 0; cg3 < splodr; ++cg3)
      for (int cg2 = 0; cg2 < splodr; ++cg2) {
        const int rc2 = (splodr <= most) ? at2[cg2] : wrap(grd[1] - cg2, ms2);
        const int rc3 = (splodr <= most) ? at3[cg3] : wrap(grd[2] - cg3, ms3);
        real_t* const row = grid + static_cast<std::size_t>(ms1) * (rc2 + static_cast<std::size_t>(ms2) * rc3);
        for (int cg1 = 0; cg1 < splodr; ++cg1) {
          const int rc1 = (splodr <= most) ? at1[cg1] : wrap(grd[0] - cg1, ms1);
          const real_t factor = chr * spl[cg1] * spl[cg2 + splodr] * spl[cg3 + 2 * splodr];
          row[rc1] = row[rc1] + factor;
        }
      }
  }
}
#endif

struct GridSize {
  int splodr;         // spline order
  int ms1, ms2, ms3;  // grid points along the three axes
};

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#define ERMOD_RECP_RESTRICT __restrict
#else
#define ERMOD_RECP_RESTRICT
#endif

// How a single thread spreads the charges of a solute: 0 = with the
// loop spread_one_thread where the build has it, 1 = with the kernel.
// For the tests.
int& spread_method() {
  static int method = 0;
  return method;
}

// How the energies are gathered: 0 = as suits the execution space,
// 1 = the kernel of gather_energy, 2 and 3 = the two ways for a single
// thread below (Kokkos Serial only; elsewhere the kernel). 1 to 3 are
// for the tests.
int& gather_method() {
  static int method = 0;
  return method;
}

#if defined(KOKKOS_ENABLE_SERIAL)
// gather_energy for a single thread on the host (Kokkos Serial).
//
// One sum over the grid points of a solvent molecule cannot be done
// faster on one core: every term waits for the one before it. The sums
// of different slots do not wait for each other, though. So the slots
// are taken "width" at a time, their grids woven into one array,
//   woven(b, rc1, rc2, rc3) = cnvslt(rc1, rc2, rc3, first slot + b),
// and every grid point of a solvent molecule is added to the sums of
// all the slots of the block at once; these are neighbours in memory.
// The spline weights and grid indices of the molecule are then also
// worked out once per block and not once per slot.
//
// Every sum has the terms, and the order, of the kernel below, so the
// energies are the same to the last bit.
//
// There are two ways. The first (gather_energy_narrow) takes up to 16
// slots at a time, with a loop over the slots of the block for every
// grid point; it is the way for a few slots (the solution system).
// The second (gather_energy_wide), for 16 slots and more:
//   - blocks of 32 or 16 slots, filled up with empty grids, and the
//     sums kept in vector registers by a kernel written for that
//     number of slots (gather_molecule);
//   - the solvent molecules are taken in the order of their place on
//     the grid and not of their numbers. A molecule touches the grid
//     points around it only, so its neighbour in space finds most of
//     what it needs in the cache of the processor, while its
//     neighbour in number is anywhere in the cell. The sum of a
//     molecule does not depend on when it is formed.

void gather_energy_narrow(const GridSize& g, const int maxdst, const int slvmax, const int* sltlist,
                          const int* tagpt, const int* mol_begin_index, const int* numsite,
                          const int* slvtag, const real_t* charge, const real_t* splslv,
                          const int* grdslv, const real_t* cnvslt, real_t* uvengy) {
  const bool use_lists = (tagpt != nullptr);
  const int splodr = g.splodr, ms1 = g.ms1, ms2 = g.ms2, ms3 = g.ms3;
  const std::size_t ngrid = static_cast<std::size_t>(ms1) * ms2 * ms3;

  // slots per block: as many as stay in the cache with their grids
  constexpr int max_width = 16;
  constexpr std::size_t cache_bytes = std::size_t(24) << 20;
  int width = max_width;
  while (width > 1 && ngrid * width * sizeof(real_t) > cache_bytes) width /= 2;
  width = std::min(width, maxdst);

  static std::vector<real_t> woven_store;  // kept between calls
  if (width > 1 && woven_store.size() < ngrid * width) woven_store.resize(ngrid * width);

  for (int first = 0; first < maxdst; first += width) {
    const int nslot = std::min(width, maxdst - first);
    const real_t* const block = cnvslt + ngrid * first;
    const real_t* woven = block;  // a single slot: its grid as it is
    if (width > 1) {
      real_t* const w = woven_store.data();
      for (std::size_t q = 0; q < ngrid; ++q) {
        real_t* const dst = w + q * width;
        for (int b = 0; b < nslot; ++b) dst[b] = block[q + ngrid * b];
        for (int b = nslot; b < width; ++b) dst[b] = 0;
      }
      woven = w;
    }

    for (int k = 0; k < slvmax; ++k) {
      const int i = use_lists ? tagpt[k] : k + 1;
      const int svi = slvtag[i - 1];  // validated by the caller
      const int stmax = numsite[i - 1];
      const int ati0 = mol_begin_index[i - 1] - 1;

      real_t pairep[max_width];
      for (int b = 0; b < width; ++b) pairep[b] = 0;
      for (int sid = 0; sid < stmax; ++sid) {
        const std::size_t ptrnk = static_cast<std::size_t>(svi - 1 + sid);
        const real_t* const spl = splslv + static_cast<std::size_t>(splodr) * 3 * ptrnk;
        const int* const grd = grdslv + 3 * ptrnk;
        const real_t chr = charge[ati0 + sid];
        for (int cg3 = 0; cg3 < splodr; ++cg3) {
          const real_t fac1 = chr * spl[cg3 + 2 * splodr];
          const int rc3 = wrap_near(grd[2] - cg3, ms3);
          for (int cg2 = 0; cg2 < splodr; ++cg2) {
            const real_t fac2 = fac1 * spl[cg2 + splodr];
            const int rc2 = wrap_near(grd[1] - cg2, ms2);
            const std::size_t row = static_cast<std::size_t>(ms1) * (rc2 + static_cast<std::size_t>(ms2) * rc3);
            for (int cg1 = 0; cg1 < splodr; ++cg1) {
              const real_t fac3 = fac2 * spl[cg1];
              const int rc1 = wrap_near(grd[0] - cg1, ms1);
              const real_t* const pot = woven + (row + rc1) * width;
              for (int b = 0; b < width; ++b) pairep[b] = pairep[b] + fac3 * pot[b];
            }
          }
        }
      }
      for (int b = 0; b < nslot; ++b) {
        const int cnt = first + b;
        if (use_lists && i == sltlist[cnt]) continue;
        real_t& uv = uvengy[k + static_cast<std::size_t>(slvmax) * cnt];
        uv = uv + pairep[b];
      }
    }
  }
}

#if defined(__GNUC__) || defined(__clang__)
#define ERMOD_RECP_WIDE 1
// Numbers side by side, as many as a vector register holds (vector
// type of GCC and Clang): registers of 32 bytes with AVX, of 16
// without. A wider type than the registers is split by the compiler
// into code that is slower than the loop over the slots.
#if defined(__AVX__)
constexpr int lane_bytes = 32;
#else
constexpr int lane_bytes = 16;
#endif
constexpr int lane_count = lane_bytes / static_cast<int>(sizeof(real_t));
typedef real_t lanes __attribute__((vector_size(lane_bytes)));

// The sums of one solvent molecule of stmax sites for the "Width"
// slots of a block (16 or 32): the grid points of the molecule,
// in the order of the kernel, each added to all the sums at once.
// charge, splslv (splodr, 3, site) and grdslv (3, site) start at the
// first site of the molecule; woven is the block.
template <int Width>
inline void gather_molecule(const int splodr, const int ms1, const int ms2, const int ms3, const int stmax,
                            const real_t* ERMOD_RECP_RESTRICT charge, const real_t* ERMOD_RECP_RESTRICT splslv,
                            const int* ERMOD_RECP_RESTRICT grdslv, const real_t* ERMOD_RECP_RESTRICT woven,
                            real_t* ERMOD_RECP_RESTRICT sums) {
  constexpr int nv = Width / lane_count;
  static_assert(Width % lane_count == 0);
  lanes acc[nv];
  for (int v = 0; v < nv; ++v) acc[v] = lanes{};
  for (int sid = 0; sid < stmax; ++sid) {
    const real_t* const spl = splslv + static_cast<std::size_t>(splodr) * 3 * sid;
    const int* const grd = grdslv + 3 * sid;
    const real_t chr = charge[sid];
    for (int cg3 = 0; cg3 < splodr; ++cg3) {
      const real_t fac1 = chr * spl[cg3 + 2 * splodr];
      const int rc3 = wrap_near(grd[2] - cg3, ms3);
      for (int cg2 = 0; cg2 < splodr; ++cg2) {
        const real_t fac2 = fac1 * spl[cg2 + splodr];
        const int rc2 = wrap_near(grd[1] - cg2, ms2);
        const std::size_t row = static_cast<std::size_t>(ms1) * (rc2 + static_cast<std::size_t>(ms2) * rc3);
        for (int cg1 = 0; cg1 < splodr; ++cg1) {
          const real_t fac3 = fac2 * spl[cg1];
          const int rc1 = wrap_near(grd[0] - cg1, ms1);
          const real_t* const pot = woven + (row + rc1) * Width;
          for (int v = 0; v < nv; ++v) {
            lanes p;
            std::memcpy(&p, pot + lane_count * v, sizeof(p));
            acc[v] = acc[v] + fac3 * p;
          }
        }
      }
    }
  }
  std::memcpy(sums, acc, sizeof(acc));
}

void gather_energy_wide(const GridSize& g, const int maxdst, const int slvmax, const int* sltlist,
                        const int* tagpt, const int* mol_begin_index, const int* numsite,
                        const int* slvtag, const real_t* charge, const real_t* splslv,
                        const int* grdslv, const real_t* cnvslt, real_t* uvengy) {
  const bool use_lists = (tagpt != nullptr);
  const int splodr = g.splodr, ms1 = g.ms1, ms2 = g.ms2, ms3 = g.ms3;
  const std::size_t ngrid = static_cast<std::size_t>(ms1) * ms2 * ms3;

  // slots per block: 32, or 16 for a large grid (measured: faster
  // there, the block being smaller)
  constexpr int max_width = 32;
  const int full_width = (ngrid * max_width * sizeof(real_t) > (std::size_t(16) << 20)) ? 16 : max_width;

  static std::vector<real_t> woven_store;  // kept between calls
  if (woven_store.size() < ngrid * full_width) woven_store.resize(ngrid * full_width);
  real_t* const woven = woven_store.data();

  // the solvent molecules in the order of the grid point of their
  // first site (those of equal place in the order of their numbers)
  static std::vector<int> order;
  static std::vector<std::int64_t> place;
  order.resize(static_cast<std::size_t>(slvmax));
  place.resize(static_cast<std::size_t>(slvmax));
  for (int k = 0; k < slvmax; ++k) {
    const int i = use_lists ? tagpt[k] : k + 1;
    const int* const grd = grdslv + 3 * static_cast<std::size_t>(slvtag[i - 1] - 1);
    order[k] = k;
    place[k] = (numsite[i - 1] > 0)
                   ? (static_cast<std::int64_t>(wrap_near(grd[2], ms3)) * ms2 + wrap_near(grd[1], ms2)) * ms1 + wrap_near(grd[0], ms1)
                   : -1;
  }
  std::stable_sort(order.begin(), order.end(), [&](const int a, const int b) { return place[a] < place[b]; });

  for (int first = 0; first < maxdst; first += full_width) {
    const int nslot = std::min(full_width, maxdst - first);
    const int width = (nslot <= 16) ? 16 : full_width;  // of this block
    const real_t* const block = cnvslt + ngrid * first;
    for (std::size_t q = 0; q < ngrid; ++q) {
      real_t* const dst = woven + q * width;
      for (int b = 0; b < nslot; ++b) dst[b] = block[q + ngrid * b];
      for (int b = nslot; b < width; ++b) dst[b] = 0;
    }

    for (int at = 0; at < slvmax; ++at) {
      const int k = order[at];
      const int i = use_lists ? tagpt[k] : k + 1;
      const int svi = slvtag[i - 1];  // validated by the caller
      const int stmax = numsite[i - 1];
      const int ati0 = mol_begin_index[i - 1] - 1;
      const real_t* const spl = splslv + static_cast<std::size_t>(splodr) * 3 * static_cast<std::size_t>(svi - 1);
      const int* const grd = grdslv + 3 * static_cast<std::size_t>(svi - 1);
      real_t pairep[max_width];
      if (width == 16)
        gather_molecule<16>(splodr, ms1, ms2, ms3, stmax, charge + ati0, spl, grd, woven, pairep);
      else
        gather_molecule<32>(splodr, ms1, ms2, ms3, stmax, charge + ati0, spl, grd, woven, pairep);
      for (int b = 0; b < nslot; ++b) {
        const int cnt = first + b;
        if (use_lists && i == sltlist[cnt]) continue;
        real_t& uv = uvengy[k + static_cast<std::size_t>(slvmax) * cnt];
        uv = uv + pairep[b];
      }
    }
  }
}
#endif

void gather_energy_serial(const GridSize& g, const int maxdst, const int slvmax, const int* sltlist,
                          const int* tagpt, const int* mol_begin_index, const int* numsite,
                          const int* slvtag, const real_t* charge, const real_t* splslv,
                          const int* grdslv, const real_t* cnvslt, real_t* uvengy) {
#if defined(ERMOD_RECP_WIDE)
  if ((gather_method() == 0 && maxdst >= 16) || gather_method() == 3) {
    gather_energy_wide(g, maxdst, slvmax, sltlist, tagpt, mol_begin_index, numsite, slvtag, charge, splslv, grdslv,
                       cnvslt, uvengy);
    return;
  }
#endif
  gather_energy_narrow(g, maxdst, slvmax, sltlist, tagpt, mol_begin_index, numsite, slvtag, charge, splslv, grdslv,
                       cnvslt, uvengy);
}
#endif

// ---------------------------------------------------------------------
// Trial: other forms of the kernel of gather_energy for a device with
// many threads, chosen with the environment variable ERMOD_RECP_TRIAL.
// Without it nothing here is used.
//
// The kernel adds, for every solvent molecule and slot, 64 terms per
// site (spline order 4): a weight times the value of the potential
// grid at a point. It is far slower per term than the arithmetic
// alone would be, and what holds it up is not known. Three suspects,
// each of which can be taken away:
//
//   the divisions      the index of every grid point is brought into
//                      the cell with a remainder (wrap), 84 for a
//                      site, and a GPU has no instruction for the
//                      division of whole numbers. Here the index of
//                      the site is brought into the cell once, and
//                      the points below it are found by a subtraction
//                      and a choice;
//   the order of the   threads next to each other have molecules next
//   molecules          to each other in number, which are anywhere in
//                      the cell, so that they read all over the grid.
//                      Here the molecules are taken in the order of
//                      their place on the grid (plane and row of the
//                      first site), so that threads next to each other
//                      read the same few rows;
//   one grid a thread  a thread reads 4 numbers of a row and leaves
//                      the rest of what was fetched with them unused.
//                      Here the grids of 16 slots are woven into one
//                      array, the 16 values of a point next to each
//                      other, and a thread takes a molecule and 16
//                      slots: what is fetched is all used, and the
//                      weights and indices are worked out once for 16
//                      slots.
//
//   ERMOD_RECP_TRIAL   1  no division in the loops
//                      2  the molecules in the order of the grid
//                      3  both
//                      4  both, and 16 slots woven and taken together
//                      5  as 4, the molecules in the order of their numbers
//
// Every sum has the terms, and the order, of the kernel: the energies
// are the same to the last bit, unless the compiler fuses the
// multiplication and the addition of a term in one form and not in
// another.
int& gather_trial() {
  static int way = [] {
    const char* env = std::getenv("ERMOD_RECP_TRIAL");
    if (env == nullptr || env[0] == '\0') return 0;
    const int v = std::atoi(env);
    return (v >= 1 && v <= 5) ? v : 0;
  }();
  return way;
}
bool gather_trial_report() {
  static const bool on = [] {
    const char* env = std::getenv("ERMOD_RECP_TRIAL");
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
  }();
  return on;
}

constexpr int woven_width = 16;

struct GatherTrial {
  ermod::DeviceView<int*> key, count, first, fill, order;
  ermod::DeviceView<real_t*****> woven;  // (woven_width, ms1, ms2, ms3, blocks)
  long calls = 0, woven_calls = 0, no_division_calls = 0;
  double t_order = 0, t_weave = 0, t_gather = 0;
  template <class V>
  static void grow(V& v, const char* name, const std::size_t n) {
    if (v.extent(0) >= n) return;
    v = V();
    v = V(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), n + n / 2);
  }
};
GatherTrial& gather_scratch() {
  static GatherTrial t;
  return t;
}

// The index of the grid point cg below the one of a site. With
// NoDivision, g has been brought into 0 .. m-1 and cg is less than m.
template <bool NoDivision>
KOKKOS_INLINE_FUNCTION int point_below(const int g, const int cg, const int m) {
  if (NoDivision) {
    const int r = g - cg;
    return r < 0 ? r + m : r;
  }
  return wrap(g - cg, m);
}

// One thread per (slot, solvent molecule), as the kernel of
// gather_energy; the molecules in the order given, if one is given.
template <bool NoDivision>
void gather_trial_kernel(const char* label, const int splodr, const int ms1, const int ms2, const int ms3,
                         const int maxdst, const int slvmax, const bool use_lists, const bool ordered,
                         const ermod::DeviceView<int*>& order, const ResidentView<const int*>& sltlist,
                         const ResidentView<const int*>& tagpt, const ResidentView<const int*>& mol_begin_index,
                         const ResidentView<const int*>& numsite, const ResidentView<const int*>& slvtag,
                         const ResidentView<const real_t*>& charge, const ResidentView<const real_t***>& splslv,
                         const ResidentView<const int**>& grdslv, const ResidentView<const real_t****>& cnvslt,
                         const ResidentView<real_t**>& uvengy) {
  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<ermod::ExecSpace>(0, maxdst * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int j = idx - cnt * slvmax;
        const int k = ordered ? order(j) : j;
        const int i = use_lists ? tagpt(k) : k + 1;
        if (use_lists && i == sltlist(cnt)) return;

        const int svi = slvtag(i - 1);
        const int stmax = numsite(i - 1);
        const int ati0 = mol_begin_index(i - 1) - 1;

        real_t pairep = 0;
        for (int sid = 0; sid < stmax; ++sid) {
          const int ptrnk = svi - 1 + sid;
          const real_t chr = charge(ati0 + sid);
          const int g1 = NoDivision ? wrap(grdslv(0, ptrnk), ms1) : grdslv(0, ptrnk);
          const int g2 = NoDivision ? wrap(grdslv(1, ptrnk), ms2) : grdslv(1, ptrnk);
          const int g3 = NoDivision ? wrap(grdslv(2, ptrnk), ms3) : grdslv(2, ptrnk);
          for (int cg3 = 0; cg3 < splodr; ++cg3) {
            const real_t fac1 = chr * splslv(cg3, 2, ptrnk);
            const int rc3 = point_below<NoDivision>(g3, cg3, ms3);
            for (int cg2 = 0; cg2 < splodr; ++cg2) {
              const real_t fac2 = fac1 * splslv(cg2, 1, ptrnk);
              const int rc2 = point_below<NoDivision>(g2, cg2, ms2);
              for (int cg1 = 0; cg1 < splodr; ++cg1) {
                const real_t fac3 = fac2 * splslv(cg1, 0, ptrnk);
                const int rc1 = point_below<NoDivision>(g1, cg1, ms1);
                pairep = pairep + fac3 * cnvslt(rc1, rc2, rc3, cnt);
              }
            }
          }
        }
        uvengy(k, cnt) = uvengy(k, cnt) + pairep;
      });
}

// The trial forms; false if the way asked for is not one of them.
bool gather_energy_trial(const int way, const char* label, const GridSize& g, const int maxdst, const int slvmax,
                         const bool use_lists, const ResidentView<const int*>& sltlist,
                         const ResidentView<const int*>& tagpt, const ResidentView<const int*>& mol_begin_index,
                         const ResidentView<const int*>& numsite, const ResidentView<const int*>& slvtag,
                         const ResidentView<const real_t*>& charge, const ResidentView<const real_t***>& splslv,
                         const ResidentView<const int**>& grdslv, const ResidentView<const real_t****>& cnvslt,
                         const ResidentView<real_t**>& uvengy) {
  if (way < 1 || way > 5) return false;
  using Range = Kokkos::RangePolicy<ermod::ExecSpace>;
  const int splodr = g.splodr, ms1 = g.ms1, ms2 = g.ms2, ms3 = g.ms3;
  GatherTrial& T = gather_scratch();
  Kokkos::Timer timer;
  ++T.calls;

  // without division only if the points below a site stay within one
  // cell length of it
  const bool no_division = (way != 2) && splodr <= ms1 && splodr <= ms2 && splodr <= ms3;
  const bool ordered = (way >= 2 && way <= 4);
  const bool woven = (way >= 4) && no_division && maxdst >= woven_width;
  if (no_division) ++T.no_division_calls;

  // ---- the molecules in the order of their place on the grid: plane
  // and row of the first site. Within a row the order is as it comes,
  // which changes nothing in the energies.
  ermod::DeviceView<int*> order;
  if (ordered) {
    const int bins = ms2 * ms3;
    GatherTrial::grow(T.key, "ermod::recpcal::order_key", slvmax);
    GatherTrial::grow(T.order, "ermod::recpcal::order", slvmax);
    GatherTrial::grow(T.count, "ermod::recpcal::order_count", bins + 1);
    GatherTrial::grow(T.first, "ermod::recpcal::order_first", bins + 1);
    GatherTrial::grow(T.fill, "ermod::recpcal::order_fill", bins + 1);
    const ermod::DeviceView<int*> key = T.key, count = T.count, first = T.first, fill = T.fill;
    order = T.order;
    const ermod::DeviceView<int*> order_out = T.order;
    Kokkos::deep_copy(count, 0);
    Kokkos::deep_copy(fill, 0);
    Kokkos::parallel_for(
        "ermod::recpcal::order_key", Range(0, slvmax),
        KOKKOS_LAMBDA(const int k) {
          const int i = use_lists ? tagpt(k) : k + 1;
          const int svi = slvtag(i - 1);
          int bin = 0;
          if (svi >= 1 && numsite(i - 1) > 0) bin = wrap(grdslv(2, svi - 1), ms3) * ms2 + wrap(grdslv(1, svi - 1), ms2);
          key(k) = bin;
          Kokkos::atomic_fetch_add(&count(bin), 1);
        });
    Kokkos::parallel_scan(
        "ermod::recpcal::order_first", Range(0, bins + 1),
        KOKKOS_LAMBDA(const int b, int& sum, const bool final) {
          if (final) first(b) = sum;
          sum += count(b);
        });
    Kokkos::parallel_for(
        "ermod::recpcal::order", Range(0, slvmax),
        KOKKOS_LAMBDA(const int k) {
          const int bin = key(k);
          order_out(first(bin) + Kokkos::atomic_fetch_add(&fill(bin), 1)) = k;
        });
    Kokkos::fence("ermod::recpcal::order");
    T.t_order += timer.seconds();
    timer.reset();
  }

  if (!woven) {
    if (no_division)
      gather_trial_kernel<true>(label, splodr, ms1, ms2, ms3, maxdst, slvmax, use_lists, ordered, order, sltlist,
                                tagpt, mol_begin_index, numsite, slvtag, charge, splslv, grdslv, cnvslt, uvengy);
    else
      gather_trial_kernel<false>(label, splodr, ms1, ms2, ms3, maxdst, slvmax, use_lists, ordered, order, sltlist,
                                 tagpt, mol_begin_index, numsite, slvtag, charge, splslv, grdslv, cnvslt, uvengy);
    Kokkos::fence(label);
    T.t_gather += timer.seconds();
    return true;
  }

  // ---- 16 slots woven: woven(b, rc1, rc2, rc3, block) is the grid of
  // slot 16 * block + b, and zero where there is no such slot
  const int nblock = (maxdst + woven_width - 1) / woven_width;
  if (T.woven.extent(1) != static_cast<std::size_t>(ms1) || T.woven.extent(2) != static_cast<std::size_t>(ms2) ||
      T.woven.extent(3) != static_cast<std::size_t>(ms3) || T.woven.extent(4) < static_cast<std::size_t>(nblock)) {
    T.woven = ermod::DeviceView<real_t*****>();
    T.woven = ermod::DeviceView<real_t*****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::woven_grids"), Kokkos::WithoutInitializing), woven_width, ms1,
        ms2, ms3, nblock);
  }
  const ermod::DeviceView<real_t*****> wov = T.woven;
  const int ngrid = ms1 * ms2 * ms3;
  if (static_cast<std::int64_t>(ngrid) * nblock > std::numeric_limits<int>::max() ||
      static_cast<std::int64_t>(nblock) * slvmax > std::numeric_limits<int>::max())
    Kokkos::abort("ermod recpcal: too many grid points for one kernel");
  Kokkos::parallel_for(
      "ermod::recpcal::weave", Range(0, ngrid * nblock),
      KOKKOS_LAMBDA(const int idx) {
        const int blk = idx / ngrid;
        const int at = idx - blk * ngrid;
        const int rc3 = at / (ms1 * ms2);
        const int rest = at - rc3 * (ms1 * ms2);
        const int rc2 = rest / ms1;
        const int rc1 = rest - rc2 * ms1;
        for (int b = 0; b < woven_width; ++b) {
          const int cnt = blk * woven_width + b;
          wov(b, rc1, rc2, rc3, blk) = (cnt < maxdst) ? cnvslt(rc1, rc2, rc3, cnt) : real_t(0);
        }
      });
  Kokkos::fence("ermod::recpcal::weave");
  T.t_weave += timer.seconds();
  timer.reset();

  // one thread per (block of slots, solvent molecule)
  Kokkos::parallel_for(
      label, Range(0, nblock * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int blk = idx / slvmax;
        const int j = idx - blk * slvmax;
        const int k = ordered ? order(j) : j;
        const int i = use_lists ? tagpt(k) : k + 1;

        const int svi = slvtag(i - 1);
        const int stmax = numsite(i - 1);
        const int ati0 = mol_begin_index(i - 1) - 1;

        real_t sum[woven_width];
        for (int b = 0; b < woven_width; ++b) sum[b] = 0;
        for (int sid = 0; sid < stmax; ++sid) {
          const int ptrnk = svi - 1 + sid;
          const real_t chr = charge(ati0 + sid);
          const int g1 = wrap(grdslv(0, ptrnk), ms1);
          const int g2 = wrap(grdslv(1, ptrnk), ms2);
          const int g3 = wrap(grdslv(2, ptrnk), ms3);
          for (int cg3 = 0; cg3 < splodr; ++cg3) {
            const real_t fac1 = chr * splslv(cg3, 2, ptrnk);
            const int rc3 = point_below<true>(g3, cg3, ms3);
            for (int cg2 = 0; cg2 < splodr; ++cg2) {
              const real_t fac2 = fac1 * splslv(cg2, 1, ptrnk);
              const int rc2 = point_below<true>(g2, cg2, ms2);
              for (int cg1 = 0; cg1 < splodr; ++cg1) {
                const real_t fac3 = fac2 * splslv(cg1, 0, ptrnk);
                const int rc1 = point_below<true>(g1, cg1, ms1);
                for (int b = 0; b < woven_width; ++b) sum[b] = sum[b] + fac3 * wov(b, rc1, rc2, rc3, blk);
              }
            }
          }
        }
        for (int b = 0; b < woven_width; ++b) {
          const int cnt = blk * woven_width + b;
          if (cnt >= maxdst) break;
          if (use_lists && i == sltlist(cnt)) continue;
          uvengy(k, cnt) = uvengy(k, cnt) + sum[b];
        }
      });
  Kokkos::fence(label);
  T.t_gather += timer.seconds();
  ++T.woven_calls;
  return true;
}

void gather_trial_report_print() {
  GatherTrial& T = gather_scratch();
  if (gather_trial_report() && T.calls > 0)
    std::fprintf(stderr,
                 "\nReciprocal-space energies with ERMOD_RECP_TRIAL=%d: %ld calls (%ld without division in the "
                 "loops, %ld with the slots woven)\n"
                 "   time in seconds: order of the molecules %.3f, weaving %.3f, energies %.3f\n",
                 gather_trial(), T.calls, T.no_division_calls, T.woven_calls, T.t_order, T.t_weave, T.t_gather);
  T = GatherTrial();
}

// Energy of the solvent sites in the potential grids; one thread per
// (slot, solvent molecule), each the only writer of its uvengy element.
//   tagpt given     : solvent molecule tagpt(k), skipped when it is the
//                     solute of the slot, sltlist(cnt)
//   tagpt not given : solvent molecule k
void gather_energy(const char* label, const GridSize& g, const int maxdst,
                   const int slvmax, const int nummol, const int numatm,
                   const int nsplsite, const int* sltlist_p,
                   const int* tagpt_p, const int* mol_begin_index_p,
                   const int* numsite_p, const int* slvtag_p,
                   const real_t* charge_p, const real_t* splslv_p,
                   const int* grdslv_p, const real_t* cnvslt_p,
                   real_t* uvengy_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  if (static_cast<std::int64_t>(maxdst) * slvmax >
      std::numeric_limits<int>::max())
    Kokkos::abort("ermod recpcal: too many solute-solvent pairs for one kernel");

#if defined(KOKKOS_ENABLE_SERIAL)
  // one thread on the host: the arrays are ordinary memory
  if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial> && gather_method() != 1 && gather_trial() == 0) {
    gather_energy_serial(g, maxdst, slvmax, sltlist_p, tagpt_p, mol_begin_index_p, numsite_p, slvtag_p,
                         charge_p, splslv_p, grdslv_p, cnvslt_p, uvengy_p);
    return;
  }
#endif

  const bool use_lists = (tagpt_p != nullptr);
  const int splodr = g.splodr, ms1 = g.ms1, ms2 = g.ms2, ms3 = g.ms3;

  const ResidentView<const int*> sltlist(sltlist_p, use_lists ? maxdst : 0);
  const ResidentView<const int*> tagpt(tagpt_p, use_lists ? slvmax : 0);
  const ResidentView<const int*> mol_begin_index(mol_begin_index_p, nummol + 1);
  const ResidentView<const int*> numsite(numsite_p, nummol);
  const ResidentView<const int*> slvtag(slvtag_p, nummol);
  const ResidentView<const real_t*> charge(charge_p, numatm);
  const ResidentView<const real_t***> splslv(splslv_p, splodr, 3, nsplsite);
  const ResidentView<const int**> grdslv(grdslv_p, 3, nsplsite);
  const ResidentView<const real_t****> cnvslt(cnvslt_p, ms1, ms2, ms3, maxdst);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, maxdst);

  // trial forms (ERMOD_RECP_TRIAL)
  if (gather_trial() != 0 && gather_energy_trial(gather_trial(), label, g, maxdst, slvmax, use_lists, sltlist, tagpt,
                                                 mol_begin_index, numsite, slvtag, charge, splslv, grdslv, cnvslt,
                                                 uvengy))
    return;

  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<ermod::ExecSpace>(0, maxdst * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int k = idx - cnt * slvmax;
        const int i = use_lists ? tagpt(k) : k + 1;
        if (use_lists && i == sltlist(cnt)) return;

        const int svi = slvtag(i - 1);  // validated by the caller
        const int stmax = numsite(i - 1);
        const int ati0 = mol_begin_index(i - 1) - 1;

        real_t pairep = 0;
        for (int sid = 0; sid < stmax; ++sid) {
          const int ptrnk = svi - 1 + sid;
          const real_t chr = charge(ati0 + sid);
          const int grid1 = grdslv(0, ptrnk);
          for (int cg3 = 0; cg3 < splodr; ++cg3) {
            const real_t fac1 = chr * splslv(cg3, 2, ptrnk);
            const int rc3 = wrap(grdslv(2, ptrnk) - cg3, ms3);
            for (int cg2 = 0; cg2 < splodr; ++cg2) {
              const real_t fac2 = fac1 * splslv(cg2, 1, ptrnk);
              const int rc2 = wrap(grdslv(1, ptrnk) - cg2, ms2);
              for (int cg1 = 0; cg1 < splodr; ++cg1) {
                const real_t fac3 = fac2 * splslv(cg1, 0, ptrnk);
                const int rc1 = wrap(grid1 - cg1, ms1);
                pairep = pairep + fac3 * cnvslt(rc1, rc2, rc3, cnt);
              }
            }
          }
        }
        uvengy(k, cnt) = uvengy(k, cnt) + pairep;
      });

  // Fortran expects the result when the call returns
  Kokkos::fence(label);
}

// Device copies of the solute's spline weights and grid points, which
// are computed on the host for every slot. Kept between calls so
// that they are allocated once; released with the FFT plans.
struct SoluteScratch {
  ermod::DeviceView<real_t***> splval;
  ermod::DeviceView<int**> grdval;
  // for several slots at once (ermod_recpcal_solute_grids)
  ermod::DeviceView<real_t****> splval_batch;  // (splodr, 3, stmax, slots)
  ermod::DeviceView<int***> grdval_batch;      // (3, stmax, slots)
  ermod::DeviceView<int*> tagslt_batch;        // molecule of every slot
  ermod::DeviceView<complex_t****> rcp_batch;  // (ms1/2 + 1, ms2, ms3, slots)
  ermod::DeviceView<real_t**> self_planes;     // (ms3, slots) self-energy, plane by plane
};
SoluteScratch& solute_scratch() {
  static SoluteScratch s;
  return s;
}

}  // namespace

namespace ermod {

void recpcal_release() {
  solute_scratch() = SoluteScratch();
  gather_trial_report_print();
}

}  // namespace ermod

extern "C" {

// from fft.cpp
void* ermod_fft_batch_plan(int n1, int n2, int n3, int nbatch, ermod::real_t* real_grids, void* complex_grids);
void ermod_fft_batch_r2c(void* handle, ermod::real_t* in, void* out);
void ermod_fft_batch_c2r(void* handle, void* in, ermod::real_t* out);
void ermod_fft_r2c(void* handle, ermod::real_t* in, void* out);
void ermod_fft_c2r(void* handle, void* in, ermod::real_t* out);

// Set the grids of slots 1..maxdst to zero.
void ermod_recpcal_clear_grids(int ms1, int ms2, int ms3, int maxdst,
                               ermod::real_t* cnvslt_p) {
  if (maxdst <= 0) return;
  const ResidentView<real_t****> cnvslt(cnvslt_p, ms1, ms2, ms3, maxdst);
  Kokkos::deep_copy(ermod::ExecSpace(), cnvslt, real_t(0));
  Kokkos::fence("ermod::recpcal_clear_grids");
}

// Whether ermod_recpcal_solute_grid sets the grid of its slot to zero
// itself (1) or expects it to be zero on entry (0). A single thread
// does it itself: a grid cleared just before the charges are spread on
// it is in the cache of the processor for that, while the grids of all
// the slots cleared in one go are not.
int ermod_recpcal_solute_grid_clears() {
#if defined(ERMOD_RECP_SPREAD_LOOP)
  if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial> && spread_method() == 0) return 1;
#endif
  return 0;
}

// Steps 1 to 5 above for slot cnt (1-based), whose grid must be zero on
// entry unless ermod_recpcal_solute_grid_clears() says otherwise.
// Returns the reciprocal self-energy of the solute.
//
//   tagslt          solute molecule; its charges are charge(first site ...)
//   stmax           number of sites of the solute
//   splval (splodr, 3, stmax), grdval (3, stmax)
//                   spline weights and grid points of the solute sites,
//                   on the HOST (computed there just before the call)
//   plan_r2c, plan_c2r   FFT plans (fft.cpp) for an (ms1, ms2, ms3) grid
ermod::real_t ermod_recpcal_solute_grid(
    void* plan_r2c, void* plan_c2r, int cnt, int tagslt, int stmax,
    int splodr, int ms1, int ms2, int ms3, int nummol, int numatm,
    const ermod::real_t* splval_host, const int* grdval_host,
    const int* mol_begin_index_p, const ermod::real_t* charge_p,
    ermod::real_t* cnvslt_p, const ermod::real_t* engfac_p, void* rcpslt_p) {
  const int cc = ms1 / 2 + 1;  // length of the half axis
  const std::int64_t ngrid = static_cast<std::int64_t>(ms1) * ms2 * ms3;
  if (ngrid > std::numeric_limits<int>::max())
    Kokkos::abort("ermod recpcal: grid too large for one kernel");

  const ResidentView<const int*> mol_begin_index(mol_begin_index_p, nummol + 1);
  const ResidentView<const real_t*> charge(charge_p, numatm);
  // the grid of this slot only
  real_t* const grid_p = cnvslt_p + ngrid * (cnt - 1);
  const ResidentView<real_t***> grid(grid_p, ms1, ms2, ms3);

  // ---- the solute's spline data: host -> device
  SoluteScratch& scratch = solute_scratch();
  if (static_cast<int>(scratch.splval.extent(0)) != splodr ||
      static_cast<int>(scratch.splval.extent(2)) != stmax) {
    scratch.splval = ermod::DeviceView<real_t***>(
        Kokkos::view_alloc(std::string("ermod::recpcal::splval"),
                           Kokkos::WithoutInitializing),
        splodr, 3, stmax);
    scratch.grdval = ermod::DeviceView<int**>(
        Kokkos::view_alloc(std::string("ermod::recpcal::grdval"),
                           Kokkos::WithoutInitializing),
        3, stmax);
  }
  Kokkos::deep_copy(scratch.splval, ermod::FortranView<const real_t***>(
                                        splval_host, splodr, 3, stmax));
  Kokkos::deep_copy(scratch.grdval,
                    ermod::FortranView<const int**>(grdval_host, 3, stmax));
  const ermod::DeviceView<const real_t***> splval = scratch.splval;
  const ermod::DeviceView<const int**> grdval = scratch.grdval;

  // ---- 1. spread the charges. Different sites reach the same grid
  // points.
  // (mol_begin_index lives on the device: it can only be read inside
  // a kernel, not here on the host)
  bool one_thread = false;
#if defined(KOKKOS_ENABLE_SERIAL)
  one_thread = std::is_same_v<ermod::ExecSpace, Kokkos::Serial>;
#endif
#if defined(ERMOD_RECP_SPREAD_LOOP)
  if (one_thread && spread_method() == 0) {
    // (with Kokkos Serial the arrays of the device are those of the
    // host.) The grid is set to zero here, just before it is used, and
    // not with all the others beforehand: see
    // ermod_recpcal_solute_grid_clears.
    std::fill(grid_p, grid_p + ngrid, real_t(0));
    spread_one_thread(stmax, splodr, ms1, ms2, ms3, splval_host, grdval_host,
                      charge_p + (mol_begin_index_p[tagslt - 1] - 1), grid_p);
  } else
#endif
  if (one_thread) {
    // the sites one after the other
    Kokkos::parallel_for(
        "ermod::recpcal::spread",
        Kokkos::RangePolicy<ermod::ExecSpace>(0, stmax),
        KOKKOS_LAMBDA(const int sid) {
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          const real_t chr = charge(ati0 + sid);
          for (int cg3 = 0; cg3 < splodr; ++cg3)
            for (int cg2 = 0; cg2 < splodr; ++cg2)
              for (int cg1 = 0; cg1 < splodr; ++cg1) {
                const int rc1 = wrap(grdval(0, sid) - cg1, ms1);
                const int rc2 = wrap(grdval(1, sid) - cg2, ms2);
                const int rc3 = wrap(grdval(2, sid) - cg3, ms3);
                const real_t factor = chr * splval(cg1, 0, sid) *
                                      splval(cg2, 1, sid) * splval(cg3, 2, sid);
                // Not "grid += factor": where the processor has a
                // fused multiply-add, the compiler would merge the
                // last product into the addition and change the last
                // bit of the grid. This form keeps the product apart,
                // as it always was.
                Kokkos::atomic_add(&grid(rc1, rc2, rc3), factor);
              }
        });
  } else {
    // many threads: one per plane of the grid (see spread_on_plane)
    Kokkos::parallel_for(
        "ermod::recpcal::spread_planes",
        Kokkos::RangePolicy<ermod::ExecSpace>(0, ms3),
        KOKKOS_LAMBDA(const int plane) {
          const int ati0 = mol_begin_index(tagslt - 1) - 1;
          spread_on_plane(grid, plane, stmax, splodr, ms1, ms2, ms3, splval, grdval, charge, ati0);
        });
  }

  // ---- 2. to reciprocal space
  ermod_fft_r2c(plan_r2c, grid_p, rcpslt_p);

  // ---- 3. self-energy: 0.5 * sum over the whole reciprocal grid of
  // engfac |rcpslt|^2. Only half of the grid is stored; by symmetry
  // every stored plane counts in full, except the first one (and the
  // last one when ms1 is even), which count half.
  //
  // Both arrays are taken as they lie in memory, element idx being
  // (i, j, k) with idx = i + cc * (j + ms2 * k): finding i, j and k
  // from idx would cost more than the work on the element.
  const bool ms1_even = (ms1 % 2 == 0);
  const int nhalf = cc * ms2 * ms3;
  const ResidentView<const real_t*> engfac_flat(engfac_p, nhalf);
  const ResidentView<complex_t*> rcpslt_flat(static_cast<complex_t*>(rcpslt_p), nhalf);
  real_t self_energy = 0;
#if defined(KOKKOS_ENABLE_SERIAL)
  if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial>) {
    // one thread on the host: the same terms in the same order as the
    // kernel below, row by row
    const real_t* const fac = engfac_p;
    complex_t* const rcp = static_cast<complex_t*>(rcpslt_p);
    const int nrow = ms2 * ms3;
    for (int row = 0; row < nrow; ++row) {
      const std::size_t at = static_cast<std::size_t>(row) * cc;
      for (int i = 0; i < cc; ++i) {
        const complex_t z = rcp[at + i];
        const real_t e = fac[at + i] * (z.real() * z.real() + z.imag() * z.imag());
        self_energy += (i == 0 || (ms1_even && i == cc - 1)) ? real_t(0.5) * e : e;
      }
    }
    // ---- 4. Green's function
    for (int idx = 0; idx < nhalf; ++idx) rcp[idx] = fac[idx] * rcp[idx];
  } else
#endif
  {
    Kokkos::parallel_reduce(
        "ermod::recpcal::self_energy",
        Kokkos::RangePolicy<ermod::ExecSpace>(0, nhalf),
        KOKKOS_LAMBDA(const int idx, real_t& sum) {
          const int i = idx % cc;
          const complex_t z = rcpslt_flat(idx);
          const real_t e = engfac_flat(idx) * (z.real() * z.real() + z.imag() * z.imag());
          sum += (i == 0 || (ms1_even && i == cc - 1)) ? real_t(0.5) * e : e;
        },
        self_energy);

    // ---- 4. Green's function
    Kokkos::parallel_for(
        "ermod::recpcal::greens_function",
        Kokkos::RangePolicy<ermod::ExecSpace>(0, nhalf),
        KOKKOS_LAMBDA(const int idx) { rcpslt_flat(idx) = engfac_flat(idx) * rcpslt_flat(idx); });
  }

  // ---- 5. back to real space
  ermod_fft_c2r(plan_c2r, rcpslt_p, grid_p);

  return self_energy;
}

// The same for the slots first .. first + nbatch - 1 at once (first
// counted from 1): one copy of the spline data, one transform each way
// and one kernel for the Green function for all of them, where
// ermod_recpcal_solute_grid, called slot by slot, starts half a dozen
// kernels and makes two copies per slot. That matters on a GPU, where starting a kernel
// costs more than the work on a grid of this size.
//
//   tagslt_host (nbatch)                   molecule of every slot
//   splval_host (splodr, 3, stmax, nbatch) spline values of its sites
//   grdval_host (3, stmax, nbatch)         and their grid points
//   self_energy_host (nbatch)              out
//
// Where several numbers are added -- the charges on a grid point, the
// terms of the self-energy -- the order is fixed, so that the result
// does not depend on how the threads run.
void ermod_recpcal_solute_grids(int first, int nbatch, int stmax, int splodr, int ms1, int ms2, int ms3,
                                int nummol, int numatm, const int* tagslt_host,
                                const ermod::real_t* splval_host, const int* grdval_host,
                                const int* mol_begin_index_p, const ermod::real_t* charge_p,
                                ermod::real_t* cnvslt_p, const ermod::real_t* engfac_p,
                                ermod::real_t* self_energy_host) {
  if (nbatch <= 0) return;
  const int cc = ms1 / 2 + 1;
  const std::int64_t ngrid = static_cast<std::int64_t>(ms1) * ms2 * ms3;
  if (ngrid > std::numeric_limits<int>::max()) Kokkos::abort("ermod recpcal: grid too large for one kernel");
  const int nhalf = cc * ms2 * ms3;

  const ResidentView<const int*> mol_begin_index(mol_begin_index_p, nummol + 1);
  const ResidentView<const real_t*> charge(charge_p, numatm);
  real_t* const grids_p = cnvslt_p + ngrid * (first - 1);
  const ResidentView<real_t****> grids(grids_p, ms1, ms2, ms3, nbatch);

  // ---- the spline data of the solute in every slot: host -> device
  SoluteScratch& scratch = solute_scratch();
  if (static_cast<int>(scratch.splval_batch.extent(0)) != splodr ||
      static_cast<int>(scratch.splval_batch.extent(2)) != stmax ||
      static_cast<int>(scratch.splval_batch.extent(3)) != nbatch) {
    scratch.splval_batch = ermod::DeviceView<real_t****>();
    scratch.grdval_batch = ermod::DeviceView<int***>();
    scratch.tagslt_batch = ermod::DeviceView<int*>();
    scratch.splval_batch = ermod::DeviceView<real_t****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::splval_batch"), Kokkos::WithoutInitializing), splodr, 3,
        stmax, nbatch);
    scratch.grdval_batch = ermod::DeviceView<int***>(
        Kokkos::view_alloc(std::string("ermod::recpcal::grdval_batch"), Kokkos::WithoutInitializing), 3, stmax,
        nbatch);
    scratch.tagslt_batch = ermod::DeviceView<int*>(
        Kokkos::view_alloc(std::string("ermod::recpcal::tagslt_batch"), Kokkos::WithoutInitializing), nbatch);
  }
  if (static_cast<int>(scratch.rcp_batch.extent(0)) != cc || static_cast<int>(scratch.rcp_batch.extent(1)) != ms2 ||
      static_cast<int>(scratch.rcp_batch.extent(2)) != ms3 ||
      static_cast<int>(scratch.rcp_batch.extent(3)) != nbatch) {
    scratch.rcp_batch = ermod::DeviceView<complex_t****>();
    scratch.rcp_batch = ermod::DeviceView<complex_t****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::rcp_batch"), Kokkos::WithoutInitializing), cc, ms2, ms3,
        nbatch);
  }
  Kokkos::deep_copy(scratch.splval_batch, ermod::FortranView<const real_t****>(splval_host, splodr, 3, stmax, nbatch));
  Kokkos::deep_copy(scratch.grdval_batch, ermod::FortranView<const int***>(grdval_host, 3, stmax, nbatch));
  Kokkos::deep_copy(scratch.tagslt_batch, ermod::FortranView<const int*>(tagslt_host, nbatch));
  const ermod::DeviceView<const real_t****> splval = scratch.splval_batch;
  const ermod::DeviceView<const int***> grdval = scratch.grdval_batch;
  const ermod::DeviceView<const int*> tagslt = scratch.tagslt_batch;
  complex_t* const rcp_p = scratch.rcp_batch.data();

  // ---- 1. spread the charges: one thread per plane of the grid of
  // every slot (see spread_on_plane)
  Kokkos::parallel_for(
      "ermod::recpcal::spread_planes_batch",
      Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, static_cast<std::int64_t>(nbatch) * ms3),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const int b = static_cast<int>(idx / ms3);
        const int plane = static_cast<int>(idx - static_cast<std::int64_t>(b) * ms3);
        const int ati0 = mol_begin_index(tagslt(b) - 1) - 1;
        using Grids = ResidentView<real_t****>;
        using Splines = ermod::DeviceView<const real_t****>;
        using Points = ermod::DeviceView<const int***>;
        spread_on_plane(SlotOf<Grids>{grids, b}, plane, stmax, splodr, ms1, ms2, ms3, SlotOf<Splines>{splval, b},
                        SlotOf<Points>{grdval, b}, charge, ati0);
      });

  // ---- 2. to reciprocal space
  void* const plans = ermod_fft_batch_plan(ms1, ms2, ms3, nbatch, grids_p, rcp_p);
  ermod_fft_batch_r2c(plans, grids_p, rcp_p);

  // ---- 3. self-energy. A sum taken by a kernel as a whole depends on
  // how the device divides it among its threads, and one thread per
  // slot going through the whole grid is slow on a GPU. So: one thread
  // per plane (third index) of every slot sums its plane in the order
  // of the memory, and the sums of the planes are added in order on
  // the host. The order is fixed, whatever the threads do.
  const bool ms1_even = (ms1 % 2 == 0);
  const ResidentView<const real_t*> engfac_flat(engfac_p, nhalf);
  if (static_cast<int>(scratch.self_planes.extent(0)) != ms3 ||
      static_cast<int>(scratch.self_planes.extent(1)) < nbatch) {
    scratch.self_planes = ermod::DeviceView<real_t**>();
    scratch.self_planes = ermod::DeviceView<real_t**>(
        Kokkos::view_alloc(std::string("ermod::recpcal::self_planes"), Kokkos::WithoutInitializing), ms3, nbatch);
  }
  const ermod::DeviceView<real_t**> self_planes = scratch.self_planes;
  const int nplane = cc * ms2;  // elements of a plane
  {
    const ResidentView<const complex_t*> rcp_read(rcp_p, static_cast<std::int64_t>(nhalf) * nbatch);
    Kokkos::parallel_for(
        "ermod::recpcal::self_energy_planes",
        Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, static_cast<std::int64_t>(nbatch) * ms3),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int b = static_cast<int>(idx / ms3);
          const int plane = static_cast<int>(idx - static_cast<std::int64_t>(b) * ms3);
          const int first = plane * nplane;
          const std::int64_t base = static_cast<std::int64_t>(nhalf) * b + first;
          real_t sum = 0;
          for (int row = 0; row < ms2; ++row) {
            const int at = row * cc;
            for (int i = 0; i < cc; ++i) {
              const complex_t z = rcp_read(base + at + i);
              const real_t e = engfac_flat(first + at + i) * (z.real() * z.real() + z.imag() * z.imag());
              sum += (i == 0 || (ms1_even && i == cc - 1)) ? real_t(0.5) * e : e;
            }
          }
          self_planes(plane, b) = sum;
        });
  }
  {
    std::vector<real_t> planes(static_cast<std::size_t>(ms3) * nbatch);
    Kokkos::deep_copy(ermod::FortranView<real_t**>(planes.data(), ms3, nbatch),
                      Kokkos::subview(self_planes, Kokkos::ALL, std::pair<int, int>(0, nbatch)));
    for (int b = 0; b < nbatch; ++b) {
      real_t sum = 0;
      for (int plane = 0; plane < ms3; ++plane) sum += planes[static_cast<std::size_t>(ms3) * b + plane];
      self_energy_host[b] = sum;
    }
  }

  // ---- 4. Green's function
  const std::int64_t nall = static_cast<std::int64_t>(nhalf) * nbatch;
  const ResidentView<complex_t*> rcp_all(rcp_p, nall);
  Kokkos::parallel_for(
      "ermod::recpcal::greens_function_batch",
      Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nall),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const std::int64_t b = idx / nhalf;
        const int at = static_cast<int>(idx - b * nhalf);
        rcp_all(idx) = engfac_flat(at) * rcp_all(idx);
      });

  // ---- 5. back to real space
  ermod_fft_batch_c2r(plans, rcp_p, grids_p);
}

// for the tests: how a single thread spreads the charges (see
// spread_method)
void ermod_recpcal_set_spread(int method) { spread_method() = method; }

// for the tests: how the energies are gathered (see gather_method)
void ermod_recpcal_set_gather(int method) { gather_method() = method; }
// for the tests: the trial forms of the kernel (see gather_trial)
void ermod_recpcal_set_trial(int way) { gather_trial() = (way >= 1 && way <= 5) ? way : 0; }

// recpcal_energy_soln: for cnt = 1..maxdst and k = 1..slvmax, adds to
// uvengy(k, cnt) the energy of solvent molecule tagpt(k) in the
// potential of solute molecule sltlist(cnt).
void ermod_recpcal_energy_soln(int splodr, int ms1, int ms2, int ms3,
                               int maxdst, int slvmax, int nummol, int numatm,
                               int nsplsite, const int* sltlist,
                               const int* tagpt, const int* mol_begin_index,
                               const int* numsite, const int* slvtag,
                               const ermod::real_t* charge,
                               const ermod::real_t* splslv, const int* grdslv,
                               const ermod::real_t* cnvslt,
                               ermod::real_t* uvengy) {
  gather_energy("ermod::recpcal_energy_soln", {splodr, ms1, ms2, ms3}, maxdst,
                slvmax, nummol, numatm, nsplsite, sltlist, tagpt,
                mol_begin_index, numsite, slvtag, charge, splslv, grdslv,
                cnvslt, uvengy);
}

// recpcal_energy_refs: for cnt = 1..maxdst and i = 1..slvmax, adds to
// uvengy(i, cnt) the energy of solvent molecule i in the potential of
// the cnt-th inserted solute.
void ermod_recpcal_energy_refs(int splodr, int ms1, int ms2, int ms3,
                               int maxdst, int slvmax, int nummol, int numatm,
                               int nsplsite, const int* mol_begin_index,
                               const int* numsite, const int* slvtag,
                               const ermod::real_t* charge,
                               const ermod::real_t* splslv, const int* grdslv,
                               const ermod::real_t* cnvslt,
                               ermod::real_t* uvengy) {
  gather_energy("ermod::recpcal_energy_refs", {splodr, ms1, ms2, ms3}, maxdst,
                slvmax, nummol, numatm, nsplsite, nullptr, nullptr,
                mol_begin_index, numsite, slvtag, charge, splslv, grdslv,
                cnvslt, uvengy);
}

}  // extern "C"
