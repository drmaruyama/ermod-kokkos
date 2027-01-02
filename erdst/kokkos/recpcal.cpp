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
// division, and slower still with a form without any branch.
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

// The same with one thread per row of a plane, for the grids made
// together on a device (ermod_recpcal_solute_grids).
//
// With one thread per plane a GPU has few threads (the planes of the
// grids of a block), and each has a long way to go: all the sites,
// four remainders for each to see whether it touches the plane, and
// for a site that does, two more for every grid point. Few threads
// with much to do one thing after the other is what a GPU does
// slowest. Here a thread has one row: one remainder a site tells
// whether the site touches the plane and with which of its weights,
// one more, for the few sites that do, the same for the row, and then
// there are the grid points of the row to add to. Measured on a GPU
// with 200 grids of 42 x 42 x 42 and 272 sites: 0.034 s in place of
// 0.180 s for 100 frames (and 0.053 s with one thread per plane and
// the one remainder a site).
//
// A grid point still has one writer, which goes through the sites in
// order: the terms and their order are those of spread_on_plane. This
// needs a spline order no larger than the grid along the second and
// third axes, so that a site touches a plane, and a row, with one
// weight only; otherwise spread_on_plane is used.
//
// 1: by rows where that is possible (the default), 0: by planes; 0 is
// for the tests.
int& spread_by_rows() {
  static int rows = 1;
  return rows;
}

template <class Grid, class Spline, class Point, class Charge>
KOKKOS_INLINE_FUNCTION void spread_on_row(const Grid& grid, const int plane, const int row, const int stmax,
                                          const int splodr, const int ms1, const int ms2, const int ms3,
                                          const Spline& splval, const Point& grdval, const Charge& charge,
                                          const int ati0) {
  for (int sid = 0; sid < stmax; ++sid) {
    const int cg3 = wrap(grdval(2, sid) - plane, ms3);
    if (cg3 >= splodr) continue;
    const int cg2 = wrap(grdval(1, sid) - row, ms2);
    if (cg2 >= splodr) continue;
    const real_t chr = charge(ati0 + sid);
    for (int cg1 = 0; cg1 < splodr; ++cg1) {
      const int rc1 = wrap(grdval(0, sid) - cg1, ms1);
      const real_t factor = chr * splval(cg1, 0, sid) * splval(cg2, 1, sid) * splval(cg3, 2, sid);
      grid(rc1, row, plane) += factor;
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
// 1 = the kernel of gather_energy with one thread per slot and
// molecule, 2 and 3 = the two ways for a single thread below (Kokkos
// Serial only; elsewhere the kernel), 4 = the slots woven 16 at a time
// (gather_energy_woven; with fewer than 16 slots the kernel). 1 to 4
// are for the tests.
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
// gather_energy for a device with many threads and 16 slots or more
//
// The kernel at the end of gather_energy gives a thread to every pair
// of a slot and a solvent molecule. Each thread works out the spline
// weights and grid indices of its molecule again, and of every stretch
// of the grid it fetches it uses 4 numbers. Here the grids of 16 slots
// are woven into one array first,
//   woven(b, rc1, rc2, rc3, block) = cnvslt(rc1, rc2, rc3, 16 * block + b),
// so that the 16 values of a grid point are neighbours in memory, and
// a thread takes a molecule and the 16 slots of a block: the weights
// and indices are worked out once for 16 slots, and what is fetched is
// all used. A block that the slots do not fill is filled with zeros.
//
// Measured on a GPU (10000 water molecules, 200 slots a frame, grid
// 42 x 42 x 42): 0.22 s in place of 0.78 s for 100 frames, the weaving
// included (0.035 s). The woven array is as large as the grids
// themselves. Also tried there, in the trial that led to this form:
//   - the solvent molecules in the order of their place on the grid,
//     so that threads next to each other read the same rows: a fifth
//     faster with one thread per slot and molecule, no difference with
//     the woven grids;
//   - the grid indices without division (the index of the site brought
//     into the cell once, the points below it by a subtraction and a
//     choice): half as slow again as with the division of wrap().
//
// Every sum has the terms, and the order, of the kernel.
constexpr int woven_width = 16;

struct WovenGrids {
  ermod::DeviceView<real_t*****> grids;  // (woven_width, ms1, ms2, ms3, blocks)
};

// Where the time of the woven form goes, with ERMOD_GRID_TIMING (see
// GridTimes below): the weaving, and the energies taken from the
// woven grids. Only then does the first kernel wait for the device
// before the second one starts.
struct EnergyTimes {
  double weave = 0, gather = 0;
  long calls = 0;
  double slots = 0, molecules = 0;
  int blocks_per_kernel = 0, blocks = 0;  // of the last call
};
EnergyTimes& energy_times() {
  static EnergyTimes t;
  return t;
}
bool grid_timing();

// The energies are taken from the woven grids a few blocks of 16
// slots at a time, one kernel after the other, and not all blocks of
// the frame in one kernel: the threads of a kernel read all over the
// blocks it covers, and the device waits for memory once these exceed
// its cache. Measured on a GeForce RTX 4080 SUPER (a million insertions into
// 3000 water molecules, grid 48 x 48 x 48, order 6, 63 blocks of 7 MB a
// frame), seconds for the energies with 1, 2, 4, 8, 16 and all 63
// blocks per kernel: 23.2, 12.1, 10.9, 8.9, 20.0, 28.9. With too few
// blocks there are too few threads; with too many, too much memory.
// Every thread does what it did, so the values are the same.
//
// The blocks of a kernel are kept within ERMOD_CACHE_MB megabytes, in
// groups of equal size. The potential grids of the solute are made in
// batches within the same size (kokkos/reciprocal.cpp), for the same
// reason.
// Unless set: 60 with Kokkos CUDA, where it was measured, and no limit
// (0: all blocks in one kernel) elsewhere. On an AMD MI300A (Kokkos
// HIP) 60 made the grids of 200 insertions a configuration half as
// slow again, in two batches of 100 instead of one of 200 (21.6 s in
// place of 14.4 s for 10000 configurations), and left the energies as
// they were: there every batch has a cost of its own that outweighs
// what the cache gains.
//
// Two NVIDIA GPUs want opposite values. Reference solvent, seconds for
// the potential grids of the solute and the reciprocal-space energies
// with 60 / without a limit:
//   GeForce RTX 4080 SUPER  slab 72.8 / 108.7 (a tenth of the run)
//                           polymer 66.3 / 148.1 (a tenth)
//   H100                    slab 89.1 / 64.2 (a tenth)
//                           polymer 735 / 495
// So with Kokkos CUDA, unless the variable is set, a run of the
// reference solvent tries both on its first configurations and goes on
// with the faster (kokkos/reciprocal.cpp, CacheTrial). The values do
// not depend on the limit. ERMOD_CACHE_MB=tune asks for the trial on
// any device.
struct CacheLimit {
  double megabytes = 0;
  bool trial = false;
};
CacheLimit& cache_limit() {
  static CacheLimit limit = [] {
    CacheLimit l;
#if defined(KOKKOS_ENABLE_CUDA)
    const bool cuda = std::is_same_v<ermod::ExecSpace, Kokkos::Cuda>;
#else
    const bool cuda = false;
#endif
    l.megabytes = cuda ? 60.0 : 0.0;
    l.trial = cuda;
    const char* env = std::getenv("ERMOD_CACHE_MB");
    if (env == nullptr || env[0] == '\0') return l;
    if (std::strcmp(env, "tune") == 0) {
      l.trial = true;
      return l;
    }
    const double v = std::atof(env);
    l.megabytes = v > 0 ? v : 0.0;
    l.trial = false;
    return l;
  }();
  return limit;
}
double gather_megabytes() { return cache_limit().megabytes; }
int gather_blocks_per_kernel(const int nblock, const std::size_t block_bytes) {
  const double mb = gather_megabytes();
  if (mb <= 0 || nblock <= 1) return nblock;
  const double fit = mb * 1048576.0 / static_cast<double>(block_bytes);
  const int most = (fit < 1.0) ? 1 : (fit >= static_cast<double>(nblock) ? nblock : static_cast<int>(fit));
  const int ngroup = (nblock + most - 1) / most;
  return (nblock + ngroup - 1) / ngroup;
}
WovenGrids& woven_grids() {
  static WovenGrids w;
  return w;
}

// Where ERMOD_LONG_MOLECULE and ERMOD_PIECE_SITES do not say: the number
// of sites above which a molecule is long, and the sites of a piece.
// Short threads are faster with Kokkos CUDA and not with Kokkos HIP.
// Seconds in the kernels on a GeForce RTX 4080 SUPER (MI300A):
//   16 chains of 722 sites, 1000 insertions, 20000 configurations,
//   pieces of 1: 335, 2: 276, 4: 274 (119), 8: 461, 16: 879 (100)
//   1920 molecules of 10 sites and 6000 of 3, 100 insertions, 1000
//   configurations: no long molecules 6.56; more than 2 sites in pieces
//   of 4: 5.68, of 2: 5.86; more than 4 sites in pieces of 4: 5.48,
//   of 2: 4.30
#if defined(KOKKOS_ENABLE_CUDA)
constexpr bool short_threads = std::is_same_v<ermod::ExecSpace, Kokkos::Cuda>;
#else
constexpr bool short_threads = false;
#endif
constexpr int default_long_molecule_sites() { return short_threads ? 4 : 64; }
constexpr int default_piece_sites() { return short_threads ? 2 : 16; }

// Long solvent molecules. The kernel below has one thread per (block
// of slots, solvent molecule), which goes through all sites of its
// molecule. For water that is three sites. For a polymer of 722 sites
// it is 2.5 million products in one thread, and with 16 such molecules
// there are 16 threads per block: 9266 s of a run of 9636 s on an AMD
// MI300A (20000 configurations of 16 chains, 1000 insertions of a
// water molecule each, grids of 64 x 64 x 64, splines of order 6),
// where 37200 sites in molecules of 3 and 10 take 2 ms a
// configuration of 100 insertions.
//
// A molecule of more than "threshold" sites is therefore taken in
// pieces of "piece" sites, one thread per (block, molecule, piece),
// and a second kernel adds the sums of the pieces of a molecule in
// their order. The order is fixed, so the energies do not depend on
// how the threads run; they differ in the last digits from those of
// one thread per molecule, which adds all sites in one chain. For
// molecules up to the threshold nothing changes.
//
// The caller names the long molecules of the next call (their places
// k in 0 .. slvmax - 1) with ermod_recpcal_long_molecules; without
// that every molecule is taken whole, as before.
struct LongMolecules {
  int threshold = default_long_molecule_sites(), piece = default_piece_sites();
  int count = 0, most_sites = 0;       // of the next call
  std::vector<int> host;               // what "list" holds
  ermod::DeviceView<int*> list;        // places k of the long molecules
  ermod::DeviceView<real_t****> part;  // (woven_width, pieces, molecules, blocks) sums of the pieces
};
// ERMOD_LONG_MOLECULE: the number of sites above which a molecule is
// long (0: none is), ERMOD_PIECE_SITES: the sites of a piece
int long_molecule_setting(const char* name, const int otherwise) {
  const char* s = std::getenv(name);
  if (s == nullptr || *s == '\0') return otherwise;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || v < 0 || v > 1000000) return otherwise;
  return static_cast<int>(v);
}
LongMolecules& long_molecules() {
  static LongMolecules l = [] {
    LongMolecules m;
    m.threshold = long_molecule_setting("ERMOD_LONG_MOLECULE", default_long_molecule_sites());
    if (m.threshold == 0) m.threshold = std::numeric_limits<int>::max();
    m.piece = long_molecule_setting("ERMOD_PIECE_SITES", default_piece_sites());
    if (m.piece < 1) m.piece = 1;
    return m;
  }();
  return l;
}

void gather_energy_woven(const char* label, const GridSize& g, const int maxdst, const int slvmax,
                         const bool use_lists, const ResidentView<const int*>& sltlist,
                         const ResidentView<const int*>& tagpt, const ResidentView<const int*>& mol_begin_index,
                         const ResidentView<const int*>& numsite, const ResidentView<const int*>& slvtag,
                         const ResidentView<const real_t*>& charge, const ResidentView<const real_t***>& splslv,
                         const ResidentView<const int**>& grdslv, const ResidentView<const real_t****>& cnvslt,
                         const ResidentView<real_t**>& uvengy) {
  using Range = Kokkos::RangePolicy<ermod::ExecSpace>;
  const int splodr = g.splodr, ms1 = g.ms1, ms2 = g.ms2, ms3 = g.ms3;
  const int nblock = (maxdst + woven_width - 1) / woven_width;
  const int ngrid = ms1 * ms2 * ms3;
  if (static_cast<std::int64_t>(ngrid) * nblock > std::numeric_limits<int>::max())
    Kokkos::abort("ermod recpcal: too many grid points for one kernel");

  WovenGrids& W = woven_grids();
  if (W.grids.extent(1) != static_cast<std::size_t>(ms1) || W.grids.extent(2) != static_cast<std::size_t>(ms2) ||
      W.grids.extent(3) != static_cast<std::size_t>(ms3) || W.grids.extent(4) < static_cast<std::size_t>(nblock)) {
    W.grids = ermod::DeviceView<real_t*****>();
    W.grids = ermod::DeviceView<real_t*****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::woven_grids"), Kokkos::WithoutInitializing), woven_width, ms1,
        ms2, ms3, nblock);
  }
  const ermod::DeviceView<real_t*****> woven = W.grids;
  const bool timing = grid_timing();
  Kokkos::Timer timer;

  // one thread per grid point and block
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
          woven(b, rc1, rc2, rc3, blk) = (cnt < maxdst) ? cnvslt(rc1, rc2, rc3, cnt) : real_t(0);
        }
      });
  if (timing) {
    Kokkos::fence("ermod::recpcal::weave");
    energy_times().weave += timer.seconds();
    timer.reset();
  }

  // the long molecules of this call, if the caller named any
  LongMolecules& L = long_molecules();
  const int nlong = L.count, long_sites = L.threshold, piece = L.piece;
  const int npiece = nlong > 0 ? (L.most_sites + piece - 1) / piece : 0;

  // one thread per (block of slots, solvent molecule), each the only
  // writer of its uvengy elements; a few blocks per kernel
  const int blocks_at_once =
      gather_blocks_per_kernel(nblock, static_cast<std::size_t>(ngrid) * woven_width * sizeof(real_t));
  if (nlong > 0 && (L.part.extent(1) < static_cast<std::size_t>(npiece) ||
                    L.part.extent(2) < static_cast<std::size_t>(nlong) ||
                    L.part.extent(3) < static_cast<std::size_t>(blocks_at_once))) {
    L.part = ermod::DeviceView<real_t****>();
    L.part = ermod::DeviceView<real_t****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::long_molecule_pieces"), Kokkos::WithoutInitializing),
        woven_width, npiece, nlong, blocks_at_once);
  }
  const ermod::DeviceView<const int*> long_list = L.list;
  const ermod::DeviceView<real_t****> part = L.part;
  for (int first_block = 0; first_block < nblock; first_block += blocks_at_once) {
  const int end_block = (first_block + blocks_at_once < nblock) ? first_block + blocks_at_once : nblock;
  Kokkos::parallel_for(
      label, Range(first_block * slvmax, end_block * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int blk = idx / slvmax;
        const int k = idx - blk * slvmax;
        const int i = use_lists ? tagpt(k) : k + 1;

        const int svi = slvtag(i - 1);  // validated by the caller
        const int stmax = numsite(i - 1);
        const int ati0 = mol_begin_index(i - 1) - 1;
        if (nlong > 0 && stmax > long_sites) return;  // in pieces, below

        real_t pairep[woven_width];
        for (int b = 0; b < woven_width; ++b) pairep[b] = 0;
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
                for (int b = 0; b < woven_width; ++b) pairep[b] = pairep[b] + fac3 * woven(b, rc1, rc2, rc3, blk);
              }
            }
          }
        }
        for (int b = 0; b < woven_width; ++b) {
          const int cnt = blk * woven_width + b;
          if (cnt >= maxdst) break;
          if (use_lists && i == sltlist(cnt)) continue;
          uvengy(k, cnt) = uvengy(k, cnt) + pairep[b];
        }
      });
  if (nlong > 0) {
    // the long molecules: one thread per (block, molecule, piece) for
    // the sites of the piece ...
    const std::int64_t per_block = static_cast<std::int64_t>(nlong) * npiece;
    using LongRange = Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>;
    Kokkos::parallel_for(
        "ermod::recpcal::energy_long_pieces", LongRange(0, per_block * (end_block - first_block)),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int lb = static_cast<int>(idx / per_block);  // block within this kernel
          const int at = static_cast<int>(idx - lb * per_block);
          const int j = at / npiece;
          const int pc = at - j * npiece;
          const int blk = first_block + lb;
          const int k = long_list(j);
          const int i = use_lists ? tagpt(k) : k + 1;
          const int stmax = numsite(i - 1);
          const int site0 = pc * piece;
          if (site0 >= stmax) return;
          const int site1 = (site0 + piece < stmax) ? site0 + piece : stmax;
          const int svi = slvtag(i - 1);
          const int ati0 = mol_begin_index(i - 1) - 1;

          real_t pairep[woven_width];
          for (int b = 0; b < woven_width; ++b) pairep[b] = 0;
          for (int sid = site0; sid < site1; ++sid) {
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
                  for (int b = 0; b < woven_width; ++b)
                    pairep[b] = pairep[b] + fac3 * woven(b, rc1, rc2, rc3, blk);
                }
              }
            }
          }
          for (int b = 0; b < woven_width; ++b) part(b, pc, j, lb) = pairep[b];
        });
    // ... and one per (block, molecule) to add the pieces in order
    Kokkos::parallel_for(
        "ermod::recpcal::energy_long_molecules",
        LongRange(0, static_cast<std::int64_t>(nlong) * (end_block - first_block)),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int lb = static_cast<int>(idx / nlong);
          const int j = static_cast<int>(idx - static_cast<std::int64_t>(lb) * nlong);
          const int blk = first_block + lb;
          const int k = long_list(j);
          const int i = use_lists ? tagpt(k) : k + 1;
          const int stmax = numsite(i - 1);
          const int pieces = (stmax + piece - 1) / piece;
          for (int b = 0; b < woven_width; ++b) {
            const int cnt = blk * woven_width + b;
            if (cnt >= maxdst) break;
            if (use_lists && i == sltlist(cnt)) continue;
            real_t sum = 0;
            for (int pc = 0; pc < pieces; ++pc) sum = sum + part(b, pc, j, lb);
            uvengy(k, cnt) = uvengy(k, cnt) + sum;
          }
        });
  }
  }
  if (timing) {
    Kokkos::fence(label);
    EnergyTimes& t = energy_times();
    t.gather += timer.seconds();
    ++t.calls;
    t.slots += maxdst;
    t.molecules += slvmax;
    t.blocks_per_kernel = blocks_at_once;
    t.blocks = nblock;
  }
}

// Energy of the solvent sites in the potential grids. With many
// threads and 16 slots or more: gather_energy_woven. Otherwise one
// thread per (slot, solvent molecule), each the only writer of its
// uvengy element.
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
  // the long molecules were named for this call only, whichever way
  // it takes
  struct ForThisCall {
    ~ForThisCall() { long_molecules().count = 0; }
  } for_this_call;
  if (maxdst <= 0 || slvmax <= 0) return;
  if (static_cast<std::int64_t>(maxdst) * slvmax >
      std::numeric_limits<int>::max())
    Kokkos::abort("ermod recpcal: too many solute-solvent pairs for one kernel");

#if defined(KOKKOS_ENABLE_SERIAL)
  // one thread on the host: the arrays are ordinary memory
  if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial> && gather_method() != 1 && gather_method() != 4) {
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

  if ((gather_method() == 0 || gather_method() == 4) && maxdst >= woven_width) {
    gather_energy_woven(label, g, maxdst, slvmax, use_lists, sltlist, tagpt, mol_begin_index, numsite, slvtag, charge,
                        splslv, grdslv, cnvslt, uvengy);
    Kokkos::fence(label);
    return;
  }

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
  ermod::DeviceView<real_t*> self_rows;        // (ms2 * ms3 * slots) the same, row by row
};
SoluteScratch& solute_scratch() {
  static SoluteScratch s;
  return s;
}

// Measurement: where the time of the potential grids of the solute
// goes when they are made together (ermod_recpcal_solute_grids), step
// by step. With the environment variable ERMOD_GRID_TIMING set, every
// step waits for the device to finish before the clock is read, and
// the sums are printed at the end of the run; without it nothing waits
// and nothing is printed.
struct GridTimes {
  enum Step { clear, splines, to_device, spread, plan, forward, self_energy, greens, backward, nstep };
  double seconds[nstep] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  long calls = 0;
  double slots = 0;
};
GridTimes& grid_times() {
  static GridTimes t;
  return t;
}
// The same for what is made once per configuration of the trajectory
// (kokkos/reciprocal.cpp): Green's function and the spline weights of
// the solvent sites, on the host, and their way to the device.
struct SolventTimes {
  enum Step { greens, greens_to_device, splines, splines_to_device, nstep };
  double seconds[nstep] = {0, 0, 0, 0};
  long calls = 0;
};
SolventTimes& solvent_times() {
  static SolventTimes t;
  return t;
}
bool grid_timing() {
  static const bool on = [] {
    const char* env = std::getenv("ERMOD_GRID_TIMING");
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
  }();
  return on;
}
void grid_times_print() {
  GridTimes& t = grid_times();
  if (grid_timing() && t.calls > 0) {
    static const char* const names[GridTimes::nstep] = {
        "grids cleared",
        "spline weights of the solute (host)",
        "spline weights to the device",
        "charges spread over the grids",
        "plans of the transforms",
        "transform to reciprocal space",
        "self-energy (kernel, to the host)",
        "Green's function",
        "transform back to real space"};
    double total = 0;
    for (int i = 0; i < GridTimes::nstep; ++i) total += t.seconds[i];
    std::fprintf(stderr, "\nPotential grids of the solute (ERMOD_GRID_TIMING): %ld calls, %.0f grids, seconds\n",
                 t.calls, t.slots);
    for (int i = 0; i < GridTimes::nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], t.seconds[i],
                   total > 0 ? 100.0 * t.seconds[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }
  t = GridTimes();

  SolventTimes& v = solvent_times();
  if (grid_timing() && v.calls > 0) {
    static const char* const names[SolventTimes::nstep] = {
        "Green's function (host)",
        "Green's function to the device",
        "spline weights of the solvent (host)",
        "spline weights to the device"};
    double total = 0;
    for (int i = 0; i < SolventTimes::nstep; ++i) total += v.seconds[i];
    std::fprintf(stderr, "\nSolvent grid (ERMOD_GRID_TIMING): %ld configurations, seconds\n", v.calls);
    for (int i = 0; i < SolventTimes::nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], v.seconds[i],
                   total > 0 ? 100.0 * v.seconds[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }
  v = SolventTimes();

  EnergyTimes& e = energy_times();
  if (grid_timing() && e.calls > 0) {
    const double total = e.weave + e.gather;
    std::fprintf(stderr,
                 "\nReciprocal-space energies from woven grids (ERMOD_GRID_TIMING): %ld calls, %.0f grids,\n"
                 "   %.0f solvent molecules a call; seconds\n",
                 e.calls, e.slots, e.molecules / static_cast<double>(e.calls));
    std::fprintf(stderr, "   (last call: %d blocks of %d grids, %d blocks per kernel; ERMOD_CACHE_MB %g)\n", e.blocks,
                 woven_width, e.blocks_per_kernel, gather_megabytes());
    std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", "grids woven", e.weave, total > 0 ? 100.0 * e.weave / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", "energies of the solvent molecules", e.gather,
                 total > 0 ? 100.0 * e.gather / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }
  e = EnergyTimes();
}

}  // namespace

namespace ermod {

void recpcal_release() {
  solute_scratch() = SoluteScratch();
  woven_grids() = WovenGrids();
  {
    // the device memory goes, the setting stays
    LongMolecules& L = long_molecules();
    L.list = ermod::DeviceView<int*>();
    L.part = ermod::DeviceView<real_t****>();
    L.host.clear();
    L.count = 0;
  }
  grid_times_print();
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
// For ERMOD_GRID_TIMING: whether it is set, and seconds spent outside
// ermod_recpcal_solute_grids, in clearing the grids (step 0) and in the
// spline weights of the solute worked out on the host (step 1); and
// per configuration of the trajectory, in Green's function on the host
// (10) and on its way to the device (11), in the spline weights of the
// solvent on the host (12) and on their way to the device (13).
int ermod_recpcal_grid_timing() { return grid_timing() ? 1 : 0; }
// The solvent molecules of the next call of ermod_recpcal_energy_soln
// or _refs that are taken in pieces (see LongMolecules): their places
// k in 0 .. slvmax - 1, in rising order, those and only those with more
// sites than ermod_recpcal_long_molecule_sites(), and the largest
// number of sites among them. Holds for that one call.
void ermod_recpcal_long_molecules(int count, const int* places, int most_sites) {
  LongMolecules& L = long_molecules();
  L.count = 0;
  if (count <= 0) return;
  bool same = static_cast<int>(L.host.size()) == count && L.list.extent(0) >= static_cast<std::size_t>(count);
  for (int j = 0; same && j < count; ++j) same = (L.host[j] == places[j]);
  if (!same) {
    L.host.assign(places, places + count);
    if (L.list.extent(0) < static_cast<std::size_t>(count)) {
      L.list = ermod::DeviceView<int*>();
      L.list = ermod::DeviceView<int*>(
          Kokkos::view_alloc(std::string("ermod::recpcal::long_molecules"), Kokkos::WithoutInitializing), count);
    }
    if (L.list.extent(0) == static_cast<std::size_t>(count))
      Kokkos::deep_copy(L.list, ermod::FortranView<const int*>(places, count));
    else
      Kokkos::deep_copy(Kokkos::subview(L.list, std::pair<int, int>(0, count)),
                        ermod::FortranView<const int*>(places, count));
  }
  L.count = count;
  L.most_sites = most_sites;
}
int ermod_recpcal_long_molecule_sites() { return long_molecules().threshold; }
// for the tests: molecules of more than "threshold" sites in pieces of
// "piece" sites; a negative threshold and piece 0: those of the build
void ermod_recpcal_set_long_molecule_pieces(int threshold, int piece) {
  LongMolecules& L = long_molecules();
  L.threshold = threshold >= 0 ? threshold : default_long_molecule_sites();
  L.piece = piece > 0 ? piece : default_piece_sites();
  L.count = 0;
}
// ERMOD_CACHE_MB: the megabytes the kernels of a step should stay
// within (0: no limit)
double ermod_recpcal_cache_megabytes() { return gather_megabytes(); }
// whether the run is to try the limits itself (see cache_limit), and
// the limit from now on (for that trial and for the tests)
int ermod_recpcal_cache_trial() { return cache_limit().trial ? 1 : 0; }
void ermod_recpcal_set_cache_megabytes(double megabytes) { cache_limit().megabytes = megabytes > 0 ? megabytes : 0.0; }
void ermod_recpcal_grid_time(int step, double seconds) {
  if (step == 0) grid_times().seconds[GridTimes::clear] += seconds;
  if (step == 1) grid_times().seconds[GridTimes::splines] += seconds;
  if (step == 10) solvent_times().seconds[SolventTimes::greens] += seconds;
  if (step == 11) solvent_times().seconds[SolventTimes::greens_to_device] += seconds;
  if (step == 12) solvent_times().seconds[SolventTimes::splines] += seconds;
  if (step == 13) {
    solvent_times().seconds[SolventTimes::splines_to_device] += seconds;
    ++solvent_times().calls;
  }
}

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

  // for ERMOD_GRID_TIMING: the time since the last lap goes to a step
  const bool timing = grid_timing();
  GridTimes& times = grid_times();
  Kokkos::Timer timer;
  const auto lap = [&](const GridTimes::Step step) {
    if (!timing) return;
    Kokkos::fence("ermod::recpcal::grid_timing");
    times.seconds[step] += timer.seconds();
    timer.reset();
  };
  if (timing) {
    ++times.calls;
    times.slots += nbatch;
  }

  // ---- the spline data of the solute in every slot: host -> device
  //
  // The work arrays have room for the largest batch so far and are not
  // made anew for a smaller one. The slots of a configuration come in
  // batches of equal size except the last, where the number of slots
  // is not a multiple of the number of batches (100 slots in batches
  // of 34, 34 and 32): made to fit every batch exactly, the arrays
  // were allocated twice per configuration, a millisecond each time
  // for the array in reciprocal space, on a GeForce RTX 4080 SUPER and
  // on an AMD MI300A alike (190 s and 388 s in a run of 100000
  // configurations, grids of 72 x 72 x 72, ERMOD_CACHE_MB=120). A
  // batch uses the first nbatch slots of them.
  SoluteScratch& scratch = solute_scratch();
  if (static_cast<int>(scratch.splval_batch.extent(0)) != splodr ||
      static_cast<int>(scratch.splval_batch.extent(2)) != stmax ||
      static_cast<int>(scratch.splval_batch.extent(3)) < nbatch) {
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
      static_cast<int>(scratch.rcp_batch.extent(3)) < nbatch) {
    scratch.rcp_batch = ermod::DeviceView<complex_t****>();
    scratch.rcp_batch = ermod::DeviceView<complex_t****>(
        Kokkos::view_alloc(std::string("ermod::recpcal::rcp_batch"), Kokkos::WithoutInitializing), cc, ms2, ms3,
        nbatch);
  }
  if (static_cast<int>(scratch.splval_batch.extent(3)) == nbatch) {
    Kokkos::deep_copy(scratch.splval_batch,
                      ermod::FortranView<const real_t****>(splval_host, splodr, 3, stmax, nbatch));
    Kokkos::deep_copy(scratch.grdval_batch, ermod::FortranView<const int***>(grdval_host, 3, stmax, nbatch));
    Kokkos::deep_copy(scratch.tagslt_batch, ermod::FortranView<const int*>(tagslt_host, nbatch));
  } else {
    // a batch smaller than the room: its slots are the first ones, and
    // with the last index running slowest they lie together
    const std::pair<int, int> slots(0, nbatch);
    Kokkos::deep_copy(Kokkos::subview(scratch.splval_batch, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, slots),
                      ermod::FortranView<const real_t****>(splval_host, splodr, 3, stmax, nbatch));
    Kokkos::deep_copy(Kokkos::subview(scratch.grdval_batch, Kokkos::ALL, Kokkos::ALL, slots),
                      ermod::FortranView<const int***>(grdval_host, 3, stmax, nbatch));
    Kokkos::deep_copy(Kokkos::subview(scratch.tagslt_batch, slots),
                      ermod::FortranView<const int*>(tagslt_host, nbatch));
  }
  const ermod::DeviceView<const real_t****> splval = scratch.splval_batch;
  const ermod::DeviceView<const int***> grdval = scratch.grdval_batch;
  const ermod::DeviceView<const int*> tagslt = scratch.tagslt_batch;
  complex_t* const rcp_p = scratch.rcp_batch.data();
  lap(GridTimes::to_device);

  // ---- 1. spread the charges: one thread per row of every plane of
  // the grid of every slot (see spread_on_row), or per plane where
  // that cannot be done (see spread_on_plane)
  if (spread_by_rows() != 0 && splodr <= ms2 && splodr <= ms3) {
    const std::int64_t rows = static_cast<std::int64_t>(ms2) * ms3;
    Kokkos::parallel_for(
        "ermod::recpcal::spread_rows_batch",
        Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, static_cast<std::int64_t>(nbatch) * rows),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int b = static_cast<int>(idx / rows);
          const int at = static_cast<int>(idx - static_cast<std::int64_t>(b) * rows);
          const int plane = at / ms2;
          const int row = at - plane * ms2;
          const int ati0 = mol_begin_index(tagslt(b) - 1) - 1;
          using Grids = ResidentView<real_t****>;
          using Splines = ermod::DeviceView<const real_t****>;
          using Points = ermod::DeviceView<const int***>;
          spread_on_row(SlotOf<Grids>{grids, b}, plane, row, stmax, splodr, ms1, ms2, ms3, SlotOf<Splines>{splval, b},
                        SlotOf<Points>{grdval, b}, charge, ati0);
        });
  } else {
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
  }
  lap(GridTimes::spread);

  // ---- 2. to reciprocal space
  void* const plans = ermod_fft_batch_plan(ms1, ms2, ms3, nbatch, grids_p, rcp_p);
  lap(GridTimes::plan);
  ermod_fft_batch_r2c(plans, grids_p, rcp_p);
  lap(GridTimes::forward);

  // ---- 3. self-energy. A sum taken by a kernel as a whole depends on
  // how the device divides it among its threads, and one thread per
  // slot going through the whole grid is slow on a GPU. So the order
  // is fixed in three steps, whatever the threads do: one thread per
  // row (first index) of every slot adds the terms of its row in the
  // order of the memory, one thread per plane (third index) adds the
  // sums of its rows in order, and the sums of the planes are added
  // in order on the host.
  //
  // (One thread per plane adding all terms of its plane, as it was,
  // took a time that did not depend on the number of slots: 0.2 ms a
  // call on a GeForce RTX 4080 SUPER for 10, 20 or 40 grids of 72 x 72
  // x 72, and 0.7 ms on an AMD MI300A for 20 or 100, a tenth of a run.
  // A thread then reads 2664 elements one after the other, and there
  // are too few threads for the device to fill the waits. With the
  // rows the last digits of the self-energies differ from those of
  // before, once.)
  const bool ms1_even = (ms1 % 2 == 0);
  const ResidentView<const real_t*> engfac_flat(engfac_p, nhalf);
  // (Without a place for the self-energies on the host, the sums of
  // the planes stay on the device, in the columns of the slots, until
  // ermod_recpcal_self_energies_end fetches those of all batches of
  // the configuration at once: a batch then goes through its steps
  // without waiting for the host in the middle.)
  const bool deferred = (self_energy_host == nullptr);
  const int column0 = deferred ? first - 1 : 0;
  if (deferred) {
    if (static_cast<int>(scratch.self_planes.extent(0)) != ms3 ||
        static_cast<int>(scratch.self_planes.extent(1)) < column0 + nbatch)
      Kokkos::abort("ermod recpcal: ermod_recpcal_self_energies_begin was not called for these slots");
  } else if (static_cast<int>(scratch.self_planes.extent(0)) != ms3 ||
             static_cast<int>(scratch.self_planes.extent(1)) < nbatch) {
    scratch.self_planes = ermod::DeviceView<real_t**>();
    scratch.self_planes = ermod::DeviceView<real_t**>(
        Kokkos::view_alloc(std::string("ermod::recpcal::self_planes"), Kokkos::WithoutInitializing), ms3, nbatch);
  }
  const std::int64_t nrow = static_cast<std::int64_t>(ms2) * ms3;  // rows of a slot
  if (static_cast<std::int64_t>(scratch.self_rows.extent(0)) < nrow * nbatch) {
    scratch.self_rows = ermod::DeviceView<real_t*>();
    scratch.self_rows = ermod::DeviceView<real_t*>(
        Kokkos::view_alloc(std::string("ermod::recpcal::self_rows"), Kokkos::WithoutInitializing),
        static_cast<std::size_t>(nrow * nbatch));
  }
  const ermod::DeviceView<real_t**> self_planes = scratch.self_planes;
  const ermod::DeviceView<real_t*> self_rows = scratch.self_rows;
  {
    const ResidentView<const complex_t*> rcp_read(rcp_p, static_cast<std::int64_t>(nhalf) * nbatch);
    // the rows: row "at" of slot b is (j, k) with at = j + ms2 * k
    Kokkos::parallel_for(
        "ermod::recpcal::self_energy_rows",
        Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nrow * nbatch),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const std::int64_t b = idx / nrow;
          const int at = static_cast<int>(idx - b * nrow) * cc;
          const std::int64_t base = static_cast<std::int64_t>(nhalf) * b + at;
          real_t sum = 0;
          for (int i = 0; i < cc; ++i) {
            const complex_t z = rcp_read(base + i);
            const real_t e = engfac_flat(at + i) * (z.real() * z.real() + z.imag() * z.imag());
            sum += (i == 0 || (ms1_even && i == cc - 1)) ? real_t(0.5) * e : e;
          }
          self_rows(idx) = sum;
        });
    // the planes: the rows of a plane lie together
    Kokkos::parallel_for(
        "ermod::recpcal::self_energy_planes",
        Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, static_cast<std::int64_t>(nbatch) * ms3),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int b = static_cast<int>(idx / ms3);
          const int plane = static_cast<int>(idx - static_cast<std::int64_t>(b) * ms3);
          const std::int64_t base = nrow * b + static_cast<std::int64_t>(plane) * ms2;
          real_t sum = 0;
          for (int row = 0; row < ms2; ++row) sum += self_rows(base + row);
          self_planes(plane, column0 + b) = sum;
        });
  }
  if (!deferred) {
    std::vector<real_t> planes(static_cast<std::size_t>(ms3) * nbatch);
    Kokkos::deep_copy(ermod::FortranView<real_t**>(planes.data(), ms3, nbatch),
                      Kokkos::subview(self_planes, Kokkos::ALL, std::pair<int, int>(0, nbatch)));
    for (int b = 0; b < nbatch; ++b) {
      real_t sum = 0;
      for (int plane = 0; plane < ms3; ++plane) sum += planes[static_cast<std::size_t>(ms3) * b + plane];
      self_energy_host[b] = sum;
    }
  }

  lap(GridTimes::self_energy);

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

  lap(GridTimes::greens);

  // ---- 5. back to real space
  ermod_fft_batch_c2r(plans, rcp_p, grids_p);
  lap(GridTimes::backward);
}

// The self-energies of the slots of a configuration whose grids are
// made in several batches (ermod_recpcal_solute_grids without a place
// for them on the host): room for the sums of the planes of "total"
// slots before the first batch, ...
void ermod_recpcal_self_energies_begin(int ms3, int total) {
  SoluteScratch& scratch = solute_scratch();
  if (static_cast<int>(scratch.self_planes.extent(0)) != ms3 ||
      static_cast<int>(scratch.self_planes.extent(1)) < total) {
    scratch.self_planes = ermod::DeviceView<real_t**>();
    scratch.self_planes = ermod::DeviceView<real_t**>(
        Kokkos::view_alloc(std::string("ermod::recpcal::self_planes"), Kokkos::WithoutInitializing), ms3, total);
  }
}
// ... and after the last one the sums to the host, added there plane
// by plane in order, as for a single batch.
void ermod_recpcal_self_energies_end(int ms3, int total, ermod::real_t* self_energy_host) {
  if (total <= 0) return;
  const bool timing = grid_timing();
  Kokkos::Timer timer;
  SoluteScratch& scratch = solute_scratch();
  std::vector<real_t> planes(static_cast<std::size_t>(ms3) * total);
  Kokkos::deep_copy(ermod::FortranView<real_t**>(planes.data(), ms3, total),
                    Kokkos::subview(scratch.self_planes, Kokkos::ALL, std::pair<int, int>(0, total)));
  for (int b = 0; b < total; ++b) {
    real_t sum = 0;
    for (int plane = 0; plane < ms3; ++plane) sum += planes[static_cast<std::size_t>(ms3) * b + plane];
    self_energy_host[b] = sum;
  }
  if (timing) grid_times().seconds[GridTimes::self_energy] += timer.seconds();
}

// for the tests: how a single thread spreads the charges (see
// spread_method)
void ermod_recpcal_set_spread(int method) { spread_method() = method; }
// for the tests: the charges of the grids made together spread by rows
// (1, the default) or by planes (0); see spread_by_rows
void ermod_recpcal_set_spread_rows(int rows) { spread_by_rows() = (rows != 0) ? 1 : 0; }

// for the tests: how the energies are gathered (see gather_method)
void ermod_recpcal_set_gather(int method) { gather_method() = method; }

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
