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

// The GPU kernels of engproc.F90: housekeeping of the energy array
// uvengy and of the correlation histogram ecorr, the update of that
// histogram, and the residual (net-charge) term of the Ewald energy.
//
// As in realcal.cpp, the arrays are the arrays of the main program
// resident on the device, used in place.
//
//   uvengy (slvmax, maxdst)    solute-solvent energies, working precision
//   ecorr  (ermax, ermax)      correlation histogram, always double

#include "ermod_kokkos.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ermod::real_t;
using ermod::ResidentView;

// number of elements of an n1 x n2 array, checked to fit the kernel index
int flat_size(const int n1, const int n2) {
  const std::int64_t n = static_cast<std::int64_t>(n1) * n2;
  if (n > std::numeric_limits<int>::max())
    Kokkos::abort("ermod engproc: array too large for one kernel");
  return static_cast<int>(n);
}

// Device copies of the lists of ermod_ecorr_update. They only grow, so
// that they are not allocated for every frame.
struct CorrScratch {
  ermod::DeviceView<double*> weight;
  ermod::DeviceView<int*> first, bin, count, col_first, col_conf, col_count;
  // for the "pairs" method: the bins occupied in some configuration,
  // the place of every list entry's bin among them, and the table
  // (configuration, occupied bin) of the molecules in the bin
  ermod::DeviceView<int*> active, slot;
  ermod::DeviceView<int**> dense;

  template <class V>
  static void grow(V& view, const char* name, const std::size_t n) {
    if (view.extent(0) >= n) return;
    view = V();  // released before the larger one is made
    view = V(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), n + n / 2);
  }
  void reserve(const int ermax, const int nconf, const int nent) {
    grow(weight, "ermod::ecorr::weight", nconf);
    grow(first, "ermod::ecorr::first", static_cast<std::size_t>(nconf) + 1);
    grow(bin, "ermod::ecorr::bin", nent);
    grow(count, "ermod::ecorr::count", nent);
    grow(col_first, "ermod::ecorr::col_first", static_cast<std::size_t>(ermax) + 1);
    grow(col_conf, "ermod::ecorr::col_conf", nent);
    grow(col_count, "ermod::ecorr::col_count", nent);
  }
};

CorrScratch& corr_scratch() {
  static CorrScratch s;
  return s;
}

// the first n elements of a host array into a device array
template <class T>
void to_device(const ermod::DeviceView<T*>& view, const T* host, const int n) {
  Kokkos::deep_copy(Kokkos::subview(view, std::pair<int, int>(0, n)),
                    ermod::FortranView<const T*>(host, n));
}

}  // namespace

// How ermod_ecorr_update goes through the matrix: 0 = as suits the
// execution space, 1 = by columns, 2 = by pairs of bins. 1 and 2 are
// for the tests.
int& corr_method() {
  static int method = 0;
  return method;
}

namespace ermod {
void engproc_release() { corr_scratch() = CorrScratch(); }
}  // namespace ermod

extern "C" {

// uvengy(1:slvmax, 1:maxdst) = 0
void ermod_uvengy_clear(int slvmax, int maxdst, ermod::real_t* uvengy_p) {
  if (slvmax <= 0 || maxdst <= 0) return;
  const ResidentView<real_t*> uvengy(uvengy_p, flat_size(slvmax, maxdst));
  Kokkos::deep_copy(ermod::ExecSpace(), uvengy, real_t(0));
  Kokkos::fence("ermod::uvengy_clear");
}

// ecorr = 0
void ermod_ecorr_clear(int ermax, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::deep_copy(ermod::ExecSpace(), ecorr, 0.0);
  Kokkos::fence("ermod::ecorr_clear");
}

// ecorr = ecorr * factor
void ermod_ecorr_multiply(int ermax, double factor, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::parallel_for(
      "ermod::ecorr_multiply",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(ermax, ermax)),
      KOKKOS_LAMBDA(const int q) { ecorr(q) = ecorr(q) * factor; });
  Kokkos::fence("ermod::ecorr_multiply");
}

// ecorr = ecorr / divisor. Kept apart from the multiplication: dividing
// and multiplying by the reciprocal do not round alike.
void ermod_ecorr_divide(int ermax, double divisor, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::parallel_for(
      "ermod::ecorr_divide",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(ermax, ermax)),
      KOKKOS_LAMBDA(const int q) { ecorr(q) = ecorr(q) / divisor; });
  Kokkos::fence("ermod::ecorr_divide");
}

// Correlation histogram of the solute configurations of a frame:
//   ecorr(p, q) += weight(c) * insdst(q, c) * insdst(p, c)
// for every configuration c and every pair of bins it occupies, the
// configurations in ascending order for every element of ecorr.
//
// A configuration occupies few of the ermax bins, hence the lists:
// configuration c occupies the bins bin(first(c) .. first(c + 1) - 1),
// in ascending order, with count(...) molecules in each. All arrays
// are on the host; indices start from 0.
//
// Two ways to go through the matrix, with the same terms in the same
// order for every element, hence the same result:
//
//   by columns: one thread per column q, which walks through the
//     configurations that occupy bin q and, for each, through the bins
//     it occupies. Nothing but the additions themselves is done; the
//     way for a single thread (Kokkos Serial).
//   by pairs: one thread per element (p, q) of the bins occupied in
//     at least one configuration, which walks through the
//     configurations that occupy bin q and looks up in a table whether
//     they occupy bin p as well. More look-ups than additions, but no
//     thread has more to do than the number of configurations, while
//     by columns the thread of a bin occupied in every configuration
//     does a large part of all the work alone; the way for a GPU.
//
// The list of configurations per column is made here.
void ermod_ecorr_set_method(int method) { corr_method() = method; }

void ermod_ecorr_update(int ermax, int nconf, const double* weight_p, const int* first_p,
                        const int* bin_p, const int* count_p, double* ecorr_p) {
  if (ermax <= 0 || nconf <= 0) return;
  const int nent = first_p[nconf];
  if (nent <= 0) return;

  // ---- the configurations of every column, in ascending order
  std::vector<int> col_first(static_cast<std::size_t>(ermax) + 1, 0);
  for (int e = 0; e < nent; ++e) ++col_first[bin_p[e] + 1];
  for (int q = 0; q < ermax; ++q) col_first[q + 1] += col_first[q];
  std::vector<int> col_conf(nent), col_count(nent), fill(col_first.begin(), col_first.end() - 1);
  for (int c = 0; c < nconf; ++c)
    for (int e = first_p[c]; e < first_p[c + 1]; ++e) {
      const int at = fill[bin_p[e]]++;
      col_conf[at] = c;
      col_count[at] = count_p[e];
    }

  // ---- to the device
  CorrScratch& scratch = corr_scratch();
  scratch.reserve(ermax, nconf, nent);
  to_device(scratch.weight, weight_p, nconf);
  to_device(scratch.first, first_p, nconf + 1);
  to_device(scratch.bin, bin_p, nent);
  to_device(scratch.count, count_p, nent);
  to_device(scratch.col_first, col_first.data(), ermax + 1);
  to_device(scratch.col_conf, col_conf.data(), nent);
  to_device(scratch.col_count, col_count.data(), nent);
  const ermod::DeviceView<const double*> weight = scratch.weight;
  const ermod::DeviceView<const int*> first = scratch.first, bin = scratch.bin, count = scratch.count;
  const ermod::DeviceView<const int*> cfirst = scratch.col_first, cconf = scratch.col_conf,
                                      ccount = scratch.col_count;

  const ResidentView<double**> ecorr(ecorr_p, ermax, ermax);

  // ---- which way
  bool by_pairs = (corr_method() == 2);
  if (corr_method() == 0) {
    by_pairs = true;
#if defined(KOKKOS_ENABLE_SERIAL)
    if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial>) by_pairs = false;
#endif
  }
  // the bins occupied in some configuration: only these rows and
  // columns of the matrix change
  std::vector<int> active;
  if (by_pairs) {
    for (int q = 0; q < ermax; ++q)
      if (col_first[q + 1] > col_first[q]) active.push_back(q);
  }
  const int nactive = static_cast<int>(active.size());
  // the table of the pairs method must be of a reasonable size
  const std::size_t dense_bytes = static_cast<std::size_t>(nconf) * nactive * sizeof(int);
  if (dense_bytes > (std::size_t(1) << 30)) by_pairs = false;

  if (!by_pairs) {
    Kokkos::parallel_for(
        "ermod::ecorr_update", Kokkos::RangePolicy<ermod::ExecSpace>(0, ermax),
        KOKKOS_LAMBDA(const int iduv) {
          for (int e = cfirst(iduv); e < cfirst(iduv + 1); ++e) {
            const int c = cconf(e);
            // as in Fortran: engnmfc * real(k) * real(q), with the counts
            // converted through single precision
            const double wk = weight(c) * static_cast<double>(static_cast<float>(ccount(e)));
            for (int r = first(c); r < first(c + 1); ++r) {
              const int iduvp = bin(r);
              ecorr(iduvp, iduv) =
                  ecorr(iduvp, iduv) + wk * static_cast<double>(static_cast<float>(count(r)));
            }
          }
        });
    Kokkos::fence("ermod::ecorr_update");
    return;
  }

  // ---- by pairs: dense(c, a) = molecules in the a-th occupied bin in
  // configuration c
  {
    std::vector<int> place(ermax, -1), slot(nent);
    for (int a = 0; a < nactive; ++a) place[active[a]] = a;
    for (int e = 0; e < nent; ++e) slot[e] = place[bin_p[e]];
    CorrScratch::grow(scratch.active, "ermod::ecorr::active", nactive);
    CorrScratch::grow(scratch.slot, "ermod::ecorr::slot", nent);
    to_device(scratch.active, active.data(), nactive);
    to_device(scratch.slot, slot.data(), nent);
  }
  if (scratch.dense.extent(0) != static_cast<std::size_t>(nconf) ||
      scratch.dense.extent(1) < static_cast<std::size_t>(nactive)) {
    scratch.dense = ermod::DeviceView<int**>();
    scratch.dense = ermod::DeviceView<int**>(
        Kokkos::view_alloc(std::string("ermod::ecorr::dense"), Kokkos::WithoutInitializing), nconf,
        nactive + nactive / 4);
  }
  const ermod::DeviceView<int**> dense = scratch.dense;
  const ermod::DeviceView<const int*> act = scratch.active, slot = scratch.slot;
  Kokkos::deep_copy(dense, 0);
  Kokkos::parallel_for(
      "ermod::ecorr_update::table", Kokkos::RangePolicy<ermod::ExecSpace>(0, nconf),
      KOKKOS_LAMBDA(const int c) {
        for (int r = first(c); r < first(c + 1); ++r) dense(c, slot(r)) = count(r);
      });
  const std::int64_t nelem = static_cast<std::int64_t>(nactive) * nactive;
  Kokkos::parallel_for(
      "ermod::ecorr_update::pairs", Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nelem),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const int a = static_cast<int>(idx / nactive);  // column
        const int ap = static_cast<int>(idx - static_cast<std::int64_t>(a) * nactive);  // row
        const int iduv = act(a), iduvp = act(ap);
        double sum = ecorr(iduvp, iduv);
        for (int e = cfirst(iduv); e < cfirst(iduv + 1); ++e) {
          const int c = cconf(e);
          const int q = dense(c, ap);
          if (q == 0) continue;
          const double wk = weight(c) * static_cast<double>(static_cast<float>(ccount(e)));
          sum = sum + wk * static_cast<double>(static_cast<float>(q));
        }
        ecorr(iduvp, iduv) = sum;
      });
  Kokkos::fence("ermod::ecorr_update");
}

// residual_ene: for cnt = 1..maxdst, k = 1..slvmax, subtracts from
// uvengy(k, cnt) the net-charge term between solute molecule
// sltlist(cnt) and solvent molecule tagpt(k), unless they are the same
// molecule.
void ermod_residual_ene_soln(int maxdst, int slvmax, int nummol,
                             ermod::real_t screen, ermod::real_t volume,
                             const int* sltlist_p, const int* tagpt_p,
                             const ermod::real_t* mol_charge_p,
                             ermod::real_t* uvengy_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  const ResidentView<const int*> sltlist(sltlist_p, maxdst);
  const ResidentView<const int*> tagpt(tagpt_p, slvmax);
  const ResidentView<const real_t*> mol_charge(mol_charge_p, nummol);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, maxdst);
  const real_t pi = static_cast<real_t>(3.1415926535897932);
  Kokkos::parallel_for(
      "ermod::residual_ene_soln",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(slvmax, maxdst)),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int k = idx - cnt * slvmax;
        const int tagslt = sltlist(cnt);
        const int i = tagpt(k);
        if (i == tagslt) return;
        const real_t epcl = pi * mol_charge(tagslt - 1) * mol_charge(i - 1) /
                            screen / screen / volume;
        uvengy(k, cnt) = uvengy(k, cnt) - epcl;
      });
  Kokkos::fence("ermod::residual_ene_soln");
}

// residual_ene_refs: the same between the inserted solute tagslt and
// solvent molecule k = 1..slvmax.
void ermod_residual_ene_refs(int tagslt, int maxdst, int slvmax, int nummol,
                             ermod::real_t screen, ermod::real_t volume,
                             const ermod::real_t* mol_charge_p,
                             ermod::real_t* uvengy_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  const ResidentView<const real_t*> mol_charge(mol_charge_p, nummol);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, maxdst);
  const real_t pi = static_cast<real_t>(3.1415926535897932);
  Kokkos::parallel_for(
      "ermod::residual_ene_refs",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(slvmax, maxdst)),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int k = idx - cnt * slvmax;
        const real_t epcl = pi * mol_charge(tagslt - 1) * mol_charge(k) /
                            screen / screen / volume;
        uvengy(k, cnt) = uvengy(k, cnt) - epcl;
      });
  Kokkos::fence("ermod::residual_ene_refs");
}

}  // extern "C"
