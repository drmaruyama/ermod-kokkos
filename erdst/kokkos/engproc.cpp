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
// One thread per column q, the only writer of that column; it walks
// through the configurations that occupy bin q. That list per column
// is made here.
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
