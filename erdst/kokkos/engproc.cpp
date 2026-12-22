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
// As in realcal.cpp, the arrays are the Fortran arrays resident on the
// device, used in place.
//
//   uvengy (slvmax, maxdst)    solute-solvent energies, working precision
//   ecorr  (ermax, ermax)      correlation histogram, always double
//   insdst (ermax)             instantaneous histogram: molecules per bin

#include "ermod_kokkos.hpp"

#include <cstdint>
#include <limits>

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

}  // namespace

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

// Correlation histogram of one solute configuration:
//   ecorr(p, q) += engnmfc * insdst(q) * insdst(p)
// for every pair of occupied bins. One thread per column q, the only
// writer of that column.
void ermod_ecorr_update(int ermax, double engnmfc, const int* insdst_p,
                        double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<const int*> insdst(insdst_p, ermax);
  const ResidentView<double**> ecorr(ecorr_p, ermax, ermax);
  Kokkos::parallel_for(
      "ermod::ecorr_update", Kokkos::RangePolicy<ermod::ExecSpace>(0, ermax),
      KOKKOS_LAMBDA(const int iduv) {
        const int k = insdst(iduv);
        if (k == 0) return;
        // as in Fortran: engnmfc * real(k) * real(q), with the counts
        // converted through single precision
        const double wk = engnmfc * static_cast<double>(static_cast<float>(k));
        for (int iduvp = 0; iduvp < ermax; ++iduvp) {
          const int q = insdst(iduvp);
          if (q == 0) continue;
          ecorr(iduvp, iduv) =
              ecorr(iduvp, iduv) + wk * static_cast<double>(static_cast<float>(q));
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
