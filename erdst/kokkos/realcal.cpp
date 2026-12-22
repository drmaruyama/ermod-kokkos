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

// Real-space solute-solvent energies (the GPU kernels of realcal.F90).
//
// realcal.F90 had four kernels -- realcal_soln, realcal_refs,
// realcal_bare and realcal_bare_refs -- that repeat one loop nest and
// differ only in which molecules a (cnt, k) element of uvengy refers to.
// Here the loop nest exists once (real_space_energy); the entry points
// at the end of the file only say how the molecules are picked.
//
// All arrays are resident on the device: the caller passes their device
// addresses, and they are used in place, with no copy. The callers are
// in realspace.cpp, which owns the coordinates; the other arrays are
// those of the main program (ermod_dev_ptr). Indices stored in the arrays
// (molecule numbers, site numbers, LJ types) are 1-based.
//
//   mol_begin_index (nummol + 1)          first site of each molecule
//   numsite         (nummol)              number of sites of each molecule
//   ljtype          (numatm)              LJ type of each site
//   charge          (numatm)              charge of each site
//   sitepos         (3, numatm_ext)       coordinates in the normal system
//   ljene_mat, ljlensq_mat (ljtype_max, ljtype_max)
//   uvengy          (slvmax, number of solute configurations), updated

#include "ermod_kokkos.hpp"
#include "pair_energy.hpp"

#include <cstdint>
#include <limits>

namespace {

using ermod::real_t;
using ermod::ResidentView;

// Sizes of the per-system arrays.
struct SystemSize {
  int nummol, numatm, numatm_ext, ljtype_max;
};

// How element (k, cnt) of uvengy maps to a pair of molecules.
struct PairLayout {
  // Solute molecule: sltlist(cnt) if sltlist is given, otherwise tagslt.
  const int* sltlist;
  int tagslt;
  // Solvent molecule: tagpt(k) if tagpt is given (the pair is skipped
  // when it is the solute itself), otherwise molecule k.
  const int* tagpt;
  // Reference solvent: the coordinates of the cnt-th inserted solute
  // are stored ismax * (cnt - 1) sites after those of the first one.
  bool shifted_solute;
  // Columns of uvengy to update: cnt_begin <= cnt < cnt_end (0-based).
  int cnt_begin, cnt_end;
};

void real_space_energy(const char* label, const ermod::PairParams& params,
                       const PairLayout& layout, const SystemSize& size,
                       const int slvmax, const int ismax,
                       const int* mol_begin_index_p, const int* numsite_p,
                       const int* ljtype_p, const real_t* charge_p,
                       const real_t* sitepos_p, const real_t* ljene_mat_p,
                       const real_t* ljlensq_mat_p, real_t* uvengy_p) {
  const ermod::PairParams p = params;
  if (p.ljswitch < ermod::LJSWT_POT_CHM || p.ljswitch > ermod::LJSWT_FRC_GMX)
    Kokkos::abort("ermod realcal: unknown ljswitch");

  const int cnt_begin = layout.cnt_begin;
  const int ncnt = layout.cnt_end - layout.cnt_begin;
  if (ncnt <= 0 || slvmax <= 0) return;
  if (static_cast<std::int64_t>(ncnt) * slvmax >
      std::numeric_limits<int>::max())
    Kokkos::abort("ermod realcal: too many solute-solvent pairs for one kernel");

  const bool use_sltlist = (layout.sltlist != nullptr);
  const bool use_tagpt = (layout.tagpt != nullptr);
  const bool shifted_solute = layout.shifted_solute;
  const int tagslt_fixed = layout.tagslt;

  const ResidentView<const int*> sltlist(layout.sltlist,
                                         use_sltlist ? layout.cnt_end : 0);
  const ResidentView<const int*> tagpt(layout.tagpt, use_tagpt ? slvmax : 0);
  const ResidentView<const int*> mol_begin_index(mol_begin_index_p,
                                                 size.nummol + 1);
  const ResidentView<const int*> numsite(numsite_p, size.nummol);
  const ResidentView<const int*> ljtype(ljtype_p, size.numatm);
  const ResidentView<const real_t*> charge(charge_p, size.numatm);
  const ResidentView<const real_t**> sitepos(sitepos_p, 3, size.numatm_ext);
  const ResidentView<const real_t**> ljene_mat(ljene_mat_p, size.ljtype_max,
                                               size.ljtype_max);
  const ResidentView<const real_t**> ljlensq_mat(ljlensq_mat_p,
                                                 size.ljtype_max,
                                                 size.ljtype_max);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, layout.cnt_end);

  // One thread per (solute configuration, solvent molecule). The site
  // loops run inside the thread, so each uvengy element has a single
  // writer: no atomic update is needed and the result does not depend
  // on how the threads are scheduled.
  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<ermod::ExecSpace>(0, ncnt * slvmax),
      KOKKOS_LAMBDA(const int idx) {
        const int c = idx / slvmax;
        const int k = idx - c * slvmax;
        const int cnt = cnt_begin + c;

        const int tagslt = use_sltlist ? sltlist(cnt) : tagslt_fixed;
        const int i = use_tagpt ? tagpt(k) : k + 1;
        if (use_tagpt && i == tagslt) return;

        // sites of the solute: charge and LJ type are those of the
        // molecule; the coordinates may belong to an inserted copy
        const int ati0 = mol_begin_index(tagslt - 1) - 1;
        const int pos0 = shifted_solute ? ati0 + cnt * ismax : ati0;
        const int atj0 = mol_begin_index(i - 1) - 1;
        const int jsmax = numsite(i - 1);

        real_t uv = uvengy(k, cnt);
        for (int is = 0; is < ismax; ++is) {
          const int ati = ati0 + is;
          const int ti = ljtype(ati) - 1;
          const real_t qi = charge(ati);
          const real_t xi = sitepos(0, pos0 + is);
          const real_t yi = sitepos(1, pos0 + is);
          const real_t zi = sitepos(2, pos0 + is);

          real_t pairep = 0;
          for (int js = 0; js < jsmax; ++js) {
            const int atj = atj0 + js;
            const int tj = ljtype(atj) - 1;
            const ermod::PairEnergy e = ermod::pair_energy(
                p, xi - sitepos(0, atj), yi - sitepos(1, atj),
                zi - sitepos(2, atj), ljene_mat(ti, tj), ljlensq_mat(ti, tj),
                qi * charge(atj));
            pairep = pairep + e.lj + e.cl;
          }
          uv = uv + pairep;
        }
        uvengy(k, cnt) = uv;
      });

  // Fortran expects the result when the call returns: wait until the
  // kernel has finished.
  Kokkos::fence(label);
}

}  // namespace

extern "C" {

// realcal_soln: solute molecule sltlist(cnt), cnt = 1..maxdst, against
// solvent molecule tagpt(k), k = 1..slvmax; adds to uvengy(k, cnt).
void ermod_realcal_soln(const ermod::PairParams* params, int maxdst,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max, const int* sltlist,
                        const int* tagpt, const int* mol_begin_index,
                        const int* numsite, const int* ljtype,
                        const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{sltlist, 0, tagpt, false, 0, maxdst};
  real_space_energy("ermod::realcal_soln", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

// realcal_refs and realcal_bare_refs: the cnt-th inserted configuration
// of solute molecule tagslt, cnt = 1..maxdst, against solvent molecule
// i = 1..slvmax; adds to uvengy(i, cnt). For the bare-Coulomb variant
// the caller sets params->screen to zero.
void ermod_realcal_refs(const ermod::PairParams* params, int tagslt,
                        int maxdst, int slvmax, int ismax, int nummol,
                        int numatm, int numatm_ext, int ljtype_max,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{nullptr, tagslt, nullptr, true, 0, maxdst};
  real_space_energy("ermod::realcal_refs", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

// realcal_bare: solute molecule tagslt against solvent molecule
// tagpt(k), k = 1..slvmax; adds to column cnt (1-based) of uvengy only.
// The caller sets params->screen to zero.
void ermod_realcal_bare(const ermod::PairParams* params, int tagslt, int cnt,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max, const int* tagpt,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy) {
  const PairLayout layout{nullptr, tagslt, tagpt, false, cnt - 1, cnt};
  real_space_energy("ermod::realcal_bare", *params, layout,
                    {nummol, numatm, numatm_ext, ljtype_max}, slvmax, ismax,
                    mol_begin_index, numsite, ljtype, charge, sitepos,
                    ljene_mat, ljlensq_mat, uvengy);
}

}  // extern "C"
