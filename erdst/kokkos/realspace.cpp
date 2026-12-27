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

// The real-space part as one object: it owns the coordinates in the
// "normal" system (cell upper triangular, sites wrapped into it) and
// the cell that goes with them, and runs the kernels of realcal.cpp on
// them. C++ version of the Fortran module realcal (realcal.F90), which
// is now a thin layer over the entry points at the end of this file.
//
// What lives where:
//   - the arithmetic on the host (normal coordinates, parameters of the
//     pair energy, intramolecular Ewald correction): host/realspace.cpp;
//   - the kernels on the device: realcal.cpp;
//   - the normal coordinates: here, as a Kokkos view with a host mirror
//     (the same memory with a CPU backend).
//
// Owned by the main program, and passed in on each call: the topology and
// force field (numsite, mol_begin_index, ljtype, charge, LJ tables),
// the coordinates and cell as read, the solute/solvent lists, and the
// energy array.

#include "ermod_kokkos.hpp"

#include <memory>
#include <string>

#include "pair_params.hpp"
#include "realspace.hpp"

extern "C" {
// realcal.cpp
void ermod_realcal_soln(const ermod::PairParams* params, int maxdst, int slvmax, int ismax,
                        int nummol, int numatm, int numatm_ext, int ljtype_max,
                        const int* sltlist, const int* tagpt, const int* mol_begin_index,
                        const int* numsite, const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos, const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat, ermod::real_t* uvengy);
void ermod_realcal_refs(const ermod::PairParams* params, int tagslt, int maxdst, int slvmax,
                        int ismax, int nummol, int numatm, int numatm_ext, int ljtype_max,
                        const int* mol_begin_index, const int* numsite, const int* ljtype,
                        const ermod::real_t* charge, const ermod::real_t* sitepos,
                        const ermod::real_t* ljene_mat, const ermod::real_t* ljlensq_mat,
                        ermod::real_t* uvengy);
// ERMOD_REAL_TIMING (realcal.cpp): whether it is set, and the seconds
// of a preparation on the host (step 0) and on the way to the device
// (step 1)
int ermod_realcal_timing();
void ermod_realcal_prepare_time(int step, double seconds);
void ermod_realcal_bare(const ermod::PairParams* params, int tagslt, int cnt, int slvmax,
                        int ismax, int nummol, int numatm, int numatm_ext, int ljtype_max,
                        const int* tagpt, const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const ermod::real_t* charge,
                        const ermod::real_t* sitepos, const ermod::real_t* ljene_mat,
                        const ermod::real_t* ljlensq_mat, ermod::real_t* uvengy);
}

namespace {

using ermod::real_t;

// The arrays of the system that the kernels read, as device addresses,
// with the sizes that describe them.
struct SystemArrays {
  int nummol, numatm, ljtype_max;
  const int* mol_begin_index;  // (nummol + 1)
  const int* numsite;          // (nummol)
  const int* ljtype;           // (numatm)
  const real_t* charge;        // (numatm)
  const real_t* ljene_mat;     // (ljtype_max, ljtype_max)
  const real_t* ljlensq_mat;   // (ljtype_max, ljtype_max)
};

class RealSpace {
 public:
  explicit RealSpace(const int natom) : natom_(natom) {
    sitepos_ = ermod::DeviceView<real_t**>(
        Kokkos::view_alloc(std::string("ermod::real::sitepos_normal"), Kokkos::WithoutInitializing),
        3, natom);
    sitepos_h_ = ermod::host_copy_of("ermod::real::sitepos_host", sitepos_);
  }

  int natom() const { return natom_; }

  // Normal coordinates for the current configuration; also records the
  // interaction settings for the calls that follow.
  ermod::NormalizeReport prepare(const int boxshp, const real_t* sitepos, const real_t* cell,
                                 const real_t elecut, const real_t lwljcut, const real_t upljcut,
                                 const real_t screen, const int ljswitch) {
    boxshp_ = boxshp;
    elecut_ = elecut;
    lwljcut_ = lwljcut;
    upljcut_ = upljcut;
    screen_ = screen;
    ljswitch_ = ljswitch;

    const bool timing = ermod_realcal_timing() != 0;  // ERMOD_REAL_TIMING
    Kokkos::Timer timer;
    ermod::NormalizeReport report;
    if (boxshp == ermod::SYS_PERIODIC) {
      report = ermod::normalize_periodic(cell, natom_, sitepos, elecut, upljcut, cell_,
                                         sitepos_h_.data());
    } else {
      const std::size_t n = static_cast<std::size_t>(3) * natom_;
      for (std::size_t q = 0; q < n; ++q) sitepos_h_.data()[q] = sitepos[q];
    }
    if (timing) {
      ermod_realcal_prepare_time(0, timer.seconds());
      timer.reset();
    }
    if (!report.cell_too_small) Kokkos::deep_copy(sitepos_, sitepos_h_);
    if (timing) ermod_realcal_prepare_time(1, timer.seconds());
    return report;
  }

  void energy_soln(const int maxdst, const int slvmax, const int ismax, const SystemArrays& a,
                   const int* sltlist_dev, const int* tagpt_dev, real_t* uvengy_dev) const {
    const ermod::PairParams p = params(false);
    ermod_realcal_soln(&p, maxdst, slvmax, ismax, a.nummol, a.numatm, natom_, a.ljtype_max,
                       sltlist_dev, tagpt_dev, a.mol_begin_index, a.numsite, a.ljtype, a.charge,
                       sitepos_.data(), a.ljene_mat, a.ljlensq_mat, uvengy_dev);
  }

  void energy_refs(const bool bare, const int tagslt, const int maxdst, const int slvmax,
                   const int ismax, const SystemArrays& a, real_t* uvengy_dev) const {
    const ermod::PairParams p = params(bare);
    ermod_realcal_refs(&p, tagslt, maxdst, slvmax, ismax, a.nummol, a.numatm, natom_,
                       a.ljtype_max, a.mol_begin_index, a.numsite, a.ljtype, a.charge,
                       sitepos_.data(), a.ljene_mat, a.ljlensq_mat, uvengy_dev);
  }

  void energy_bare(const int tagslt, const int cnt, const int slvmax, const int ismax,
                   const SystemArrays& a, const int* tagpt_dev, real_t* uvengy_dev) const {
    const ermod::PairParams p = params(true);
    ermod_realcal_bare(&p, tagslt, cnt, slvmax, ismax, a.nummol, a.numatm, natom_, a.ljtype_max,
                       tagpt_dev, a.mol_begin_index, a.numsite, a.ljtype, a.charge,
                       sitepos_.data(), a.ljene_mat, a.ljlensq_mat, uvengy_dev);
  }

  // Intramolecular Ewald correction of a molecule of nsite sites whose
  // charges start at charge and whose coordinates start at site
  // first_site (1-based).
  real_t self_energy(const int first_site, const int nsite, const real_t* charge) const {
    if (first_site < 1 || first_site - 1 + nsite > natom_)
      Kokkos::abort("ermod realspace: sites of the solute are out of range");
    return ermod::real_self_energy(cell_, screen_, nsite, charge,
                                   sitepos_h_.data() + 3 * static_cast<std::size_t>(first_site - 1));
  }

 private:
  ermod::PairParams params(const bool bare) const {
    return ermod::make_pair_params(boxshp_, elecut_, lwljcut_, upljcut_, screen_, ljswitch_, bare,
                                   cell_);
  }

  int natom_;
  ermod::DeviceView<real_t**> sitepos_;  // (3, natom) normal coordinates
  ermod::HostCopy<real_t**> sitepos_h_;  // filled by the host for every configuration
  // Kept from one configuration to the next: see the notes in
  // host/realspace.cpp on what normalize_periodic reads from it.
  ermod::NormalCell cell_;

  int boxshp_ = ermod::SYS_NONPERIODIC, ljswitch_ = ermod::LJSWT_POT_CHM;
  real_t elecut_ = 0, lwljcut_ = 0, upljcut_ = 0, screen_ = 0;
};

std::unique_ptr<RealSpace>& instance() {
  static std::unique_ptr<RealSpace> real;
  return real;
}

RealSpace& get() {
  if (!instance()) Kokkos::abort("ermod realspace: used before ermod_real_prepare");
  return *instance();
}

}  // namespace

namespace ermod {

void realspace_release() { instance().reset(); }

}  // namespace ermod

// Entry points for the main program. Arguments named *_dev are device
// addresses (ermod_dev_ptr); all other arrays are host arrays.
// Molecule and site numbers are 1-based.
extern "C" {

// Normal coordinates of the natom sites in sitepos (3, natom) for the
// cell given (3, 3; used when boxshp is periodic), and the interaction
// settings for the calls that follow.
//   n_rotated : 1 if the cell had to be rotated (warning "cell")
//   n_wrapped : number of cell vectors wrapped back (warning "cel2")
// Returns 0, or 1 if a cutoff exceeds half of a cell edge.
int ermod_real_prepare(int boxshp, int natom, const real_t* sitepos, const real_t* cell,
                       real_t elecut, real_t lwljcut, real_t upljcut, real_t screen, int ljswitch,
                       int* n_rotated, int* n_wrapped) {
  if (!instance()) instance() = std::make_unique<RealSpace>(natom);
  if (get().natom() != natom) Kokkos::abort("ermod realspace: the number of sites has changed");
  const ermod::NormalizeReport report =
      get().prepare(boxshp, sitepos, cell, elecut, lwljcut, upljcut, screen, ljswitch);
  *n_rotated = report.rotated;
  *n_wrapped = report.tilt_wrapped;
  return report.cell_too_small ? 1 : 0;
}

// Solute molecule sltlist(cnt), cnt = 1..maxdst, against solvent
// molecule tagpt(k), k = 1..slvmax; adds to uvengy(k, cnt).
void ermod_real_energy_soln(int maxdst, int slvmax, int ismax, int nummol, int numatm,
                            int ljtype_max, const int* sltlist_dev, const int* tagpt_dev,
                            const int* mol_begin_index_dev, const int* numsite_dev,
                            const int* ljtype_dev, const real_t* charge_dev,
                            const real_t* ljene_mat_dev, const real_t* ljlensq_mat_dev,
                            real_t* uvengy_dev) {
  get().energy_soln(maxdst, slvmax, ismax,
                    {nummol, numatm, ljtype_max, mol_begin_index_dev, numsite_dev, ljtype_dev,
                     charge_dev, ljene_mat_dev, ljlensq_mat_dev},
                    sltlist_dev, tagpt_dev, uvengy_dev);
}

// The cnt-th inserted configuration of solute molecule tagslt,
// cnt = 1..maxdst, against solvent molecule i = 1..slvmax; adds to
// uvengy(i, cnt). bare != 0: bare 1/r Coulomb.
void ermod_real_energy_refs(int bare, int tagslt, int maxdst, int slvmax, int ismax, int nummol,
                            int numatm, int ljtype_max, const int* mol_begin_index_dev,
                            const int* numsite_dev, const int* ljtype_dev,
                            const real_t* charge_dev, const real_t* ljene_mat_dev,
                            const real_t* ljlensq_mat_dev, real_t* uvengy_dev) {
  get().energy_refs(bare != 0, tagslt, maxdst, slvmax, ismax,
                    {nummol, numatm, ljtype_max, mol_begin_index_dev, numsite_dev, ljtype_dev,
                     charge_dev, ljene_mat_dev, ljlensq_mat_dev},
                    uvengy_dev);
}

// Solute molecule tagslt against solvent molecule tagpt(k),
// k = 1..slvmax, with bare 1/r Coulomb; adds to column cnt of uvengy.
void ermod_real_energy_bare(int tagslt, int cnt, int slvmax, int ismax, int nummol, int numatm,
                            int ljtype_max, const int* tagpt_dev, const int* mol_begin_index_dev,
                            const int* numsite_dev, const int* ljtype_dev,
                            const real_t* charge_dev, const real_t* ljene_mat_dev,
                            const real_t* ljlensq_mat_dev, real_t* uvengy_dev) {
  get().energy_bare(tagslt, cnt, slvmax, ismax,
                    {nummol, numatm, ljtype_max, mol_begin_index_dev, numsite_dev, ljtype_dev,
                     charge_dev, ljene_mat_dev, ljlensq_mat_dev},
                    tagpt_dev, uvengy_dev);
}

// Intramolecular Ewald correction of a molecule of nsite sites: charge
// points at the charge of its first site (host array), first_site is
// the place of its coordinates among the sites given to
// ermod_real_prepare.
real_t ermod_real_self_energy(int first_site, int nsite, const real_t* charge) {
  return get().self_energy(first_site, nsite, charge);
}

}  // extern "C"
