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

// The reciprocal-space part of PME / PPPM as one object: it owns the
// grids and tables, prepares them from the configuration, and runs the
// kernels of recpcal.cpp on them. C++ version of the Fortran module
// reciprocal (recpcal.F90), which is now a thin layer over the entry
// points at the end of this file.
//
// What lives where:
//   - the arithmetic on the host (spline weights, Green's function):
//     host/pme.cpp, called from here;
//   - the kernels on the device: recpcal.cpp, called from here;
//   - the arrays: here. They are Kokkos views with a host mirror; with a
//     CPU backend the two are the same memory.
//
// Owned by the main program, and passed in on each call: the topology
// (numsite, mol_begin_index, charge), the coordinates, the cell, and
// the solute/solvent lists.

#include "ermod_kokkos.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "pme.hpp"
#include "spline.hpp"

extern "C" {
// fft.cpp
void* ermod_fft_plan_r2c(int n1, int n2, int n3);
void* ermod_fft_plan_c2r(int n1, int n2, int n3);
// recpcal.cpp
void ermod_recpcal_clear_grids(int ms1, int ms2, int ms3, int maxdst, ermod::real_t* cnvslt);
int ermod_recpcal_solute_grid_clears();
int ermod_recpcal_grid_timing();
double ermod_recpcal_cache_megabytes();
int ermod_recpcal_cache_trial();
void ermod_recpcal_set_cache_megabytes(double megabytes);
void ermod_recpcal_self_energies_begin(int ms3, int total);
void ermod_recpcal_self_energies_end(int ms3, int total, ermod::real_t* self_energy_host);
void ermod_recpcal_grid_time(int step, double seconds);
void ermod_recpcal_solute_grids(int first, int nbatch, int stmax, int splodr, int ms1, int ms2, int ms3,
                                int nummol, int numatm, const int* tagslt_host,
                                const ermod::real_t* splval_host, const int* grdval_host,
                                const int* mol_begin_index, const ermod::real_t* charge,
                                ermod::real_t* cnvslt, const ermod::real_t* engfac,
                                ermod::real_t* self_energy_host);
ermod::real_t ermod_recpcal_solute_grid(void* plan_r2c, void* plan_c2r, int cnt, int tagslt,
                                        int stmax, int splodr, int ms1, int ms2, int ms3,
                                        int nummol, int numatm, const ermod::real_t* splval_host,
                                        const int* grdval_host, const int* mol_begin_index,
                                        const ermod::real_t* charge, ermod::real_t* cnvslt,
                                        const ermod::real_t* engfac, void* rcpslt);
void ermod_recpcal_energy_soln(int splodr, int ms1, int ms2, int ms3, int maxdst, int slvmax,
                               int nummol, int numatm, int nsplsite, const int* sltlist,
                               const int* tagpt, const int* mol_begin_index, const int* numsite,
                               const int* slvtag, const ermod::real_t* charge,
                               const ermod::real_t* splslv, const int* grdslv,
                               const ermod::real_t* cnvslt, ermod::real_t* uvengy);
void ermod_recpcal_energy_refs(int splodr, int ms1, int ms2, int ms3, int maxdst, int slvmax,
                               int nummol, int numatm, int nsplsite, const int* mol_begin_index,
                               const int* numsite, const int* slvtag,
                               const ermod::real_t* charge, const ermod::real_t* splslv,
                               const int* grdslv, const ermod::real_t* cnvslt,
                               ermod::real_t* uvengy);
void ermod_recpcal_long_molecules(int count, const int* places, int most_sites);
int ermod_recpcal_long_molecule_sites();
}

namespace {

using ermod::real_t;
using complex_t = Kokkos::complex<real_t>;

template <class DataType>
using HostMirror = typename ermod::DeviceView<DataType>::host_mirror_type;

// The potential grids of the solute slots: one slot after the other
// (ermod_recpcal_solute_grid), or many at a time
// (ermod_recpcal_solute_grids). -1: as suits the execution space, 0:
// one by one, 1: together; 0 and 1 are for the tests.
//
// One by one is right for a single thread on the host: there is
// nothing to gain from fewer kernels, and the results of the CPU
// version stay as they are. Everywhere else the kernels are few and
// large when the slots are taken together.
int& solute_grids_mode() {
  static int mode = -1;
  return mode;
}
bool solute_grids_together() {
  if (solute_grids_mode() >= 0) return solute_grids_mode() != 0;
  return ermod::many_thread_paths();
}

// The trial of ERMOD_CACHE_MB (kokkos/recpcal.cpp, cache_limit): the
// first configurations of a run with 16 insertions or more are done
// with each of the two limits in turn, one configuration to let the
// work arrays take their size and three that are timed, and the run
// goes on with the limit that took less for the potential grids of the
// solute and the reciprocal-space energies together. The device is
// waited for before and after each of the two steps while the trial
// lasts. The values are the same with either limit.
struct CacheTrial {
  static constexpr int candidates = 2, warm = 1, timed = 3;
  const double megabytes[candidates] = {60.0, 0.0};
  double seconds[candidates] = {0.0, 0.0};
  int configuration = 0;  // of the trial
  bool over = false;
  bool now = false;       // this configuration belongs to the trial

  void begin_configuration(const int maxdst) {
    now = false;
    if (over) return;
    if (ermod_recpcal_cache_trial() == 0) {
      over = true;
      return;
    }
    if (maxdst < 16) return;
    now = true;
    ermod_recpcal_set_cache_megabytes(megabytes[configuration / (warm + timed)]);
  }
  void add(const double s) {
    if (now && configuration % (warm + timed) >= warm) seconds[configuration / (warm + timed)] += s;
  }
  void end_configuration() {
    if (!now) return;
    now = false;
    if (++configuration < candidates * (warm + timed)) return;
    over = true;
    int best = 0;
    for (int c = 1; c < candidates; ++c)
      if (seconds[c] < seconds[best]) best = c;
    ermod_recpcal_set_cache_megabytes(megabytes[best]);
    if (ermod_recpcal_grid_timing() != 0)
      std::fprintf(stderr,
                   "ERMOD_CACHE_MB: %d configurations took %.3f s with %g and %.3f s with %g (no limit); the run "
                   "goes on with %g\n",
                   timed, seconds[0], megabytes[0], seconds[1], megabytes[1], megabytes[best]);
  }
};
CacheTrial& cache_trial() {
  static CacheTrial t;
  return t;
}
// one of the two steps of a configuration of the trial
struct CacheTrialStep {
  Kokkos::Timer timer;
  const bool on;
  CacheTrialStep() : on(cache_trial().now) {
    if (on) {
      Kokkos::fence("ermod::reciprocal::cache_trial");
      timer.reset();
    }
  }
  ~CacheTrialStep() {
    if (on) {
      Kokkos::fence("ermod::reciprocal::cache_trial");
      cache_trial().add(timer.seconds());
    }
  }
};

class Reciprocal {
 public:
  // order : spline order;  ms : grid size;  nslot : number of solute
  // configurations handled at once (solute molecules, or insertions);
  // tagpt(1:slvmax) : the molecules treated as solvent, whose sites get
  // consecutive places in the spline tables.
  Reciprocal(const int order, const int ms1, const int ms2, const int ms3, const int nslot,
             const int nummol, const int slvmax, const int* tagpt, const int* numsite)
      : order_(order), ms_{ms1, ms2, ms3}, nslot_(nslot), nummol_(nummol), spline_(order) {
    const int cc = ms1 / 2 + 1;

    slvtag_ = ermod::DeviceView<int*>("ermod::recp::slvtag", nummol);
    slvtag_h_ = Kokkos::create_mirror_view(slvtag_);
    for (int m = 0; m < nummol; ++m) slvtag_h_(m) = -1;
    int ptrnk = 0;
    for (int k = 0; k < slvmax; ++k) {
      const int m = tagpt[k];
      slvtag_h_(m - 1) = ptrnk + 1;
      ptrnk += numsite[m - 1];
    }
    Kokkos::deep_copy(slvtag_, slvtag_h_);
    nsplsite_ = ptrnk;
    numsite_h_.assign(numsite, numsite + nummol);

    splslv_ = ermod::DeviceView<real_t***>("ermod::recp::splslv", order, 3, ptrnk);
    grdslv_ = ermod::DeviceView<int**>("ermod::recp::grdslv", 3, ptrnk);
    splslv_h_ = ermod::host_copy_of("ermod::recp::splslv_host", splslv_);
    grdslv_h_ = ermod::host_copy_of("ermod::recp::grdslv_host", grdslv_);

    cnvslt_ = ermod::DeviceView<real_t****>(
        Kokkos::view_alloc(std::string("ermod::recp::cnvslt"), Kokkos::WithoutInitializing), ms1,
        ms2, ms3, nslot);
    engfac_ = ermod::DeviceView<real_t***>("ermod::recp::engfac", cc, ms2, ms3);
    engfac_h_ = ermod::host_copy_of("ermod::recp::engfac_host", engfac_);
    rcpslt_ = ermod::DeviceView<complex_t***>(
        Kokkos::view_alloc(std::string("ermod::recp::rcpslt"), Kokkos::WithoutInitializing), cc,
        ms2, ms3);

    self_energy_.assign(nslot, real_t(0));
    for (int i = 0; i < 3; ++i) {
      splfc_[i].resize(ms_[i]);
      ermod::spline_axis_factor(spline_, ms_[i], splfc_[i].data());
    }
    gf_b_.resize(order);
    ermod::pppm_denominator_coefficients(order, gf_b_.data());

    plan_r2c_ = ermod_fft_plan_r2c(ms1, ms2, ms3);
    plan_c2r_ = ermod_fft_plan_c2r(ms1, ms2, ms3);
  }

  // Green's function for the current cell (smooth PME).
  void spline_greenfunc(const real_t* invcl, const real_t volume, const real_t screen) {
    const bool timing = ermod_recpcal_grid_timing() != 0;  // ERMOD_GRID_TIMING
    Kokkos::Timer timer;
    ermod::pme_greens_function(order_, ms_, invcl, volume, screen, splfc_[0].data(), splfc_[1].data(),
                               splfc_[2].data(), engfac_h_.data());
    if (timing) {
      ermod_recpcal_grid_time(10, timer.seconds());
      timer.reset();
    }
    Kokkos::deep_copy(engfac_, engfac_h_);
    if (timing) ermod_recpcal_grid_time(11, timer.seconds());
  }

  // Green's function for the current cell (PPPM); status as in pme.hpp.
  int pppm_greenfunc(const real_t* invcl, const real_t* cell, const real_t volume,
                     const real_t screen) {
    const bool timing = ermod_recpcal_grid_timing() != 0;  // ERMOD_GRID_TIMING
    Kokkos::Timer timer;
    const int status = ermod::pppm_greens_function(order_, ms_, invcl, cell, volume, screen, gf_b_.data(),
                                                   engfac_h_.data());
    if (timing) {
      ermod_recpcal_grid_time(10, timer.seconds());
      timer.reset();
    }
    if (status == 0) Kokkos::deep_copy(engfac_, engfac_h_);
    if (timing) ermod_recpcal_grid_time(11, timer.seconds());
    return status;
  }

  // Spline weights of the solvent sites for the current coordinates.
  // Returns false if a molecule of tagpt was not announced at
  // construction.
  bool prepare_solvent(const int slvmax, const int* tagpt, const int* numsite,
                       const int* mol_begin_index, const real_t* sitepos, const real_t* invcl) {
    // The sites of molecules that follow each other, in the coordinates
    // and in the spline tables alike, are handed over in one stretch
    // (site_splines works on many sites at once).
    const bool timing = ermod_recpcal_grid_timing() != 0;  // ERMOD_GRID_TIMING
    Kokkos::Timer timer;
    // (order, 3, sites) and (3, sites), the first index running fastest
    real_t* const weights = splslv_h_.data();
    int* const grid = grdslv_h_.data();
    int run_ati = 0, run_p = 0, run_n = 0;
    const auto flush = [&]() {
      if (run_n > 0)
        ermod::site_splines(spline_, invcl, ms_, static_cast<std::size_t>(run_n), sitepos + 3 * run_ati,
                            weights + static_cast<std::size_t>(order_) * 3 * run_p, grid + static_cast<std::size_t>(3) * run_p);
      run_n = 0;
    };
    for (int k = 0; k < slvmax; ++k) {
      const int i = tagpt[k];
      const int svi = slvtag_h_(i - 1);
      if (svi <= 0) return false;
      const int stmax = numsite[i - 1];
      const int ati = mol_begin_index[i - 1] - 1;
      const int p = svi - 1;
      if (run_n > 0 && (ati != run_ati + run_n || p != run_p + run_n)) flush();
      if (run_n == 0) {
        run_ati = ati;
        run_p = p;
      }
      run_n += stmax;
    }
    flush();
    if (timing) {
      ermod_recpcal_grid_time(12, timer.seconds());
      timer.reset();
    }
    Kokkos::deep_copy(splslv_, splslv_h_);
    Kokkos::deep_copy(grdslv_, grdslv_h_);
    if (timing) ermod_recpcal_grid_time(13, timer.seconds());
    return true;
  }

  // Potential grids and self-energies of the solute configurations
  // 1..maxdst.
  //   sltlist given : slot cnt is molecule sltlist(cnt), at its place in
  //                   sitepos (solution system)
  //   otherwise     : every slot is molecule tagslt; the coordinates of
  //                   the cnt-th insertion are stored (cnt - 1) * (number
  //                   of sites) after those of the first
  void prepare_solute(const int maxdst, const int* sltlist, const int tagslt, const int* numsite,
                      const int* mol_begin_index, const real_t* sitepos, const real_t* invcl,
                      const int numatm, const int* mol_begin_index_dev, const real_t* charge_dev) {
    if (maxdst > nslot_) Kokkos::abort("ermod reciprocal: more solute configurations than grids");
    if (maxdst <= 0) return;
    const int first = sltlist ? sltlist[0] : tagslt;
    const int stmax = numsite[first - 1];
    splval_.resize(static_cast<std::size_t>(order_) * 3 * stmax);
    grdval_.resize(static_cast<std::size_t>(3) * stmax);

    const bool together = solute_grids_together();
    // the reference solvent with many insertions: the trial of
    // ERMOD_CACHE_MB, while it lasts
    if (together && sltlist == nullptr) cache_trial().begin_configuration(maxdst);
    const CacheTrialStep trial_step;
    const bool timing = together && ermod_recpcal_grid_timing() != 0;  // ERMOD_GRID_TIMING
    Kokkos::Timer timer;
    if (together || ermod_recpcal_solute_grid_clears() == 0)
      ermod_recpcal_clear_grids(ms_[0], ms_[1], ms_[2], maxdst, cnvslt_.data());
    if (timing) ermod_recpcal_grid_time(0, timer.seconds());

    if (together) {
      // ---- several slots at a time, in batches of equal size. A batch
      // is as many slots as keep its grids, in real and in reciprocal
      // space, within ERMOD_CACHE_MB megabytes (60 unless set), so
      // that the device can hold them in its cache from one step to
      // the next; without a limit, as many as keep the work array in
      // reciprocal space within a quarter of a gigabyte.
      // Measured on a GeForce RTX 4080 SUPER (a million grids of 48 x 48 x
      // 48, 1000 a configuration), seconds for all steps with batches
      // of 500, 250, 143, 71 and 36 slots: 14.4, 13.7, 12.1, 8.9, 10.5
      // (the two transforms alone: 8.5, 8.5, 6.1, 3.4, 3.4; with small
      // batches the steps that go to the host and back for every
      // batch take longer). The values are the same.
      const std::size_t nhalf = static_cast<std::size_t>(ms_[0] / 2 + 1) * ms_[1] * ms_[2];
      const std::size_t nreal = static_cast<std::size_t>(ms_[0]) * ms_[1] * ms_[2];
      const double cache_mb = ermod_recpcal_cache_megabytes();
      const std::size_t fit =
          (cache_mb > 0)
              ? static_cast<std::size_t>(cache_mb * 1048576.0 /
                                         static_cast<double>(nhalf * sizeof(complex_t) + nreal * sizeof(real_t)))
              : (std::size_t(256) << 20) / (nhalf * sizeof(complex_t));
      const int nmax = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(fit, maxdst)));
      const int nblock = (maxdst + nmax - 1) / nmax;
      const int block = (maxdst + nblock - 1) / nblock;
      const std::size_t per_slot = static_cast<std::size_t>(order_) * 3 * stmax;
      splval_.resize(per_slot * block);
      grdval_.resize(static_cast<std::size_t>(3) * stmax * block);
      tagslt_block_.resize(block);
      // the self-energies of all batches come to the host together
      ermod_recpcal_self_energies_begin(ms_[2], maxdst);
      for (int first = 1; first <= maxdst; first += block) {
        const int nb = std::min(block, maxdst - first + 1);
        timer.reset();
        for (int b = 0; b < nb; ++b) {
          const int cnt = first + b;
          const int imol = sltlist ? sltlist[cnt - 1] : tagslt;
          const int offset = sltlist ? 0 : (cnt - 1) * stmax;
          tagslt_block_[b] = imol;
          const int ati = mol_begin_index[imol - 1] - 1 + offset;
          ermod::site_splines(spline_, invcl, ms_, static_cast<std::size_t>(stmax), sitepos + 3 * ati,
                              &splval_[per_slot * b], &grdval_[static_cast<std::size_t>(3) * stmax * b]);
        }
        if (timing) ermod_recpcal_grid_time(1, timer.seconds());
        ermod_recpcal_solute_grids(first, nb, stmax, order_, ms_[0], ms_[1], ms_[2], nummol_, numatm,
                                   tagslt_block_.data(), splval_.data(), grdval_.data(), mol_begin_index_dev,
                                   charge_dev, cnvslt_.data(), engfac_.data(), nullptr);
      }
      ermod_recpcal_self_energies_end(ms_[2], maxdst, self_energy_.data());
      return;
    }

    for (int cnt = 1; cnt <= maxdst; ++cnt) {
      const int imol = sltlist ? sltlist[cnt - 1] : tagslt;
      const int offset = sltlist ? 0 : (cnt - 1) * stmax;
      const int ati = mol_begin_index[imol - 1] - 1 + offset;
      ermod::site_splines(spline_, invcl, ms_, static_cast<std::size_t>(stmax), sitepos + 3 * ati, splval_.data(),
                          grdval_.data());
      self_energy_[cnt - 1] = ermod_recpcal_solute_grid(
          plan_r2c_, plan_c2r_, cnt, imol, stmax, order_, ms_[0], ms_[1], ms_[2], nummol_, numatm,
          splval_.data(), grdval_.data(), mol_begin_index_dev, charge_dev, cnvslt_.data(),
          engfac_.data(), rcpslt_.data());
    }
  }

  real_t self_energy(const int cnt) const { return self_energy_[cnt - 1]; }

  // Adds the reciprocal-space energies to uvengy(1:slvmax, 1:maxdst).
  // tagpt_host given: solution system, solvent molecule tagpt(k);
  // otherwise reference solvent, solvent molecule k. Returns false if a
  // solvent molecule has no spline data.
  bool energy(const int maxdst, const int slvmax, const int numatm, const int* tagpt_host,
              const int* sltlist_dev, const int* tagpt_dev, const int* mol_begin_index_dev,
              const int* numsite_dev, const real_t* charge_dev, real_t* uvengy_dev) const {
    // the molecules with so many sites that the kernel takes them in
    // pieces (ermod_recpcal_long_molecules)
    const int long_sites = ermod_recpcal_long_molecule_sites();
    long_places_.clear();
    int most_sites = 0;
    for (int k = 0; k < slvmax; ++k) {
      const int i = tagpt_host ? tagpt_host[k] : k + 1;
      if (slvtag_h_(i - 1) <= 0) return false;
      const int sites = numsite_h_[static_cast<std::size_t>(i - 1)];
      if (sites > long_sites) {
        long_places_.push_back(k);
        if (sites > most_sites) most_sites = sites;
      }
    }
    ermod_recpcal_long_molecules(static_cast<int>(long_places_.size()), long_places_.data(), most_sites);
    // the second step of a configuration of the trial of ERMOD_CACHE_MB
    struct TrialEnd {
      ~TrialEnd() { cache_trial().end_configuration(); }
    } trial_end;
    const CacheTrialStep trial_step;
    if (tagpt_host)
      ermod_recpcal_energy_soln(order_, ms_[0], ms_[1], ms_[2], maxdst, slvmax, nummol_, numatm,
                                nsplsite_, sltlist_dev, tagpt_dev, mol_begin_index_dev,
                                numsite_dev, slvtag_.data(), charge_dev, splslv_.data(),
                                grdslv_.data(), cnvslt_.data(), uvengy_dev);
    else
      ermod_recpcal_energy_refs(order_, ms_[0], ms_[1], ms_[2], maxdst, slvmax, nummol_, numatm,
                                nsplsite_, mol_begin_index_dev, numsite_dev, slvtag_.data(),
                                charge_dev, splslv_.data(), grdslv_.data(), cnvslt_.data(),
                                uvengy_dev);
    return true;
  }

 private:
  int order_;
  int ms_[3];
  int nslot_;
  int nummol_;
  int nsplsite_ = 0;
  ermod::BSpline spline_;
  std::vector<int> numsite_h_;               // sites of every molecule
  mutable std::vector<int> long_places_;     // work of energy()

  // device arrays and, where the host fills them, their host copies
  ermod::DeviceView<int*> slvtag_;          // first spline entry of each molecule, 1-based
  ermod::DeviceView<real_t***> splslv_;     // (order, 3, sites) spline weights
  ermod::DeviceView<int**> grdslv_;         // (3, sites) grid points
  ermod::DeviceView<real_t****> cnvslt_;    // (ms1, ms2, ms3, slots) charge / potential grids
  ermod::DeviceView<real_t***> engfac_;     // (ms1/2+1, ms2, ms3) Green's function
  ermod::DeviceView<complex_t***> rcpslt_;  // (ms1/2+1, ms2, ms3) work grid in reciprocal space
  HostMirror<int*> slvtag_h_;
  ermod::HostCopy<real_t***> splslv_h_;
  ermod::HostCopy<int**> grdslv_h_;
  ermod::HostCopy<real_t***> engfac_h_;

  // host-only data
  std::vector<real_t> splfc_[3];     // spline factors of the Green's function, per axis
  std::vector<real_t> gf_b_;         // PPPM denominator coefficients
  std::vector<real_t> self_energy_;  // per slot
  std::vector<real_t> splval_;       // (order, 3, sites of the solute), work
  std::vector<int> grdval_;          // (3, sites of the solute), work
  std::vector<int> tagslt_block_;    // molecule of every slot of a block, work

  void* plan_r2c_ = nullptr;  // owned by fft.cpp, released with all plans
  void* plan_c2r_ = nullptr;
};

std::unique_ptr<Reciprocal>& instance() {
  static std::unique_ptr<Reciprocal> recp;
  return recp;
}

Reciprocal& get() {
  if (!instance()) Kokkos::abort("ermod reciprocal: used before ermod_recp_init");
  return *instance();
}

}  // namespace

namespace ermod {

void reciprocal_release() { instance().reset(); }

}  // namespace ermod

// Entry points for the main program. Arguments named *_dev are device
// addresses (ermod_dev_ptr); all other arrays are host arrays.
// Molecule numbers and list entries are 1-based.
extern "C" {

// Returns 0, or 1 if the spline order is not supported.
int ermod_recp_init(int order, int ms1, int ms2, int ms3, int nslot, int nummol, int slvmax,
                    const int* tagpt, const int* numsite) {
  if (order < 2 || order > ermod::BSpline::max_order) return 1;
  instance() = std::make_unique<Reciprocal>(order, ms1, ms2, ms3, nslot, nummol, slvmax, tagpt,
                                            numsite);
  return 0;
}

void ermod_recp_spline_greenfunc(const real_t* invcl, real_t volume, real_t screen) {
  get().spline_greenfunc(invcl, volume, screen);
}

// Returns 0, 1 (range of the aliasing sum) or 2 (odd order).
int ermod_recp_pppm_greenfunc(const real_t* invcl, const real_t* cell, real_t volume,
                              real_t screen) {
  return get().pppm_greenfunc(invcl, cell, volume, screen);
}

// Returns 0, or 1 if a molecule of tagpt has no place in the tables.
int ermod_recp_prepare_solvent(int slvmax, const int* tagpt, const int* numsite,
                               const int* mol_begin_index, const real_t* sitepos,
                               const real_t* invcl) {
  return get().prepare_solvent(slvmax, tagpt, numsite, mol_begin_index, sitepos, invcl) ? 0 : 1;
}

// For the tests: -1 = as suits the execution space, 0 = the solute
// slots one by one, 1 = many at a time.
void ermod_recp_set_solute_grids_together(int mode) { solute_grids_mode() = mode; }

void ermod_recp_prepare_solute_soln(int maxdst, const int* sltlist, const int* numsite,
                                    const int* mol_begin_index, const real_t* sitepos,
                                    const real_t* invcl, int numatm,
                                    const int* mol_begin_index_dev, const real_t* charge_dev) {
  get().prepare_solute(maxdst, sltlist, 0, numsite, mol_begin_index, sitepos, invcl, numatm,
                       mol_begin_index_dev, charge_dev);
}

void ermod_recp_prepare_solute_refs(int tagslt, int maxdst, const int* numsite,
                                    const int* mol_begin_index, const real_t* sitepos,
                                    const real_t* invcl, int numatm,
                                    const int* mol_begin_index_dev, const real_t* charge_dev) {
  get().prepare_solute(maxdst, nullptr, tagslt, numsite, mol_begin_index, sitepos, invcl, numatm,
                       mol_begin_index_dev, charge_dev);
}

// Reciprocal self-energy of solute configuration cnt (1-based).
real_t ermod_recp_self_energy(int cnt) { return get().self_energy(cnt); }

// Returns 0, or 1 if a solvent molecule has no spline data.
int ermod_recp_energy_soln(int maxdst, int slvmax, int numatm, const int* tagpt,
                           const int* sltlist_dev, const int* tagpt_dev,
                           const int* mol_begin_index_dev, const int* numsite_dev,
                           const real_t* charge_dev, real_t* uvengy_dev) {
  return get().energy(maxdst, slvmax, numatm, tagpt, sltlist_dev, tagpt_dev, mol_begin_index_dev,
                      numsite_dev, charge_dev, uvengy_dev)
             ? 0
             : 1;
}

int ermod_recp_energy_refs(int maxdst, int slvmax, int numatm, const int* mol_begin_index_dev,
                           const int* numsite_dev, const real_t* charge_dev,
                           real_t* uvengy_dev) {
  return get().energy(maxdst, slvmax, numatm, nullptr, nullptr, nullptr, mol_begin_index_dev,
                      numsite_dev, charge_dev, uvengy_dev)
             ? 0
             : 1;
}

}  // extern "C"
