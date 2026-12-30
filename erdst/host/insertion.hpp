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

// Test-particle insertion of the solute: where its centre goes, how it
// is turned, and whether the result is accepted; and the reference
// structure (RefInfo) that some kinds of insertion are tied to. C++
// version of the geometry of the Fortran module ptinsrt
// (insertion.F90); the floating-point operations follow the Fortran
// source one by one, so that the same seed places the solute at the
// same coordinates.
//
// Sites and molecules are numbered from 1, as in the arrays of
// Topology. The coordinates of the cnt-th insertion of the solute
// follow those of the first one, (cnt - 1) * (number of sites) later.

#ifndef ERMOD_HOST_INSERTION_HPP
#define ERMOD_HOST_INSERTION_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "ene_param.hpp"
#include "randgen.hpp"
#include "real.hpp"
#include "topology.hpp"

namespace ermod {

// Structure the insertion refers to, from the PDB file RefInfo: the
// sites of the species named by refspec ("host") and of the solute.
struct RefStructure {
  int host_natom = 0, slt_natom = 0;
  std::vector<int> host_specatm, slt_specatm;    // sites in the system
  std::vector<real_t> host_crd, slt_crd;         // (3, natom)
  std::vector<real_t> host_weight, slt_weight;   // weights of the fit
};

// The first group are the stop statements of the Fortran routines, the
// second their calls of halt_with_error with the code of that name,
// the third the failures of the fitting routines.
enum class InsertStatus : int {
  ok = 0,
  unknown_insorigin = 1,
  unknown_insposition = 2,
  unknown_insorient = 3,
  bad_refinfo = 4,  // RefInfo cannot be read; see message
  ins_geo = 201,
  ins_bug = 202,
  ins_ref = 203,
  ins_str = 204,
  zero_mass = 301,
  fit_not_converged = 302
};

// Reads the reference structure for solute molecule sltmol from file
// path. On bad_refinfo, message says what is wrong.
InsertStatus load_refstructure(const std::string& path, const EneParam& p, const Topology& t,
                               int sltmol, RefStructure& ref, std::string& message);

// Centre of mass of the species named by hostspec (the aggregate that
// some kinds of insertion are placed relative to).
void com_aggregate(const EneParam& p, const Topology& t, const real_t* sitepos, real_t center[3]);

class Insertion {
 public:
  // insml : the molecule to insert (the last one of the system)
  // The settings, the topology and the reference structure must
  // outlive this object.
  Insertion(const EneParam& p, const Topology& t, const RefStructure& ref, int insml)
      : p_(p), t_(t), ref_(ref), insml_(insml) {}

  // Starts the random numbers; process rank of a parallel run takes
  // the rank-th of the non-overlapping sequences.
  void seed(std::int64_t seed_value, int rank);

  // uniform in [0, 1), and normal N(0, 1)
  real_t urand();
  real_t nrand();

  // Places insertion cnt of the solute: structure bfcoord (3, sites of
  // the solute) into sitepos, moved and turned as the settings say,
  // until the configuration is accepted. weight is the statistical
  // weight of the insertion, updated where the placement is biased.
  //   cell (3, 3) : cell vectors as columns;  celllen (3) : their lengths
  //   announce : print the parameters of the Gaussian placement when
  //              they are set up (the first process of a parallel run)
  InsertStatus place(int cnt, const real_t* bfcoord, real_t* sitepos, const real_t* cell,
                     const real_t* celllen, real_t& weight, bool announce);

  // Says that the coordinates of the solvent in sitepos are those of
  // another configuration than at the last call of place. From this
  // call on the centre of mass of the aggregate (insorigin: the origin
  // of the insertion at an aggregate) is worked out once for the
  // placements that follow and kept until the next call. Without any
  // call it is worked out for every placement. The values are the
  // same: the insertions only write the sites of the solute, and where
  // the solute is of a species of the aggregate nothing is kept.
  void begin_configuration() {
    aggregate_kept_ = true;
    aggregate_ready_ = false;
  }

 private:
  InsertStatus set_solute_origin(int cnt, const real_t* bfcoord, real_t* sitepos);
  InsertStatus set_shift_com(int cnt, real_t* sitepos, const real_t* cell, const real_t* celllen,
                             real_t& weight, bool announce);
  InsertStatus apply_orientation(int cnt, real_t* sitepos);
  InsertStatus check_solute_configuration(const real_t* sitepos, bool& out_of_range) const;
  void set_solute_com(int cnt, real_t* sitepos, const real_t com[3]) const;
  void shift_solute_com(int cnt, real_t* sitepos, const real_t com[3]) const;
  void reffit(const real_t* bfcoord, real_t* sitepos);
  void aggregate_center(const real_t* sitepos, real_t center[3]);
  void uniform_gauss_mixture(const real_t* cell, const real_t* celllen, real_t com[3],
                             real_t& weight, bool announce);

  // sites of the solute, and its mass and coordinates for insertion cnt
  int nsite() const { return t_.numsite[insml_ - 1]; }
  const real_t* mass() const { return &t_.sitemass[t_.mol_begin_index[insml_ - 1] - 1]; }
  real_t* solute(real_t* sitepos, const int cnt) const {
    return sitepos + 3 * static_cast<std::ptrdiff_t>(t_.mol_begin_index[insml_ - 1] - 1 + (cnt - 1) * nsite());
  }

  const EneParam& p_;
  const Topology& t_;
  const RefStructure& ref_;
  int insml_;
  Xoshiro256ss rng_;

  // the centre of mass of the aggregate for the configuration at hand
  // (begin_configuration)
  bool aggregate_kept_ = false, aggregate_ready_ = false;
  real_t aggregate_com_[3] = {0, 0, 0};

  std::vector<real_t> refslt_bestfit_;  // reference of the solute, fitted to the current host

  // Gaussian placement: set up on first use, and alternating between
  // its two distributions from one call to the next
  bool gauss_ready_ = false, use_uniform_ = false;
  real_t l_of_sigma_[3] = {0, 0, 0}, z0_ = 0, z1_ = 0;
};

}  // namespace ermod

#endif  // ERMOD_HOST_INSERTION_HPP
