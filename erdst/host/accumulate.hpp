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

// What is done with the energies of one solute configuration: they are
// binned and added, with their statistical weight, to the histograms;
// and, before that, the small pieces around the energy calculation --
// the geometry of the cell, the correction for the net charge, and
// the test of whether a solute of the solution system lies in the
// region the analysis is restricted to. C++ version of
// engproc::update_histogram, volcorrect, residual_self_ene,
// get_inverted_cell and check_mol_configuration.

#ifndef ERMOD_HOST_ACCUMULATE_HPP
#define ERMOD_HOST_ACCUMULATE_HPP

#include <cstdint>

#include "ene_param.hpp"
#include "energy_mesh.hpp"
#include "insertion.hpp"
#include "real.hpp"
#include "topology.hpp"

namespace ermod {

// Volume, inverse (as rows the reciprocal vectors) and edge lengths of
// the cell whose vectors are the columns of cell (3, 3).
void cell_geometry(const real_t* cell, real_t* invcl, real_t* celllen, real_t& volume);

// Correction of the self-energy of molecule mol (1-based) for its net
// charge in Ewald-type electrostatics: zero for bare Coulomb.
real_t residual_self_energy(const EneParam& p, const Topology& t, int mol, real_t volume);

// Weight of a configuration at constant pressure: the volume and, with
// Ewald-type electrostatics, the factor for the net charge of the system.
void volcorrect(const EneParam& p, const Topology& t, real_t volume, real_t& weight);

// The sums that every configuration adds to.
struct Totals {
  double avslf;    // sum of the weights
  double engnorm;  // ... with the factor of the solute self-energy: the normalization
  double engsmpl;  // number of configurations
  double voffset;  // offset of the self-energy in that factor
  int voffset_initialized;  // logical
};

// Why a configuration could not be added. where_pti and where_engval
// of update_histogram say for which species and energy.
enum class AccumulateStatus : int {
  ok = 0,
  unknown_wgtslf = 1,
  eng_bug = 404,
  eng_min = 412,  // an energy below the mesh
  eng_sft = 413,  // solution system: an energy beyond the linear part
  eng_cns = 414,  // a solvent molecule without a solvent species
  eng_par = 415   // the kinds of molecules do not suit the type of the system
};

// Do the kinds of the molecules (solvent, solute, molecule to insert)
// suit the type of the system? Returns ok, eng_bug or eng_par.
AccumulateStatus check_sluvid(const EneParam& p, const Topology& t);

// The molecules that are in the trajectory -- all but the one to
// insert -- in order, 1-based, into list (nummol); returns how many.
int physical_molecules(const Topology& t, int* list);

// A number that tells two sets of n coordinates apart (equal sets give
// equal numbers), as utility::hash of ERmod does: rotate by seven bits
// and exclusive-or with the bits of each coordinate.
std::int64_t coordinate_hash(const real_t* x, int n);

// ---- a block of the trajectory: the sums are cleared before it and
// turned into averages after it.
//   edens (ermax), eself (esmax, with selfcal only), slnuv (numslv,
//   solution only) as in update_histogram

// Before a block. The offset of the self-energy is kept.
void clear_block(const EneParam& p, const EnergyMesh& mesh, double* edens, double* eself,
                 real_t* slnuv, Totals& totals);

// With several processes, each has its own offset of the self-energy.
// Brings the sums of this process (offset voffset_local; if it has not
// added any configuration, has_offset is false) to the common offset
// voffset. Returns the factor applied, which the correlation matrix
// needs as well.
double rescale_block(const EneParam& p, const EnergyMesh& mesh, double voffset_local,
                     bool has_offset, double voffset, double* edens, double* eself, real_t* slnuv,
                     double& engnorm);

// After block "division" (1-based): the histograms are divided by the
// normalization, and the averages of the block are stored:
//   aveuv  : (engdiv, numslv) average energy with each solvent species; solution only
//   avediv : (engdiv, 2) average weight, and the free-energy-like
//            average of the solute self-energy
// totals.avslf becomes the average of the weights.
void normalize_block(const EneParam& p, const EnergyMesh& mesh, int division, double* edens,
                     double* eself, const real_t* slnuv, real_t* aveuv, double* avediv,
                     Totals& totals);

// Adds one solute configuration.
//   uvengy0  : self-energy of the solute
//   uvengy   : (slvmax) energy with the molecules tagpt(1..slvmax);
//              tagslt, the solute itself, is skipped
//   insdst   : (ermax) work; on return the number of molecules per bin
//   flceng   : (numslv) on return the energy with each solvent species
//   slnuv    : (numslv) weighted sum of those, solution system only
//   minuv, maxuv : (0..numslv) range of the energies met
//   edens (ermax), eself (esmax; with selfcal only) : the histograms
//   engnmfc  : on return the weight of the configuration
//   top_pti, top_engval : species and energy of the first energy below
//              1000 that fell into the last bin of its species, or
//              top_pti = -1 (the caller warns once about it)
//   bins     : null, or (slvmax) the bin of every uvengy(k) where it is
//              already known (as iduv of getiduv), 0 where not; a
//              known bin must be the one getiduv would give, and never
//              the last bin of a species
//   counted  : null, or what going through the molecules would give
//              (see Counted); uvengy, tagpt and bins are then not
//              looked at
// The molecules of a solute configuration counted beforehand (on the
// device, ermod_energy_counts), every bin known and none of them the
// last of its species:
//   counts (ermax)   the number of molecules in each bin
//   sum (numslv)     the sum of the energies with each species, the
//                    molecules added in the order of their slots; or
//                    null where it is not used (the reference solvent:
//                    flceng is then left zero)
//   least, most (numslv)  the smallest and the largest energy of each
//                    species, or the largest and the smallest number
//                    there is if it has no molecule
struct Counted {
  const int* counts;
  const real_t* sum;
  const real_t* least;
  const real_t* most;
};

AccumulateStatus update_histogram(const EneParam& p, const Topology& t, const EnergyMesh& mesh,
                                  real_t stat_weight_system, real_t stat_weight_solute,
                                  real_t volume, real_t uvengy0, const real_t* uvengy, int slvmax,
                                  const int* tagpt, int tagslt, int* insdst, real_t* flceng,
                                  real_t* slnuv, real_t* minuv, real_t* maxuv, double* edens,
                                  double* eself, Totals& totals, double& engnmfc, int& where_pti,
                                  real_t& where_engval, int& top_pti, real_t& top_engval,
                                  const int* bins = nullptr, const Counted* counted = nullptr);

// Is solute molecule tagslt outside the region or the range of
// structures that the settings restrict the analysis to? The geometry
// follows that of the insertion (insertion.hpp).
//   invcl, celllen : from cell_geometry
// Returns ok, unknown_insposition, bad_refinfo for an unknown
// insstructure, ins_geo for a slab in a non-periodic system, ins_bug
// for a reference structure of the wrong size, or a failure of the fit.
InsertStatus check_mol_configuration(const EneParam& p, const Topology& t, const RefStructure& ref,
                                     int tagslt, const real_t* sitepos, const real_t* invcl,
                                     const real_t* celllen, bool& out_of_range);

}  // namespace ermod

#endif  // ERMOD_HOST_ACCUMULATE_HPP
