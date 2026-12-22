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

// The energy coordinate: which molecules are the solute, which solvent
// species each molecule counts as, and the mesh of the energy
// histograms (one stretch of bins per solvent species, and one for the
// self-energy of the solute), with the look-up of the bin of an energy.
// Built from the group &hist of parameters_er and, when asked for, from
// EcdInfo and EcdMesh. C++ version of the first part of
// engproc::enginit and of getiduv with its helpers.

#ifndef ERMOD_HOST_ENERGY_MESH_HPP
#define ERMOD_HOST_ENERGY_MESH_HPP

#include <string>
#include <vector>

#include "ene_param.hpp"
#include "real.hpp"
#include "topology.hpp"

namespace ermod {

// Species are numbered from 1 and "species 0" is the self-energy of
// the solute; bins are numbered from 1.
struct EnergyMesh {
  static constexpr int regions = 5;  // linearly graduated regions of a mesh

  int numslt = 0;            // number of solute molecules
  std::vector<int> sltlist;  // (numslt) the solute molecules
  int numslv = 0;            // number of solvent species
  std::vector<int> uvspec;   // (nummol) solvent species of each molecule, 0 for the solute
  std::vector<int> uvmax;    // (numslv) number of bins of each species
  std::vector<int> uvsoft;   // (numslv) ... of which in the linearly graduated part
  int esmax = 0;             // number of bins of the self-energy
  int ermax = 0;             // total number of bins of the solvent species
  std::vector<double> uvcrd;  // (ermax) lower edge of each bin, species after species
  std::vector<double> escrd;  // (esmax) the same for the self-energy

  // For a mesh made of regions: the bin at which each region starts
  // (0 .. regions + 1 for each of the species 0 .. numslv), and the
  // number of logarithmic bins beyond them.
  std::vector<int> region_idx;     // (regions + 2, numslv + 1)
  std::vector<int> region_pecore;  // (numslv + 1)
  bool regular = true;             // false once a mesh was read from EcdMesh
};

// The halt_with_error codes of the Fortran routine, and one condition
// that it leaves to the run-time library.
enum class MeshStatus : int {
  ok = 0,
  bad_input = 1,  // parameters_er, EcdInfo or EcdMesh cannot be read; see message
  eng_typ = 401,
  eng_num = 402,
  eng_ins = 403,
  eng_bug = 404,
  eng_per = 405,
  eng_eci = 406,
  eng_pcr = 407,
  eng_ecd = 408,
  eng_siz = 409,
  eng_ecm = 410,
  eng_emf = 411,
  eng_min = 412,
  eng_sft = 413
};

// Builds the energy coordinate from the files in directory dir.
MeshStatus build_energy_mesh(const std::string& dir, const EneParam& p, const Topology& t,
                             EnergyMesh& mesh, std::string& message);

// Smallest index i with coord(i) >= v among coord(1..n), minus one:
// the bin of v. 0 if v is below the mesh, n if it is above.
int binsearch(const double* coord, int n, real_t v);

// The same in one step for a mesh made of regions; ridx (0..6) are the
// bins at which the regions start.
int direct_bin_lookup(const double* coord, int n, real_t v, const int* ridx, bool has_pecore);

// Bin of energy engval for species pti (0: self-energy of the solute),
// counted over all species. Returns ok, eng_min (below the mesh),
// eng_sft (solution system: beyond the linearly graduated part) or
// eng_bug. top_bin is set when the energy falls into the last bin of
// its species.
MeshStatus getiduv(const EnergyMesh& mesh, int slttype, int pti, real_t engval, int& iduv,
                   bool& top_bin);

}  // namespace ermod

#endif  // ERMOD_HOST_ENERGY_MESH_HPP
