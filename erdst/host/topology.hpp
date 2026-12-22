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

// The molecules of the system and their force field: which molecule is
// of which species, the sites with their charges, masses and
// Lennard-Jones types, and the table of pair parameters. Built from
// MDinfo, SltInfo, MolPrm1, MolPrm2, ... and LJTable. C++ version of
// setconf::setparam and what it calls (OUT_MDinfo, check_param,
// getmass).

#ifndef ERMOD_HOST_TOPOLOGY_HPP
#define ERMOD_HOST_TOPOLOGY_HPP

#include <string>
#include <vector>

#include "ene_param.hpp"
#include "real.hpp"

namespace ermod {

// Molecule and site numbers stored in the arrays are 1-based, as the
// Fortran code and the kernels expect them.
struct Topology {
  int maxcnf = 0;      // number of configurations in the trajectory
  int numtype = 0;     // number of species, the inserted solute included
  int nummol = 0;      // number of molecules
  int numatm = 0;      // number of sites
  int numatm_ext = 0;  // ... with room for every insertion of the solute
  int ljtype_max = 0;  // number of LJ types
  int solute_sites = 0;  // sites of a solute molecule (second extent of bfcoord)
  bool solute_charge_is_zero = false;

  std::vector<int> moltype;          // (nummol) species of each molecule
  std::vector<int> numsite;          // (nummol) number of sites
  std::vector<int> sluvid;           // (nummol) PT_SOLVENT, or the kind of solute
  std::vector<int> mol_begin_index;  // (nummol + 1) first site of each molecule
  std::vector<int> belong_to;        // (numatm) molecule of each site
  std::vector<int> ljtype;           // (numatm) LJ type of each site
  std::vector<real_t> sitemass;      // (numatm)
  std::vector<real_t> charge;        // (numatm) in (kcal/mol Angstrom)^(1/2)
  std::vector<real_t> mol_charge;    // (nummol)
  std::vector<real_t> bfcoord;       // (3, solute_sites) structure of a rigid solute
  std::vector<real_t> ljlensq_mat;   // (ljtype_max, ljtype_max) sigma^2, by columns
  std::vector<real_t> ljene_mat;     // (ljtype_max, ljtype_max) epsilon, by columns
};

// The first group are conditions the Fortran routine stops on with a
// message of its own or leaves to the run-time library; the second its
// calls of halt_with_error with the code of the same name.
enum class SetupStatus : int {
  ok = 0,
  bad_file = 1,           // a file is missing or cannot be read; see message
  numatm_mismatch = 2,    // "something is wrong in setconf::setparam, numatm"
  incorrect_cmbrule = 3,  // "Incorrect cmbrule"
  set_num = 101,
  set_slt = 102,
  set_bug = 103,
  set_ins = 104
};

// Builds the topology from the files in directory dir ("" or "." for
// the current one) under the settings p. As in the Fortran routine,
// hostspec and refspec of p are cleared when the kind of insertion
// does not use them. On bad_file, message names the file and the line.
SetupStatus build_topology(const std::string& dir, EneParam& p, Topology& t, std::string& message);

// Mass of a site from its atom type, for molecule files without a mass
// column. mass is left as it is when the type is not recognized.
void getmass(real_t& mass, const std::string& atmtype);

}  // namespace ermod

#endif  // ERMOD_HOST_TOPOLOGY_HPP
