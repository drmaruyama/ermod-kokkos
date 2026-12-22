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

// The settings of a run: namelist group &ene_param of parameters_er,
// with its defaults and consistency checks. C++ version of
// setconf::iniparam.

#ifndef ERMOD_HOST_ENE_PARAM_HPP
#define ERMOD_HOST_ENE_PARAM_HPP

#include <string>

#include "constants.hpp"
#include "real.hpp"

namespace ermod {

constexpr int max_for_spec = 100;  // maximum number of species

// The variables of &ene_param, under the names they have in
// parameters_er, and what is derived from them (temp, insorigin).
// Plain data.
struct EneParam {
  double inptemp;  // temperature in Kelvin
  double temp;     // ... in kcal/mol
  real_t lwreg, upreg, lwstr, upstr;
  real_t elecut, lwljcut, upljcut, screen, ewtoler;
  int iseed;
  int skpcnf, corrcal, selfcal;
  int slttype, wgtslf, wgtsys, wgtins, boxshp, estype;
  int sltspec, hostspec[max_for_spec], refspec[max_for_spec];
  int insorigin, insposition, insorient, insstructure;
  int sltpick, refpick, inscnd, inscfg;  // deprecated
  int ljformat, ljswitch;
  int engdiv, maxins;
  int intprm, cmbrule, cltype, splodr;
  int ew1max, ew2max, ew3max, ms1max, ms2max, ms3max;
  int ermax_limit;
  int force_calculation;   // logical
  int zero_solute_charge;  // logical
  char scrtype[8];         // blank padded
};

// Why the settings could not be established. The first group are the
// "stop" statements of the Fortran routine, the second its calls of
// halt_with_error with the code of the same name.
enum class ParamStatus : int {
  ok = 0,
  no_file = 1,
  unknown_intprm = 2,
  unknown_slttype = 3,
  unknown_inscnd = 4,
  unknown_inscfg = 5,
  unknown_cltype = 6,
  unknown_ljformat = 7,
  unknown_ljswitch = 8,
  unknown_insposition = 9,
  unknown_insorigin = 10,
  unknown_insorient = 11,
  unknown_insstructure = 12,
  bad_input = 13,  // parameters_er cannot be read as a namelist; see message
  set_ewa = 101,
  set_prs = 102,
  set_ins = 103,
  set_reg = 104,
  set_bug = 105,
  set_str = 106,
  set_slt = 107
};

// Settings from the text of parameters_er. On bad_input, message says
// what is wrong with the text.
ParamStatus init_ene_param(const std::string& text, EneParam& p, std::string& message);

// The same from the file.
ParamStatus load_ene_param(const char* path, EneParam& p, std::string& message);

// Only what the group &ene_param of text assigns; everything else in p
// is left as it is. Throws NamelistError; returns false if text has no
// such group.
bool read_ene_param(const std::string& text, EneParam& p);

// Ewald screening parameter for which the real-space term at the
// cutoff equals the tolerance: erfc(screen * elecut) = ewtoler, or
// erfc(screen * elecut) / elecut = ewtoler when by_distance is set.
real_t getscrn(real_t ewtoler, real_t elecut, bool by_distance);

}  // namespace ermod

#endif  // ERMOD_HOST_ENE_PARAM_HPP
