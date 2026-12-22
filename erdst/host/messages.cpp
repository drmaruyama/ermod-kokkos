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

#include "messages.hpp"

#include <string_view>

#include "constants.hpp"

namespace ermod {

bool host_code_is_optimized() {
  // GCC, Clang and the Intel compiler define __OPTIMIZE__ when they
  // optimize; with other compilers nothing is known
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__NVCOMPILER) && !defined(__PGI) && !defined(__OPTIMIZE__)
  return false;
#else
  return true;
#endif
}


namespace {

struct Entry {
  std::string_view code, text;
};

constexpr Entry errors[] = {
    {"eng_typ", " The number of solute types is incorrectly set"},
    {"eng_num", " The number of solute molecules is incorrectly set"},
    {"eng_ins", " The solute numbering is incorrect for insertion"},
    {"eng_par", " The input parameter is incorrectly set"},
    {"eng_siz", " The number of energy-coordinate meshes is too large"},
    {"eng_min", " The minimum of the energy coordinate is too high; the ecdmin parameter needs to be lower"},
    {"eng_sft", " The eccore parameter is too small; there should be no distribution at energy coordinate larger than eccore in the solution system"},
    {"eng_pcr", " The pecore parameter is incorrectly set"},
    {"eng_ecd", " The energy-coordinate system is inconsistent"},
    {"eng_per", " parameters_er file does not exist"},
    {"eng_eci", " EcdInfo file does not exist"},
    {"eng_ecm", " EcdMesh file does not exist"},
    {"eng_emf", " EcdMesh file has wrong format"},
    {"eng_cns", " Inconsistency is present in the engproc program"},
    {"eng_slb", " Slab condition can only used in periodic system"},
    {"eng_bug", " Bug in engproc.F90"},
    {"rcp_fst", " The first particle needs to be the solute"},
    {"rcp_cns", " Inconsistency is present in the recpcal program"},
    {"ins_set", " The solute specification is incorrectly set"},
    {"ins_siz", " Inconsistency is present in the setting of the size of bfcoord"},
    {"ins_geo", " The system geometry is incorrectly set"},
    {"ins_ref", " RefInfo file is missing"},
    {"ins_str", " Incorrect size for RefInfo file"},
    {"ins_bug", " Bug in insertion.F90"},
    {"set_slt", " The solute type is incorrectly set"},
    {"set_num", " The number of molecules or atoms is incorrectly set"},
    {"set_prs", " The system parameters are incorrectly set"},
    {"set_ins", " The insertion parameters are incorrectly set"},
    {"set_reg", " The lwreg and/or upreg parameter is incorrectly set"},
    {"set_str", " The lwstr and/or upstr parameter is incorrectly set"},
    {"set_ewa", " The Ewald parameters are incorrectly set"},
    {"set_trj", " Trajectory is shorter than specified in MDinfo"},
    {"set_pmt", " Permutation index file is invalid"},
    {"set_bug", " Bug in setconf.F90"},
    {"bst_zrw", " Division by zero due to inappropriate setting of mass or weight"},
};

constexpr Entry warnings[] = {
    {"mbin", " Warning: the maximum binning energy is too low for this species"},
    {"emax", " Warning: number of total bins in distribution function is too large (and will presumably require large memory)"},
    {"cell", " Warning: the simulation cell is not upper-triangular; rotating the coordinate system so that it is"},
    {"cel2", " Warning: a cell vector is tilted more than half of another axis; wrapping it back by an integer multiple of that axis"},
};

}  // namespace

std::string error_message(const std::string& code, const EneParam& p) {
  for (const Entry& e : errors)
    if (e.code == code) {
      std::string text(e.text);
      text += "\n";
      if (code == "eng_min" && p.slttype == SLT_REFS_FLEX)
        text += " If ecdmin seems unphysically negative, the solute structure in SltConf could be fragmented. "
                "If so, unwrap the trajectory for the isolated solute and link SltConf to the unwrapped trajectory\n";
      return text;
    }
  return " Unknown error code passed to halt_with_error: " + code + "\n";
}

std::string warning_message(const std::string& code, const EneParam& p, bool& stops) {
  std::string text;
  for (const Entry& e : warnings)
    if (e.code == code) {
      text = std::string(e.text) + "\n";
      break;
    }
  stops = (p.force_calculation == 0);
  if (stops)
    text += "The program aborts because there is a warning\n"
            "If you wish to force program running, specify 'force_calculation = .true.' in parameters_er, at &ene_param section.\n";
  return text;
}

}  // namespace ermod
