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

#include "ene_param.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include "literal.hpp"
#include "namelist.hpp"

namespace ermod {

namespace {

void set_string(char (&dst)[8], const char* s) {
  std::memset(dst, ' ', sizeof(dst));
  std::memcpy(dst, s, std::min(std::strlen(s), sizeof(dst)));
}

bool string_is(const char (&s)[8], const char* what) {
  char padded[8];
  set_string(padded, what);
  return std::memcmp(s, padded, sizeof(padded)) == 0;
}

Namelist ene_param_group(EneParam& p) {
  Namelist nml("ene_param");
  nml.add("iseed", &p.iseed);
  nml.add("skpcnf", &p.skpcnf);
  nml.add("corrcal", &p.corrcal);
  nml.add("selfcal", &p.selfcal);
  nml.add("slttype", &p.slttype);
  nml.add("wgtslf", &p.wgtslf);
  nml.add("wgtsys", &p.wgtsys);
  nml.add("wgtins", &p.wgtins);
  nml.add("boxshp", &p.boxshp);
  nml.add("estype", &p.estype);
  nml.add("sltspec", &p.sltspec);
  nml.add("hostspec", p.hostspec, max_for_spec);
  nml.add("refspec", p.refspec, max_for_spec);
  nml.add("lwreg", &p.lwreg);
  nml.add("upreg", &p.upreg);
  nml.add("lwstr", &p.lwstr);
  nml.add("upstr", &p.upstr);
  nml.add("insposition", &p.insposition);
  nml.add("insorient", &p.insorient);
  nml.add("insstructure", &p.insstructure);
  nml.add("sltpick", &p.sltpick);
  nml.add("refpick", &p.refpick);
  nml.add("inscnd", &p.inscnd);
  nml.add("inscfg", &p.inscfg);
  nml.add("ljformat", &p.ljformat);
  nml.add("ljswitch", &p.ljswitch);
  nml.add("inptemp", &p.inptemp);
  nml.add("temp", &p.temp);
  nml.add("engdiv", &p.engdiv);
  nml.add("maxins", &p.maxins);
  nml.add("intprm", &p.intprm);
  nml.add("elecut", &p.elecut);
  nml.add("lwljcut", &p.lwljcut);
  nml.add("upljcut", &p.upljcut);
  nml.add("cmbrule", &p.cmbrule);
  nml.add("cltype", &p.cltype);
  nml.add("screen", &p.screen);
  nml.add("ewtoler", &p.ewtoler);
  nml.add("splodr", &p.splodr);
  nml.add_string("scrtype", p.scrtype, 8);
  nml.add("ew1max", &p.ew1max);
  nml.add("ew2max", &p.ew2max);
  nml.add("ew3max", &p.ew3max);
  nml.add("ms1max", &p.ms1max);
  nml.add("ms2max", &p.ms2max);
  nml.add("ms3max", &p.ms3max);
  nml.add("ermax_limit", &p.ermax_limit);
  nml.add_logical("force_calculation", &p.force_calculation);
  nml.add_logical("zero_solute_charge", &p.zero_solute_charge);
  return nml;
}

// The body of iniparam, in the order of the Fortran routine: the order
// decides which default a setting falls back to and which problem is
// reported first.
ParamStatus init_checked(const std::string& text, EneParam& p) {
  using S = ParamStatus;
  const real_t tiny = ERMOD_WP(1.0e-20);

  p = EneParam{};
  std::memset(p.scrtype, ' ', sizeof(p.scrtype));

  // ---- defaults that do not depend on the input
  p.intprm = 1;  // trajectory reading
  p.boxshp = SYS_PERIODIC;
  p.estype = ES_NPT;  // constant pressure
  p.cltype = EL_PME;
  p.ms1max = 64;
  p.inptemp = static_cast<double>(300.0f);  // Kelvin
  p.engdiv = 1;                             // number of divisions
  p.elecut = from_single(12.0f);
  p.screen = from_single(0.0f);
  p.ewtoler = from_single(1.0e-5f);
  p.splodr = 6;
  set_string(p.scrtype, "relative");
  p.upljcut = p.elecut;
  p.lwljcut = p.upljcut - from_single(2.0f);

  p.sltpick = 0;  // deprecated
  p.refpick = 0;
  p.inscnd = 0;
  p.inscfg = 0;

  p.insposition = INSPOS_RANDOM;
  p.insorient = INSROT_RANDOM;
  p.insstructure = INSSTR_NOREJECT;

  p.ermax_limit = 15000;     // maximum size of the distribution functions
  p.force_calculation = 0;   // the program stops when there is a warning
  p.zero_solute_charge = 0;

  // ---- first reading: only to learn what the defaults below depend
  // on (slttype, cltype, the grid size, the deprecated settings)
  if (!read_ene_param(text, p)) throw NamelistError("namelist group &ene_param not found");

  // ---- defaults that depend on those
  p.skpcnf = 1;  // no skip for trajectory reading
  p.wgtslf = NO;
  p.wgtsys = NO;
  p.wgtins = NO;
  p.selfcal = NO;  // no construction of self-energy distribution

  switch (p.slttype) {
    case SLT_SOLN:
      p.corrcal = NO;  // no calculation of correlation matrix
      break;
    case SLT_REFS_RIGID:
    case SLT_REFS_FLEX:
      p.corrcal = YES;
      if (p.cltype == EL_EWALD || p.cltype == EL_PME || p.cltype == EL_PPPM) p.wgtslf = YES;
      break;
    default:
      return S::unknown_slttype;
  }

  p.sltspec = 1;
  for (int& h : p.hostspec) h = 0;
  for (int& r : p.refspec) r = 0;

  p.ljformat = LJFMT_EPS_Rminh;
  p.ljswitch = LJSWT_POT_CHM;

  // 1 in a solution system, where it is not used; otherwise the default
  // number of particle insertions
  p.maxins = (p.slttype == SLT_SOLN) ? 1 : 1000;

  // unphysical on purpose: the run stops if they are used without
  // having been set
  p.lwreg = from_single(-1.0f);
  p.upreg = p.lwreg - from_single(1.0f);
  p.lwstr = from_single(-1.0f);
  p.upstr = p.lwstr - from_single(1.0f);

  if (p.intprm != 0) {
    p.cmbrule = LJCMB_ARITH;  // arithmetic mean of LJ sigma
    p.ew2max = p.ew1max;
    p.ew3max = p.ew1max;
    p.ms2max = p.ms1max;
    p.ms3max = p.ms1max;
  }

  if (p.sltpick > 0) p.sltspec = p.sltpick;     // deprecated
  if (p.refpick > 0) p.refspec[0] = p.refpick;  // deprecated

  switch (p.inscnd) {  // deprecated
    case 0: p.insposition = INSPOS_RANDOM; break;
    case 1: p.insposition = INSPOS_SPHERE; break;
    case 2: p.insposition = INSPOS_SLAB_SYMMETRIC; break;  // symmetric bilayer
    case 3: p.insposition = INSPOS_RMSD; break;            // reference
    default: return S::unknown_inscnd;
  }

  switch (p.inscfg) {  // deprecated
    case 0: p.insorient = INSROT_RANDOM; break;    // only the intramolecular configuration is from the file
    case 1: p.insorient = INSROT_NOCHANGE; break;  // orientation fixed, position random
    case 2:                                        // position and orientation both fixed
      p.insorient = INSROT_NOCHANGE;
      p.insposition = INSPOS_NOCHANGE;
      break;
    default: return S::unknown_inscfg;
  }

  // ---- second reading: what the input sets explicitly
  read_ene_param(text, p);

  // random seed
  if (p.iseed == 0) {
    std::random_device device;
    const double real_seed = std::uniform_real_distribution<double>(0.0, 1.0)(device);
    p.iseed = 100000 + static_cast<int>(899999 * real_seed);
  }

  // temperature in kcal/mol; the two constants are single precision in
  // the Fortran source
  p.temp = p.inptemp * static_cast<double>(8.314510e-3f) / static_cast<double>(4.184f);

  // screening parameter of Ewald, PME and PPPM
  if (p.cltype == EL_EWALD || p.cltype == EL_PME || p.cltype == EL_PPPM) {
    if (p.screen <= tiny) {
      if (p.ewtoler <= tiny) return S::set_ewa;
      p.screen = getscrn(p.ewtoler, p.elecut, string_is(p.scrtype, "distance"));
    }
  }

  switch (p.cltype) {
    case EL_COULOMB: break;
    case EL_EWALD: return S::set_prs;  // not available in the current version
    case EL_PME:
    case EL_PPPM:
      if (p.ms1max * p.ms2max * p.ms3max == 0) return S::set_ewa;
      break;
    default: return S::unknown_cltype;
  }

  if (p.ljformat < LJFMT_EPS_cal_SGM_nm || p.ljformat > LJFMT_TABLE) return S::unknown_ljformat;
  if (p.ljswitch < LJSWT_POT_CHM || p.ljswitch > LJSWT_FRC_GMX) return S::unknown_ljswitch;

  switch (p.slttype) {
    case SLT_SOLN:
      p.maxins = 1;  // not used in calculation of solution
      break;
    case SLT_REFS_RIGID:
      if (p.maxins < 1) return S::set_ins;
      // more than one insertion makes no sense if the coordinates of a
      // rigid solute are used as they are
      if (p.insposition == INSPOS_NOCHANGE && p.insorient == INSROT_NOCHANGE && p.maxins != 1)
        return S::set_ins;
      break;
    case SLT_REFS_FLEX:
      if (p.maxins < 1) return S::set_ins;
      break;
    default:
      return S::unknown_slttype;
  }

  // non-periodic system
  if (p.boxshp == SYS_NONPERIODIC) {
    if (p.estype == ES_NPT || p.cltype != EL_COULOMB) return S::set_prs;
  }

  // structure-dependent weight of the inserted solute
  if (p.wgtins == YES) {
    if (p.slttype != SLT_REFS_FLEX) return S::set_ins;
  }

  // origin of the insertion, and the region it is restricted to
  const real_t zero = from_single(0.0f);
  switch (p.insposition) {
    case INSPOS_RANDOM:
      p.insorigin = INSORG_ORIGIN;
      break;
    case INSPOS_NOCHANGE:  // fixed configuration
      p.insorigin = INSORG_NOCHANGE;
      break;
    case INSPOS_SPHERE:
      p.insorigin = INSORG_AGGCEN;
      if (p.lwreg < zero || p.upreg < zero || p.lwreg > p.upreg) return S::set_reg;
      break;
    case INSPOS_SLAB_GENERIC:
    case INSPOS_SLAB_SYMMETRIC:
      p.insorigin = INSORG_AGGCEN;
      if (p.lwreg > p.upreg) return S::set_reg;
      if (p.insposition == INSPOS_SLAB_SYMMETRIC) {  // symmetric bilayer
        if (p.lwreg < zero || p.upreg < zero) return S::set_reg;
      }
      break;
    case INSPOS_RMSD:
    case INSPOS_GAUSS:  // comparison to reference
      p.insorigin = INSORG_REFSTR;
      if (p.lwreg < zero || p.upreg < zero || p.lwreg > p.upreg) return S::set_reg;
      break;
    default:
      return S::unknown_insposition;
  }

  switch (p.insorigin) {
    case INSORG_ORIGIN:
      if (p.insposition != INSPOS_RANDOM) return S::set_bug;
      break;
    case INSORG_NOCHANGE:
      if (p.insposition != INSPOS_NOCHANGE) return S::set_bug;
      break;
    case INSORG_AGGCEN:
      if (p.insposition != INSPOS_SPHERE && p.insposition != INSPOS_SLAB_GENERIC &&
          p.insposition != INSPOS_SLAB_SYMMETRIC)
        return S::set_bug;
      break;
    case INSORG_REFSTR:
      if (p.insposition != INSPOS_RMSD && p.insposition != INSPOS_GAUSS) return S::set_bug;
      break;
    default:
      return S::unknown_insorigin;
  }

  if (p.insorient != INSROT_RANDOM && p.insorient != INSROT_NOCHANGE) return S::unknown_insorient;

  switch (p.insstructure) {
    case INSSTR_NOREJECT:  // no rejection of solute structure
      break;
    case INSSTR_RMSD:  // rejection by RMSD
      if (p.lwstr < zero || p.upstr < zero || p.lwstr > p.upstr) return S::set_str;
      if (p.slttype == SLT_REFS_RIGID) return S::set_slt;
      break;
    default:
      return S::unknown_insstructure;
  }

  return S::ok;
}

}  // namespace

bool read_ene_param(const std::string& text, EneParam& p) { return ene_param_group(p).read(text); }

real_t getscrn(const real_t ewtoler, const real_t elecut, const bool by_distance) {
  const real_t error = ERMOD_WP(1.0e-15);
  real_t factor = error + real_t(1), ewasml = 0, ewalrg = ERMOD_WP(1.0e3), scrfac = 0;
  // bisection
  while (factor > error) {
    scrfac = (ewasml + ewalrg) / real_t(2);
    // Stop when rounding leaves no representable midpoint: every
    // further step would repeat this one. In single precision that is
    // the usual case, as the tolerance on erfc is below the spacing of
    // the numbers. (As in ERmod since its commit 64c3e604; before it,
    // the loop did not end there.)
    if (scrfac == ewasml || scrfac == ewalrg) break;
    factor = std::erfc(scrfac * elecut);
    if (by_distance) factor = factor / elecut;
    if (factor > ewtoler) {
      ewasml = scrfac;
    } else {
      ewalrg = scrfac;
    }
    factor = std::abs(factor - ewtoler);
  }
  return scrfac;
}

ParamStatus init_ene_param(const std::string& text, EneParam& p, std::string& message) {
  message.clear();
  try {
    return init_checked(text, p);
  } catch (const NamelistError& e) {
    message = e.what();
    return ParamStatus::bad_input;
  }
}

ParamStatus load_ene_param(const char* path, EneParam& p, std::string& message) {
  std::ifstream in(path);
  if (!in) {
    message.clear();
    return ParamStatus::no_file;
  }
  std::ostringstream text;
  text << in.rdbuf();
  return init_ene_param(text.str(), p, message);
}

}  // namespace ermod
