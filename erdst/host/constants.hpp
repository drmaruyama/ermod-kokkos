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

// Numeric codes of the settings; they are what parameters_er contains
// and must match the parameters of the same names in engmain.F90.

#ifndef ERMOD_HOST_CONSTANTS_HPP
#define ERMOD_HOST_CONSTANTS_HPP

namespace ermod {

enum : int { NO = 0, YES = 1 };
enum : int { SYS_NONPERIODIC = 0, SYS_PERIODIC = 1 };
enum : int { ES_NVT = 1, ES_NPT = 2 };
enum : int {
  LJFMT_EPS_cal_SGM_nm = 0,
  LJFMT_EPS_Rminh = 1,
  LJFMT_EPS_J_SGM_A = 2,
  LJFMT_A_C = 3,
  LJFMT_C12_C6 = 4,
  LJFMT_TABLE = 5
};
enum : int {
  LJSWT_POT_CHM = 0,  // potential switch, CHARMM form
  LJSWT_POT_GMX = 1,  // potential switch, GROMACS form
  LJSWT_FRC_CHM = 2,  // force switch, CHARMM form
  LJSWT_FRC_GMX = 3   // force switch, GROMACS form
};
enum : int { LJCMB_ARITH = 0, LJCMB_GEOM = 1 };
enum : int { EL_COULOMB = 0, EL_EWALD = 1, EL_PME = 2, EL_PPPM = 3 };
enum : int { SLT_SOLN = 1, SLT_REFS_RIGID = 2, SLT_REFS_FLEX = 3 };
enum : int { INSORG_ORIGIN = 0, INSORG_NOCHANGE = 1, INSORG_AGGCEN = 2, INSORG_REFSTR = 3 };
enum : int {
  INSPOS_RANDOM = 0,
  INSPOS_NOCHANGE = 1,
  INSPOS_SPHERE = 2,
  INSPOS_SLAB_GENERIC = 3,
  INSPOS_SLAB_SYMMETRIC = 4,
  INSPOS_RMSD = 5,
  INSPOS_GAUSS = 6
};
enum : int { INSROT_RANDOM = 0, INSROT_NOCHANGE = 1 };
enum : int { INSSTR_NOREJECT = 0, INSSTR_RMSD = 1 };

}  // namespace ermod

#endif  // ERMOD_HOST_CONSTANTS_HPP
