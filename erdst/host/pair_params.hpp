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

// Parameters of the real-space pair energy. Plain data, shared by the
// host code that fills it (realspace.cpp) and the kernels that read it
// (kokkos/pair_energy.hpp).

#ifndef ERMOD_HOST_PAIR_PARAMS_HPP
#define ERMOD_HOST_PAIR_PARAMS_HPP

#include "constants.hpp"  // SYS_*, LJSWT_*
#include "real.hpp"

namespace ermod {

// Everything the pair energy needs besides the two sites themselves.
struct PairParams {
  real_t upljcut;            // LJ cutoff (upper end of the switching range)
  real_t lwljcut;            // start of the LJ switching range
  real_t reelcut;            // real-space Coulomb cutoff
  real_t screen;             // Ewald screening parameter
  real_t half_cell[3];       // half of the box edges (cuboid cell)
  real_t cell_normal[9];     // cell vectors as columns, upper triangular
  real_t invcell_normal[3];  // 1 / diagonal of cell_normal
  real_t lwljcut3, upljcut3, lwljcut6, upljcut6;  // LJSWT_FRC_CHM
  real_t repA, repB, repC, attA, attB, attC;      // LJSWT_FRC_GMX
  int periodic;              // non-zero: periodic system
  int is_cuboid;             // non-zero: rectangular cell
  int ljswitch;              // one of LJSWT_*
};

}  // namespace ermod

#endif  // ERMOD_HOST_PAIR_PARAMS_HPP
