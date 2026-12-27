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

// Host-side arithmetic of the real-space part: the "normal" coordinate
// system (cell made upper triangular, sites wrapped into it), the
// parameters of the pair energy, and the intramolecular Ewald
// correction of the solute. C++ version of the host code of the
// Fortran module realcal; the floating-point operations follow the
// Fortran source one by one.
//
// 3x3 matrices are stored by columns as in Fortran: cell(a, b) is
// cell[(a - 1) + 3 * (b - 1)], and the columns are the cell vectors.

#ifndef ERMOD_HOST_REALSPACE_HPP
#define ERMOD_HOST_REALSPACE_HPP

#include <cstddef>
#include "pair_params.hpp"
#include "real.hpp"

namespace ermod {

// The cell in the normal coordinate system.
struct NormalCell {
  real_t cell[9] = {};      // upper triangular
  real_t invcell[3] = {};   // 1 / |diagonal|
  real_t cell_len[3] = {};  // |diagonal|
  bool is_cuboid = false;
};

// What normalize_periodic came across.
struct NormalizeReport {
  int rotated = 0;            // 1: the cell was not upper triangular and has been rotated
  int tilt_wrapped = 0;       // number of cell vectors wrapped back (0..3)
  bool cell_too_small = false;  // a cutoff exceeds half of a cell edge; nc and
                                // sitepos_normal are then incomplete
};

// Periodic system: brings the cell to upper triangular form, with no
// cell vector tilted by more than half of another axis, and writes the
// coordinates of the natom sites, wrapped into the cell, to
// sitepos_normal (3, natom). nc is set; what it held before does not
// matter.
NormalizeReport normalize_periodic(const real_t cell[9], int natom, const real_t* sitepos,
                                   real_t elecut, real_t upljcut, NormalCell& nc,
                                   real_t* sitepos_normal);

// Coefficients of the GROMACS force switch for r^(-pow).
void gmx_switching_force_params(int pow, real_t lwljcut, real_t upljcut, real_t& coeffA,
                                real_t& coeffB, real_t& coeffC);

// Parameters of the pair energy.
//   bare : bare 1/r Coulomb, i.e. no Ewald screening
PairParams make_pair_params(int boxshp, real_t elecut, real_t lwljcut, real_t upljcut,
                            real_t screen, int ljswitch, bool bare, const NormalCell& nc);

// For the tests: the last step of normalize_periodic, every site into
// the box of the cell lengths, site by site (normalize_periodic takes
// a few hundred sites at a time; the two agree to the last bit).
void wrap_sites_by_site(const NormalCell& nc, std::ptrdiff_t natom, real_t* pos);

// Ewald correction within one molecule of nsite sites: the self term
// of every site and the screened interaction of every pair of sites,
// both with a minus sign. charge (nsite) and pos (3, nsite, normal
// coordinates) are those of the molecule.
//
// In single precision the error function is ermod::erf_single
// (erf_single.hpp), or that of the C library when the environment
// variable ERMOD_LIBM_ERF is set; in double precision that of the C
// library.
real_t real_self_energy(const NormalCell& nc, real_t screen, int nsite, const real_t* charge,
                        const real_t* pos);

// For the tests: the same sum made pair by pair (real_self_energy
// makes it row by row of the pairs; the two agree to the last bit),
// and the choice of the error function: 0 ermod::erf_single, 1 the C
// library, negative as the environment says.
real_t real_self_energy_by_pairs(const NormalCell& nc, real_t screen, int nsite, const real_t* charge,
                                 const real_t* pos);
void real_self_energy_libm(int use);

}  // namespace ermod

#endif  // ERMOD_HOST_REALSPACE_HPP
