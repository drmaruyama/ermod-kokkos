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

// Real-space interaction energy of one pair of sites: minimum image,
// Lennard-Jones with the four switching schemes, and screened Coulomb.
//
// In realcal.F90 this arithmetic was written out once in each of
// realcal_soln, realcal_refs, realcal_bare and realcal_bare_refs. Here
// it exists once and every kernel calls it.
//
// The order of the floating-point operations follows the Fortran source
// expression by expression, so that results stay comparable with the
// Fortran version down to rounding.

#ifndef ERMOD_PAIR_ENERGY_HPP
#define ERMOD_PAIR_ENERGY_HPP

#include "ermod_kokkos.hpp"
#include "pair_params.hpp"  // ermod::PairParams, LJSWT_* (host/)

namespace ermod {

struct PairEnergy {
  real_t lj;  // Lennard-Jones part
  real_t cl;  // Coulomb part
};

// Energy of the pair separated by (x1, x2, x3) before the minimum-image
// correction. ljeps and ljsgm2 are the entries of ljene_mat and
// ljlensq_mat for the two site types; qq is the product of the charges.
KOKKOS_INLINE_FUNCTION PairEnergy pair_energy(const PairParams& p, real_t x1,
                                              real_t x2, real_t x3,
                                              const real_t ljeps,
                                              const real_t ljsgm2,
                                              const real_t qq) {
  const real_t one = 1, two = 2, three = 3, four = 4;

  if (p.periodic != 0) {
    if (p.is_cuboid != 0) {
      x1 = p.half_cell[0] - Kokkos::abs(p.half_cell[0] - Kokkos::abs(x1));
      x2 = p.half_cell[1] - Kokkos::abs(p.half_cell[1] - Kokkos::abs(x2));
      x3 = p.half_cell[2] - Kokkos::abs(p.half_cell[2] - Kokkos::abs(x3));
    } else {
      // cell_normal is upper triangular, so the components can be
      // reduced one cell vector at a time, last vector first. Each
      // shift is taken from the component before that step changes it.
      real_t sh = Kokkos::round(x3 * p.invcell_normal[2]);
      x1 = x1 - p.cell_normal[6] * sh;
      x2 = x2 - p.cell_normal[7] * sh;
      x3 = x3 - p.cell_normal[8] * sh;
      sh = Kokkos::round(x2 * p.invcell_normal[1]);
      x1 = x1 - p.cell_normal[3] * sh;
      x2 = x2 - p.cell_normal[4] * sh;
      x3 = x3 - p.cell_normal[5] * sh;
      sh = Kokkos::round(x1 * p.invcell_normal[0]);
      x1 = x1 - p.cell_normal[0] * sh;
      x2 = x2 - p.cell_normal[1] * sh;
      x3 = x3 - p.cell_normal[2] * sh;
    }
  }

  const real_t dis2 = x1 * x1 + x2 * x2 + x3 * x3;
  const real_t rst = Kokkos::sqrt(dis2);

  PairEnergy e;

  if (rst > p.upljcut) {
    e.lj = 0;
  } else {
    const real_t invr2 = ljsgm2 / dis2;
    const real_t invr6 = invr2 * invr2 * invr2;
    if (p.ljswitch == LJSWT_POT_CHM || p.ljswitch == LJSWT_POT_GMX) {
      e.lj = four * ljeps * invr6 * (invr6 - one);
      if (rst > p.lwljcut) {
        real_t swth;
        if (p.ljswitch == LJSWT_POT_CHM) {
          const real_t lwljcut2 = p.lwljcut * p.lwljcut;
          const real_t upljcut2 = p.upljcut * p.upljcut;
          const real_t d = dis2 - upljcut2;
          const real_t w = upljcut2 - lwljcut2;
          swth = (two * dis2 + upljcut2 - three * lwljcut2) * (d * d) /
                 (w * w * w);
        } else {
          const real_t swfac = (rst - p.lwljcut) / (p.upljcut - p.lwljcut);
          const real_t sw2 = swfac * swfac;
          swth = one - real_t(10) * (sw2 * swfac) + real_t(15) * (sw2 * sw2) -
                 real_t(6) * (sw2 * sw2 * swfac);
        }
        e.lj = swth * e.lj;
      }
    } else if (p.ljswitch == LJSWT_FRC_CHM) {
      const real_t ljsgm6 = ljsgm2 * ljsgm2 * ljsgm2;
      real_t vdwa, vdwb;
      if (rst <= p.lwljcut) {
        vdwa = invr6 * invr6 - ljsgm6 * ljsgm6 / (p.lwljcut6 * p.upljcut6);
        vdwb = invr6 - ljsgm6 / (p.lwljcut3 * p.upljcut3);
      } else {
        const real_t invr3 = Kokkos::sqrt(invr6);
        const real_t ljsgm3 = Kokkos::sqrt(ljsgm6);
        const real_t a = invr6 - ljsgm6 / p.upljcut6;
        const real_t b = invr3 - ljsgm3 / p.upljcut3;
        vdwa = p.upljcut6 / (p.upljcut6 - p.lwljcut6) * (a * a);
        vdwb = p.upljcut3 / (p.upljcut3 - p.lwljcut3) * (b * b);
      }
      e.lj = four * ljeps * (vdwa - vdwb);
    } else {  // LJSWT_FRC_GMX; other values are rejected before the kernel
      const real_t ljsgm6 = ljsgm2 * ljsgm2 * ljsgm2;
      real_t vdwa, vdwb;
      if (rst <= p.lwljcut) {
        vdwa = invr6 * invr6 - ljsgm6 * ljsgm6 * p.repC;
        vdwb = invr6 - ljsgm6 * p.attC;
      } else {
        const real_t swfac = rst - p.lwljcut;
        const real_t sw2 = swfac * swfac;
        const real_t sw3 = sw2 * swfac;
        const real_t sw4 = sw2 * sw2;
        vdwa = invr6 * invr6 -
               ljsgm6 * ljsgm6 * (p.repA * sw3 + p.repB * sw4 + p.repC);
        vdwb = invr6 - ljsgm6 * (p.attA * sw3 + p.attB * sw4 + p.attC);
      }
      e.lj = four * ljeps * (vdwa - vdwb);
    }
  }

  if (rst >= p.reelcut) {
    e.cl = 0;
  } else {
    e.cl = qq * (one - Kokkos::erf(p.screen * rst)) / rst;
  }
  return e;
}

}  // namespace ermod

#endif  // ERMOD_PAIR_ENERGY_HPP
