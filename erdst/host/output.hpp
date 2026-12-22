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

// The output files of erdst: the energy distribution functions
// (engsln / engref), the correlation matrix (corsln / corref), the
// distribution of the self-energy (slfeng), the block averages
// (aveuv.tt, weight_soln / weight_refs), the range of the energies
// (uvrange.tt), and the files written as the run proceeds (flcuv.tt,
// progress.tt). C++ version of the writing in engproc::engstore and
// engconst; the text is what the Fortran formats produce.

#ifndef ERMOD_HOST_OUTPUT_HPP
#define ERMOD_HOST_OUTPUT_HPP

#include <cstdio>
#include <string>

#include "ene_param.hpp"
#include "energy_mesh.hpp"
#include "real.hpp"

namespace ermod {

// What a bin of the energy coordinate stands for.
struct BinInfo {
  double left = 0;      // lower edge
  double middle = 0;    // representative energy
  double invwidth = 0;  // 1 / width; 0 for a bin that is open at the top
  int species = 0;      // solvent species, 1-based
};

// Bin iduv (1-based, over all species). Returns false if there is no
// such bin (the Fortran routine halts with 'eng_ecd').
bool representative_bin_info(const EnergyMesh& mesh, int iduv, BinInfo& info);

// Representative energy of bin iduv of the self-energy, in single
// precision as the Fortran function returns it.
bool representative_bin_selfenergy(const EnergyMesh& mesh, int iduv, float& engcoord);

// Suffix of the files of block "division": ".tt" when the run is not
// divided into blocks, otherwise ".01", ".02", ...
std::string division_suffix(int engdiv, int division);

// The files of one block, into directory dir; each returns false if
// its file cannot be written.
//   engsln / engref : distribution of the solute-solvent energy, edens (ermax)
//   corsln / corref : correlation matrix, ecorr (ermax, ermax)
//   slfeng          : distribution of the self-energy, eself (esmax)
bool write_energy_distribution(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                               int division, const double* edens);
bool write_correlation(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                       int division, const double* ecorr);
bool write_self_distribution(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                             int division, const double* eself);

// The files written once, after the last block: aveuv.tt (solution
// system only), weight_soln / weight_refs, uvrange.tt.
//   aveuv (engdiv, numslv; not read for a reference solvent),
//   avediv (engdiv, 2), minuv and maxuv (0 .. numslv)
bool write_summary(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                   const real_t* aveuv, const double* avediv, const real_t* minuv,
                   const real_t* maxuv);

// flcuv.tt (solution system) or progress.tt (reference solvent), one
// line per configuration as the run proceeds.
class ProgressFile {
 public:
  ~ProgressFile() { close(); }
  // The file must not exist yet. Returns false if it cannot be created.
  bool open(const std::string& dir, const EneParam& p);
  // Solution system: the solute-solvent energy of solute molecule
  // cntdst with each solvent species, for the configuration "step".
  void write_energies(int maxdst, int cntdst, int step, int numslv, const real_t* flceng);
  // Reference solvent: the configurations done.
  void write_steps(int n, const int* steps);
  void flush();
  void close();

 private:
  std::FILE* file_ = nullptr;
};

}  // namespace ermod

#endif  // ERMOD_HOST_OUTPUT_HPP
