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

#include "output.hpp"

#include <cmath>
#include <cstdint>

#include "fortran_format.hpp"

namespace ermod {

namespace {

std::string in_dir(const std::string& dir, const std::string& file) {
  return (dir.empty() || dir == ".") ? file : dir + "/" + file;
}

bool soln(const EneParam& p) { return p.slttype == SLT_SOLN; }

bool put(std::FILE* file, const std::string& line) {
  return std::fputs(line.c_str(), file) >= 0 && std::fputc('\n', file) != EOF;
}

}  // namespace

bool representative_bin_info(const EnergyMesh& mesh, const int iduv, BinInfo& info) {
  // the species the bin belongs to
  int idmin = 0, cnt = 1;
  for (; cnt <= mesh.numslv; ++cnt) {
    const int idpt = idmin + mesh.uvmax[cnt - 1];
    if (iduv <= idpt) break;
    idmin = idpt;
  }
  if (cnt > mesh.numslv) return false;
  info.species = cnt;
  const int idsoft = mesh.uvsoft[cnt - 1], idmax = mesh.uvmax[cnt - 1];
  const int idpt = iduv - idmin;
  if (idpt < 1 || idpt > idmax) return false;

  const double here = mesh.uvcrd[iduv - 1];
  info.left = here;
  if (idpt == idmax) {
    // The last bin of a species has no upper edge.
    // NOTE: the Fortran source does this in the logarithmic part only;
    // for a species that ends with the linear part it takes the entry
    // after the last edge of the species as the upper edge, which is
    // the first edge of the next species or, for the last one, beyond
    // the end of the array.
    info.middle = here;
    info.invwidth = 0;
    return true;
  }
  const double next = mesh.uvcrd[iduv];
  info.middle = (idpt <= idsoft) ? (here + next) / 2.0  // linear graduation
                                 : std::sqrt(here * next);  // logarithmic graduation
  info.invwidth = 1.0 / (next - here);
  return true;
}

bool representative_bin_selfenergy(const EnergyMesh& mesh, const int iduv, float& engcoord) {
  if (iduv < 1 || iduv > mesh.esmax) return false;
  if (iduv < mesh.esmax) engcoord = static_cast<float>((mesh.escrd[iduv - 1] + mesh.escrd[iduv]) / 2.0);
  else engcoord = static_cast<float>(mesh.escrd[mesh.esmax - 1]);
  return true;
}

std::string division_suffix(const int engdiv, const int division) {
  if (engdiv == 1) return ".tt";
  const char digits[] = "0123456789";
  std::string s = ".";
  s.push_back(digits[(division / 10) % 10]);
  s.push_back(digits[division % 10]);
  return s;
}

// distribution of the solute-solvent pair energy
bool write_energy_distribution(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                               const int division, const double* edens) {
  namespace f = fortran;
  const std::string suffix = division_suffix(p.engdiv, division);
  {
    std::FILE* file = std::fopen(in_dir(dir, (soln(p) ? "engsln" : "engref") + suffix).c_str(), "w");
    if (!file) return false;
    bool ok = put(file, f::A("# ", 2) + f::A("bin_left", 13) + f::A("bin_middle", 15) + f::A("spec", 5) +
                            f::A("ratio", 25) + f::A("dens", 25));
    for (int iduv = 1; ok && iduv <= mesh.ermax; ++iduv) {
      BinInfo bin;
      if (!representative_bin_info(mesh, iduv, bin)) {
        ok = false;
        break;
      }
      ok = put(file, f::G(bin.left, 15, 7) + f::G(bin.middle, 15, 7) + f::I(bin.species, 5) +
                         f::G(edens[iduv - 1], 25, 15) + f::G(edens[iduv - 1] * bin.invwidth, 25, 15));
    }
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }
  return true;
}

// correlation matrix of the solvent in the energy representation
bool write_correlation(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                       const int division, const double* ecorr) {
  namespace f = fortran;
  const std::string suffix = division_suffix(p.engdiv, division);
  {
    std::FILE* file = std::fopen(in_dir(dir, (soln(p) ? "corsln" : "corref") + suffix).c_str(), "wb");
    if (!file) return false;
    const std::uint64_t bytes = static_cast<std::uint64_t>(mesh.ermax) * static_cast<std::uint64_t>(mesh.ermax) * sizeof(double);
    bool ok = f::write_unformatted_record(file, ecorr, bytes);
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }
  return true;
}

// distribution of the self-energy of the solute
bool write_self_distribution(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                             const int division, const double* eself) {
  namespace f = fortran;
  const std::string suffix = division_suffix(p.engdiv, division);
  {
    std::FILE* file = std::fopen(in_dir(dir, "slfeng" + suffix).c_str(), "w");
    if (!file) return false;
    bool ok = true;
    for (int iduv = 1; ok && iduv <= mesh.esmax; ++iduv) {
      float engcoord = 0;
      representative_bin_selfenergy(mesh, iduv, engcoord);
      ok = put(file, f::G(static_cast<double>(engcoord), 15, 7) + f::G(eself[iduv - 1], 25, 15));
    }
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }
  return true;
}

bool write_summary(const std::string& dir, const EneParam& p, const EnergyMesh& mesh,
                   const real_t* aveuv, const double* avediv, const real_t* minuv,
                   const real_t* maxuv) {
  namespace f = fortran;
  const int engdiv = p.engdiv, numslv = mesh.numslv;

  // ---- average solute-solvent energy of each block, per species
  if (soln(p)) {
    std::FILE* file = std::fopen(in_dir(dir, "aveuv.tt").c_str(), "w");
    if (!file) return false;
    bool ok = true;
    for (int k = 1; ok && k <= engdiv; ++k) {
      std::string line = f::I(k, 5);
      for (int pti = 1; pti <= numslv; ++pti)
        line += f::F(static_cast<double>(aveuv[(k - 1) + engdiv * (pti - 1)]), 15, 5);
      ok = put(file, line);
    }
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }

  // ---- weight of each block
  {
    std::FILE* file = std::fopen(in_dir(dir, soln(p) ? "weight_soln" : "weight_refs").c_str(), "w");
    if (!file) return false;
    bool ok = true;
    for (int k = 1; ok && k <= engdiv; ++k) {
      std::string line = f::I(k, 5) + f::E(avediv[k - 1], 20, 8);
      if (p.wgtslf == YES) line += f::E(avediv[(k - 1) + engdiv], 20, 7);
      else if (p.wgtslf != NO) continue;  // the Fortran select writes nothing
      ok = put(file, line);
    }
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }

  // ---- lowest and highest energy met, per species (0: self-energy)
  {
    std::FILE* file = std::fopen(in_dir(dir, "uvrange.tt").c_str(), "w");
    if (!file) return false;
    bool ok = put(file, " species     minimum        maximum");
    for (int pti = 0; ok && pti <= numslv; ++pti) {
      const double lo = static_cast<double>(minuv[pti]), hi = static_cast<double>(maxuv[pti]);
      const bool plain = maxuv[pti] < static_cast<real_t>(1.0e5f);
      ok = put(file, f::I(pti, 5) + f::F(lo, 15, 5) + (plain ? f::F(hi, 15, 5) : f::G(hi, 18, 5)));
    }
    ok = (std::fclose(file) == 0) && ok;
    if (!ok) return false;
  }
  return true;
}

bool ProgressFile::open(const std::string& dir, const EneParam& p) {
  close();
  // "x": fail if the file exists, as status = 'new' does
  file_ = std::fopen(in_dir(dir, soln(p) ? "flcuv.tt" : "progress.tt").c_str(), "wx");
  return file_ != nullptr;
}

void ProgressFile::write_energies(const int maxdst, const int cntdst, const int step,
                                  const int numslv, const real_t* flceng) {
  if (!file_) return;
  namespace f = fortran;
  std::string line = (maxdst == 1) ? f::I(step, 9) : f::I(cntdst, 9) + f::I(step, 9);
  for (int pti = 0; pti < numslv; ++pti) line += f::F(static_cast<double>(flceng[pti]), 15, 5);
  put(file_, line);
}

void ProgressFile::write_steps(const int n, const int* steps) {
  if (!file_) return;
  std::string line;
  for (int k = 0; k < n; ++k) line += fortran::list_integer(steps[k]);
  put(file_, line);
}

void ProgressFile::flush() {
  if (file_) std::fflush(file_);
}

void ProgressFile::close() {
  if (file_) std::fclose(file_);
  file_ = nullptr;
}

}  // namespace ermod
