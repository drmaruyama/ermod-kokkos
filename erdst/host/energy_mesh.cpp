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

#include "energy_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "listio.hpp"
#include "literal.hpp"
#include "namelist.hpp"

namespace ermod {

namespace {

constexpr int PT_SOLVENT = 0;
constexpr int rglmax = EnergyMesh::regions;
constexpr int large = 10000;  // largest number of bins of one species

struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string in_dir(const std::string& dir, const std::string& file) {
  return (dir.empty() || dir == ".") ? file : dir + "/" + file;
}

// The variables of the namelist group &hist. They are read anew for
// every species, but keep their values from one species to the next
// where the file does not set them -- after the changes the
// construction of the mesh makes to them.
struct HistParam {
  double ecdmin = 0, ecfmns = 0, ecdcen = 0, eccore = 0, ecdmax = 0;
  double eclbin = 0, ecfbin = 0, ec0bin = 0, finfac = 0;
  int pecore = 0;
  int ecprread = NO, meshread = NO, peread = NO;  // peread is deprecated
};

void read_hist(const std::string& text, HistParam& h) {
  Namelist nml("hist");
  nml.add("ecdmin", &h.ecdmin);
  nml.add("ecfmns", &h.ecfmns);
  nml.add("ecdcen", &h.ecdcen);
  nml.add("eccore", &h.eccore);
  nml.add("ecdmax", &h.ecdmax);
  nml.add("eclbin", &h.eclbin);
  nml.add("ecfbin", &h.ecfbin);
  nml.add("ec0bin", &h.ec0bin);
  nml.add("finfac", &h.finfac);
  nml.add("pecore", &h.pecore);
  nml.add("ecprread", &h.ecprread);
  nml.add("meshread", &h.meshread);
  nml.add("peread", &h.peread);
  try {
    if (!nml.read(text)) throw InputError("parameters_er: namelist group &hist not found");
  } catch (const NamelistError& e) {
    throw InputError(std::string("parameters_er: ") + e.what());
  }
}

// Parameters of the mesh of species pti from EcdInfo, if it has a line
// for that species.
MeshStatus read_ecdinfo(const std::string& path, const int pti, HistParam& h) {
  std::ifstream in(path);
  if (!in) return MeshStatus::eng_eci;
  std::string comment;
  std::getline(in, comment);
  for (int i = 0; i < large; ++i) {
    const std::streampos start = in.tellg();
    int q = 0;
    {
      ListRead r(in);
      r >> q;
      if (!r.ok()) {
        if (in.eof()) break;
        throw InputError(path + ": a line does not start with the number of a species");
      }
    }
    if (q != pti) continue;
    // the line again, in full
    in.clear();
    in.seekg(start);
    ListRead r(in);
    int iduv = 0;
    double ecpmrd[9] = {};
    r >> iduv;
    if (pti == 0) {  // self-energy of the solute: no logarithmic part
      for (int k = 0; k < 8; ++k) r >> ecpmrd[k];
      if (!r.ok()) throw InputError(path + ": the line of the self-energy cannot be read");
      h.pecore = 0;
    } else {
      for (int k = 0; k < 9; ++k) r >> ecpmrd[k];
      r >> h.pecore;
      if (!r.ok()) throw InputError(path + ": the line of species " + std::to_string(pti) + " cannot be read");
      h.ecdmax = ecpmrd[8];
      if (h.pecore <= 1) return MeshStatus::eng_pcr;
    }
    h.eclbin = ecpmrd[0];
    h.ecfbin = ecpmrd[1];
    h.ec0bin = ecpmrd[2];
    h.finfac = ecpmrd[3];
    h.ecdmin = ecpmrd[4];
    h.ecfmns = ecpmrd[5];
    h.ecdcen = ecpmrd[6];
    h.eccore = ecpmrd[7];
    if (h.eccore < static_cast<double>(ERMOD_WP(1.0e-30))) h.pecore = 0;
    if (h.pecore == 1) return MeshStatus::eng_pcr;
    break;
  }
  return MeshStatus::ok;
}

// The mesh of species pti from EcdMesh: a first line with the number
// of bins (and of logarithmic ones), then one line per bin.
MeshStatus read_ecdmesh(const std::string& path, const int pti, std::vector<double>& ercrd,
                        int& pemax, int& pesoft, int& pecore) {
  std::ifstream in(path);
  if (!in) return MeshStatus::eng_ecm;
  bool start_line = true;
  int iduv = -1;
  for (int i = 0; i < large; ++i) {
    const std::streampos start = in.tellg();
    int q = 0;
    {
      ListRead r(in);
      r >> q;
      if (!r.ok()) {
        if (in.eof()) break;
        throw InputError(path + ": a line does not start with the number of a species");
      }
    }
    if (q != pti) continue;
    in.clear();
    in.seekg(start);
    ListRead r(in);
    int dummy = 0;
    if (start_line) {
      start_line = false;
      iduv = 0;
      r >> dummy >> pemax;
      if (pti == 0) pecore = 0;  // self-energy of the solute: no logarithmic part
      else r >> pecore;
      if (!r.ok()) throw InputError(path + ": the first line of species " + std::to_string(pti) + " cannot be read");
      pesoft = pemax - pecore;
    } else {
      ++iduv;
      if (iduv > large) return MeshStatus::eng_emf;
      r >> dummy >> dummy >> ercrd[iduv];
      if (!r.ok()) throw InputError(path + ": a line of species " + std::to_string(pti) + " cannot be read");
    }
  }
  bool check_ok = (iduv == pemax) && (pemax > pecore) && (pemax <= large);
  for (int k = 1; check_ok && k <= pemax - 1; ++k)
    if (ercrd[k] >= ercrd[k + 1]) check_ok = false;
  return check_ok ? MeshStatus::ok : MeshStatus::eng_emf;
}

MeshStatus build(const std::string& dir, const EneParam& p, const Topology& t, EnergyMesh& mesh) {
  using S = MeshStatus;
  mesh = EnergyMesh{};
  const int nummol = t.nummol;
  const bool refs = (p.slttype == SLT_REFS_RIGID || p.slttype == SLT_REFS_FLEX);

  // ---- the solute molecules; all of one species, which no solvent
  // molecule belongs to
  int solute_moltype = 0;
  for (int i = 0; i < nummol; ++i)
    if (t.sluvid[i] > 0) {
      mesh.sltlist.push_back(i + 1);
      solute_moltype = t.moltype[i];
    }
  mesh.numslt = static_cast<int>(mesh.sltlist.size());
  for (int i = 0; i < nummol; ++i) {
    if (t.sluvid[i] != PT_SOLVENT && t.moltype[i] != solute_moltype) return S::eng_typ;
    if (t.sluvid[i] == PT_SOLVENT && t.moltype[i] == solute_moltype) return S::eng_typ;
  }
  if (mesh.numslt <= 0 || (refs && mesh.numslt != 1)) return S::eng_num;
  // the solute to insert is the last molecule
  if (refs && mesh.sltlist[0] != nummol) return S::eng_ins;

  // ---- solvent species: those of the system without the solute,
  // unless the solute has several molecules, which then count as a
  // solvent species too
  mesh.numslv = (mesh.numslt == 1) ? t.numtype - 1 : t.numtype;
  mesh.uvspec = t.moltype;
  if (mesh.numslt == 1)
    for (int i = 0; i < nummol; ++i) {
      if (t.sluvid[i] != PT_SOLVENT) mesh.uvspec[i] = 0;
      if (t.sluvid[i] == PT_SOLVENT && t.moltype[i] > solute_moltype) mesh.uvspec[i] = mesh.uvspec[i] - 1;
    }
  {
    int highest = mesh.uvspec.empty() ? 0 : *std::max_element(mesh.uvspec.begin(), mesh.uvspec.end());
    if (mesh.numslv != highest) return S::eng_bug;
  }
  const int numslv = mesh.numslv;

  mesh.uvmax.assign(numslv, 0);
  mesh.uvsoft.assign(numslv, 0);
  mesh.region_idx.assign(static_cast<std::size_t>(rglmax + 2) * (numslv + 1), 0);
  mesh.region_pecore.assign(numslv + 1, 0);
  mesh.regular = true;

  // ---- the mesh of each species, the self-energy first
  std::string text;
  {
    std::ifstream in(in_dir(dir, "parameters_er"));
    if (!in) return S::eng_per;
    std::ostringstream all;
    all << in.rdbuf();
    text = all.str();
  }
  // ercrd(1..) of each species; room for the one edge that the
  // construction places past the last bin
  std::vector<std::vector<double>> ercrd(numslv + 1, std::vector<double>(large + 2, 0.0));
  HistParam h;
  mesh.ermax = 0;
  for (int pti = 0; pti <= numslv; ++pti) {
    read_hist(text, h);
    if (h.peread == YES) h.ecprread = YES;  // deprecated

    if (h.ecprread == YES) {
      const S st = read_ecdinfo(in_dir(dir, "EcdInfo"), pti, h);
      if (st != S::ok) return st;
    }
    if (h.pecore < 0) return S::eng_pcr;

    // the edges of the regions: the mesh is symmetric about ecdcen up
    // to ecfpls, then coarse up to eccore, then logarithmic up to ecdmax
    const double ectmvl = h.finfac * h.ecfbin;
    h.ecdmin = h.ecdmin - ectmvl;
    h.ecfmns = h.ecfmns - ectmvl;
    const double ecmns0 = h.ecdcen - ectmvl;
    const double ecpls0 = 2.0 * h.ecdcen - ecmns0;
    const double ecfpls = 2.0 * h.ecdcen - h.ecfmns;
    h.eccore = h.eccore + ecfpls - h.ecdcen;
    const double cdrgvl[rglmax + 2] = {h.ecdmin, h.ecfmns, ecmns0, ecpls0, ecfpls, h.eccore, h.ecdmax};

    int uprgcd[rglmax + 2];
    uprgcd[0] = 1;
    for (int regn = 1; regn <= rglmax; ++regn) {
      const double width = (regn == 1 || regn == 5) ? h.eclbin : (regn == 2 || regn == 4) ? h.ecfbin : h.ec0bin;
      const double incre = cdrgvl[regn] - cdrgvl[regn - 1];
      if (incre < width) return S::eng_ecd;
      const double bins = std::round(incre / width);
      if (!(bins < 2.0 * large)) return S::eng_siz;
      uprgcd[regn] = uprgcd[regn - 1] + static_cast<int>(bins);
    }
    int pesoft = uprgcd[rglmax] - uprgcd[0];
    int pecore = h.pecore;
    int pemax = pesoft + pecore;
    uprgcd[rglmax + 1] = pemax;
    if (pemax > large) return S::eng_siz;
    std::vector<double>& e = ercrd[pti];
    for (int k = 0; k <= rglmax + 1; ++k) e[uprgcd[k]] = cdrgvl[k];

    for (int k = 0; k <= rglmax + 1; ++k) mesh.region_idx[k + (rglmax + 2) * pti] = uprgcd[k];
    mesh.region_pecore[pti] = pecore;

    // bins within each region: equal steps, or equal ratios in the
    // logarithmic region
    const int nregion = (pecore == 0) ? rglmax : rglmax + 1;
    for (int regn = 1; regn <= nregion; ++regn) {
      const int minrg = uprgcd[regn - 1], maxrg = uprgcd[regn];
      const bool logarithmic = (regn == rglmax + 1);
      const double span = logarithmic ? std::log(e[maxrg] / e[minrg]) : e[maxrg] - e[minrg];
      const double step = span / static_cast<double>(maxrg - minrg);
      const double base = e[minrg];
      for (int iduv = minrg; iduv <= maxrg - 1; ++iduv) {
        const double incre = step * static_cast<double>(iduv - minrg);
        e[iduv] = logarithmic ? base * std::exp(incre) : base + incre;
      }
    }

    // or a mesh given bin by bin
    if (h.meshread == YES) {
      mesh.regular = false;
      const S st = read_ecdmesh(in_dir(dir, "EcdMesh"), pti, e, pemax, pesoft, pecore);
      if (st != S::ok) return st;
      h.pecore = pecore;
    }

    if (pti == 0) {
      mesh.esmax = pesoft;
    } else {
      mesh.uvmax[pti - 1] = pemax;
      mesh.uvsoft[pti - 1] = pesoft;
      mesh.ermax += pemax;
    }
  }

  mesh.uvcrd.reserve(mesh.ermax);
  for (int pti = 1; pti <= numslv; ++pti)
    for (int iduv = 1; iduv <= mesh.uvmax[pti - 1]; ++iduv) mesh.uvcrd.push_back(ercrd[pti][iduv]);
  mesh.escrd.assign(ercrd[0].begin() + 1, ercrd[0].begin() + 1 + std::max(mesh.esmax, 0));
  return S::ok;
}

}  // namespace

MeshStatus build_energy_mesh(const std::string& dir, const EneParam& p, const Topology& t,
                             EnergyMesh& mesh, std::string& message) {
  message.clear();
  try {
    return build(dir, p, t, mesh);
  } catch (const InputError& e) {
    message = e.what();
    return MeshStatus::bad_input;
  }
}

int binsearch(const double* coord, const int n, const real_t v) {
  if (v < coord[0]) return 0;
  if (v > coord[n - 1]) return n;
  int rmin = 1, rmax = n + 1;
  while (rmax - rmin > 1) {
    const int rmid = (rmin + rmax - 1) >> 1;
    if (v > coord[rmid - 1]) rmin = rmid + 1;
    else rmax = rmid + 1;
  }
  return rmin - 1;
}

int direct_bin_lookup(const double* coord, const int n, const real_t v, const int* ridx,
                      const bool has_pecore) {
  if (v < coord[0]) return 0;
  if (v > coord[n - 1]) return n;
  const double vv = static_cast<double>(v);
  const int nregions = has_pecore ? 6 : 5;
  for (int regn = 1; regn <= nregions; ++regn) {
    // NOTE: the Fortran source takes ridx(regn) as it is. Where the mesh
    // ends with the linearly graduated part -- a species without
    // logarithmic bins, and always the self-energy -- the upper edge of
    // the last region is not an edge of the mesh: ridx(5) is n + 1, and
    // the Fortran routine reads past the end of coord there, which puts
    // energies of the last region into wrong bins. Here the region ends
    // with the mesh.
    const int minrg = ridx[regn - 1], maxrg = std::min(ridx[regn], n);
    if (maxrg <= minrg) continue;  // empty region
    if (vv <= coord[maxrg - 1] || regn == nregions) {
      const double lo = coord[minrg - 1], hi = coord[maxrg - 1];
      double pos;
      if (regn <= 5)  // equal steps
        pos = static_cast<double>(minrg) + (vv - lo) / (hi - lo) * static_cast<double>(maxrg - minrg);
      else  // equal ratios
        pos = static_cast<double>(minrg) + std::log(vv / lo) / std::log(hi / lo) * static_cast<double>(maxrg - minrg);
      return std::min(std::max(static_cast<int>(pos), minrg), maxrg - 1);
    }
  }
  return n;  // not reached: v <= coord(n) holds here
}

MeshStatus getiduv(const EnergyMesh& mesh, const int slttype, const int pti, const real_t engval,
                   int& iduv, bool& top_bin) {
  using S = MeshStatus;
  top_bin = false;
  if (pti < 0 || pti > mesh.numslv) return S::eng_bug;

  int idmin = 0, idnum;
  const double* coord;
  if (pti > 0) {
    for (int k = 0; k < pti - 1; ++k) idmin += mesh.uvmax[k];
    idnum = mesh.uvmax[pti - 1];
    coord = mesh.uvcrd.data() + idmin;
  } else {
    idnum = mesh.esmax;
    coord = mesh.escrd.data();
  }
  const int* ridx = &mesh.region_idx[static_cast<std::size_t>(EnergyMesh::regions + 2) * pti];
  const int idpti = mesh.regular ? direct_bin_lookup(coord, idnum, engval, ridx, mesh.region_pecore[pti] > 0)
                                 : binsearch(coord, idnum, engval);

  if (idpti <= 0) return S::eng_min;    // below the mesh
  if (idpti > idnum) return S::eng_bug;
  // solution system: the interaction with a solvent molecule must stay
  // within the linearly graduated part
  if (slttype == SLT_SOLN && pti > 0 && idpti > mesh.uvsoft[pti - 1]) return S::eng_sft;
  top_bin = (idpti == idnum);
  iduv = idmin + idpti;
  return S::ok;
}

}  // namespace ermod
