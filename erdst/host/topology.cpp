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

#include "topology.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "listio.hpp"
#include "literal.hpp"

namespace ermod {

namespace {

// particle type of a species: solvent, or the kind of solute
constexpr int PT_SOLVENT = 0;

// A file that cannot be used; what() names it.
struct FileError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string in_dir(const std::string& dir, const std::string& file) {
  return (dir.empty() || dir == ".") ? file : dir + "/" + file;
}

std::ifstream open_input(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw FileError(path + " cannot be opened");
  return in;
}

real_t ipow(real_t x, int n) {
  real_t y = (n % 2) ? x : real_t(1);
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return y;
}

// MDinfo: number of configurations and of species, then the number of
// molecules and of sites of each species
struct MDinfo {
  int nrun = 0, ntype = 0;
  std::vector<int> nmol, site;
};

MDinfo read_mdinfo(const std::string& path) {
  std::ifstream in = open_input(path);
  MDinfo md;
  {
    ListRead r(in);
    r >> md.nrun >> md.ntype;
    if (!r.ok() || md.ntype < 0) throw FileError(path + ": cannot read the number of configurations and species");
  }
  md.nmol.assign(md.ntype, 0);
  md.site.assign(md.ntype, 0);
  {
    ListRead r(in);
    for (int& n : md.nmol) r >> n;
    if (!r.ok()) throw FileError(path + ": cannot read the number of molecules of each species");
  }
  {
    ListRead r(in);
    for (int& n : md.site) r >> n;
    if (!r.ok()) throw FileError(path + ": cannot read the number of sites of each species");
  }
  return md;
}

// Consistency of the insertion settings with the number of species
// (check_param). Returns false where the Fortran routine halts with
// 'set_ins'.
bool check_param(EneParam& p, const int numtype) {
  // number of species physically present
  const int phys_numtype = (p.slttype == SLT_SOLN) ? numtype : numtype - 1;

  auto check = [phys_numtype](const int* spec) {
    int positive = 0;
    for (int k = 0; k < max_for_spec; ++k)
      if (spec[k] < 0) return false;
    for (int k = 0; k < max_for_spec; ++k)
      if (spec[k] >= 1) ++positive;
    if (positive == 0) return false;
    for (int k = 0; k < max_for_spec; ++k)
      if (spec[k] > phys_numtype) return false;
    return positive <= phys_numtype;
  };

  // restrained relative to an aggregate: the species that form it
  if (p.insposition == INSPOS_SPHERE || p.insposition == INSPOS_SLAB_GENERIC ||
      p.insposition == INSPOS_SLAB_SYMMETRIC) {
    if (!check(p.hostspec)) return false;
  } else {
    for (int& h : p.hostspec) h = 0;
  }
  // restrained against a reference structure: the species of the reference
  if (p.insposition == INSPOS_RMSD || p.insposition == INSPOS_GAUSS) {
    if (!check(p.refspec)) return false;
  } else {
    for (int& r : p.refspec) r = 0;
  }
  return true;
}

}  // namespace

void getmass(real_t& stmass, const std::string& atmtype_in) {
  const real_t massM = ERMOD_WP(0.0);         // dummy atom
  const real_t massH = ERMOD_WP(1.00794);     // hydrogen
  const real_t massD = ERMOD_WP(2.014102);    // deuterium
  const real_t massC = ERMOD_WP(12.0107);     // carbon
  const real_t massO = ERMOD_WP(15.9994);     // oxygen
  const real_t massN = ERMOD_WP(14.00674);    // nitrogen
  const real_t massS = ERMOD_WP(32.066);      // sulfur
  const real_t massP = ERMOD_WP(30.973761);   // phosphorus
  const real_t massHe = ERMOD_WP(4.0026);     // helium
  const real_t massB = ERMOD_WP(10.811);      // boron
  const real_t massSi = ERMOD_WP(28.0855);    // silicon
  const real_t massLi = ERMOD_WP(6.941);      // lithium
  const real_t massNa = ERMOD_WP(22.989770);  // sodium
  const real_t massK = ERMOD_WP(39.0983);     // potassium
  const real_t massF = ERMOD_WP(18.9984032);  // fluorine
  const real_t massCl = ERMOD_WP(35.4527);    // chlorine
  const real_t massBr = ERMOD_WP(79.904);     // bromine
  const real_t massI = ERMOD_WP(126.90447);   // iodine
  const real_t massCa = ERMOD_WP(40.078);     // calcium
  const real_t massZn = ERMOD_WP(65.409);     // zinc
  const real_t massFe = ERMOD_WP(55.845);     // iron
  const real_t massCu = ERMOD_WP(63.546);     // copper

  // the type as a blank-padded string, so that prefixes compare as in Fortran
  std::string atmtype = atmtype_in.substr(0, 5);
  atmtype.resize(5, ' ');
  // Later matches override earlier ones: 'Cl' after 'C', 'CH3' after 'CH'.
  const char e1 = atmtype[0];
  if (e1 == 'M') stmass = massM;
  if (e1 == 'H') stmass = massH;
  if (e1 == 'D') stmass = massD;
  if (e1 == 'C') stmass = massC;
  if (e1 == 'O') stmass = massO;
  if (e1 == 'N') stmass = massN;
  if (e1 == 'S') stmass = massS;
  if (e1 == 'P') stmass = massP;
  if (e1 == 'B') stmass = massB;
  if (e1 == 'K') stmass = massK;
  if (e1 == 'F') stmass = massF;
  if (e1 == 'I') stmass = massI;
  const std::string e2 = atmtype.substr(0, 2);
  if (e2 == "He") stmass = massHe;
  if (e2 == "Si") stmass = massSi;
  if (e2 == "Li") stmass = massLi;
  if (e2 == "Na") stmass = massNa;
  if (e2 == "Cl") stmass = massCl;
  if (e2 == "Br") stmass = massBr;
  if (e2 == "Ca") stmass = massCa;
  if (e2 == "Zn") stmass = massZn;
  if (e2 == "Fe") stmass = massFe;
  if (e2 == "Cu") stmass = massCu;
  if (e2 == "CH") stmass = massC + massH;
  const std::string e3 = atmtype.substr(0, 3);
  if (e3 == "CH2") stmass = massC + from_single(2.0f) * massH;
  if (e3 == "CH3") stmass = massC + from_single(3.0f) * massH;
}

namespace {

SetupStatus build(const std::string& dir, EneParam& p, Topology& t) {
  using S = SetupStatus;
  const real_t sgmcnv = ERMOD_WP(1.7817974362806784);       // from Rmin/2 to sigma, 2^(5/6)
  const real_t lencnv = ERMOD_WP(10.0);                     // from nm to Angstrom
  const real_t engcnv = ERMOD_WP(1.0) / ERMOD_WP(4.184);    // from kJ/mol to kcal/mol

  t = Topology{};
  const MDinfo md = read_mdinfo(in_dir(dir, "MDinfo"));

  t.maxcnf = md.nrun;
  const bool soln = (p.slttype == SLT_SOLN);
  // the inserted solute is a species of its own, after those of MDinfo
  t.numtype = soln ? md.ntype : md.ntype + 1;
  const int numtype = t.numtype;

  if (!check_param(p, numtype)) return S::set_ins;

  // per species: kind of particle, number of molecules, number of sites
  std::vector<int> pttype(numtype, PT_SOLVENT), ptcnt(numtype, 0), ptsite(numtype, 0);
  for (int k = 0; k < md.ntype; ++k) {
    ptcnt[k] = md.nmol[k];
    ptsite[k] = md.site[k];
  }

  int solute_index;  // 1-based
  if (soln) {
    solute_index = 1;
    if (1 <= p.sltspec && p.sltspec <= numtype) solute_index = p.sltspec;
    pttype[solute_index - 1] = SLT_SOLN;
  } else {
    // the solute to insert: one molecule, with as many sites as SltInfo
    // has lines that hold anything
    ptcnt[numtype - 1] = 1;
    const std::string path = in_dir(dir, "SltInfo");
    std::ifstream in = open_input(path);
    int stmax = 0;
    for (;;) {
      ListRead r(in);
      int m = 0;
      r >> m;
      if (!r.ok()) {
        if (in.eof()) break;
        throw FileError(path + ": line " + std::to_string(stmax + 1) + " does not start with a number");
      }
      ++stmax;
    }
    ptsite[numtype - 1] = stmax;
    pttype[numtype - 1] = p.slttype;
    solute_index = numtype;
  }

  int nummol = 0, numatm = 0, total_sites = 0;
  for (int k = 0; k < numtype; ++k) {
    nummol += ptcnt[k];
    numatm += ptcnt[k] * ptsite[k];
    total_sites += ptsite[k];
  }
  t.nummol = nummol;
  t.numatm = numatm;
  t.numatm_ext = soln ? numatm : numatm + (p.maxins - ptcnt[numtype - 1]) * ptsite[numtype - 1];
  if (nummol < 0 || numatm < 0) return S::set_num;

  // molecule -> species, in the order of the species
  t.moltype.assign(nummol, 0);
  t.numsite.assign(nummol, 0);
  t.sluvid.assign(nummol, 0);
  {
    int cmax = 0;
    for (int pti = 1; pti <= numtype; ++pti)
      for (int c = 0; c < ptcnt[pti - 1]; ++c) t.moltype[cmax++] = pti;
    if (cmax != nummol) return S::set_num;
  }
  for (int i = 0; i < nummol; ++i) {
    t.numsite[i] = ptsite[t.moltype[i] - 1];
    t.sluvid[i] = pttype[t.moltype[i] - 1];
  }

  // all solute molecules must have the same number of sites
  int stmax = -1;
  for (int i = 0; i < nummol; ++i)
    if (t.moltype[i] == solute_index) {
      if (stmax == -1) stmax = t.numsite[i];
      else if (stmax != t.numsite[i]) return S::set_slt;
    }
  {
    int sum = 0;
    for (int i = 0; i < nummol; ++i) sum += t.numsite[i];
    if (numatm != sum) return S::numatm_mismatch;
  }

  t.solute_sites = std::max(stmax, 0);
  t.bfcoord.assign(static_cast<std::size_t>(3) * t.solute_sites, real_t(0));
  t.sitemass.assign(numatm, real_t(0));
  t.charge.assign(numatm, real_t(0));
  t.ljtype.assign(numatm, 0);
  t.belong_to.assign(numatm, 0);
  t.mol_charge.assign(nummol, real_t(0));

  // sites of molecule i: mol_begin_index(i) .. mol_begin_index(i + 1) - 1
  t.mol_begin_index.assign(nummol + 1, 0);
  t.mol_begin_index[0] = 1;
  for (int i = 0; i < nummol; ++i) t.mol_begin_index[i + 1] = t.mol_begin_index[i] + t.numsite[i];
  if (t.mol_begin_index[nummol] != numatm + 1) return S::set_bug;
  for (int i = 0; i < nummol; ++i)
    for (int a = t.mol_begin_index[i]; a < t.mol_begin_index[i + 1]; ++a) t.belong_to[a - 1] = i + 1;

  // the LJ parameters met so far: one LJ type per distinct pair
  std::vector<real_t> ljlen_table, ljene_table;
  ljlen_table.reserve(total_sites);
  ljene_table.reserve(total_sites);

  int cur_solvent = 0, cur_atom = 0;  // cur_atom: sites filled so far
  int ljtype_max = 0;
  // mass carries over from one line to the next, as the variable of the
  // Fortran routine does: a type that getmass does not know keeps it
  real_t mass = 0;
  real_t xst[3] = {0, 0, 0}, psite_line[3] = {0, 0, 0};

  // ---- one file per species
  for (int pti = 1; pti <= numtype; ++pti) {
    const int uvtype = pttype[pti - 1];
    std::string molfile;
    if (uvtype == PT_SOLVENT) {
      ++cur_solvent;
      molfile = "MolPrm" + std::to_string(cur_solvent);
    } else {
      if (ptcnt[pti - 1] > 1) ++cur_solvent;
      molfile = "SltInfo";  // solute, or the molecule to insert
    }
    const int nsite = ptsite[pti - 1];
    std::vector<real_t> sitemass_temp(nsite), charge_temp(nsite), ljlen_temp(nsite), ljene_temp(nsite),
        psite(static_cast<std::size_t>(3) * nsite, real_t(0));
    std::vector<int> ljtype_temp(nsite);

    const std::string path = in_dir(dir, molfile);
    std::ifstream in = open_input(path);
    for (int sid = 0; sid < nsite; ++sid) {
      std::string line;
      if (!std::getline(in, line))
        throw FileError(path + ": " + std::to_string(nsite) + " sites expected, " + std::to_string(sid) + " found");
      line = line.substr(0, 120);  // the Fortran routine reads 120 characters of a line
      const bool rigid = (uvtype == SLT_REFS_RIGID);
      int m = 0;
      std::string atmtype, atmname;
      // the format with mass and atom name ...
      {
        ListRead r(line);
        r >> m >> mass;
        r.string(atmtype, 12).string(atmname, 8) >> xst[0] >> xst[1] >> xst[2];
        if (rigid) r >> psite_line[0] >> psite_line[1] >> psite_line[2];
        if (!r.ok()) {
          // ... or the old one, where the mass follows from the atom type
          ListRead old(line);
          old >> m;
          old.string(atmtype, 12) >> xst[0] >> xst[1] >> xst[2];
          if (rigid) old >> psite_line[0] >> psite_line[1] >> psite_line[2];
          if (!old.ok()) throw FileError(path + ": line " + std::to_string(sid + 1) + " cannot be read");
          getmass(mass, atmtype);
        }
      }
      sitemass_temp[sid] = mass;
      if (rigid)
        for (int k = 0; k < 3; ++k) psite[3 * sid + k] = psite_line[k];

      // charge, epsilon, sigma, whatever the file gives
      charge_temp[sid] = xst[0];
      if (p.ljformat == LJFMT_EPS_Rminh) xst[2] = sgmcnv * xst[2];
      if (p.ljformat == LJFMT_A_C || p.ljformat == LJFMT_C12_C6) {
        if (xst[2] != from_single(0.0f)) {
          const real_t factor = std::pow(xst[1] / xst[2], from_single(1.0f / 6.0f));
          xst[1] = xst[2] / (from_single(4.0f) * ipow(factor, 6));
          xst[2] = factor;
        } else {
          xst[1] = from_single(0.0f);
        }
      }
      if (p.ljformat == LJFMT_EPS_J_SGM_A || p.ljformat == LJFMT_C12_C6) {
        xst[1] = engcnv * xst[1];
        xst[2] = lencnv * xst[2];
      }
      ljene_temp[sid] = xst[1];
      ljlen_temp[sid] = xst[2];
    }

    // the solute without its charges (LJ parameters are left as they are)
    if (p.zero_solute_charge != 0 && pti == solute_index)
      for (real_t& q : charge_temp) q = real_t(0);

    if (p.ljformat == LJFMT_TABLE) {
      // the column holds the LJ type itself
      for (int sid = 0; sid < nsite; ++sid) ljtype_temp[sid] = static_cast<int>(ljene_temp[sid]);
    } else {
      for (int sid = 0; sid < nsite; ++sid) {
        int found = 0;
        for (int i = 0; i < ljtype_max; ++i)
          if (ljlen_table[i] == ljlen_temp[sid] && ljene_table[i] == ljene_temp[sid]) {
            found = i + 1;
            break;
          }
        if (found == 0) {
          ljlen_table.push_back(ljlen_temp[sid]);
          ljene_table.push_back(ljene_temp[sid]);
          found = ++ljtype_max;
        }
        ljtype_temp[sid] = found;
      }
    }

    for (int i = 0; i < ptcnt[pti - 1]; ++i) {
      for (int sid = 0; sid < nsite; ++sid) {
        t.ljtype[cur_atom + sid] = ljtype_temp[sid];
        t.charge[cur_atom + sid] = charge_temp[sid];
        t.sitemass[cur_atom + sid] = sitemass_temp[sid];
      }
      cur_atom += nsite;
    }

    if (uvtype == SLT_REFS_RIGID) std::copy(psite.begin(), psite.end(), t.bfcoord.begin());
  }

  // ---- table of pair parameters
  if (p.ljformat == LJFMT_TABLE) {
    const std::string path = in_dir(dir, "LJTable");
    std::ifstream in = open_input(path);
    {
      ListRead r(in);
      r >> ljtype_max;
      if (!r.ok() || ljtype_max < 0) throw FileError(path + ": cannot read the number of LJ types");
    }
    const std::size_t n = static_cast<std::size_t>(ljtype_max);
    t.ljlensq_mat.assign(n * n, real_t(0));
    t.ljene_mat.assign(n * n, real_t(0));
    // one row per read statement: sigma first, then epsilon
    for (std::size_t i = 0; i < n; ++i) {
      ListRead r(in);
      for (std::size_t j = 0; j < n; ++j) r >> t.ljlensq_mat[i + n * j];
      if (!r.ok()) throw FileError(path + ": cannot read row " + std::to_string(i + 1) + " of sigma");
      for (std::size_t j = 0; j < n; ++j) t.ljlensq_mat[i + n * j] = ipow(t.ljlensq_mat[i + n * j], 2);
    }
    for (std::size_t i = 0; i < n; ++i) {
      ListRead r(in);
      for (std::size_t j = 0; j < n; ++j) r >> t.ljene_mat[i + n * j];
      if (!r.ok()) throw FileError(path + ": cannot read row " + std::to_string(i + 1) + " of epsilon");
    }
  } else {
    const std::size_t n = static_cast<std::size_t>(ljtype_max);
    t.ljlensq_mat.assign(n * n, real_t(0));
    t.ljene_mat.assign(n * n, real_t(0));
    for (std::size_t i = 0; i < n; ++i) {
      switch (p.cmbrule) {
        case LJCMB_ARITH:  // arithmetic mean
          for (std::size_t k = 0; k < n; ++k)
            t.ljlensq_mat[k + n * i] = ipow((ljlen_table[k] + ljlen_table[i]) / from_single(2.0f), 2);
          break;
        case LJCMB_GEOM:  // geometric mean
          for (std::size_t k = 0; k < n; ++k) t.ljlensq_mat[k + n * i] = ljlen_table[k] * ljlen_table[i];
          break;
        default:
          return S::incorrect_cmbrule;
      }
      for (std::size_t k = 0; k < n; ++k) t.ljene_mat[k + n * i] = std::sqrt(ljene_table[k] * ljene_table[i]);
    }
  }
  t.ljtype_max = ljtype_max;

  // charges in (kcal/mol Angstrom)^(1/2):
  // sqrt(e^2 * Coulomb constant * Avogadro / (kcal / mol Angstrom))
  for (real_t& q : t.charge) q = from_single(18.22261721f) * q;

  for (int i = 0; i < nummol; ++i) {
    real_t sum = 0;
    for (int a = t.mol_begin_index[i]; a < t.mol_begin_index[i + 1]; ++a) sum = sum + t.charge[a - 1];
    t.mol_charge[i] = sum;
  }

  // Is every charge of the solute exactly zero? Then its reciprocal-
  // space part vanishes and can be skipped.
  t.solute_charge_is_zero = true;
  for (int i = 0; i < nummol && t.solute_charge_is_zero; ++i)
    if (t.moltype[i] == solute_index)
      for (int a = t.mol_begin_index[i]; a < t.mol_begin_index[i + 1]; ++a)
        if (t.charge[a - 1] != real_t(0)) {
          t.solute_charge_is_zero = false;
          break;
        }

  return S::ok;
}

}  // namespace

SetupStatus build_topology(const std::string& dir, EneParam& p, Topology& t, std::string& message) {
  message.clear();
  try {
    return build(dir, p, t);
  } catch (const FileError& e) {
    message = e.what();
    return SetupStatus::bad_file;
  }
}

}  // namespace ermod
