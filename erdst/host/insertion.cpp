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

#include "insertion.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <system_error>

#include "bestfit.hpp"
#include "literal.hpp"

namespace ermod {

namespace {

const real_t PI = ERMOD_WP(3.1415926535897932);

real_t ipow(real_t x, int n) {
  real_t y = (n % 2) ? x : real_t(1);
  while (n >>= 1) {
    x = x * x;
    if (n % 2) y = y * x;
  }
  return y;
}

// cell * r, summed as Fortran's matmul does
void cell_times(const real_t* cell, const real_t r[3], real_t out[3]) {
  for (int i = 0; i < 3; ++i) out[i] = ((real_t(0) + cell[i] * r[0]) + cell[i + 3] * r[1]) + cell[i + 6] * r[2];
}

real_t sum_sq3(const real_t r[3]) { return ((real_t(0) + r[0] * r[0]) + r[1] * r[1]) + r[2] * r[2]; }

// A number in a fixed field of a formatted record, read as with the
// edit descriptor Fw.d: blanks do not count, an empty field is zero,
// and digits without a decimal point have d of them after the point.
bool fixed_field(const std::string& line, const std::size_t first, const std::size_t width,
                 const int d, real_t& out) {
  std::string t;
  for (std::size_t k = first; k < first + width && k < line.size(); ++k)
    if (line[k] != ' ' && line[k] != '\t' && line[k] != '\r') t.push_back(line[k]);
  if (t.empty()) {
    out = 0;
    return true;
  }
  bool point = false;
  for (char& c : t) {
    if (c == '.') point = true;
    if (c == 'd' || c == 'D') c = 'e';
  }
  const char* b = t.data();
  const char* e = b + t.size();
  if (*b == '+') ++b;
  if (point || t.find('e') != std::string::npos || t.find('E') != std::string::npos) {
    const auto r = std::from_chars(b, e, out);
    return r.ec == std::errc() && r.ptr == e;
  }
  // an integer: scale by 10^(-d), as one decimal number
  std::string scaled(b, e);
  scaled += "e-" + std::to_string(d);
  const auto r = std::from_chars(scaled.data(), scaled.data() + scaled.size(), out);
  return r.ec == std::errc() && r.ptr == scaled.data() + scaled.size();
}

bool is_atom_record(const std::string& line) {
  std::string header = line.substr(0, 6);
  header.resize(6, ' ');
  return header == "ATOM  " || header == "HETATM";
}

InsertStatus fit_status_of(const std::exception& e) {
  return dynamic_cast<const ZeroMassError*>(&e) ? InsertStatus::zero_mass : InsertStatus::fit_not_converged;
}

}  // namespace

InsertStatus load_refstructure(const std::string& path, const EneParam& p, const Topology& t,
                               const int sltmol, RefStructure& ref, std::string& message) {
  using S = InsertStatus;
  message.clear();
  ref = RefStructure{};

  auto in_refspec = [&p](const int species) {
    for (int k = 0; k < max_for_spec; ++k)
      if (p.refspec[k] == species) return true;
    return false;
  };

  // sites of the species used as the reference, in the order of the system
  for (int i = 0; i < t.nummol; ++i)
    if (in_refspec(t.moltype[i]))
      for (int sid = 0; sid < t.numsite[i]; ++sid) ref.host_specatm.push_back(t.mol_begin_index[i] + sid);
  ref.host_natom = static_cast<int>(ref.host_specatm.size());

  ref.slt_natom = t.numsite[sltmol - 1];
  for (int sid = 0; sid < ref.slt_natom; ++sid) ref.slt_specatm.push_back(t.mol_begin_index[sltmol - 1] + sid);

  std::ifstream in(path);
  if (!in) return S::ins_ref;
  std::vector<std::string> atoms;  // the ATOM / HETATM records, in order
  for (std::string line; std::getline(in, line);)
    if (is_atom_record(line)) atoms.push_back(line);
  if (static_cast<int>(atoms.size()) != ref.host_natom + ref.slt_natom) return S::ins_str;

  const real_t massHe = ERMOD_WP(4.0026);  // atomic weight of helium
  std::size_t record = 0;
  auto read_atom = [&](const int ati, real_t crd[3], real_t& wgt) {
    const std::string& line = atoms[record++];
    // columns 31-54: coordinates; 55-60: occupancy, which says whether
    // the atom takes part in the reference
    real_t refindex = 0;
    const bool ok = fixed_field(line, 30, 8, 3, crd[0]) && fixed_field(line, 38, 8, 3, crd[1]) &&
                    fixed_field(line, 46, 8, 3, crd[2]) && fixed_field(line, 54, 6, 2, refindex);
    if (!ok) return false;
    if (refindex == real_t(0)) {
      wgt = 0;
    } else {
      // hydrogens are left out of the fit; all other atoms weigh the same
      wgt = t.sitemass[ati - 1];
      wgt = (wgt > ERMOD_WP(0.95) * massHe) ? real_t(1) : real_t(0);
    }
    return true;
  };
  auto fail = [&]() {
    message = path + ": atom record " + std::to_string(record) + " cannot be read";
    return S::bad_refinfo;
  };

  ref.host_crd.assign(static_cast<std::size_t>(3) * ref.host_natom, real_t(0));
  ref.host_weight.assign(ref.host_natom, real_t(0));
  ref.slt_crd.assign(static_cast<std::size_t>(3) * ref.slt_natom, real_t(0));
  ref.slt_weight.assign(ref.slt_natom, real_t(0));
  for (int i = 0; i < ref.host_natom; ++i)
    if (!read_atom(ref.host_specatm[i], &ref.host_crd[3 * i], ref.host_weight[i])) return fail();
  for (int i = 0; i < ref.slt_natom; ++i)
    if (!read_atom(ref.slt_specatm[i], &ref.slt_crd[3 * i], ref.slt_weight[i])) return fail();
  return S::ok;
}

void Insertion::seed(const std::int64_t seed_value, const int rank) {
  rng_.seed(static_cast<std::uint64_t>(seed_value));
  // each process of a parallel run needs a sequence of its own
  for (int i = 0; i < rank; ++i) rng_.long_jump();
}

real_t Insertion::urand() { return static_cast<real_t>(rng_.next_double()); }

// Box-Muller
real_t Insertion::nrand() {
  real_t r1 = urand();
  const real_t r2 = urand();
  r1 = real_t(1) - r1;  // (0, 1] instead of [0, 1)
  return std::sqrt(from_single(-2.0f) * std::log(r1)) * std::cos(real_t(2) * PI * r2);
}

InsertStatus Insertion::place(const int cnt, const real_t* bfcoord, real_t* sitepos,
                              const real_t* cell, const real_t* celllen, real_t& weight,
                              const bool announce) {
  using S = InsertStatus;
  try {
    bool reject = true;
    while (reject) {
      S st = set_solute_origin(cnt, bfcoord, sitepos);
      if (st != S::ok) return st;
      st = set_shift_com(cnt, sitepos, cell, celllen, weight, announce);
      if (st != S::ok) return st;
      st = apply_orientation(cnt, sitepos);
      if (st != S::ok) return st;
      reject = false;
      st = check_solute_configuration(sitepos, reject);
      if (st != S::ok) return st;
    }
  } catch (const ZeroMassError& e) {
    return fit_status_of(e);
  } catch (const FitConvergenceError& e) {
    return fit_status_of(e);
  }
  return S::ok;
}

InsertStatus Insertion::set_solute_origin(const int cnt, const real_t* bfcoord, real_t* sitepos) {
  real_t* pos = solute(sitepos, cnt);
  for (int q = 0; q < 3 * nsite(); ++q) pos[q] = bfcoord[q];

  switch (p_.insorigin) {
    case INSORG_ORIGIN: {
      const real_t syscen[3] = {0, 0, 0};
      set_solute_com(cnt, sitepos, syscen);  // centre of mass to the origin
      break;
    }
    case INSORG_NOCHANGE:
      // the coordinates as read from the file
      break;
    case INSORG_AGGCEN: {
      real_t syscen[3];
      aggregate_center(sitepos, syscen);
      set_solute_com(cnt, sitepos, syscen);  // centre of mass to that of the aggregate
      break;
    }
    case INSORG_REFSTR:
      reffit(bfcoord, sitepos);
      break;
    default:
      return InsertStatus::unknown_insorigin;
  }
  return InsertStatus::ok;
}

// The centre of mass of the aggregate. It is a sum over all sites of
// the species of the aggregate (19200 for a slab of 1920 molecules of
// ten sites), and worked out for every placement it was most of a
// run of the reference solvent with many insertions: 4456 s of 5192 s
// with 100 insertions into each of 100000 configurations. The solvent
// does not move between the insertions of a configuration, so the
// centre is kept from the first of them (begin_configuration). Not
// where the solute is itself of a species of the aggregate: then the
// sum contains the sites that the insertion has just written.
void Insertion::aggregate_center(const real_t* sitepos, real_t center[3]) {
  bool keep = aggregate_kept_;
  if (keep) {
    const int species = t_.moltype[insml_ - 1];
    for (int k = 0; k < max_for_spec; ++k)
      if (p_.hostspec[k] == species) keep = false;
  }
  if (!keep) {
    com_aggregate(p_, t_, sitepos, center);
    return;
  }
  if (!aggregate_ready_) {
    com_aggregate(p_, t_, sitepos, aggregate_com_);
    aggregate_ready_ = true;
  }
  for (int m = 0; m < 3; ++m) center[m] = aggregate_com_[m];
}

void Insertion::shift_solute_com(const int cnt, real_t* sitepos, const real_t com[3]) const {
  real_t* pos = solute(sitepos, cnt);
  for (int a = 0; a < nsite(); ++a)
    for (int m = 0; m < 3; ++m) pos[3 * a + m] = pos[3 * a + m] + com[m];
}

void Insertion::set_solute_com(const int cnt, real_t* sitepos, const real_t com[3]) const {
  real_t tempcom[3];
  com_shift(nsite(), solute(sitepos, cnt), mass(), tempcom);
  shift_solute_com(cnt, sitepos, com);
}

InsertStatus Insertion::set_shift_com(const int cnt, real_t* sitepos, const real_t* cell,
                                      const real_t* celllen, real_t& weight, const bool announce) {
  using S = InsertStatus;
  const real_t margin_factor = ERMOD_WP(3.0);
  const real_t two = from_single(2.0f), one = from_single(1.0f);
  real_t com[3], r[3];

  switch (p_.insposition) {
    case INSPOS_RANDOM:
      // anywhere in the periodic cell
      if (p_.boxshp == SYS_NONPERIODIC) return S::ins_geo;
      for (int i = 0; i < 3; ++i) r[i] = urand();
      cell_times(cell, r, com);
      set_solute_com(cnt, sitepos, com);
      return S::ok;

    case INSPOS_NOCHANGE:
      // the position as read from the file
      return S::ok;

    case INSPOS_SPHERE: {
      // in a spherical shell, uniform in volume
      real_t t = urand();
      t = std::pow(t * (ipow(p_.upreg, 3) - ipow(p_.lwreg, 3)) + ipow(p_.lwreg, 3),
                   from_single(1.0f / 3.0f));
      real_t norm;
      for (;;) {
        for (int i = 0; i < 3; ++i) r[i] = urand();
        for (int i = 0; i < 3; ++i) r[i] = r[i] * two - one;
        norm = sum_sq3(r);
        if (real_t(0) < norm && norm <= real_t(1)) break;
      }
      norm = std::sqrt(norm);
      for (int i = 0; i < 3; ++i) com[i] = t * r[i] / norm;
      shift_solute_com(cnt, sitepos, com);
      return S::ok;
    }

    case INSPOS_SLAB_GENERIC:
    case INSPOS_SLAB_SYMMETRIC: {
      // in a slab normal to the third cell vector
      if (p_.boxshp == SYS_NONPERIODIC) return S::ins_geo;
      r[0] = urand();
      r[1] = urand();
      real_t t = urand();
      t = t * (p_.upreg - p_.lwreg) + p_.lwreg;
      if (p_.insposition == INSPOS_SLAB_SYMMETRIC) {  // either side of a bilayer
        const real_t dir = urand();
        if (dir > from_single(0.5f)) t = -t;
      }
      r[2] = t / celllen[2];
      cell_times(cell, r, com);
      shift_solute_com(cnt, sitepos, com);
      return S::ok;
    }

    case INSPOS_RMSD: {
      // random translation within upreg plus the size of the molecule
      const real_t* pos = solute(sitepos, cnt);
      center_of_mass(nsite(), pos, mass(), com);
      real_t maxdis = 0;
      for (int a = 0; a < nsite(); ++a) {
        for (int m = 0; m < 3; ++m) r[m] = pos[3 * a + m] - com[m];
        const real_t dst = sum_sq3(r);
        if (dst > maxdis) maxdis = dst;
      }
      maxdis = std::sqrt(maxdis);  // largest distance of a site from the centre of mass
      // the margin makes the translation, with the rotation that
      // follows, cover every configuration of RMSD below upreg
      const real_t movmax = p_.upreg + margin_factor * maxdis;
      for (int i = 0; i < 3; ++i) r[i] = urand();
      for (int i = 0; i < 3; ++i) com[i] = movmax * (two * r[i] - one);
      shift_solute_com(cnt, sitepos, com);
      return S::ok;
    }

    case INSPOS_GAUSS:
      // half uniform, half Gaussian
      uniform_gauss_mixture(cell, celllen, com, weight, announce);
      shift_solute_com(cnt, sitepos, com);
      return S::ok;

    default:
      return S::unknown_insposition;
  }
}

// FIXME (from the Fortran source): does not work for a skewed cell
void Insertion::uniform_gauss_mixture(const real_t* cell, const real_t* celllen, real_t com[3],
                                      real_t& weight, const bool announce) {
  const real_t uniform_ratio = ERMOD_WP(0.5);
  if (!gauss_ready_) {
    for (int i = 0; i < 3; ++i) l_of_sigma_[i] = (celllen[i] / real_t(2)) / p_.upreg;
    if (announce)
      std::printf(" Lx/2 / sigma =  %g %g %g\n", double(l_of_sigma_[0]), double(l_of_sigma_[1]),
                  double(l_of_sigma_[2]));
    z0_ = real_t(8) * l_of_sigma_[0] * l_of_sigma_[1] * l_of_sigma_[2];
    z1_ = ipow(std::sqrt(PI), 3) * std::erf(l_of_sigma_[0]) * std::erf(l_of_sigma_[1]) * std::erf(l_of_sigma_[2]);
    gauss_ready_ = true;
  }

  real_t scaled_coord[3];
  use_uniform_ = !use_uniform_;
  if (use_uniform_) {
    for (int i = 0; i < 3; ++i) {
      const real_t r = urand();
      scaled_coord[i] = (real_t(2) * r - real_t(1)) * l_of_sigma_[i];
    }
  } else {
    // three normal variates, each within the cell
    for (int i = 0; i < 3; ++i) {
      real_t r;
      do {
        r = nrand() / from_single(std::sqrt(2.0f));
      } while (!(std::abs(r) < l_of_sigma_[i]));
      scaled_coord[i] = r;
    }
  }
  const real_t sqsum = sum_sq3(scaled_coord);
  // weight of the mixture, as in WHAM
  weight = weight / (uniform_ratio * real_t(1) / z0_ + (real_t(1) - uniform_ratio) * std::exp(-sqsum) / z1_);
  real_t fraction[3];
  for (int i = 0; i < 3; ++i) fraction[i] = scaled_coord[i] / (l_of_sigma_[i] * real_t(2));
  cell_times(cell, fraction, com);
}

InsertStatus Insertion::apply_orientation(const int cnt, real_t* sitepos) {
  switch (p_.insorient) {
    case INSROT_RANDOM: {
      real_t* pos = solute(sitepos, cnt);
      real_t com[3], randq[4];
      com_shift(nsite(), pos, mass(), com);
      // a random unit quaternion: a point in the unit 4-ball, projected
      // onto its surface
      real_t norm2;
      for (;;) {
        for (int i = 0; i < 4; ++i) randq[i] = urand();
        for (int i = 0; i < 4; ++i) randq[i] = randq[i] * from_single(2.0f) - from_single(1.0f);
        norm2 = (((real_t(0) + randq[0] * randq[0]) + randq[1] * randq[1]) + randq[2] * randq[2]) + randq[3] * randq[3];
        if (norm2 < real_t(1)) break;
      }
      const real_t norm = std::sqrt(norm2);
      for (int i = 0; i < 4; ++i) randq[i] = randq[i] / norm;
      rotate_inplace(nsite(), pos, randq);
      com_unshift(nsite(), pos, com);
      return InsertStatus::ok;
    }
    case INSROT_NOCHANGE:
      return InsertStatus::ok;
    default:
      return InsertStatus::unknown_insorient;
  }
}

InsertStatus Insertion::check_solute_configuration(const real_t* sitepos, bool& out_of_range) const {
  if (out_of_range) return InsertStatus::ok;
  if (p_.insorigin != INSORG_REFSTR) return InsertStatus::ok;
  if (p_.insposition != INSPOS_RMSD && p_.insposition != INSPOS_GAUSS) return InsertStatus::ins_bug;
  if (nsite() != ref_.slt_natom) return InsertStatus::ins_bug;
  // NOTE: as in the Fortran source, the coordinates tested are those
  // of the first insertion, whatever insertion is being placed.
  const real_t* pos = sitepos + 3 * static_cast<std::ptrdiff_t>(t_.mol_begin_index[insml_ - 1] - 1);
  const real_t rmsd = rmsd_nofit(ref_.slt_natom, refslt_bestfit_.data(), pos, ref_.slt_weight.data());
  if (p_.lwreg > rmsd || rmsd > p_.upreg) out_of_range = true;
  return InsertStatus::ok;
}

// Fit to the reference structure.
void Insertion::reffit(const real_t* bfcoord, real_t* sitepos) {
  refslt_bestfit_.resize(static_cast<std::size_t>(3) * ref_.slt_natom);
  std::vector<real_t> hostcrd(static_cast<std::size_t>(3) * ref_.host_natom),
      fit_sltcrd(static_cast<std::size_t>(3) * ref_.slt_natom);
  for (int i = 0; i < ref_.host_natom; ++i)
    for (int m = 0; m < 3; ++m) hostcrd[3 * i + m] = sitepos[3 * (ref_.host_specatm[i] - 1) + m];
  // 1) the reference of the host onto the host as it is now, which
  //    carries the reference of the solute along
  fit_a_rotate_b(ref_.host_natom, hostcrd.data(), ref_.host_crd.data(), ref_.host_weight.data(),
                 ref_.slt_natom, ref_.slt_crd.data(), refslt_bestfit_.data());
  // 2) the structure to insert onto that reference
  fit(ref_.slt_natom, refslt_bestfit_.data(), bfcoord, ref_.slt_weight.data(), fit_sltcrd.data());
  // NOTE: as in the Fortran source, the result goes to the place of the
  // first insertion, whatever insertion is being placed.
  for (int i = 0; i < ref_.slt_natom; ++i)
    for (int m = 0; m < 3; ++m) sitepos[3 * (ref_.slt_specatm[i] - 1) + m] = fit_sltcrd[3 * i + m];
}

// The sums are those of center_of_mass over the sites of the aggregate
// in their order, each with the same terms in the same order, taken
// from sitepos directly and kept in four variables. Gathering the
// sites into arrays of their own first, and asking for every molecule
// through all of hostspec whether its species is of the aggregate,
// took fifteen times as long for 19200 sites among 7921 molecules (377
// against 25 microseconds).
void com_aggregate(const EneParam& p, const Topology& t, const real_t* sitepos, real_t center[3]) {
  // whether a species is of the aggregate, once for all molecules
  bool host[max_for_spec + 1] = {};
  bool listed_beyond = false;  // a species outside the table: asked for as before
  for (int k = 0; k < max_for_spec; ++k) {
    const int species = p.hostspec[k];
    if (species >= 0 && species <= max_for_spec)
      host[species] = true;
    else
      listed_beyond = true;
  }
  auto in_hostspec = [&](const int species) {
    if (species >= 0 && species <= max_for_spec) return host[species];
    if (listed_beyond)
      for (int k = 0; k < max_for_spec; ++k)
        if (p.hostspec[k] == species) return true;
    return false;
  };
  const real_t* mass = t.sitemass.data();
  real_t sum_of_masses = 0, dot0 = 0, dot1 = 0, dot2 = 0;
  for (int i = 0; i < t.nummol; ++i)
    if (in_hostspec(t.moltype[i])) {
      const int begin = t.mol_begin_index[i] - 1, end = t.mol_begin_index[i + 1] - 1;
      for (int a = begin; a < end; ++a) {
        const real_t m = mass[a];
        sum_of_masses = sum_of_masses + m;
        dot0 = dot0 + sitepos[3 * a] * m;
        dot1 = dot1 + sitepos[3 * a + 1] * m;
        dot2 = dot2 + sitepos[3 * a + 2] * m;
      }
    }
  if (sum_of_masses == real_t(0)) throw ZeroMassError();
  center[0] = dot0 / sum_of_masses;
  center[1] = dot1 / sum_of_masses;
  center[2] = dot2 / sum_of_masses;
}

}  // namespace ermod
