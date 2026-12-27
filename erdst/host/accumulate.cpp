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

#include "accumulate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <cstring>
#include <vector>

#include "bestfit.hpp"
#include "literal.hpp"

namespace ermod {

namespace {

const real_t PI = ERMOD_WP(3.1415926535897932);
constexpr int PT_SOLVENT = 0, PT_SOLUTE = 1;

bool reference_solvent(const EneParam& p) {
  return p.slttype == SLT_REFS_RIGID || p.slttype == SLT_REFS_FLEX;
}

// element (a, b), 1-based, of a 3x3 matrix stored by columns
real_t at(const real_t* m, const int a, const int b) { return m[(a - 1) + 3 * (b - 1)]; }

bool ewald_type(const EneParam& p) {
  return p.cltype == EL_EWALD || p.cltype == EL_PME || p.cltype == EL_PPPM;
}

}  // namespace

void cell_geometry(const real_t* cell, real_t* invcl, real_t* celllen, real_t& volume) {
  auto c = [cell](const int a, const int b) { return at(cell, a, b); };
  volume = c(1, 1) * c(2, 2) * c(3, 3) + c(1, 2) * c(2, 3) * c(3, 1) + c(1, 3) * c(2, 1) * c(3, 2) -
           c(1, 3) * c(2, 2) * c(3, 1) - c(1, 2) * c(2, 1) * c(3, 3) - c(1, 1) * c(2, 3) * c(3, 2);
  real_t inv[9];
  auto set = [&inv](const int a, const int b, const real_t v) { inv[(a - 1) + 3 * (b - 1)] = v; };
  set(1, 1, c(2, 2) * c(3, 3) - c(2, 3) * c(3, 2));
  set(1, 2, c(1, 3) * c(3, 2) - c(1, 2) * c(3, 3));
  set(1, 3, c(1, 2) * c(2, 3) - c(1, 3) * c(2, 2));
  set(2, 1, c(2, 3) * c(3, 1) - c(2, 1) * c(3, 3));
  set(2, 2, c(1, 1) * c(3, 3) - c(1, 3) * c(3, 1));
  set(2, 3, c(1, 3) * c(2, 1) - c(1, 1) * c(2, 3));
  set(3, 1, c(2, 1) * c(3, 2) - c(2, 2) * c(3, 1));
  set(3, 2, c(1, 2) * c(3, 1) - c(1, 1) * c(3, 2));
  set(3, 3, c(1, 1) * c(2, 2) - c(1, 2) * c(2, 1));
  for (int q = 0; q < 9; ++q) invcl[q] = inv[q] / volume;
  for (int i = 1; i <= 3; ++i)
    celllen[i - 1] = std::sqrt(((real_t(0) + c(1, i) * c(1, i)) + c(2, i) * c(2, i)) + c(3, i) * c(3, i));
}

real_t residual_self_energy(const EneParam& p, const Topology& t, const int mol, const real_t volume) {
  if (p.cltype == EL_COULOMB) return 0;
  const real_t q = t.mol_charge[mol - 1];
  real_t epcl = PI * q * q / p.screen / p.screen / volume;
  epcl = epcl / ERMOD_WP(2.0);  // self-interaction
  return real_t(0) - epcl;
}

real_t net_charge_present(const Topology& t) {
  real_t total_charge = 0;
  for (int i = 0; i < t.nummol; ++i)
    if (t.sluvid[i] == PT_SOLVENT || t.sluvid[i] == PT_SOLUTE) total_charge = total_charge + t.mol_charge[i];
  return total_charge;
}

void volcorrect(const EneParam& p, const real_t volume, const real_t net_charge, real_t& weight) {
  weight = weight * volume;
  if (ewald_type(p)) {
    const real_t total_charge = net_charge;
    const real_t factor = PI * (total_charge * total_charge) / (p.screen * p.screen) / volume / from_single(2.0f);
    weight = static_cast<real_t>(static_cast<double>(weight) * std::exp(static_cast<double>(factor) / p.temp));
  }
}

void volcorrect(const EneParam& p, const Topology& t, const real_t volume, real_t& weight) {
  // net charge of the molecules that are physically there
  volcorrect(p, volume, ewald_type(p) ? net_charge_present(t) : real_t(0), weight);
}

AccumulateStatus check_sluvid(const EneParam& p, const Topology& t) {
  using S = AccumulateStatus;
  int count[4] = {0, 0, 0, 0};
  for (int i = 0; i < t.nummol; ++i) {
    if (t.sluvid[i] < 0 || t.sluvid[i] > 3) return S::eng_bug;
    ++count[t.sluvid[i]];
  }
  if (p.slttype == SLT_SOLN) {
    // solvent or solute only
    if (count[2] + count[3] > 0) return S::eng_par;
  } else if (reference_solvent(p)) {
    // solvent and the molecule to insert; the solvent must be there
    if (count[1] > 0) return S::eng_par;
    if (count[0] == 0) return S::eng_par;
  }
  // a solute, or a molecule to insert, must be there
  if (count[0] == t.nummol) return S::eng_par;
  return S::ok;
}

int physical_molecules(const Topology& t, int* list) {
  int n = 0;
  for (int i = 0; i < t.nummol; ++i)
    if (t.sluvid[i] == PT_SOLVENT || t.sluvid[i] == PT_SOLUTE) list[n++] = i + 1;
  return n;
}

std::int64_t coordinate_hash(const real_t* x, const int n) {
  std::uint64_t ret = 0;
  for (int i = 0; i < n; ++i) {
    ret = std::rotl(ret, 7);
    // the bits of the coordinate; in single precision they fill the
    // lower half
    std::uint64_t bits = 0;
    if constexpr (sizeof(real_t) == sizeof(std::uint64_t)) {
      std::memcpy(&bits, &x[i], sizeof(bits));
    } else {
      std::uint32_t half = 0;
      std::memcpy(&half, &x[i], sizeof(half));
      bits = half;
    }
    ret ^= bits;
  }
  return static_cast<std::int64_t>(ret);
}

void clear_block(const EneParam& p, const EnergyMesh& mesh, double* edens, double* eself,
                 real_t* slnuv, Totals& totals) {
  for (int q = 0; q < mesh.ermax; ++q) edens[q] = 0.0;
  if (p.selfcal == YES)
    for (int q = 0; q < mesh.esmax; ++q) eself[q] = 0.0;
  if (p.slttype == SLT_SOLN)
    for (int q = 0; q < mesh.numslv; ++q) slnuv[q] = 0;
  totals.avslf = 0.0;
  totals.engnorm = 0.0;
  totals.engsmpl = 0.0;
}

double rescale_block(const EneParam& p, const EnergyMesh& mesh, double voffset_local,
                     const bool has_offset, const double voffset, double* edens, double* eself,
                     real_t* slnuv, double& engnorm) {
  // a process that has added nothing has nothing to rescale; its own
  // offset would only bring a NaN in
  if (!has_offset) voffset_local = voffset;
  double scale = 1.0;
  if (p.slttype == SLT_SOLN)
    scale = std::exp((voffset_local - voffset) / p.temp);
  else if (reference_solvent(p))
    scale = std::exp(-(voffset_local - voffset) / p.temp);

  engnorm = engnorm * scale;
  if (p.selfcal == YES)
    for (int q = 0; q < mesh.esmax; ++q) eself[q] = eself[q] * scale;
  if (p.slttype == SLT_SOLN)
    for (int q = 0; q < mesh.numslv; ++q) slnuv[q] = static_cast<real_t>(static_cast<double>(slnuv[q]) * scale);
  for (int q = 0; q < mesh.ermax; ++q) edens[q] = edens[q] * scale;
  return scale;
}

void normalize_block(const EneParam& p, const EnergyMesh& mesh, const int division, double* edens,
                     double* eself, const real_t* slnuv, real_t* aveuv, double* avediv,
                     Totals& totals) {
  const double engnorm = totals.engnorm;
  for (int q = 0; q < mesh.ermax; ++q) edens[q] = edens[q] / engnorm;
  if (p.selfcal == YES)
    for (int q = 0; q < mesh.esmax; ++q) eself[q] = eself[q] / engnorm;

  totals.avslf = totals.avslf / engnorm;
  const std::ptrdiff_t engdiv = p.engdiv;
  avediv[division - 1] = engnorm / totals.engsmpl;
  if (p.slttype == SLT_SOLN) {
    for (int pti = 0; pti < mesh.numslv; ++pti)
      aveuv[(division - 1) + engdiv * pti] = static_cast<real_t>(static_cast<double>(slnuv[pti]) / engnorm);
    avediv[(division - 1) + engdiv] = totals.voffset - p.temp * std::log(totals.avslf);
  } else if (reference_solvent(p)) {
    avediv[(division - 1) + engdiv] = totals.voffset + p.temp * std::log(totals.avslf);
  }
}

bool molecule_sums(const EnergyMesh& mesh, const int slvmax, const int* tagpt, const int tagslt, const int nconf,
                   const real_t* uvengy, const int* bins, MoleculeSums& sums, const int* counted, const int* open,
                   const int nopen) {
  const int numslv = mesh.numslv, ermax = mesh.ermax;
  sums.nconf = nconf;
  sums.numslv = numslv;
  sums.ermax = ermax;

  // ---- the species of every slot, and the runs of the same species
  sums.species.resize(slvmax);
  sums.run_first.clear();
  for (int k = 0; k < slvmax; ++k) {
    const int i = tagpt[k];
    int pti = 0;
    if (i != tagslt) {
      pti = mesh.uvspec[i - 1];
      if (pti <= 0) return false;
    }
    sums.species[k] = pti;
    if (k == 0 || pti != sums.species[k - 1]) sums.run_first.push_back(k);
  }
  const int nrun = static_cast<int>(sums.run_first.size());
  sums.run_first.push_back(slvmax);

  const real_t infinity = std::numeric_limits<real_t>::infinity();
  const std::size_t per_conf = static_cast<std::size_t>(numslv);
  sums.flceng.assign(per_conf * nconf, real_t(0));
  sums.minuv.assign(per_conf * nconf, infinity);
  sums.maxuv.assign(per_conf * nconf, -infinity);

  // ---- sum of the energies with every species: `side` configurations
  // side by side, each in the order of its molecules
  constexpr int side = 8;
  for (int c0 = 0; c0 < nconf; c0 += side) {
    const int n = (nconf - c0 < side) ? nconf - c0 : side;
    // (the places that are left over do the last configuration again,
    // and what they find is dropped)
    const real_t* col[side];
    for (int l = 0; l < side; ++l) col[l] = uvengy + static_cast<std::size_t>(slvmax) * (c0 + (l < n ? l : n - 1));
    for (int r = 0; r < nrun; ++r) {
      const int pti = sums.species[sums.run_first[r]];
      if (pti == 0) continue;
      real_t sum[side];
      for (int l = 0; l < side; ++l) sum[l] = sums.flceng[per_conf * (c0 + (l < n ? l : n - 1)) + (pti - 1)];
      const int k1 = sums.run_first[r + 1];
      for (int k = sums.run_first[r]; k < k1; ++k)
        for (int l = 0; l < side; ++l) sum[l] = sum[l] + col[l][k];
      for (int l = 0; l < n; ++l) sums.flceng[per_conf * (c0 + l) + (pti - 1)] = sum[l];
    }
  }

  // ---- smallest and largest energy with every species. The order of
  // the molecules does not matter for these, except where the result
  // is zero: of a positive and a negative zero, the one met first
  // stays. So `lanes` molecules of a configuration are compared side
  // by side, and a run whose result is zero is gone through once more
  // in order (as is a short run from the start).
  constexpr int lanes = 32;
  for (int c = 0; c < nconf; ++c) {
    const real_t* const e = uvengy + static_cast<std::size_t>(slvmax) * c;
    for (int r = 0; r < nrun; ++r) {
      const int pti = sums.species[sums.run_first[r]];
      if (pti == 0) continue;
      const int k0 = sums.run_first[r], k1 = sums.run_first[r + 1];
      real_t low = infinity, high = -infinity;
      if (k1 - k0 < 4 * lanes) {
        // a short run: in order
        for (int k = k0; k < k1; ++k) {
          const real_t pairep = e[k];
          low = (pairep < low) ? pairep : low;     // std::min(low, pairep)
          high = (high < pairep) ? pairep : high;  // std::max(high, pairep)
        }
      } else {
        real_t lo[lanes], hi[lanes];
        for (int j = 0; j < lanes; ++j) {
          lo[j] = infinity;
          hi[j] = -infinity;
        }
        int k = k0;
        for (; k + lanes <= k1; k += lanes)
          for (int j = 0; j < lanes; ++j) {
            const real_t pairep = e[k + j];
            lo[j] = (pairep < lo[j]) ? pairep : lo[j];
            hi[j] = (hi[j] < pairep) ? pairep : hi[j];
          }
        for (int j = 0; k < k1; ++k, ++j) {
          const real_t pairep = e[k];
          lo[j] = (pairep < lo[j]) ? pairep : lo[j];
          hi[j] = (hi[j] < pairep) ? pairep : hi[j];
        }
        low = lo[0];
        high = hi[0];
        for (int j = 1; j < lanes; ++j) {
          low = (lo[j] < low) ? lo[j] : low;
          high = (high < hi[j]) ? hi[j] : high;
        }
        if (low == real_t(0)) {
          low = infinity;
          for (int q = k0; q < k1; ++q) low = (e[q] < low) ? e[q] : low;
        }
        if (high == real_t(0)) {
          high = -infinity;
          for (int q = k0; q < k1; ++q) high = (high < e[q]) ? e[q] : high;
        }
      }
      // with what the earlier runs of the species gave
      const std::size_t at = per_conf * c + (pti - 1);
      sums.minuv[at] = (low < sums.minuv[at]) ? low : sums.minuv[at];
      sums.maxuv[at] = (sums.maxuv[at] < high) ? high : sums.maxuv[at];
    }
  }

  // ---- the molecules in every bin where the bin is known, `beside`
  // configurations side by side; the slots where it is not, in order
  sums.open.clear();
  sums.open_first.assign(static_cast<std::size_t>(nconf) + 1, 0);
  sums.counted = counted;
  if (counted != nullptr) {
    // counted elsewhere: only the slots without a bin are put in order
    // (configuration by configuration, ascending in each)
    sums.insdst.clear();
    std::vector<int>& codes = sums.open;
    codes.assign(open, open + nopen);
    std::sort(codes.begin(), codes.end());
    int at = 0;
    for (int c = 0; c < nconf; ++c) {
      const std::int64_t end = static_cast<std::int64_t>(c + 1) * slvmax;
      while (at < nopen && codes[at] < end) {
        codes[at] -= c * slvmax;
        ++at;
      }
      sums.open_first[c + 1] = at;
    }
    return true;
  }
  sums.insdst.assign(static_cast<std::size_t>(ermax) * nconf, 0);
  constexpr int beside = 4;
  std::vector<int> pending[beside];
  for (int c0 = 0; c0 < nconf; c0 += beside) {
    const int n = (nconf - c0 < beside) ? nconf - c0 : beside;
    int* hist[beside];
    const int* bin[beside];
    for (int l = 0; l < n; ++l) {
      hist[l] = &sums.insdst[static_cast<std::size_t>(ermax) * (c0 + l)];
      bin[l] = bins + static_cast<std::size_t>(slvmax) * (c0 + l);
      pending[l].clear();
    }
    for (int k = 0; k < slvmax; ++k) {
      if (sums.species[k] == 0) continue;
      for (int l = 0; l < n; ++l) {
        const int iduv = bin[l][k];
        if (iduv > 0)
          hist[l][iduv - 1] = hist[l][iduv - 1] + 1;
        else
          pending[l].push_back(k);
      }
    }
    for (int l = 0; l < n; ++l) {
      sums.open.insert(sums.open.end(), pending[l].begin(), pending[l].end());
      sums.open_first[c0 + l + 1] = static_cast<int>(sums.open.size());
    }
  }
  return true;
}

AccumulateStatus update_histogram(const EneParam& p, const Topology& t, const EnergyMesh& mesh,
                                  const real_t stat_weight_system, const real_t stat_weight_solute,
                                  const real_t volume, const real_t uvengy0, const real_t* uvengy,
                                  const int slvmax, const int* tagpt, const int tagslt, int* insdst,
                                  real_t* flceng, real_t* slnuv, real_t* minuv, real_t* maxuv,
                                  double* edens, double* eself, Totals& totals, double& engnmfc,
                                  int& where_pti, real_t& where_engval, int& top_pti,
                                  real_t& top_engval, const int* bins, const MoleculeSums* sums,
                                  const int configuration) {
  using S = AccumulateStatus;
  const real_t warn_threshold = ERMOD_WP(1.0e3);
  where_pti = -1;
  where_engval = 0;
  top_pti = -1;
  top_engval = 0;
  const bool soln = (p.slttype == SLT_SOLN);

  // bin of an energy, with the bookkeeping the callers of getiduv need
  auto bin_of = [&](const int pti, const real_t engval, int& iduv) {
    bool top = false;
    const MeshStatus st = getiduv(mesh, p.slttype, pti, engval, iduv, top);
    if (st != MeshStatus::ok) {
      where_pti = pti;
      where_engval = engval;
      return st == MeshStatus::eng_min ? S::eng_min : st == MeshStatus::eng_sft ? S::eng_sft : S::eng_bug;
    }
    if (top && engval < warn_threshold && top_pti < 0) {
      top_pti = pti;
      top_engval = engval;
    }
    return S::ok;
  };

  // ---- weight of the configuration
  switch (p.wgtslf) {
    case NO:
      engnmfc = 1.0;
      break;
    case YES: {
      // the factor of the solute self-energy, shifted by an offset
      // that keeps the exponential in range
      if (totals.voffset_initialized == 0) {
        totals.voffset = static_cast<double>(uvengy0);
        totals.voffset_initialized = 1;
      }
      // single precision in the Fortran source
      const float factor = static_cast<float>(static_cast<double>(uvengy0) - totals.voffset);
      engnmfc = soln ? std::exp(static_cast<double>(factor) / p.temp)
                     : std::exp(static_cast<double>(-factor) / p.temp);
      break;
    }
    default:
      return S::unknown_wgtslf;
  }
  real_t total_weight = stat_weight_system * stat_weight_solute;
  if (p.estype == ES_NPT) {
    // (the net charge is a sum over all the molecules, the same for
    // every configuration: it is worked out for the first one only)
    if (totals.net_charge_known == 0) {
      totals.net_charge = ewald_type(p) ? net_charge_present(t) : real_t(0);
      totals.net_charge_known = 1;
    }
    volcorrect(p, volume, totals.net_charge, total_weight);
  }
  engnmfc = engnmfc * static_cast<double>(total_weight);

  totals.engnorm = totals.engnorm + engnmfc;                           // normalization
  totals.engsmpl = totals.engsmpl + 1.0;                               // number of samples
  totals.avslf = totals.avslf + static_cast<double>(total_weight);     // without the self-energy

  // ---- self-energy of the solute
  if (p.selfcal == YES) {
    int iduv = 0;
    const S st = bin_of(0, uvengy0, iduv);
    if (st != S::ok) return st;
    eself[iduv - 1] = eself[iduv - 1] + engnmfc;
  }
  minuv[0] = std::min(minuv[0], uvengy0);
  maxuv[0] = std::max(maxuv[0], uvengy0);

  // ---- solute-solvent energies: how many molecules in each bin, and
  // the sum per species
  if (sums == nullptr) {
    for (int q = 0; q < mesh.ermax; ++q) insdst[q] = 0;
    for (int q = 0; q < mesh.numslv; ++q) flceng[q] = 0;
    for (int k = 0; k < slvmax; ++k) {
      const int i = tagpt[k];
      if (i == tagslt) continue;
      const int pti = mesh.uvspec[i - 1];
      if (pti <= 0) return S::eng_cns;

      const real_t pairep = uvengy[k];
      int iduv = (bins != nullptr) ? bins[k] : 0;
      if (iduv <= 0) {
        const S st = bin_of(pti, pairep, iduv);
        if (st != S::ok) return st;
      }

      insdst[iduv - 1] = insdst[iduv - 1] + 1;
      flceng[pti - 1] = flceng[pti - 1] + pairep;
      minuv[pti] = std::min(minuv[pti], pairep);
      maxuv[pti] = std::max(maxuv[pti], pairep);
    }
  } else {
    // molecule_sums went through the molecules; what is left are those
    // whose bin is not known, in their order
    const std::size_t c = static_cast<std::size_t>(configuration);
    const int* const counted =
        (sums->counted != nullptr ? sums->counted : sums->insdst.data()) + static_cast<std::size_t>(mesh.ermax) * c;
    for (int q = 0; q < mesh.ermax; ++q) insdst[q] = counted[q];
    const auto place = [&](const int k) {
      int iduv = 0;
      const S st = bin_of(sums->species[k], uvengy[k], iduv);
      if (st == S::ok) insdst[iduv - 1] = insdst[iduv - 1] + 1;
      return st;
    };
    for (int o = sums->open_first[c]; o < sums->open_first[c + 1]; ++o) {
      const S st = place(sums->open[o]);
      if (st != S::ok) return st;
    }
    for (int q = 0; q < mesh.numslv; ++q) {
      const std::size_t at = static_cast<std::size_t>(mesh.numslv) * c + q;
      flceng[q] = sums->flceng[at];
      minuv[q + 1] = std::min(minuv[q + 1], sums->minuv[at]);
      maxuv[q + 1] = std::max(maxuv[q + 1], sums->maxuv[at]);
    }
  }

  if (soln)
    for (int q = 0; q < mesh.numslv; ++q)
      slnuv[q] = static_cast<real_t>(static_cast<double>(slnuv[q]) + static_cast<double>(flceng[q]) * engnmfc);

  // (the sum is worked out for every bin and kept only for an occupied
  // one: no branch to be guessed wrong, and the same numbers)
  for (int q = 0; q < mesh.ermax; ++q) {
    const int k = insdst[q];
    const double added = edens[q] + engnmfc * static_cast<double>(static_cast<float>(k));
    edens[q] = (k != 0) ? added : edens[q];
  }
  return S::ok;
}

InsertStatus check_mol_configuration(const EneParam& p, const Topology& t, const RefStructure& ref,
                                     const int tagslt, const real_t* sitepos, const real_t* invcl,
                                     const real_t* celllen, bool& out_of_range) {
  using S = InsertStatus;
  out_of_range = false;
  const int nsite = t.numsite[tagslt - 1];
  const real_t* pos = sitepos + 3 * static_cast<std::ptrdiff_t>(t.mol_begin_index[tagslt - 1] - 1);
  const real_t* mass = &t.sitemass[t.mol_begin_index[tagslt - 1] - 1];

  // centre of mass of the solute relative to that of the aggregate
  auto relative_com = [&](real_t dx[3]) {
    real_t solute_com[3], aggregate_com[3];
    center_of_mass(nsite, pos, mass, solute_com);
    com_aggregate(p, t, sitepos, aggregate_com);
    for (int k = 0; k < 3; ++k) dx[k] = solute_com[k] - aggregate_com[k];
  };
  auto outside = [](const real_t lower, const real_t upper, const real_t value) {
    return lower > value || value > upper;
  };

  try {
    switch (p.insposition) {
      case INSPOS_RANDOM:
      case INSPOS_NOCHANGE:
        break;
      case INSPOS_SPHERE: {
        real_t dx[3];
        relative_com(dx);
        const real_t distance = std::sqrt(((real_t(0) + dx[0] * dx[0]) + dx[1] * dx[1]) + dx[2] * dx[2]);
        if (outside(p.lwreg, p.upreg, distance)) {
          out_of_range = true;
          return S::ok;
        }
        break;
      }
      case INSPOS_SLAB_GENERIC:
      case INSPOS_SLAB_SYMMETRIC: {
        // along the third cell vector
        if (p.boxshp == SYS_NONPERIODIC) return S::ins_geo;
        real_t dx[3];
        relative_com(dx);
        real_t distance = (((real_t(0) + at(invcl, 3, 1) * dx[0]) + at(invcl, 3, 2) * dx[1]) + at(invcl, 3, 3) * dx[2]) * celllen[2];
        if (p.insposition == INSPOS_SLAB_SYMMETRIC) distance = std::abs(distance);
        if (outside(p.lwreg, p.upreg, distance)) {
          out_of_range = true;
          return S::ok;
        }
        break;
      }
      case INSPOS_RMSD: {
        // against the reference of the solute, carried by the fit of
        // the reference of the host onto the host as it is now
        if (nsite != ref.slt_natom) return S::ins_bug;
        std::vector<real_t> hostcrd(static_cast<std::size_t>(3) * ref.host_natom),
            refslt_bestfit(static_cast<std::size_t>(3) * ref.slt_natom);
        for (int i = 0; i < ref.host_natom; ++i)
          for (int m = 0; m < 3; ++m) hostcrd[3 * i + m] = sitepos[3 * (ref.host_specatm[i] - 1) + m];
        fit_a_rotate_b(ref.host_natom, hostcrd.data(), ref.host_crd.data(), ref.host_weight.data(),
                       ref.slt_natom, ref.slt_crd.data(), refslt_bestfit.data());
        const real_t distance = rmsd_nofit(ref.slt_natom, refslt_bestfit.data(), pos, ref.slt_weight.data());
        if (outside(p.lwreg, p.upreg, distance)) {
          out_of_range = true;
          return S::ok;
        }
        break;
      }
      case INSPOS_GAUSS:
        // nothing is tested (experimental in the Fortran source)
        break;
      default:
        return S::unknown_insposition;
    }

    switch (p.insstructure) {
      case INSSTR_NOREJECT:
        break;
      case INSSTR_RMSD: {
        // structure of the solute against its reference
        if (nsite != ref.slt_natom) return S::ins_bug;
        const real_t distance = rmsd_bestfit(ref.slt_natom, ref.slt_crd.data(), pos, ref.slt_weight.data());
        if (outside(p.lwstr, p.upstr, distance)) {
          out_of_range = true;
          return S::ok;
        }
        break;
      }
      default:
        return S::bad_refinfo;
    }
  } catch (const ZeroMassError&) {
    return S::zero_mass;
  } catch (const FitConvergenceError&) {
    return S::fit_not_converged;
  }
  return S::ok;
}

}  // namespace ermod
