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

// Check of the kernels of kokkos/engproc.cpp against the Fortran loops
// they replace, written out on the host. These kernels involve no
// reordering of sums, so the results must agree to the last few bits
// (not necessarily exactly: a GPU may fuse a multiplication and an
// addition into one rounding step).

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "constants.hpp"
#include "energy_mesh.hpp"
#include "ermod_kokkos.hpp"

using R = ermod::real_t;

extern "C" {
void ermod_uvengy_clear(int slvmax, int maxdst, R* uvengy);
void ermod_energy_counts(int numslv, int ermax, int maxdst, int slvmax, const int* species, const int* self_slot,
                         const R* uvengy, const int* bins, int* counts, R* sum, R* least, R* most, int* undecided);
void ermod_ecorr_clear(int ermax, double* ecorr);
void ermod_ecorr_multiply(int ermax, double factor, double* ecorr);
void ermod_ecorr_divide(int ermax, double divisor, double* ecorr);
void ermod_ecorr_update(int ermax, int nconf, const double* weight, const int* first, const int* bin,
                        const int* count, double* ecorr);
void ermod_ecorr_set_method(int method);
void ermod_energy_bins(int soln, int regular, int numslv, int ermax, int region_stride, const double* uvcrd,
                       const int* uvmax, const int* uvsoft, const int* region_idx, const int* region_pecore,
                       const int* species, int maxdst, int slvmax, const R* uvengy, int* bins);
void ermod_residual_ene_soln(int maxdst, int slvmax, int nummol, R screen, R volume, const int* sltlist,
                             const int* tagpt, const R* mol_charge, R* uvengy);
void ermod_residual_ene_refs(int tagslt, int maxdst, int slvmax, int nummol, R screen, R volume,
                             const R* mol_charge, R* uvengy);
}

namespace {

template <class T>
ermod::DeviceView<T*> to_device(const char* name, const std::vector<T>& v) {
  ermod::DeviceView<T*> d(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), v.size());
  Kokkos::deep_copy(d, ermod::FortranView<const T*>(v.data(), v.size()));
  return d;
}

template <class T>
std::vector<T> to_host(const ermod::DeviceView<T*>& d) {
  std::vector<T> v(d.extent(0));
  Kokkos::deep_copy(ermod::FortranView<T*>(v.data(), v.size()), d);
  return v;
}

int nfail = 0;

template <class T>
void check(const char* what, const std::vector<T>& got, const std::vector<T>& want) {
  const double tol = 8 * double(std::numeric_limits<T>::epsilon());
  std::size_t bad = 0;
  for (std::size_t q = 0; q < want.size(); ++q) {
    const double g = double(got[q]), w = double(want[q]);
    if (!(std::fabs(g - w) <= tol * std::max(1.0, std::fabs(w)))) ++bad;
  }
  if (bad) ++nfail;
  std::printf("%-22s %6zu elements, %zu differ  %s\n", what, want.size(), bad, bad ? "FAIL" : "ok");
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::mt19937 rng(1357);
    std::uniform_real_distribution<double> U(0, 1);

    // ---- correlation histogram
    const int ermax = 37;
    std::vector<double> ecorr(ermax * ermax);
    for (auto& v : ecorr) v = U(rng);
    const double factor = 1.37, divisor = 5.3;

    std::vector<double> want = ecorr;
    auto d_ecorr = to_device("ecorr", ecorr);

    ermod_ecorr_multiply(ermax, factor, d_ecorr.data());
    for (auto& v : want) v = v * factor;
    check("ecorr_multiply", to_host(d_ecorr), want);

    // several solute configurations, twice (the lists on the device
    // are used again): most bins empty, as in practice; the bins of
    // the configurations overlap; one configuration occupies no bin
    for (int round = 0; round < 2; ++round) {
      const int nconf = (round == 0) ? 6 : 9;
      std::vector<double> weight(nconf);
      std::vector<int> first(1, 0), bin, count;
      for (int c = 0; c < nconf; ++c) {
        weight[c] = 0.1 + U(rng);
        std::vector<int> insdst(ermax, 0);
        if (c != 2)
          for (int q = c % 3; q < ermax; q += 2 + c % 4) insdst[q] = int(U(rng) * 40);
        for (int q = 0; q < ermax; ++q)
          if (insdst[q] != 0) {
            bin.push_back(q);
            count.push_back(insdst[q]);
          }
        first.push_back(static_cast<int>(bin.size()));
        // one configuration after the other, as the program did before
        for (int iduv = 0; iduv < ermax; ++iduv) {
          const int k = insdst[iduv];
          if (k == 0) continue;
          for (int iduvp = 0; iduvp < ermax; ++iduvp) {
            const int q = insdst[iduvp];
            if (q == 0) continue;
            want[iduvp + ermax * iduv] =
                want[iduvp + ermax * iduv] + weight[c] * double(float(k)) * double(float(q));
          }
        }
      }
      // the three ways through the matrix, from the same start: the
      // same bits (0: the way that suits this execution space; 3, by
      // whole columns, is by columns except with Kokkos Serial)
      const std::vector<double> before = to_host(d_ecorr);
      std::vector<double> by_columns, by_pairs, by_whole_columns;
      for (int method = 3; method >= 0; --method) {
        auto d_work = to_device("ecorr_work", before);
        ermod_ecorr_set_method(method);
        ermod_ecorr_update(ermax, nconf, weight.data(), first.data(), bin.data(), count.data(), d_work.data());
        ermod_ecorr_set_method(0);
        if (method == 3) by_whole_columns = to_host(d_work);
        if (method == 2) by_pairs = to_host(d_work);
        if (method == 1) by_columns = to_host(d_work);
        if (method == 0) Kokkos::deep_copy(d_ecorr, d_work);
      }
      check(round == 0 ? "ecorr_update" : "ecorr_update, again", to_host(d_ecorr), want);
      const std::vector<double> chosen = to_host(d_ecorr);
      const bool same = (std::memcmp(by_columns.data(), by_pairs.data(), by_pairs.size() * sizeof(double)) == 0) &&
                        (std::memcmp(by_columns.data(), by_whole_columns.data(), by_pairs.size() * sizeof(double)) == 0) &&
                        (std::memcmp(by_columns.data(), chosen.data(), chosen.size() * sizeof(double)) == 0);
      std::printf("%-28s by columns, by whole columns and by pairs: %s\n",
                  round == 0 ? "ecorr_update" : "ecorr_update, again", same ? "same bits  ok" : "DIFFERENT  FAIL");
      if (!same) ++nfail;
    }

    ermod_ecorr_divide(ermax, divisor, d_ecorr.data());
    for (auto& v : want) v = v / divisor;
    check("ecorr_divide", to_host(d_ecorr), want);

    ermod_ecorr_clear(ermax, d_ecorr.data());
    check("ecorr_clear", to_host(d_ecorr), std::vector<double>(ermax * ermax, 0.0));

    // ---- the same for frames of the size of a calculation, so that
    // the way by whole columns is the one chosen for a single thread,
    // with more configurations per column than it adds in one pass,
    // and (second case) with the rows taken in several stretches
    for (int shape = 0; shape < 2; ++shape) {
      const int big = (shape == 0) ? 300 : 120;
      const int nconf = (shape == 0) ? 43 : 2100;
      std::vector<double> start(static_cast<std::size_t>(big) * big, 0.0);
      // some bins never occupied, and a matrix that is not empty
      for (int q = 0; q < big; ++q)
        for (int p = 0; p < big; ++p)
          if (q % 5 != 3 && p % 5 != 3) start[p + static_cast<std::size_t>(big) * q] = U(rng);
      std::vector<double> big_want = start, weight(nconf);
      std::vector<int> first(1, 0), bin, count;
      for (int c = 0; c < nconf; ++c) {
        weight[c] = 0.1 + U(rng);
        std::vector<int> insdst(big, 0);
        for (int q = 0; q < big; ++q)
          if (q % 5 != 3 && U(rng) < 0.6) insdst[q] = 1 + int(U(rng) * 300);
        for (int q = 0; q < big; ++q)
          if (insdst[q] != 0) {
            bin.push_back(q);
            count.push_back(insdst[q]);
          }
        first.push_back(static_cast<int>(bin.size()));
        for (int iduv = 0; iduv < big; ++iduv) {
          const int k = insdst[iduv];
          if (k == 0) continue;
          for (int iduvp = 0; iduvp < big; ++iduvp) {
            const int q = insdst[iduvp];
            if (q == 0) continue;
            big_want[iduvp + static_cast<std::size_t>(big) * iduv] =
                big_want[iduvp + static_cast<std::size_t>(big) * iduv] + weight[c] * double(float(k)) * double(float(q));
          }
        }
      }
      std::vector<double> result[4];
      for (int method = 3; method >= 0; --method) {
        auto d_work = to_device("ecorr_work", start);
        ermod_ecorr_set_method(method);
        ermod_ecorr_update(big, nconf, weight.data(), first.data(), bin.data(), count.data(), d_work.data());
        ermod_ecorr_set_method(0);
        result[method] = to_host(d_work);
      }
      const char* const label = (shape == 0) ? "ecorr_update, larger" : "ecorr_update, many";
      check(label, result[0], big_want);
      bool same = true;
      for (int method = 1; method <= 3; ++method)
        same = same && (std::memcmp(result[0].data(), result[method].data(), result[0].size() * sizeof(double)) == 0);
      std::printf("%-28s by columns, by whole columns and by pairs: %s\n", label, same ? "same bits  ok" : "DIFFERENT  FAIL");
      if (!same) ++nfail;
    }

    // ---- residual term and clearing of uvengy
    const int nummol = 12, maxdst = 3, slvmax_alloc = 11;
    const R screen = R(0.31), volume = R(2700.0), pi = R(3.1415926535897932);
    std::vector<R> mol_charge(nummol);
    for (auto& v : mol_charge) v = R(U(rng) - 0.5);
    const std::vector<int> sltlist = {11, 12, 11};
    const std::vector<int> tagpt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12};  // holds a solute
    auto d_mol_charge = to_device("mol_charge", mol_charge);
    auto d_sltlist = to_device("sltlist", sltlist);
    auto d_tagpt = to_device("tagpt", tagpt);

    {
      const int slvmax = int(tagpt.size());
      std::vector<R> uv(slvmax * maxdst);
      for (auto& v : uv) v = R(U(rng));
      std::vector<R> uv_want = uv;
      auto d_uv = to_device("uvengy", uv);
      ermod_residual_ene_soln(maxdst, slvmax, nummol, screen, volume, d_sltlist.data(), d_tagpt.data(),
                              d_mol_charge.data(), d_uv.data());
      for (int cnt = 0; cnt < maxdst; ++cnt)
        for (int k = 0; k < slvmax; ++k) {
          const int tagslt = sltlist[cnt], i = tagpt[k];
          if (i == tagslt) continue;
          const R epcl = pi * mol_charge[tagslt - 1] * mol_charge[i - 1] / screen / screen / volume;
          uv_want[k + slvmax * cnt] = uv_want[k + slvmax * cnt] - epcl;
        }
      check("residual_ene_soln", to_host(d_uv), uv_want);
    }
    {
      const int slvmax = slvmax_alloc, tagslt = 12;
      // one column more than is used: it must stay as it is
      std::vector<R> uv(slvmax * (maxdst + 1));
      for (auto& v : uv) v = R(U(rng));
      std::vector<R> uv_want = uv;
      auto d_uv = to_device("uvengy", uv);
      ermod_residual_ene_refs(tagslt, maxdst, slvmax, nummol, screen, volume, d_mol_charge.data(), d_uv.data());
      for (int cnt = 0; cnt < maxdst; ++cnt)
        for (int k = 0; k < slvmax; ++k) {
          const R epcl = pi * mol_charge[tagslt - 1] * mol_charge[k] / screen / screen / volume;
          uv_want[k + slvmax * cnt] = uv_want[k + slvmax * cnt] - epcl;
        }
      check("residual_ene_refs", to_host(d_uv), uv_want);

      ermod_uvengy_clear(slvmax, maxdst, d_uv.data());
      for (int q = 0; q < slvmax * maxdst; ++q) uv_want[q] = R(0);
      check("uvengy_clear", to_host(d_uv), uv_want);
    }

    // ---- the bins found on the device: where one is given, it is the
    // bin the host finds (ermod::getiduv), and never one for which the
    // host has more to do; and one is given for nearly every energy
    {
      // a mesh of two species: five linearly graduated regions, then,
      // for the second species only, bins of equal ratio
      ermod::EnergyMesh m;
      m.numslv = 2;
      const int stride = ermod::EnergyMesh::regions + 2;
      m.region_idx.assign(stride * 3, 0);
      m.region_pecore.assign(3, 0);
      const double edge[6] = {-20.0, -0.2, 0.0, 0.3, 1.5, 20.0};
      const int nbin[5] = {99, 20, 300, 60, 37};
      for (int pti = 1; pti <= 2; ++pti) {
        const int ncore = (pti == 2) ? 40 : 0;
        int* ridx = &m.region_idx[stride * pti];
        int n = 0;
        ridx[0] = 1;
        for (int r = 0; r < 5; ++r) {
          for (int j = 0; j < nbin[r]; ++j) m.uvcrd.push_back(edge[r] + (edge[r + 1] - edge[r]) * j / nbin[r]);
          n += nbin[r];
          ridx[r + 1] = n + 1;
        }
        // the last coordinate: the edge of the linear part, or the end
        // of the bins of equal ratio
        const double top = 1.0e6;
        for (int j = 0; j < ncore; ++j) m.uvcrd.push_back(edge[5] * std::pow(top / edge[5], double(j) / ncore));
        m.uvcrd.push_back(ncore ? top : edge[5]);
        n += ncore + 1;
        ridx[6] = n;
        m.region_pecore[pti] = ncore;
        m.uvmax.push_back(n);
        m.uvsoft.push_back(nbin[0] + nbin[1] + nbin[2] + nbin[3] + nbin[4]);
      }
      m.ermax = int(m.uvcrd.size());

      const int slvmax = 23, maxdst = 400;
      std::vector<int> species(slvmax);
      for (int k = 0; k < slvmax; ++k) species[k] = (k == 5) ? 0 : 1 + k % 2;  // slot 5: the solute
      std::vector<R> uv(slvmax * maxdst);
      for (int q = 0; q < slvmax * maxdst; ++q) {
        const int kind = q % 10;
        const double x = U(rng);
        const std::vector<double>& c = m.uvcrd;
        const double at = c[std::size_t(x * (c.size() - 1))];
        R v;
        if (kind < 4) v = R(-19.9 + 39.8 * x);                    // the linear part
        else if (kind < 6) v = R(-0.2 + 0.5 * x);                 // its finest bins
        else if (kind == 6) v = R(20.0 * std::pow(4.0e4, x));     // equal ratios (second species)
        else if (kind == 7) v = R(at);                            // on an edge
        else if (kind == 8) v = std::nextafter(R(at), R(x < 0.5 ? -1e30 : 1e30));  // next to one
        else v = R(x < 0.3 ? -25.0 : x < 0.6 ? 3.0e7 : 20.0);     // outside, and at the end of the linear part
        uv[q] = v;
      }
      auto d_uv = to_device("uvengy", uv);
      for (int variant = 0; variant < 4; ++variant) {
        const bool soln = (variant % 2 == 1);
        m.regular = (variant < 2);
        std::vector<int> bins(slvmax * maxdst, -7);
        auto d_bins = to_device("bins", bins);
        ermod_energy_bins(soln ? 1 : 0, m.regular ? 1 : 0, m.numslv, m.ermax, stride, m.uvcrd.data(), m.uvmax.data(),
                          m.uvsoft.data(), m.region_idx.data(), m.region_pecore.data(), species.data(), maxdst,
                          slvmax, d_uv.data(), d_bins.data());
        bins = to_host(d_bins);
        int given = 0, wrong = 0, plain = 0, plain_given = 0;
        for (int q = 0; q < slvmax * maxdst; ++q) {
          const int pti = species[q % slvmax];
          int iduv = 0;
          bool top = false;
          const ermod::MeshStatus st =
              (pti > 0) ? ermod::getiduv(m, soln ? ermod::SLT_SOLN : ermod::SLT_REFS_RIGID, pti, uv[q], iduv, top)
                        : ermod::MeshStatus::eng_bug;
          if (bins[q] != 0) {
            ++given;
            if (bins[q] < 0 || st != ermod::MeshStatus::ok || top || iduv != bins[q]) ++wrong;
          }
          // an energy in the linear part, away from the edges: no reason not to give its bin
          if (q % 10 < 4 && pti > 0) {
            ++plain;
            if (bins[q] != 0) ++plain_given;
          }
        }
        const bool ok = (wrong == 0) && (plain_given > plain - plain / 1000 - 2);
        if (!ok) ++nfail;
        std::printf("energy_bins %-8s %-9s %5d of %5d given, %d wrong; ordinary energies: %d of %d given  %s\n",
                    soln ? "solution" : "refs", m.regular ? "regular" : "read mesh", given, slvmax * maxdst, wrong,
                    plain_given, plain, ok ? "ok" : "FAIL");

        // the molecules counted on the device against going through
        // them here: counts, the sums of the species (the same bits),
        // the extremes, and how many bins are left to the host
        {
          const std::vector<int> self_slot(maxdst, 5);
          std::vector<int> counts(std::size_t(m.ermax) * maxdst, -3), undecided(maxdst, -3);
          std::vector<R> sum(std::size_t(m.numslv) * maxdst, R(7)), least = sum, most = sum;
          ermod_energy_counts(m.numslv, m.ermax, maxdst, slvmax, species.data(), self_slot.data(), d_uv.data(),
                              d_bins.data(), counts.data(), sum.data(), least.data(), most.data(), undecided.data());
          int bad = 0, complete = 0;
          for (int cnt = 0; cnt < maxdst; ++cnt) {
            std::vector<int> want(m.ermax, 0);
            std::vector<R> want_sum(m.numslv, R(0)), want_least(m.numslv, std::numeric_limits<R>::max()),
                want_most(m.numslv, -std::numeric_limits<R>::max());
            int open = 0;
            for (int k = 0; k < slvmax; ++k) {
              if (k == 5) continue;
              const int iduv = bins[k + slvmax * cnt], pti = species[k];
              if (iduv <= 0) {
                ++open;
                continue;
              }
              const R v = uv[k + slvmax * cnt];
              ++want[iduv - 1];
              want_sum[pti - 1] = want_sum[pti - 1] + v;
              want_least[pti - 1] = std::min(want_least[pti - 1], v);
              want_most[pti - 1] = std::max(want_most[pti - 1], v);
            }
            if (open == 0) ++complete;
            if (undecided[cnt] != open ||
                std::memcmp(want.data(), &counts[std::size_t(m.ermax) * cnt], m.ermax * sizeof(int)) != 0 ||
                std::memcmp(want_sum.data(), &sum[std::size_t(m.numslv) * cnt], m.numslv * sizeof(R)) != 0 ||
                std::memcmp(want_least.data(), &least[std::size_t(m.numslv) * cnt], m.numslv * sizeof(R)) != 0 ||
                std::memcmp(want_most.data(), &most[std::size_t(m.numslv) * cnt], m.numslv * sizeof(R)) != 0)
              ++bad;
          }
          std::printf("energy_counts %-8s %-9s %d configurations, %d with every bin known; %d differ  %s\n",
                      soln ? "solution" : "refs", m.regular ? "regular" : "read mesh", maxdst, complete, bad,
                      bad == 0 ? "ok" : "FAIL");
          if (bad != 0) ++nfail;
        }
      }
    }
    ermod::engproc_release();  // the lists of ecorr_update on the device
  }
  Kokkos::finalize();
  std::printf(nfail ? "FAILED (%d)\n" : "ALL OK\n", nfail);
  return nfail;
}
