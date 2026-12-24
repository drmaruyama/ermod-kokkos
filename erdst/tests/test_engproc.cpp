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

#include "ermod_kokkos.hpp"

using R = ermod::real_t;

extern "C" {
void ermod_uvengy_clear(int slvmax, int maxdst, R* uvengy);
void ermod_ecorr_clear(int ermax, double* ecorr);
void ermod_ecorr_multiply(int ermax, double factor, double* ecorr);
void ermod_ecorr_divide(int ermax, double divisor, double* ecorr);
void ermod_ecorr_update(int ermax, int nconf, const double* weight, const int* first, const int* bin,
                        const int* count, double* ecorr);
void ermod_ecorr_set_method(int method);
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
      // the two ways through the matrix, from the same start: the
      // same bits (0: the way that suits this execution space)
      const std::vector<double> before = to_host(d_ecorr);
      std::vector<double> by_columns, by_pairs;
      for (int method = 2; method >= 0; --method) {
        auto d_work = to_device("ecorr_work", before);
        ermod_ecorr_set_method(method);
        ermod_ecorr_update(ermax, nconf, weight.data(), first.data(), bin.data(), count.data(), d_work.data());
        ermod_ecorr_set_method(0);
        if (method == 2) by_pairs = to_host(d_work);
        if (method == 1) by_columns = to_host(d_work);
        if (method == 0) Kokkos::deep_copy(d_ecorr, d_work);
      }
      check(round == 0 ? "ecorr_update" : "ecorr_update, again", to_host(d_ecorr), want);
      const std::vector<double> chosen = to_host(d_ecorr);
      const bool same = (std::memcmp(by_columns.data(), by_pairs.data(), by_pairs.size() * sizeof(double)) == 0) &&
                        (std::memcmp(by_columns.data(), chosen.data(), chosen.size() * sizeof(double)) == 0);
      std::printf("%-28s by columns and by pairs: %s\n", round == 0 ? "ecorr_update" : "ecorr_update, again",
                  same ? "same bits  ok" : "DIFFERENT  FAIL");
      if (!same) ++nfail;
    }

    ermod_ecorr_divide(ermax, divisor, d_ecorr.data());
    for (auto& v : want) v = v / divisor;
    check("ecorr_divide", to_host(d_ecorr), want);

    ermod_ecorr_clear(ermax, d_ecorr.data());
    check("ecorr_clear", to_host(d_ecorr), std::vector<double>(ermax * ermax, 0.0));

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
    ermod::engproc_release();  // the lists of ecorr_update on the device
  }
  Kokkos::finalize();
  std::printf(nfail ? "FAILED (%d)\n" : "ALL OK\n", nfail);
  return nfail;
}
