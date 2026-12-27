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

// The GPU kernels of engproc.F90: housekeeping of the energy array
// uvengy and of the correlation histogram ecorr, the update of that
// histogram, and the residual (net-charge) term of the Ewald energy.
//
// As in realcal.cpp, the arrays are the arrays of the main program
// resident on the device, used in place.
//
//   uvengy (slvmax, maxdst)    solute-solvent energies, working precision
//   ecorr  (ermax, ermax)      correlation histogram, always double

#include "ermod_kokkos.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ermod::real_t;
using ermod::ResidentView;

// number of elements of an n1 x n2 array, checked to fit the kernel index
int flat_size(const int n1, const int n2) {
  const std::int64_t n = static_cast<std::int64_t>(n1) * n2;
  if (n > std::numeric_limits<int>::max())
    Kokkos::abort("ermod engproc: array too large for one kernel");
  return static_cast<int>(n);
}

// Device copies of the lists of ermod_ecorr_update. They only grow, so
// that they are not allocated for every frame.
struct CorrScratch {
  ermod::DeviceView<double*> weight;
  ermod::DeviceView<int*> first, bin, count, col_first, col_conf, col_count;
  // for the "pairs" method: the bins occupied in some configuration,
  // the place of every list entry's bin among them, and the table
  // (configuration, occupied bin) of the molecules in the bin
  ermod::DeviceView<int*> active, slot;
  ermod::DeviceView<int**> dense;
  // for the trial with blocks of rows: the same table the other way
  // round, (occupied bin, configuration), as single-precision numbers
  // and with the rows filled up to a multiple of the block
  ermod::DeviceView<float**> rows;
  // the same in double precision, and what the trial without lists by
  // column needs: the place of every bin among the occupied ones
  ermod::DeviceView<double**> rows_double;
  ermod::DeviceView<int*> place;
  std::vector<int> place_host, active_host;

  template <class V>
  static void grow(V& view, const char* name, const std::size_t n) {
    if (view.extent(0) >= n) return;
    view = V();  // released before the larger one is made
    view = V(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), n + n / 2);
  }
  void reserve(const int ermax, const int nconf, const int nent) {
    grow(weight, "ermod::ecorr::weight", nconf);
    grow(first, "ermod::ecorr::first", static_cast<std::size_t>(nconf) + 1);
    grow(bin, "ermod::ecorr::bin", nent);
    grow(count, "ermod::ecorr::count", nent);
    grow(col_first, "ermod::ecorr::col_first", static_cast<std::size_t>(ermax) + 1);
    grow(col_conf, "ermod::ecorr::col_conf", nent);
    grow(col_count, "ermod::ecorr::col_count", nent);
  }
};

CorrScratch& corr_scratch() {
  static CorrScratch s;
  return s;
}

// the first n elements of a host array into a device array
template <class T>
void to_device(const ermod::DeviceView<T*>& view, const T* host, const int n) {
  Kokkos::deep_copy(Kokkos::subview(view, std::pair<int, int>(0, n)),
                    ermod::FortranView<const T*>(host, n));
}

}  // namespace

// Device copies of the mesh for ermod_energy_bins.
struct BinScratch {
  ermod::DeviceView<double*> uvcrd;
  ermod::DeviceView<int*> first, uvmax, uvsoft, region_idx, region_pecore, species;
};
BinScratch& bin_scratch() {
  static BinScratch s;
  return s;
}

// How ermod_ecorr_update goes through the matrix: 0 = as suits the
// execution space, 1 = by columns, 2 = by pairs of bins, 3 = by whole
// columns (Kokkos Serial only; elsewhere the same as 1), 4 to 6 = by
// pairs with the rows in blocks (trials, see ermod_ecorr_update). 1 to
// 6 are for the tests.
int& corr_method() {
  static int method = 0;
  return method;
}

// Trial and measurement, for a device with many threads.
//   ERMOD_CORR_TRIAL   where the matrix would be gone through by
//                      pairs, it is gone through by pairs with the
//                      rows in blocks: 1 = with the lists by column,
//                      2 = without them, 3 = as 2 with the table in
//                      double precision (see ermod_ecorr_update)
//   ERMOD_CORR_TIMING  set: every step of ermod_ecorr_update waits for
//                      the device before the clock is read, and the
//                      sums are printed at the end of the run
bool env_set(const char* name) {
  const char* env = std::getenv(name);
  return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
}
int corr_trial() {
  static const int way = [] {
    const char* env = std::getenv("ERMOD_CORR_TRIAL");
    if (env == nullptr || env[0] == '\0') return 0;
    const int v = std::atoi(env);
    return (v >= 1 && v <= 3) ? v : 0;
  }();
  return way;
}
bool corr_timing() {
  static const bool on = env_set("ERMOD_CORR_TIMING");
  return on;
}
struct CorrTimes {
  enum Step { lists, to_device, table, kernel, nstep };
  double seconds[nstep] = {0, 0, 0, 0};
  long calls = 0, in_blocks = 0, by_pairs = 0, without_lists = 0;
  double nconf = 0, nent = 0, nactive = 0, ermax = 0;
};
CorrTimes& corr_times() {
  static CorrTimes t;
  return t;
}
void corr_times_print() {
  CorrTimes& t = corr_times();
  if (corr_timing() && t.calls > 0) {
    static const char* const names[CorrTimes::nstep] = {
        "lists made on the host", "lists to the device", "table of the occupied bins", "additions (kernel)"};
    double total = 0;
    for (int i = 0; i < CorrTimes::nstep; ++i) total += t.seconds[i];
    const double n = static_cast<double>(t.calls);
    std::fprintf(stderr,
                 "\nCorrelation matrix (ERMOD_CORR_TIMING): %ld calls (%ld by pairs, %ld by pairs with the rows in "
                 "blocks, %ld of these without lists by column)\n"
                 "   a call on average: %.0f configurations, %.0f bins of %.0f occupied in some configuration, %.1f "
                 "in one\n"
                 "   seconds\n",
                 t.calls, t.by_pairs, t.in_blocks, t.without_lists, t.nconf / n, t.nactive / n, t.ermax / n,
                 t.nconf > 0 ? t.nent / t.nconf : 0.0);
    for (int i = 0; i < CorrTimes::nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], t.seconds[i],
                   total > 0 ? 100.0 * t.seconds[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }
  t = CorrTimes();
}

// rows taken together by one thread in the trial
constexpr int corr_block = 16;

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#define ERMOD_RESTRICT __restrict
#else
#define ERMOD_RESTRICT
#endif

// The correlation histogram by whole columns, for a single thread on
// the host (see ermod_ecorr_update). ecorr is the matrix itself;
// active (nactive) are the bins occupied in some configuration, in
// ascending order; the other arguments are the lists of
// ermod_ecorr_update, on the host.
//
// table(a, c) = molecules of configuration c in bin active(a), as the
// single-precision number the terms are made of, 0 if there are none.
// For a column q, rows active(a) are taken out of the matrix side by
// side, and each configuration c that occupies q adds wk * table(a, c)
// to all of them: a loop over plain arrays without indices, which the
// compiler turns into vector instructions. Eight configurations are
// added in one pass over the rows, one after the other for each row.
//
// The rows are taken a stretch at a time, all columns for one stretch
// before the next, so that the part of the table in use stays in the
// cache of the processor.
//
// A row the configuration does not occupy gets wk * 0 added, which
// leaves the element as it is: adding zero of either sign changes
// nothing but -0 into +0, and an element is never -0 (the matrix
// starts from 0, and a sum is -0 only if both its terms are). The
// other rows get the term of the other ways, in the same order.

// col[a] += w[i] * d[i][a] for a < n, for i = 0 .. 7 in this order
// for every a
void add_eight(const int n, double* ERMOD_RESTRICT col, const float* const* d, const double* w) {
  const float* ERMOD_RESTRICT d0 = d[0];
  const float* ERMOD_RESTRICT d1 = d[1];
  const float* ERMOD_RESTRICT d2 = d[2];
  const float* ERMOD_RESTRICT d3 = d[3];
  const float* ERMOD_RESTRICT d4 = d[4];
  const float* ERMOD_RESTRICT d5 = d[5];
  const float* ERMOD_RESTRICT d6 = d[6];
  const float* ERMOD_RESTRICT d7 = d[7];
  const double w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7];
  for (int a = 0; a < n; ++a) {
    double v = col[a];
    v = v + w0 * static_cast<double>(d0[a]);
    v = v + w1 * static_cast<double>(d1[a]);
    v = v + w2 * static_cast<double>(d2[a]);
    v = v + w3 * static_cast<double>(d3[a]);
    v = v + w4 * static_cast<double>(d4[a]);
    v = v + w5 * static_cast<double>(d5[a]);
    v = v + w6 * static_cast<double>(d6[a]);
    v = v + w7 * static_cast<double>(d7[a]);
    col[a] = v;
  }
}

// col[a] += w * d[a] for a < n
void add_one(const int n, double* ERMOD_RESTRICT col, const float* ERMOD_RESTRICT d, const double w) {
  for (int a = 0; a < n; ++a) col[a] = col[a] + w * static_cast<double>(d[a]);
}

void ecorr_by_whole_columns(const int ermax, const int nconf, const int nactive, const int* active,
                            const double* weight, const int* first, const int* bin, const int* count,
                            const int* col_first, const int* col_conf, const int* col_count, double* ecorr,
                            std::vector<float>& table, std::vector<double>& factor, std::vector<double>& column) {
  const std::size_t na = static_cast<std::size_t>(nactive);
  std::vector<int> place(static_cast<std::size_t>(ermax), -1);
  for (int a = 0; a < nactive; ++a) place[active[a]] = a;
  table.assign(na * static_cast<std::size_t>(nconf), 0.0f);
  for (int c = 0; c < nconf; ++c) {
    float* const row = table.data() + na * static_cast<std::size_t>(c);
    for (int r = first[c]; r < first[c + 1]; ++r) row[place[bin[r]]] = static_cast<float>(count[r]);
  }
  // as in Fortran: engnmfc * real(k) * real(q), with the counts
  // converted through single precision; wk = engnmfc * real(k) for
  // every entry of the lists of the columns
  const int nent = col_first[ermax];
  factor.resize(static_cast<std::size_t>(nent));
  for (int e = 0; e < nent; ++e)
    factor[e] = weight[col_conf[e]] * static_cast<double>(static_cast<float>(col_count[e]));

  // rows per stretch: the stretches of all configurations in a quarter
  // of a megabyte
  int stretch = static_cast<int>((std::size_t(1) << 18) / (sizeof(float) * static_cast<std::size_t>(nconf)));
  stretch = std::max(32, std::min(stretch, nactive)) / 8 * 8;
  column.resize(static_cast<std::size_t>(stretch));
  double* const col = column.data();
  const float* const tab = table.data();
  const double* const wk = factor.data();

  for (int a0 = 0; a0 < nactive; a0 += stretch) {
    const int n = std::min(stretch, nactive - a0);
    const int* const rows = active + a0;
    for (int aq = 0; aq < nactive; ++aq) {
      const int iduv = active[aq];
      double* const whole = ecorr + static_cast<std::size_t>(ermax) * iduv;
      for (int a = 0; a < n; ++a) col[a] = whole[rows[a]];
      const int end = col_first[iduv + 1];
      int e = col_first[iduv];
      for (; e + 8 <= end; e += 8) {
        const float* d[8];
        for (int i = 0; i < 8; ++i) d[i] = tab + na * static_cast<std::size_t>(col_conf[e + i]) + a0;
        add_eight(n, col, d, wk + e);
      }
      for (; e < end; ++e) add_one(n, col, tab + na * static_cast<std::size_t>(col_conf[e]) + a0, wk[e]);
      for (int a = 0; a < n; ++a) whole[rows[a]] = col[a];
    }
  }
}

// work space of ecorr_by_whole_columns
struct WholeColumns {
  std::vector<float> table;
  std::vector<double> factor, column;
};
WholeColumns& whole_columns() {
  static WholeColumns w;
  return w;
}

namespace {

// ermod_ecorr_update by pairs with the rows in blocks, without lists
// by column (a trial, described there). False if the table would be
// too large.
template <class Number>
bool ecorr_blocks_without_lists(const int ermax, const int nconf, const int nent, const double* weight_p,
                                const int* first_p, const int* bin_p, const int* count_p, double* ecorr_p,
                                ermod::DeviceView<Number**>& table) {
  const bool timing = corr_timing();
  CorrTimes& times = corr_times();
  Kokkos::Timer timer;
  const auto lap = [&](const CorrTimes::Step step) {
    if (!timing) return;
    Kokkos::fence("ermod::ecorr_timing");
    times.seconds[step] += timer.seconds();
    timer.reset();
  };

  // ---- host: which bins are occupied in some configuration
  CorrScratch& scratch = corr_scratch();
  std::vector<int>& place = scratch.place_host;
  std::vector<int>& active = scratch.active_host;
  place.assign(ermax, 0);
  for (int e = 0; e < nent; ++e) place[bin_p[e]] = 1;
  active.clear();
  for (int q = 0; q < ermax; ++q) {
    if (place[q] != 0) {
      place[q] = static_cast<int>(active.size());
      active.push_back(q);
    } else {
      place[q] = -1;
    }
  }
  const int nactive = static_cast<int>(active.size());
  const int nblock = (nactive + corr_block - 1) / corr_block;
  const int npad = nblock * corr_block;
  if (static_cast<std::size_t>(npad) * nconf * sizeof(Number) > (std::size_t(1) << 30)) return false;
  if (timing) {
    ++times.calls;
    times.nconf += nconf;
    times.nent += nent;
    times.nactive += nactive;
    times.ermax += ermax;
  }
  lap(CorrTimes::lists);

  // ---- to the device
  CorrScratch::grow(scratch.weight, "ermod::ecorr::weight", nconf);
  CorrScratch::grow(scratch.first, "ermod::ecorr::first", static_cast<std::size_t>(nconf) + 1);
  CorrScratch::grow(scratch.bin, "ermod::ecorr::bin", nent);
  CorrScratch::grow(scratch.count, "ermod::ecorr::count", nent);
  CorrScratch::grow(scratch.active, "ermod::ecorr::active", nactive);
  CorrScratch::grow(scratch.place, "ermod::ecorr::place", ermax);
  to_device(scratch.weight, weight_p, nconf);
  to_device(scratch.first, first_p, nconf + 1);
  to_device(scratch.bin, bin_p, nent);
  to_device(scratch.count, count_p, nent);
  to_device(scratch.active, active.data(), nactive);
  to_device(scratch.place, place.data(), ermax);
  const ermod::DeviceView<const double*> weight = scratch.weight;
  const ermod::DeviceView<const int*> first = scratch.first, bin = scratch.bin, count = scratch.count,
                                      act = scratch.active, plc = scratch.place;
  lap(CorrTimes::to_device);

  // ---- rows(a, c) = molecules in the a-th occupied bin in
  // configuration c; one thread per list entry, which finds its
  // configuration in the list of the first entries
  if (table.extent(0) < static_cast<std::size_t>(npad) || table.extent(1) < static_cast<std::size_t>(nconf)) {
    table = ermod::DeviceView<Number**>();
    table = ermod::DeviceView<Number**>(
        Kokkos::view_alloc(std::string("ermod::ecorr::rows"), Kokkos::WithoutInitializing), npad + npad / 4 + corr_block,
        nconf);
  }
  const ermod::DeviceView<Number**> rows = table;
  Kokkos::deep_copy(rows, Number(0));
  Kokkos::parallel_for(
      "ermod::ecorr_update::rows", Kokkos::RangePolicy<ermod::ExecSpace>(0, nent),
      KOKKOS_LAMBDA(const int r) {
        int lo = 0, hi = nconf;  // first(lo) <= r < first(hi)
        while (hi - lo > 1) {
          const int mid = lo + (hi - lo) / 2;
          if (first(mid) <= r)
            lo = mid;
          else
            hi = mid;
        }
        rows(plc(bin(r)), lo) = static_cast<Number>(static_cast<float>(count(r)));
      });
  lap(CorrTimes::table);

  // ---- one thread per column and block of rows
  const ResidentView<double**> ecorr(ecorr_p, ermax, ermax);
  const std::int64_t nthread = static_cast<std::int64_t>(nactive) * nblock;
  Kokkos::parallel_for(
      "ermod::ecorr_update::blocks", Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nthread),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const int a = static_cast<int>(idx / nblock);  // column
        const int row0 = static_cast<int>(idx - static_cast<std::int64_t>(a) * nblock) * corr_block;
        const int iduv = act(a);
        double sum[corr_block];
        for (int b = 0; b < corr_block; ++b) sum[b] = (row0 + b < nactive) ? ecorr(act(row0 + b), iduv) : 0.0;
        for (int c = 0; c < nconf; ++c) {
          const Number k = rows(a, c);
          if (k == Number(0)) continue;
          const double wk = weight(c) * static_cast<double>(k);
          for (int b = 0; b < corr_block; ++b) {
            const Number q = rows(row0 + b, c);
            if (q != Number(0)) sum[b] = sum[b] + wk * static_cast<double>(q);
          }
        }
        for (int b = 0; b < corr_block; ++b)
          if (row0 + b < nactive) ecorr(act(row0 + b), iduv) = sum[b];
      });
  Kokkos::fence("ermod::ecorr_update");
  lap(CorrTimes::kernel);
  if (timing) {
    ++times.in_blocks;
    ++times.without_lists;
  }
  return true;
}

}  // namespace

namespace ermod {
void engproc_release() {
  whole_columns() = WholeColumns();
  corr_scratch() = CorrScratch();
  bin_scratch() = BinScratch();
  corr_times_print();
}
}  // namespace ermod

extern "C" {

// uvengy(1:slvmax, 1:maxdst) = 0
void ermod_uvengy_clear(int slvmax, int maxdst, ermod::real_t* uvengy_p) {
  if (slvmax <= 0 || maxdst <= 0) return;
  const ResidentView<real_t*> uvengy(uvengy_p, flat_size(slvmax, maxdst));
  Kokkos::deep_copy(ermod::ExecSpace(), uvengy, real_t(0));
  Kokkos::fence("ermod::uvengy_clear");
}

// ecorr = 0
void ermod_ecorr_clear(int ermax, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::deep_copy(ermod::ExecSpace(), ecorr, 0.0);
  Kokkos::fence("ermod::ecorr_clear");
}

// ecorr = ecorr * factor
void ermod_ecorr_multiply(int ermax, double factor, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::parallel_for(
      "ermod::ecorr_multiply",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(ermax, ermax)),
      KOKKOS_LAMBDA(const int q) { ecorr(q) = ecorr(q) * factor; });
  Kokkos::fence("ermod::ecorr_multiply");
}

// ecorr = ecorr / divisor. Kept apart from the multiplication: dividing
// and multiplying by the reciprocal do not round alike.
void ermod_ecorr_divide(int ermax, double divisor, double* ecorr_p) {
  if (ermax <= 0) return;
  const ResidentView<double*> ecorr(ecorr_p, flat_size(ermax, ermax));
  Kokkos::parallel_for(
      "ermod::ecorr_divide",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(ermax, ermax)),
      KOKKOS_LAMBDA(const int q) { ecorr(q) = ecorr(q) / divisor; });
  Kokkos::fence("ermod::ecorr_divide");
}

// Correlation histogram of the solute configurations of a frame:
//   ecorr(p, q) += weight(c) * insdst(q, c) * insdst(p, c)
// for every configuration c and every pair of bins it occupies, the
// configurations in ascending order for every element of ecorr.
//
// A configuration occupies few of the ermax bins, hence the lists:
// configuration c occupies the bins bin(first(c) .. first(c + 1) - 1),
// in ascending order, with count(...) molecules in each. All arrays
// are on the host; indices start from 0.
//
// Three ways to go through the matrix, with the same terms in the same
// order for every element, hence the same result:
//
//   by columns: one thread per column q, which walks through the
//     configurations that occupy bin q and, for each, through the bins
//     it occupies. Nothing but the additions themselves is done.
//   by whole columns: the same walk, but a configuration adds to all
//     the rows occupied in some configuration of the frame, zero to
//     those it does not occupy itself (ecorr_by_whole_columns). More
//     additions, each of them several times cheaper: no indices, hence
//     vector instructions. The way for a single thread (Kokkos Serial)
//     unless the configurations have few bins in common, in which case
//     it is by columns.
//   by pairs: one thread per element (p, q) of the bins occupied in
//     at least one configuration, which walks through the
//     configurations that occupy bin q and looks up in a table whether
//     they occupy bin p as well. More look-ups than additions, but no
//     thread has more to do than the number of configurations, while
//     by columns the thread of a bin occupied in every configuration
//     does a large part of all the work alone; the way for a GPU.
//
//   by pairs with the rows in blocks (a trial): one thread per column
//     q and block of 16 rows. The table is kept the other way round,
//     the bins of a configuration next to each other, so that the 16
//     numbers a thread needs for a configuration are fetched together;
//     the weight of the configuration is worked out once for the 16
//     rows.
//
//   the same without lists by column (a trial): the thread of a
//     column goes through all the configurations and takes from the
//     table whether, and with how many molecules, a configuration
//     occupies its bin. The host then has no lists by column to make
//     and to send, only to find which bins are occupied at all. The
//     table is filled with one thread per list entry. Methods 5 (table
//     in single precision) and 6 (in double precision, so that no
//     number is converted in the additions).
//
// The list of configurations per column is made here.
void ermod_ecorr_set_method(int method) { corr_method() = method; }

void ermod_ecorr_update(int ermax, int nconf, const double* weight_p, const int* first_p,
                        const int* bin_p, const int* count_p, double* ecorr_p) {
  if (ermax <= 0 || nconf <= 0) return;
  const int nent = first_p[nconf];
  if (nent <= 0) return;

  // ---- trial: by pairs with the rows in blocks, without lists by
  // column
  {
    int direct = 0;
    if (corr_method() == 5 || corr_method() == 6) direct = corr_method() - 4;
    if (corr_method() == 0 && ermod::many_thread_paths() && corr_trial() >= 2) direct = corr_trial() - 1;
    if (direct == 1 && ecorr_blocks_without_lists<float>(ermax, nconf, nent, weight_p, first_p, bin_p, count_p, ecorr_p,
                                                         corr_scratch().rows))
      return;
    if (direct == 2 && ecorr_blocks_without_lists<double>(ermax, nconf, nent, weight_p, first_p, bin_p, count_p,
                                                          ecorr_p, corr_scratch().rows_double))
      return;
  }

  // for ERMOD_CORR_TIMING: the time since the last lap goes to a step
  const bool timing = corr_timing();
  CorrTimes& times = corr_times();
  Kokkos::Timer timer;
  const auto lap = [&](const CorrTimes::Step step) {
    if (!timing) return;
    Kokkos::fence("ermod::ecorr_timing");
    times.seconds[step] += timer.seconds();
    timer.reset();
  };

  // ---- the configurations of every column, in ascending order
  std::vector<int> col_first(static_cast<std::size_t>(ermax) + 1, 0);
  for (int e = 0; e < nent; ++e) ++col_first[bin_p[e] + 1];
  for (int q = 0; q < ermax; ++q) col_first[q + 1] += col_first[q];
  std::vector<int> col_conf(nent), col_count(nent), fill(col_first.begin(), col_first.end() - 1);
  for (int c = 0; c < nconf; ++c)
    for (int e = first_p[c]; e < first_p[c + 1]; ++e) {
      const int at = fill[bin_p[e]]++;
      col_conf[at] = c;
      col_count[at] = count_p[e];
    }

  // ---- which way
  bool by_pairs = (corr_method() == 2 || corr_method() == 4);
  if (corr_method() == 0) by_pairs = ermod::many_thread_paths();
  const bool in_blocks = (corr_method() == 4) || (corr_method() == 0 && by_pairs && corr_trial() == 1);
  // the bins occupied in some configuration: only these rows and
  // columns of the matrix change
  std::vector<int> active;
  for (int q = 0; q < ermax; ++q)
    if (col_first[q + 1] > col_first[q]) active.push_back(q);
  const int nactive = static_cast<int>(active.size());

#if defined(KOKKOS_ENABLE_SERIAL)
  // by whole columns: for one thread on the host, where the matrix of
  // the device is the matrix of the host
  if (std::is_same_v<ermod::ExecSpace, Kokkos::Serial> && !by_pairs && corr_method() != 1) {
    // additions by whole columns and by columns; the first are taken
    // to be 3 times cheaper each (measured: 5)
    double whole = 0, listed = 0;
    for (int c = 0; c < nconf; ++c) {
      const double bins = static_cast<double>(first_p[c + 1] - first_p[c]);
      whole += bins * nactive;
      listed += bins * bins;
    }
    const std::size_t table_bytes = static_cast<std::size_t>(nconf) * nactive * sizeof(float);
    const bool pays = (whole <= 3.0 * listed) && table_bytes <= (std::size_t(1) << 30);
    if (pays || corr_method() == 3) {
      ecorr_by_whole_columns(ermax, nconf, nactive, active.data(), weight_p, first_p, bin_p, count_p, col_first.data(),
                             col_conf.data(), col_count.data(), ecorr_p, whole_columns().table, whole_columns().factor,
                             whole_columns().column);
      return;
    }
  }
#endif

  if (timing) {
    ++times.calls;
    times.nconf += nconf;
    times.nent += nent;
    times.nactive += nactive;
    times.ermax += ermax;
  }
  lap(CorrTimes::lists);

  // ---- to the device
  CorrScratch& scratch = corr_scratch();
  scratch.reserve(ermax, nconf, nent);
  to_device(scratch.weight, weight_p, nconf);
  to_device(scratch.first, first_p, nconf + 1);
  to_device(scratch.bin, bin_p, nent);
  to_device(scratch.count, count_p, nent);
  to_device(scratch.col_first, col_first.data(), ermax + 1);
  to_device(scratch.col_conf, col_conf.data(), nent);
  to_device(scratch.col_count, col_count.data(), nent);
  const ermod::DeviceView<const double*> weight = scratch.weight;
  const ermod::DeviceView<const int*> first = scratch.first, bin = scratch.bin, count = scratch.count;
  const ermod::DeviceView<const int*> cfirst = scratch.col_first, cconf = scratch.col_conf,
                                      ccount = scratch.col_count;

  const ResidentView<double**> ecorr(ecorr_p, ermax, ermax);
  // the table of the pairs method must be of a reasonable size
  const std::size_t dense_bytes = static_cast<std::size_t>(nconf) * nactive * sizeof(int);
  if (dense_bytes > (std::size_t(1) << 30)) by_pairs = false;

  lap(CorrTimes::to_device);

  if (!by_pairs) {
    Kokkos::parallel_for(
        "ermod::ecorr_update", Kokkos::RangePolicy<ermod::ExecSpace>(0, ermax),
        KOKKOS_LAMBDA(const int iduv) {
          for (int e = cfirst(iduv); e < cfirst(iduv + 1); ++e) {
            const int c = cconf(e);
            // as in Fortran: engnmfc * real(k) * real(q), with the counts
            // converted through single precision
            const double wk = weight(c) * static_cast<double>(static_cast<float>(ccount(e)));
            for (int r = first(c); r < first(c + 1); ++r) {
              const int iduvp = bin(r);
              ecorr(iduvp, iduv) =
                  ecorr(iduvp, iduv) + wk * static_cast<double>(static_cast<float>(count(r)));
            }
          }
        });
    Kokkos::fence("ermod::ecorr_update");
    lap(CorrTimes::kernel);
    return;
  }

  // ---- by pairs: dense(c, a) = molecules in the a-th occupied bin in
  // configuration c
  {
    std::vector<int> place(ermax, -1), slot(nent);
    for (int a = 0; a < nactive; ++a) place[active[a]] = a;
    for (int e = 0; e < nent; ++e) slot[e] = place[bin_p[e]];
    CorrScratch::grow(scratch.active, "ermod::ecorr::active", nactive);
    CorrScratch::grow(scratch.slot, "ermod::ecorr::slot", nent);
    to_device(scratch.active, active.data(), nactive);
    to_device(scratch.slot, slot.data(), nent);
  }
  const ermod::DeviceView<const int*> act = scratch.active, slot = scratch.slot;

  if (in_blocks) {
    // ---- trial: rows(a, c) = molecules in the a-th occupied bin in
    // configuration c, zero for the rows that fill up the last block
    const int nblock = (nactive + corr_block - 1) / corr_block;
    const int npad = nblock * corr_block;
    if (scratch.rows.extent(0) < static_cast<std::size_t>(npad) ||
        scratch.rows.extent(1) < static_cast<std::size_t>(nconf)) {
      scratch.rows = ermod::DeviceView<float**>();
      scratch.rows = ermod::DeviceView<float**>(
          Kokkos::view_alloc(std::string("ermod::ecorr::rows"), Kokkos::WithoutInitializing), npad + npad / 4 + corr_block,
          nconf);
    }
    const ermod::DeviceView<float**> rows = scratch.rows;
    Kokkos::deep_copy(rows, 0.0f);
    Kokkos::parallel_for(
        "ermod::ecorr_update::rows", Kokkos::RangePolicy<ermod::ExecSpace>(0, nconf),
        KOKKOS_LAMBDA(const int c) {
          for (int r = first(c); r < first(c + 1); ++r) rows(slot(r), c) = static_cast<float>(count(r));
        });
    lap(CorrTimes::table);
    const std::int64_t nthread = static_cast<std::int64_t>(nactive) * nblock;
    Kokkos::parallel_for(
        "ermod::ecorr_update::blocks",
        Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nthread),
        KOKKOS_LAMBDA(const std::int64_t idx) {
          const int a = static_cast<int>(idx / nblock);  // column
          const int row0 = static_cast<int>(idx - static_cast<std::int64_t>(a) * nblock) * corr_block;
          const int iduv = act(a);
          double sum[corr_block];
          for (int b = 0; b < corr_block; ++b) sum[b] = (row0 + b < nactive) ? ecorr(act(row0 + b), iduv) : 0.0;
          for (int e = cfirst(iduv); e < cfirst(iduv + 1); ++e) {
            const int c = cconf(e);
            const double wk = weight(c) * static_cast<double>(static_cast<float>(ccount(e)));
            for (int b = 0; b < corr_block; ++b) {
              const float q = rows(row0 + b, c);
              if (q != 0.0f) sum[b] = sum[b] + wk * static_cast<double>(q);
            }
          }
          for (int b = 0; b < corr_block; ++b)
            if (row0 + b < nactive) ecorr(act(row0 + b), iduv) = sum[b];
        });
    Kokkos::fence("ermod::ecorr_update");
    lap(CorrTimes::kernel);
    if (timing) ++times.in_blocks;
    return;
  }

  if (scratch.dense.extent(0) != static_cast<std::size_t>(nconf) ||
      scratch.dense.extent(1) < static_cast<std::size_t>(nactive)) {
    scratch.dense = ermod::DeviceView<int**>();
    scratch.dense = ermod::DeviceView<int**>(
        Kokkos::view_alloc(std::string("ermod::ecorr::dense"), Kokkos::WithoutInitializing), nconf,
        nactive + nactive / 4);
  }
  const ermod::DeviceView<int**> dense = scratch.dense;
  Kokkos::deep_copy(dense, 0);
  Kokkos::parallel_for(
      "ermod::ecorr_update::table", Kokkos::RangePolicy<ermod::ExecSpace>(0, nconf),
      KOKKOS_LAMBDA(const int c) {
        for (int r = first(c); r < first(c + 1); ++r) dense(c, slot(r)) = count(r);
      });
  lap(CorrTimes::table);
  const std::int64_t nelem = static_cast<std::int64_t>(nactive) * nactive;
  Kokkos::parallel_for(
      "ermod::ecorr_update::pairs", Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, nelem),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const int a = static_cast<int>(idx / nactive);  // column
        const int ap = static_cast<int>(idx - static_cast<std::int64_t>(a) * nactive);  // row
        const int iduv = act(a), iduvp = act(ap);
        double sum = ecorr(iduvp, iduv);
        for (int e = cfirst(iduv); e < cfirst(iduv + 1); ++e) {
          const int c = cconf(e);
          const int q = dense(c, ap);
          if (q == 0) continue;
          const double wk = weight(c) * static_cast<double>(static_cast<float>(ccount(e)));
          sum = sum + wk * static_cast<double>(static_cast<float>(q));
        }
        ecorr(iduvp, iduv) = sum;
      });
  Kokkos::fence("ermod::ecorr_update");
  lap(CorrTimes::kernel);
  if (timing) ++times.by_pairs;
}

// Bins of the solute-solvent energies, for the histograms:
//   bins(k, cnt) = bin of uvengy(k, cnt) in the mesh of the species of
//                  solvent slot k, counted from 1 over all species
//                  (iduv of ermod::getiduv), or 0.
// 0 means "let the host find it": the host then calls getiduv as it
// always did. That is the answer whenever the host would do more than
// return a bin (an energy outside the mesh or in its last bin, a slot
// that is not a solvent molecule), and whenever the position worked
// out here is within 1e-6 of a whole number, where the last bit of the
// arithmetic -- fused multiply-add, the logarithm of the device --
// could decide the bin. A bin given here is therefore the bin the host
// finds, and the histograms are the same to the last bit.
//
// Host arrays: the mesh (see ermod::EnergyMesh) and
//   species (slvmax)  species of the solvent molecule of every slot,
//                     0 for the solute
// On the device: uvengy (slvmax, maxdst) and bins (slvmax, maxdst).
void ermod_energy_bins(int soln, int regular, int numslv, int ermax, int region_stride,
                       const double* uvcrd_host, const int* uvmax_host, const int* uvsoft_host,
                       const int* region_idx_host, const int* region_pecore_host,
                       const int* species_host, int maxdst, int slvmax,
                       const ermod::real_t* uvengy_p, int* bins_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  const std::int64_t npair = static_cast<std::int64_t>(maxdst) * slvmax;

  // ---- the mesh and the species, host -> device (small)
  BinScratch& scratch = bin_scratch();
  CorrScratch::grow(scratch.uvcrd, "ermod::bins::uvcrd", ermax);
  CorrScratch::grow(scratch.first, "ermod::bins::first", numslv);
  CorrScratch::grow(scratch.uvmax, "ermod::bins::uvmax", numslv);
  CorrScratch::grow(scratch.uvsoft, "ermod::bins::uvsoft", numslv);
  CorrScratch::grow(scratch.region_idx, "ermod::bins::region_idx", static_cast<std::size_t>(region_stride) * (numslv + 1));
  CorrScratch::grow(scratch.region_pecore, "ermod::bins::region_pecore", static_cast<std::size_t>(numslv) + 1);
  CorrScratch::grow(scratch.species, "ermod::bins::species", slvmax);
  std::vector<int> first_host(numslv, 0);
  for (int q = 1; q < numslv; ++q) first_host[q] = first_host[q - 1] + uvmax_host[q - 1];
  to_device(scratch.uvcrd, uvcrd_host, ermax);
  to_device(scratch.first, first_host.data(), numslv);
  to_device(scratch.uvmax, uvmax_host, numslv);
  to_device(scratch.uvsoft, uvsoft_host, numslv);
  to_device(scratch.region_idx, region_idx_host, region_stride * (numslv + 1));
  to_device(scratch.region_pecore, region_pecore_host, numslv + 1);
  to_device(scratch.species, species_host, slvmax);
  const ermod::DeviceView<const double*> uvcrd = scratch.uvcrd;
  const ermod::DeviceView<const int*> first = scratch.first, uvmax = scratch.uvmax, uvsoft = scratch.uvsoft,
                                      region_idx = scratch.region_idx, region_pecore = scratch.region_pecore,
                                      species = scratch.species;

  const ResidentView<const ermod::real_t**> uvengy(uvengy_p, slvmax, maxdst);
  const ResidentView<int**> bins(bins_p, slvmax, maxdst);
  Kokkos::parallel_for(
      "ermod::energy_bins", Kokkos::RangePolicy<ermod::ExecSpace, Kokkos::IndexType<std::int64_t>>(0, npair),
      KOKKOS_LAMBDA(const std::int64_t idx) {
        const int cnt = static_cast<int>(idx / slvmax);
        const int k = static_cast<int>(idx - static_cast<std::int64_t>(cnt) * slvmax);
        bins(k, cnt) = 0;
        const int pti = species(k);
        if (pti <= 0 || pti > numslv) return;
        const int idmin = first(pti - 1), n = uvmax(pti - 1);
        if (n <= 0) return;
        const ermod::real_t v = uvengy(k, cnt);
        // the comparisons are those of ermod::direct_bin_lookup and
        // ermod::binsearch; a comparison gives the same answer anywhere
        if (!(v >= uvcrd(idmin)) || !(v <= uvcrd(idmin + n - 1))) return;  // outside the mesh, or not a number

        int idpti = 0;
        if (regular != 0) {
          const double vv = static_cast<double>(v);
          const int nregions = (region_pecore(pti) > 0) ? 6 : 5;
          for (int regn = 1; regn <= nregions; ++regn) {
            const int minrg = region_idx(region_stride * pti + regn - 1);
            const int upper = region_idx(region_stride * pti + regn);
            const int maxrg = (upper < n) ? upper : n;
            if (maxrg <= minrg) continue;
            if (vv <= uvcrd(idmin + maxrg - 1) || regn == nregions) {
              if (minrg < 1) return;
              const double lo = uvcrd(idmin + minrg - 1), hi = uvcrd(idmin + maxrg - 1);
              double pos;
              if (regn <= 5)
                pos = static_cast<double>(minrg) + (vv - lo) / (hi - lo) * static_cast<double>(maxrg - minrg);
              else
                pos = static_cast<double>(minrg) +
                      Kokkos::log(vv / lo) / Kokkos::log(hi / lo) * static_cast<double>(maxrg - minrg);
              // far from a whole number only
              if (!(pos > -1.0e9 && pos < 1.0e9)) return;
              const double frac = pos - Kokkos::floor(pos);
              if (!(frac > 1.0e-6 && frac < 1.0 - 1.0e-6)) return;
              int at = static_cast<int>(pos);
              if (at < minrg) at = minrg;
              if (at > maxrg - 1) at = maxrg - 1;
              idpti = at;
              break;
            }
          }
        } else {
          int rmin = 1, rmax = n + 1;
          while (rmax - rmin > 1) {
            const int rmid = (rmin + rmax - 1) >> 1;
            if (v > uvcrd(idmin + rmid - 1))
              rmin = rmid + 1;
            else
              rmax = rmid + 1;
          }
          idpti = rmin - 1;
        }
        // the host has more to do below the mesh, in the last bin and,
        // in the solution, beyond the linearly graduated part
        if (idpti <= 0 || idpti >= n) return;
        if (soln != 0 && idpti > uvsoft(pti - 1)) return;
        bins(k, cnt) = idmin + idpti;
      });
  Kokkos::fence("ermod::energy_bins");
}

// residual_ene: for cnt = 1..maxdst, k = 1..slvmax, subtracts from
// uvengy(k, cnt) the net-charge term between solute molecule
// sltlist(cnt) and solvent molecule tagpt(k), unless they are the same
// molecule.
void ermod_residual_ene_soln(int maxdst, int slvmax, int nummol,
                             ermod::real_t screen, ermod::real_t volume,
                             const int* sltlist_p, const int* tagpt_p,
                             const ermod::real_t* mol_charge_p,
                             ermod::real_t* uvengy_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  const ResidentView<const int*> sltlist(sltlist_p, maxdst);
  const ResidentView<const int*> tagpt(tagpt_p, slvmax);
  const ResidentView<const real_t*> mol_charge(mol_charge_p, nummol);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, maxdst);
  const real_t pi = static_cast<real_t>(3.1415926535897932);
  Kokkos::parallel_for(
      "ermod::residual_ene_soln",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(slvmax, maxdst)),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int k = idx - cnt * slvmax;
        const int tagslt = sltlist(cnt);
        const int i = tagpt(k);
        if (i == tagslt) return;
        const real_t epcl = pi * mol_charge(tagslt - 1) * mol_charge(i - 1) /
                            screen / screen / volume;
        uvengy(k, cnt) = uvengy(k, cnt) - epcl;
      });
  Kokkos::fence("ermod::residual_ene_soln");
}

// residual_ene_refs: the same between the inserted solute tagslt and
// solvent molecule k = 1..slvmax.
void ermod_residual_ene_refs(int tagslt, int maxdst, int slvmax, int nummol,
                             ermod::real_t screen, ermod::real_t volume,
                             const ermod::real_t* mol_charge_p,
                             ermod::real_t* uvengy_p) {
  if (maxdst <= 0 || slvmax <= 0) return;
  const ResidentView<const real_t*> mol_charge(mol_charge_p, nummol);
  const ResidentView<real_t**> uvengy(uvengy_p, slvmax, maxdst);
  const real_t pi = static_cast<real_t>(3.1415926535897932);
  Kokkos::parallel_for(
      "ermod::residual_ene_refs",
      Kokkos::RangePolicy<ermod::ExecSpace>(0, flat_size(slvmax, maxdst)),
      KOKKOS_LAMBDA(const int idx) {
        const int cnt = idx / slvmax;
        const int k = idx - cnt * slvmax;
        const real_t epcl = pi * mol_charge(tagslt - 1) * mol_charge(k) /
                            screen / screen / volume;
        uvengy(k, cnt) = uvengy(k, cnt) - epcl;
      });
  Kokkos::fence("ermod::residual_ene_refs");
}

}  // extern "C"
