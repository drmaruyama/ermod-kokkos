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

// Test of the process layer (parallel/parallel.cpp). Run with any
// number of processes; without MPI it checks what one process does.

#include <cstdio>
#include <vector>

#include "parallel.hpp"

namespace par = ermod::par;

int main() {
  par::init();
  const int np = par::size(), me = par::rank();
  int nfail = 0;
  auto expect = [&](const bool ok, const char* what) {
    if (!ok) {
      ++nfail;
      std::printf("process %d: %s  FAIL\n", me, what);
    } else if (me == 0) {
      std::printf("%-58s ok\n", what);
    }
  };

  expect(np >= 1 && me >= 0 && me < np && par::local_size() >= 1 && par::local_rank() >= 0 && par::local_rank() < par::local_size(),
         "ranks and sizes");

  // sums, minima and maxima over the processes arrive on process 0
  {
    double d[3] = {1.0 + me, 10.0 * (me + 1), -1.0 * me};
    float f[2] = {0.5f * (me + 1), 100.0f - me};
    double dmin[1] = {3.0 + me}, dmax[1] = {3.0 + me};
    par::reduce(d, 3, par::Op::sum, 0);
    par::reduce(f, 2, par::Op::sum, 0);
    par::reduce(dmin, 1, par::Op::min, 0);
    par::reduce(dmax, 1, par::Op::max, 0);
    if (me == 0) {
      const double tri = 0.5 * np * (np - 1);  // 0 + 1 + ... + (np - 1)
      expect(d[0] == np + tri && d[1] == 10.0 * (np + tri) && d[2] == -tri && f[0] == 0.5f * float(np + tri) &&
                 f[1] == 100.0f * np - float(tri) && dmin[0] == 3.0 && dmax[0] == 3.0 + (np - 1),
             "reduce: sum, minimum and maximum on process 0");
    }
    expect(par::allreduce_max(-5.0 + me) == -5.0 + (np - 1), "allreduce: maximum on every process");
  }

  // frames go from process 0 to each of the others
  {
    const int n = 7;
    std::vector<float> f(n);
    std::vector<double> d(n);
    if (me == 0) {
      for (int to = 1; to < np; ++to) {
        for (int i = 0; i < n; ++i) {
          f[i] = float(100 * to + i);
          d[i] = 0.25 * (100 * to + i);
        }
        par::send(f.data(), n, to, 12);
        par::send(d.data(), n, to, 11);
      }
      expect(true, "send and receive");
    } else {
      par::recv(f.data(), n, 0, 12);
      par::recv(d.data(), n, 0, 11);
      bool ok = true;
      for (int i = 0; i < n; ++i) ok = ok && f[i] == float(100 * me + i) && d[i] == 0.25 * (100 * me + i);
      expect(ok, "send and receive");
    }
  }

  // the active processes: all of them, then all but the last
  for (const int nactive : {np, np > 1 ? np - 1 : 1}) {
    expect(par::active_begin(nactive), "group of the active processes");
    if (me < nactive) {
      // one seed for all: that of process 0
      expect(par::allreduce_sum_active(me == 0 ? 4242 : 0) == 4242, "active processes: the seed of process 0");
      const int n = 3;
      std::vector<float> mine(n), all(static_cast<std::size_t>(n) * nactive, -1.0f);
      std::vector<int> imine(n), iall(static_cast<std::size_t>(n) * nactive, -1);
      for (int i = 0; i < n; ++i) {
        mine[i] = float(10 * me + i);
        imine[i] = (me + i) % 2;
      }
      par::gather_active(mine.data(), n, all.data());
      par::gather_active(imine.data(), n, iall.data());
      if (me == 0) {
        bool ok = true;
        for (int r = 0; r < nactive; ++r)
          for (int i = 0; i < n; ++i) ok = ok && all[n * r + i] == float(10 * r + i) && iall[n * r + i] == (r + i) % 2;
        expect(ok, "active processes: gathered in the order of the processes");
      }
    }
    par::active_end();
  }

  double total[1] = {double(nfail)};
  par::reduce(total, 1, par::Op::sum, 0);
  if (me == 0) std::printf(total[0] > 0 ? "FAILED (%d)\n" : "ALL OK (%d processes)\n", total[0] > 0 ? int(total[0]) : np);
  const int failures = int(par::allreduce_max(double(nfail)));
  par::finalize();
  return failures > 0 ? 1 : 0;
}
