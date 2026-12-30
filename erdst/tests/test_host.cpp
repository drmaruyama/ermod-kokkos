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

// Check of the host-side C++ (host/): random numbers against known
// answers, B-splines against their closed form, the rigid-body fitting
// on transformations it must recover, the PME tables against the
// formulas written out independently, and the real-space arithmetic
// (normal coordinates, switching coefficients, intramolecular Ewald
// correction) against its defining properties, and the settings read
// from parameters_er against values worked out by hand from the rules
// of the Fortran routine. (test_iniparam.f90 compares the same files
// with that routine itself.)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <bit>
#include <cstdint>

#include "erf_float.hpp"
#include "host_isa.hpp"
#include "erf_single.hpp"
#include "accumulate.hpp"
#include "bestfit.hpp"
#include "ene_param.hpp"
#include "energy_mesh.hpp"
#include "fortran_format.hpp"
#include "insertion.hpp"
#include "messages.hpp"
#include "namelist.hpp"
#include "output.hpp"
#include "pme.hpp"
#include "randgen.hpp"
#include "real.hpp"
#include "realspace.hpp"
#include "spline.hpp"
#include "topology.hpp"
#include "trajectory.hpp"

using R = ermod::real_t;

namespace {
int nfail = 0;
void expect(const bool ok, const char* what) {
  if (!ok) ++nfail;
  std::printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
}
template <class T, std::size_t N>
bool same(const T (&a)[N], const T (&b)[N]) {
  for (std::size_t i = 0; i < N; ++i)
    if (a[i] != b[i]) return false;
  return true;
}
}  // namespace

// Frames from memory, in place of a trajectory file.
class MemoryFrames final : public ermod::FrameSource {
 public:
  MemoryFrames(const int natom, const int nframe) : natom_(natom), nframe_(nframe) {}
  bool open(const std::string&) override {
    ++opened;
    next_ = 0;
    return !refuse_open;
  }
  void close() override {}
  bool read(const int natom, float* crd, float* cell) override {
    if (natom != natom_ || next_ >= nframe_) return false;
    for (int q = 0; q < 3 * natom; ++q) crd[q] = value(next_, q);
    for (int q = 0; q < 9; ++q) cell[q] = 100.0f * static_cast<float>(next_ + 1) + static_cast<float>(q);
    ++next_;
    return true;
  }
  // coordinate q of frame f
  static float value(const int f, const int q) { return static_cast<float>(f + 1) + 0.001f * static_cast<float>(q); }
  int opened = 0;
  bool refuse_open = false;

 private:
  int natom_, nframe_, next_ = 0;
};

// Structures of a four-site solute: three legs at right angles, of the
// length given per frame.
class SoluteFrames final : public ermod::FrameSource {
 public:
  explicit SoluteFrames(std::vector<float> stretch) : stretch_(std::move(stretch)) {}
  bool open(const std::string&) override {
    next_ = 0;
    return true;
  }
  void close() override {}
  bool read(const int natom, float* crd, float*) override {
    if (natom != 4 || next_ >= stretch_.size()) return false;
    const float f = stretch_[next_++];
    // turned about a tilted axis and moved: the fit removes both
    const float shape[12] = {0, 0, 0, 0.48f * f, 0.64f * f, 0.6f * f, -0.8f * f, 0.6f * f, 0, -0.36f * f, -0.48f * f, 0.8f * f};
    for (int q = 0; q < 12; ++q) crd[q] = shape[q] + 5.0f;
    return true;
  }

 private:
  std::vector<float> stretch_;
  std::size_t next_ = 0;
};

int main() {
  const bool dbl = (sizeof(R) == 8);

  // ------------------------------------------------- erf_single
  // against the error function in double precision: the nearest
  // single-precision number, or the one next to it
  {
    double worst = 0;
    long not_nearest = 0, count = 0;
    for (long q = 0; q < 4000000; ++q) {
      const float x = static_cast<float>(4.5 * (static_cast<double>(q) + 0.37) / 4000000.0);
      const double exact = std::erf(static_cast<double>(x));
      const float got = ermod::erf_single(x);
      worst = std::max(worst, std::fabs(static_cast<double>(got) - exact));
      if (got != static_cast<float>(exact)) ++not_nearest;
      ++count;
    }
    double worst_relative = 0;  // small arguments
    for (float x = 1.0e-30f; x < 1.0f; x *= 1.003f) {
      const double exact = std::erf(static_cast<double>(x));
      worst_relative = std::max(worst_relative, std::fabs(static_cast<double>(ermod::erf_single(x)) - exact) / exact);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const bool ok = worst <= 6.0e-8 && not_nearest * 10000 <= count && worst_relative <= 1.3e-7 &&
                    ermod::erf_single(0.0f) == 0.0f && ermod::erf_single(4.0f) == 1.0f &&
                    ermod::erf_single(1.0e10f) == 1.0f && std::isnan(ermod::erf_single(nan));
    std::printf("erf_single: largest error %.3g, not the nearest number in %ld of %ld, largest relative error below 1: %.3g\n",
                worst, not_nearest, count, worst_relative);
    expect(ok, "erf_single");
  }
  // ------------------------------------------------- erf_float
  // the error function in single precision throughout: the nearest
  // single-precision number or the one next to it
  {
    double worst = 0;
    long not_nearest = 0, count = 0, differ = 0;
    std::vector<float> arg(16), out(16);
    for (long q = 0; q < 4000000; ++q) {
      const float x = static_cast<float>(4.5 * (static_cast<double>(q) + 0.37) / 4000000.0);
      const double exact = std::erf(static_cast<double>(x));
      const float got = ermod::erf_float(x);
      worst = std::max(worst, std::fabs(static_cast<double>(got) - exact));
      if (got != static_cast<float>(exact)) ++not_nearest;
      ++count;
      // the form for several arguments, the same bits
      arg[static_cast<std::size_t>(q % 16)] = x;
      if (q % 16 == 15) {
        ermod::erf_float_padded(16, arg.data(), out.data());
        for (std::size_t j = 0; j < 16; ++j) {
          const float one = ermod::erf_float(arg[j]);
          if (std::memcmp(&one, &out[j], sizeof(float)) != 0) ++differ;
        }
      }
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const bool ok = worst <= 1.2e-7 && not_nearest * 2 <= count && differ == 0 && ermod::erf_float(4.0f) == 1.0f &&
                    ermod::erf_float(1.0e10f) == 1.0f && std::isnan(ermod::erf_float(nan)) &&
                    std::fabs(ermod::erf_float(0.0f)) <= 1.0e-7f;
    std::printf("erf_float: largest error %.3g, not the nearest number in %ld of %ld; %d at once: %ld values differ\n", worst,
                not_nearest, count, ermod::erf_float_lanes(), differ);
    expect(ok, "erf_float");
  }

  // the form for several arguments: the same values to the last bit
  // (with the flags of this program; test_realcal does the same with
  // those of the kernels)
  {
    std::vector<float> arg, out;
    long differ = 0, count = 0;
    for (int length = 1; length <= 1000; length += 37) {
      arg.resize(static_cast<std::size_t>(length));
      out.resize(arg.size());
      for (int j = 0; j < length; ++j)
        arg[static_cast<std::size_t>(j)] = static_cast<float>(4.5 * (static_cast<double>(count + j) + 0.61) / 14000.0);
      ermod::erf_single(length, arg.data(), out.data());
      for (int j = 0; j < length; ++j) {
        const float one = ermod::erf_single(arg[static_cast<std::size_t>(j)]);
        if (std::memcmp(&one, &out[static_cast<std::size_t>(j)], sizeof(float)) != 0) ++differ;
      }
      count += length;
    }
    std::printf("erf_single, %d at once: %ld of %ld values differ from one at a time\n", ermod::erf_single_lanes(), differ,
                count);
    expect(differ == 0, "erf_single, several arguments");
  }

  // ------------------------------------------------------------ random
  // Known answers. The first two sets are the published test vectors of
  // xoshiro256** (state 1, 2, 3, 4) and of splitmix64 (seed 1234567);
  // the others were computed with an independent implementation.
  {
    ermod::Xoshiro256ss g;
    g.s[0] = 1; g.s[1] = 2; g.s[2] = 3; g.s[3] = 4;
    const std::uint64_t want[6] = {11520ull, 0ull, 1509978240ull, 1215971899390074240ull,
                                   1216172134540287360ull, 607988272756665600ull};
    std::uint64_t got[6];
    for (auto& x : got) x = g.next();
    expect(same(got, want), "xoshiro256**: published test vector");
  }
  {
    std::uint64_t x = 1234567;
    const std::uint64_t want[5] = {6457827717110365317ull, 3203168211198807973ull,
                                   9817491932198370423ull, 4593380528125082431ull,
                                   16408922859458223821ull};
    std::uint64_t got[5];
    for (auto& v : got) v = ermod::Xoshiro256ss::splitmix64(x);
    expect(same(got, want), "splitmix64: published test vector");
  }
  {
    ermod::Xoshiro256ss g;
    g.seed(1);
    const std::uint64_t state[4] = {17928649692400055157ull, 15541052589837281271ull,
                                    2948846242091380515ull, 6929072272838546467ull};
    expect(same(g.s, state), "seed(1): state after seeding");
    const std::uint64_t want[3] = {12860671823995680371ull, 2648436617965840162ull,
                                   1310552918490157286ull};
    std::uint64_t got[3];
    for (auto& x : got) x = g.next();
    expect(same(got, want), "seed(1): first outputs");

    g.seed(1);
    const double dwant[3] = {0x1.64f491c534466p-1, 0x1.260918937fed0p-3, 0x1.23004ef8df510p-4};
    double dgot[3];
    for (auto& x : dgot) x = g.next_double();
    expect(same(dgot, dwant), "seed(1): next_double");

    g.seed(1);
    const std::int32_t iwant[3] = {438515315, 1878894370, 234164454};
    std::int32_t igot[3];
    for (auto& x : igot) x = g.next_int31();
    expect(same(igot, iwant), "seed(1): next_int31");

    g.seed(1);
    g.jump();
    const std::uint64_t jstate[4] = {4288708520076980217ull, 6888598894771267969ull,
                                     14601625645213192355ull, 17123241727920125995ull};
    expect(same(g.s, jstate), "seed(1): state after jump");

    g.seed(1);
    g.long_jump();
    const std::uint64_t lstate[4] = {9517675045240614575ull, 12855102737228767468ull,
                                     13534843426218888423ull, 15519550235405555294ull};
    expect(same(g.s, lstate), "seed(1): state after long_jump");

    g.seed(static_cast<std::uint64_t>(std::int64_t{-5}));
    const std::uint64_t nstate[4] = {2287509702598910916ull, 14205978431008691443ull,
                                     7784138424074707156ull, 13252639368149745485ull};
    expect(same(g.s, nstate), "negative seed: state after seeding");
  }

  // ------------------------------------------------------------ spline
  for (const int order : {4, 5, 6, 8}) {
    const ermod::BSpline sp(order);
    double worst = 0, worst_sum = 0;
    for (int iu = 0; iu < 200; ++iu) {
      const R u = static_cast<R>(iu) / R(200);
      R v[ermod::BSpline::max_order];
      sp.values_all(u, v);
      double sum = 0;
      for (int spi = 0; spi < order; ++spi) {
        sum += double(v[spi]);
        worst = std::max(worst, std::fabs(double(v[spi]) - double(sp.value(u + static_cast<R>(spi)))));
      }
      worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
    }
    // the closed form subtracts large terms, hence its looser tolerance
    const bool ok = worst < (dbl ? 1e-10 : 3e-3) && worst_sum < (dbl ? 1e-13 : 1e-5);
    char what[96];
    std::snprintf(what, sizeof(what), "spline order %d: recursion = closed form (%.1e), sum = 1 (%.1e)",
                  order, worst, worst_sum);
    expect(ok, what);
  }
  {
    bool thrown = false;
    try {
      ermod::BSpline bad(1);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    expect(thrown, "spline: unsupported order is rejected");
  }

  // ----------------------------------------------------------- bestfit
  const double tol = dbl ? 1e-10 : 2e-4;
  {
    const R s = std::sqrt(R(0.5));
    const R q[4] = {s, 0, 0, s};  // quarter turn about z
    const R x[3] = {1, 0, 0};
    R y[3];
    ermod::rotate(x, q, y);
    expect(std::fabs(y[0]) < tol && std::fabs(y[1] - 1) < tol && std::fabs(y[2]) < tol,
           "rotate: quarter turn about z maps x to y");
  }
  {
    const R pts[6] = {0, 0, 0, 4, 8, -4};
    const R m[2] = {1, 3};
    R c[3];
    ermod::center_of_mass(2, pts, m, c);
    expect(c[0] == 3 && c[1] == 6 && c[2] == -3, "center_of_mass");

    const R zero[2] = {1, -1};
    bool thrown = false;
    try {
      ermod::center_of_mass(2, pts, zero, c);
    } catch (const ermod::ZeroMassError&) {
      thrown = true;
    }
    expect(thrown, "zero total mass: exception");
  }
  {
    std::mt19937 rng(424242);
    std::uniform_real_distribution<double> U(-1, 1);
    const int n = 4;
    double a[16], a0[16], e[4];
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i) a0[i + n * j] = a0[j + n * i] = U(rng);
    for (int q = 0; q < 16; ++q) a[q] = a0[q];
    const bool conv = ermod::jacobi(n, a, e);
    double resid = 0, ortho = 0;
    bool ordered = true;
    for (int k = 0; k < n; ++k) {
      if (k > 0 && e[k] < e[k - 1]) ordered = false;
      for (int i = 0; i < n; ++i) {
        double av = 0;
        for (int j = 0; j < n; ++j) av += a0[i + n * j] * a[j + n * k];
        resid = std::max(resid, std::fabs(av - e[k] * a[i + n * k]));
      }
      for (int l = 0; l < n; ++l) {
        double dot = 0;
        for (int i = 0; i < n; ++i) dot += a[i + n * k] * a[i + n * l];
        ortho = std::max(ortho, std::fabs(dot - (k == l ? 1.0 : 0.0)));
      }
    }
    expect(conv && ordered && resid < 1e-9 && ortho < 1e-9,
           "jacobi: eigenpairs of a random symmetric 4 x 4 matrix");
  }
  {
    // zeros in the first row, and a lowest eigenvalue of larger
    // magnitude than the highest: [[0,0,0,0],[0,1,2,0],[0,2,1,0],[0,0,0,-5]]
    double a[16] = {0, 0, 0, 0, 0, 1, 2, 0, 0, 2, 1, 0, 0, 0, 0, -5}, e[4];
    const bool conv = ermod::jacobi(4, a, e);
    expect(conv && std::fabs(e[0] + 5) < 1e-12 && std::fabs(e[1] + 1) < 1e-12 && std::fabs(e[2]) < 1e-12 && std::fabs(e[3] - 3) < 1e-12 &&
               std::fabs(std::fabs(a[1 + 4 * 3]) - std::sqrt(0.5)) < 1e-12 && std::fabs(a[1 + 4 * 3] - a[2 + 4 * 3]) < 1e-12,
           "jacobi: zero elements, eigenvalues in increasing order");
  }
  {
    // Sites in a plane -- any three sites, a ring -- and an unrotated
    // copy: the cases the eigenvalue routine of ermod-gpu got wrong.
    // Scaled by f about the centre, a structure is |f - 1| times its
    // radius of gyration away from the original after the best fit.
    std::mt19937 rng(97531);
    std::uniform_real_distribution<double> U(-1, 1);
    int npass = 0, ncase = 0;
    for (const int n : {3, 6, 5}) {
      const bool planar = (n != 5);
      for (int trial = 0; trial < 40; ++trial) {
        std::vector<R> ref(3 * n), w(n, R(1)), moved(3 * n);
        std::vector<double> x(3 * n);
        for (int i = 0; i < n; ++i) {
          x[3 * i] = 2 * U(rng);
          x[3 * i + 1] = 2 * U(rng);
          x[3 * i + 2] = planar ? 0.0 : 2 * U(rng);
        }
        double c[3] = {0, 0, 0}, rg = 0;
        for (int i = 0; i < n; ++i)
          for (int m = 0; m < 3; ++m) c[m] += x[3 * i + m] / n;
        for (int i = 0; i < n; ++i)
          for (int m = 0; m < 3; ++m) rg += (x[3 * i + m] - c[m]) * (x[3 * i + m] - c[m]) / n;
        rg = std::sqrt(rg);
        // a rotation (the identity in every fourth trial), a scaling, a shift
        double q[4] = {1, 0, 0, 0};
        if (trial % 4 != 0) {
          double norm = 0;
          for (double& v : q) {
            v = U(rng);
            norm += v * v;
          }
          for (double& v : q) v /= std::sqrt(norm);
        }
        const double rot[3][3] = {
            {1 - 2 * (q[2] * q[2] + q[3] * q[3]), 2 * (q[1] * q[2] - q[0] * q[3]), 2 * (q[1] * q[3] + q[0] * q[2])},
            {2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[1] * q[1] + q[3] * q[3]), 2 * (q[2] * q[3] - q[0] * q[1])},
            {2 * (q[1] * q[3] - q[0] * q[2]), 2 * (q[2] * q[3] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])}};
        const double f = (trial % 3 == 0) ? 1.0 : 1.0 + 0.6 * U(rng);
        for (int i = 0; i < n; ++i) {
          for (int m = 0; m < 3; ++m) {
            ref[3 * i + m] = R(x[3 * i + m]);
            double v = 0;
            for (int k = 0; k < 3; ++k) v += rot[m][k] * f * (x[3 * i + k] - c[k]);
            moved[3 * i + m] = R(v + 3.0 * (m + 1));
          }
        }
        ++ncase;
        try {
          const double rmsd = double(ermod::rmsd_bestfit(n, ref.data(), moved.data(), w.data()));
          if (std::fabs(rmsd - std::fabs(f - 1) * rg) < (dbl ? 1e-9 : 2e-4)) ++npass;
        } catch (const ermod::FitConvergenceError&) {
        }
      }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "best fit of planar and of unrotated structures, %d of %d", npass, ncase);
    expect(npass == ncase, what);
  }
  {
    // A set of points, and the same set after a known rotation and
    // translation; fitting the second onto the first must undo both.
    std::mt19937 rng(777);
    std::uniform_real_distribution<double> U(-1, 1);
    const int n = 12, nb = 5;
    std::vector<R> ref(3 * n), moved(3 * n), mass(n), b(3 * nb), b_moved(3 * nb), out(3 * n), bout(3 * nb);
    for (auto& v : ref) v = R(5 * U(rng));
    for (auto& v : b) v = R(5 * U(rng));
    for (auto& v : mass) v = R(1.5 + U(rng));
    double qn[4] = {0.3, -0.5, 0.7, 0.2}, norm = 0;
    for (double v : qn) norm += v * v;
    R q[4];
    for (int i = 0; i < 4; ++i) q[i] = R(qn[i] / std::sqrt(norm));
    const R shift[3] = {R(3.5), R(-2.25), R(7.0)};
    for (int i = 0; i < n; ++i) {
      ermod::rotate(&ref[3 * i], q, &moved[3 * i]);
      for (int d = 0; d < 3; ++d) moved[d + 3 * i] += shift[d];
    }
    for (int i = 0; i < nb; ++i) {
      ermod::rotate(&b[3 * i], q, &b_moved[3 * i]);
      for (int d = 0; d < 3; ++d) b_moved[d + 3 * i] += shift[d];
    }

    ermod::fit(n, ref.data(), moved.data(), mass.data(), out.data());
    double worst = 0;
    for (int k = 0; k < 3 * n; ++k) worst = std::max(worst, std::fabs(double(out[k]) - double(ref[k])));
    expect(worst < 20 * tol, "fit: recovers a known rotation and translation");

    ermod::fit_a_rotate_b(n, ref.data(), moved.data(), mass.data(), nb, b_moved.data(), bout.data());
    worst = 0;
    for (int k = 0; k < 3 * nb; ++k) worst = std::max(worst, std::fabs(double(bout[k]) - double(b[k])));
    expect(worst < 20 * tol, "fit_a_rotate_b: carries other points along");

    const R r_fit = ermod::rmsd_bestfit(n, ref.data(), moved.data(), mass.data());
    const R r_raw = ermod::rmsd_nofit(n, ref.data(), moved.data(), mass.data());
    expect(double(r_fit) < 20 * tol && double(r_raw) > 1.0, "rmsd: zero after the fit, large before");
  }

  // --------------------------------------------------------------- pme
  {
    // spline weights of a site: grid point, and agreement with the
    // closed form evaluated at the same offsets
    const int order = 6, ms[3] = {12, 10, 16};
    const ermod::BSpline sp(order);
    // inverse of a triclinic cell (upper triangular, as erdst keeps it)
    const R invcl[9] = {R(1.0 / 24), 0, 0, R(-0.004), R(1.0 / 21), 0, R(0.003), R(-0.006), R(1.0 / 27)};
    const R x[3] = {R(-31.7), R(48.2), R(5.3)};  // outside the cell: must be folded in
    R w[3 * 6];
    int grid[3];
    ermod::site_spline(sp, invcl, ms, x, w, grid);
    bool ok = true;
    for (int m = 0; m < 3; ++m) {
      double frac = double(invcl[m + 0]) * x[0] + double(invcl[m + 3]) * x[1] + double(invcl[m + 6]) * x[2];
      frac -= std::floor(frac);
      const double g = frac * ms[m];
      if (grid[m] != int(g)) ok = false;
      double sum = 0;
      for (int spi = 0; spi < order; ++spi) {
        sum += double(w[spi + order * m]);
        if (std::fabs(double(w[spi + order * m]) - double(sp.value(R(g - int(g)) + R(spi)))) > (dbl ? 1e-9 : 2e-3))
          ok = false;
      }
      if (std::fabs(sum - 1.0) > (dbl ? 1e-12 : 1e-5)) ok = false;
    }
    expect(ok, "site_spline: grid point, weights, folding into the cell");
  }
  {
    // the same for many sites at once (site_splines): the bits of
    // site_spline, for every order with a routine of its own and one
    // without, numbers of sites around the block of 256, positions
    // inside, outside and far from the cell, zeros of either sign
    const int ms[3] = {12, 10, 16};
    const R invcl[9] = {R(1.0 / 24), 0, 0, R(-0.004), R(1.0 / 21), 0, R(0.003), R(-0.006), R(1.0 / 27)};
    std::uint64_t state = 88172645463325252ull;
    const auto uniform = [&state]() {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return double(state >> 11) / 9007199254740992.0;
    };
    // ... and with every set of instructions the processor has
    // (host_isa.hpp)
    int differ = 0, cases = 0;
    const int widest = static_cast<int>(ermod::host_isa_available());
    for (int isa = 0; isa <= widest; ++isa)
    for (int order = 2; order <= 10; ++order) {
      ermod::host_isa_set(isa);
      const ermod::BSpline sp(order);
      for (const int n : {1, 3, 255, 256, 257, 700}) {
        std::vector<R> x(3 * std::size_t(n)), w(std::size_t(order) * 3 * n), w1(order * 3);
        std::vector<int> g(3 * std::size_t(n));
        for (auto& v : x) v = R(-80 + 200 * uniform());
        const R special[] = {R(0), R(-0.0), R(24), R(-24), R(48), R(1e-30), R(-1e-30), R(3e6), R(-3e6), R(23.999999)};
        for (std::size_t q = 0; q < x.size() && q < sizeof(special) / sizeof(special[0]); ++q) x[(q * 7) % x.size()] = special[q];
        ermod::site_splines(sp, invcl, ms, std::size_t(n), x.data(), w.data(), g.data());
        ++cases;
        bool same = true;
        for (int i = 0; i < n && same; ++i) {
          int g1[3];
          ermod::site_spline(sp, invcl, ms, &x[3 * i], w1.data(), g1);
          if (std::memcmp(g1, &g[3 * i], sizeof(g1)) != 0) same = false;
          if (std::memcmp(w1.data(), &w[std::size_t(order) * 3 * i], sizeof(R) * order * 3) != 0) same = false;
        }
        if (!same) ++differ;
      }
    }
    ermod::host_isa_set(-1);
    char what[160];
    std::snprintf(what, sizeof(what), "site_splines: the bits of site_spline in %d cases, up to %s (differ in %d)", cases,
                  ermod::host_isa_name(ermod::host_isa_available()), differ);
    expect(differ == 0, what);
  }
  {
    // Green's function of smooth PME is made a row at a time: the
    // bits of the form point by point, for even and odd orders and
    // sizes, a rectangular and a triclinic cell, and a grid fine
    // enough for values that underflow.
    int cases = 0, differ = 0;
    const int sizes[5][3] = {{12, 10, 16}, {42, 42, 42}, {15, 14, 9}, {64, 50, 48}, {96, 20, 18}};
    for (const auto& msz : sizes)
      for (const int order : {3, 4, 5, 6})
        for (int shape = 0; shape < 2; ++shape) {
          const int ms[3] = {msz[0], msz[1], msz[2]};
          const double l[3] = {24.0, 21.5, 27.0};
          R invcl[9] = {R(1 / l[0]), 0, 0, 0, R(1 / l[1]), 0, 0, 0, R(1 / l[2])};
          if (shape == 1) {
            invcl[3] = R(-0.004);
            invcl[6] = R(0.003);
            invcl[7] = R(-0.005);
          }
          const ermod::BSpline sp(order);
          const int cc = ms[0] / 2 + 1;
          const std::size_t n = static_cast<std::size_t>(cc) * ms[1] * ms[2];
          std::vector<R> f1(ms[0]), f2(ms[1]), f3(ms[2]), a(n, R(-1)), b(n, R(-2));
          ermod::spline_axis_factor(sp, ms[0], f1.data());
          ermod::spline_axis_factor(sp, ms[1], f2.data());
          ermod::spline_axis_factor(sp, ms[2], f3.data());
          const R vol = R(l[0] * l[1] * l[2]), kappa = R(0.31);
          ermod::pme_greens_function_by_points(order, ms, invcl, vol, kappa, f1.data(), f2.data(), f3.data(), a.data());
          ermod::pme_greens_function(order, ms, invcl, vol, kappa, f1.data(), f2.data(), f3.data(), b.data());
          ++cases;
          if (std::memcmp(a.data(), b.data(), n * sizeof(R)) != 0) ++differ;
        }
    char what[160];
    std::snprintf(what, sizeof(what), "Green's function a row at a time: the bits of point by point in %d cases (differ in %d)",
                  cases, differ);
    expect(differ == 0, what);
  }
  {
    // Green's function of smooth PME against the formula written out
    // independently in double precision:
    //   G(m) = exp(-pi^2 m^2 / kappa^2) / (pi V m^2) / (|b1|^2 |b2|^2 |b3|^2),
    //   b_i(k) = sum_{j=0}^{n-2} M_n(j + 1) exp(2 pi i j k / K_i),
    //   M_n(x) = 1/(n-1)! sum_k (-1)^k C(n, k) max(x - k, 0)^(n-1)
    const int ms[3] = {12, 10, 16};
    const double cellm[9] = {24, 0, 0, 2, 21, 0, -1.5, 3, 27};  // columns = cell vectors
    const double vol = cellm[0] * cellm[4] * cellm[8], kappa = 0.31;
    // inverse of the upper triangular matrix
    double inv[9] = {1 / cellm[0], 0, 0, -cellm[3] / (cellm[0] * cellm[4]), 1 / cellm[4], 0, 0, -cellm[7] / (cellm[4] * cellm[8]), 1 / cellm[8]};
    inv[6] = (cellm[3] * cellm[7] - cellm[6] * cellm[4]) / (cellm[0] * cellm[4] * cellm[8]);
    R invcl[9];
    for (int q = 0; q < 9; ++q) invcl[q] = R(inv[q]);
    const double pi = std::acos(-1.0);

    for (const int order : {4, 5, 6}) {
      const ermod::BSpline sp(order);
      const int cc = ms[0] / 2 + 1;
      std::vector<R> f1(ms[0]), f2(ms[1]), f3(ms[2]), engfac(cc * ms[1] * ms[2], R(-1));
      ermod::spline_axis_factor(sp, ms[0], f1.data());
      ermod::spline_axis_factor(sp, ms[1], f2.data());
      ermod::spline_axis_factor(sp, ms[2], f3.data());
      ermod::pme_greens_function(order, ms, invcl, R(vol), R(kappa), f1.data(), f2.data(), f3.data(), engfac.data());

      auto M = [order](const double x) {
        double fact = 1, sum = 0, binom = 1;
        for (int k = 2; k <= order - 1; ++k) fact *= k;
        for (int k = 0; k <= order; ++k) {
          if (k > 0) binom = binom * (order - k + 1) / k;
          if (x - k > 0) sum += ((k % 2) ? -1.0 : 1.0) * binom * std::pow(x - k, order - 1);
        }
        return sum / fact;
      };
      auto b2 = [&](const int k, const int K) {
        double re = 0, im = 0;
        for (int j = 0; j <= order - 2; ++j) {
          re += M(j + 1) * std::cos(2 * pi * j * k / K);
          im += M(j + 1) * std::sin(2 * pi * j * k / K);
        }
        return re * re + im * im;
      };
      double worst = 0;
      bool finite = true;
      for (int k3 = 0; k3 < ms[2]; ++k3)
        for (int k2 = 0; k2 < ms[1]; ++k2)
          for (int k1 = 0; k1 < cc; ++k1) {
            const double got = engfac[k1 + cc * (k2 + ms[1] * k3)];
            if (!std::isfinite(got)) finite = false;
            const int kk[3] = {k1, k2, k3};
            double want = 0;
            bool nyq = false;
            double m[3];
            for (int i = 0; i < 3; ++i) {
              if (order % 2 == 1 && 2 * kk[i] == ms[i]) nyq = true;
              m[i] = (kk[i] <= ms[i] / 2) ? kk[i] : kk[i] - ms[i];
            }
            if (!(k1 == 0 && k2 == 0 && k3 == 0) && !nyq) {
              double m2 = 0;
              for (int i = 0; i < 3; ++i) {
                const double v = inv[0 + 3 * i] * m[0] + inv[1 + 3 * i] * m[1] + inv[2 + 3 * i] * m[2];
                m2 += v * v;
              }
              want = std::exp(-pi * pi * m2 / (kappa * kappa)) / (pi * vol * m2) / (b2(k1, ms[0]) * b2(k2, ms[1]) * b2(k3, ms[2]));
            }
            // relative to the size of the entry, with a floor for the tiny ones
            worst = std::max(worst, std::fabs(got - want) / std::max(std::fabs(want), 1e-12));
          }
      char what[96];
      std::snprintf(what, sizeof(what), "PME Green's function, order %d: max relative difference %.1e", order, worst);
      expect(finite && worst < (dbl ? 1e-9 : 2e-3), what);
    }

    // PPPM influence function: a different approximation of the same
    // quantity, so only its general behaviour is checked here
    {
      const int order = 6, cc = ms[0] / 2 + 1;
      R cell[9];
      for (int q = 0; q < 9; ++q) cell[q] = R(cellm[q]);
      std::vector<R> gfb(order), inf(cc * ms[1] * ms[2], R(-1)), pme(cc * ms[1] * ms[2]);
      ermod::pppm_denominator_coefficients(order, gfb.data());
      const int st = ermod::pppm_greens_function(order, ms, invcl, cell, R(vol), R(kappa), gfb.data(), inf.data());
      const ermod::BSpline sp(order);
      std::vector<R> f1(ms[0]), f2(ms[1]), f3(ms[2]);
      ermod::spline_axis_factor(sp, ms[0], f1.data());
      ermod::spline_axis_factor(sp, ms[1], f2.data());
      ermod::spline_axis_factor(sp, ms[2], f3.data());
      ermod::pme_greens_function(order, ms, invcl, R(vol), R(kappa), f1.data(), f2.data(), f3.data(), pme.data());
      bool ok = (st == 0) && inf[0] == R(0);
      for (const R v : inf)
        if (!std::isfinite(double(v)) || v < R(0)) ok = false;
      // at the longest wavelengths both schemes reduce to the same
      // continuum expression
      const double r1 = double(inf[1]) / double(pme[1]), r2 = double(inf[cc]) / double(pme[cc]);
      char what[96];
      std::snprintf(what, sizeof(what), "PPPM influence function: sane, ratio to PME at small k %.3f %.3f", r1, r2);
      expect(ok && std::fabs(r1 - 1) < 0.05 && std::fabs(r2 - 1) < 0.05, what);

      // The three axes enter the influence function in the same way:
      // exchanging the second and third axes of the cell and of the
      // grid must exchange the two indices of the result. The cell is
      // orthorhombic, the two grid sizes differ, and the screening
      // parameter is large enough for the aliasing sum to have terms
      // beyond the first one along every axis.
      {
        const int o = 4, n1 = 6, n2 = 8, n3 = 10, c1 = n1 / 2 + 1;
        const double l1 = 6.6, l2 = 8.4, l3 = 9.5, kap = 2.6;
        const int msa[3] = {n1, n2, n3}, msb[3] = {n1, n3, n2};
        const R cella[9] = {R(l1), 0, 0, 0, R(l2), 0, 0, 0, R(l3)};
        const R cellb[9] = {R(l1), 0, 0, 0, R(l3), 0, 0, 0, R(l2)};
        const R inva[9] = {R(1 / l1), 0, 0, 0, R(1 / l2), 0, 0, 0, R(1 / l3)};
        const R invb[9] = {R(1 / l1), 0, 0, 0, R(1 / l3), 0, 0, 0, R(1 / l2)};
        std::vector<R> gb(o), ga(c1 * n2 * n3), gbx(c1 * n3 * n2);
        ermod::pppm_denominator_coefficients(o, gb.data());
        const int sa = ermod::pppm_greens_function(o, msa, inva, cella, R(l1 * l2 * l3), R(kap), gb.data(), ga.data());
        const int sb = ermod::pppm_greens_function(o, msb, invb, cellb, R(l1 * l2 * l3), R(kap), gb.data(), gbx.data());
        double worst_sym = 0, largest = 0;
        for (const R v : ga) largest = std::max(largest, std::fabs(double(v)));
        // relative to the size of the entry, with a floor at a
        // millionth of the largest one
        for (int k3 = 0; k3 < n3; ++k3)
          for (int k2 = 0; k2 < n2; ++k2)
            for (int k1 = 0; k1 < c1; ++k1) {
              const double a = ga[k1 + c1 * (k2 + n2 * k3)], b = gbx[k1 + c1 * (k3 + n3 * k2)];
              if (!std::isfinite(a) || !std::isfinite(b)) worst_sym = 1e300;
              worst_sym = std::max(worst_sym, std::fabs(a - b) / std::max(std::fabs(a), 1e-6 * largest));
            }
        std::snprintf(what, sizeof(what), "PPPM: second and third axes are treated alike, max relative difference %.1e", worst_sym);
        expect(sa == 0 && sb == 0 && largest > 0 && worst_sym < (dbl ? 1e-9 : 3e-2), what);
      }

      std::vector<R> gfb5(5), dummy(cc * ms[1] * ms[2]);
      ermod::pppm_denominator_coefficients(5, gfb5.data());
      expect(ermod::pppm_greens_function(5, ms, invcl, cell, R(vol), R(kappa), gfb5.data(), dummy.data()) == 2,
             "PPPM: odd order is reported as unsupported");
    }
  }

  // -------------------------------------------------------- real space
  {
    // GROMACS force switch for r^(-n): with
    //   v(r) = r^(-n) - A (r - r1)^3 - B (r - r1)^4 - C
    // the potential, the force and the derivative of the force all
    // vanish at the cutoff rc.
    for (const int n : {6, 12}) {
      const double r1 = 9.0, rc = 12.0, d = rc - r1;
      R A, B, C;
      ermod::gmx_switching_force_params(n, R(r1), R(rc), A, B, C);
      // each condition relative to the size of its first term
      const double v = (std::pow(rc, -n) - A * d * d * d - B * d * d * d * d - C) / std::pow(rc, -n);
      const double f = (-n * std::pow(rc, -n - 1) - 3 * A * d * d - 4 * B * d * d * d) / (n * std::pow(rc, -n - 1));
      const double g = (n * (n + 1) * std::pow(rc, -n - 2) - 6 * A * d - 12 * B * d * d) / (n * (n + 1) * std::pow(rc, -n - 2));
      char what[96];
      std::snprintf(what, sizeof(what), "force-switch coefficients, r^-%d: %.1e %.1e %.1e", n, v, f, g);
      const double tol = dbl ? 1e-12 : 2e-5;
      expect(std::fabs(v) < tol && std::fabs(f) < tol && std::fabs(g) < tol, what);
    }
  }
  {
    // Normal coordinates. Whatever the cell, the wrapped sites must
    //   - lie in the box spanned by the diagonal of the normal cell,
    //   - keep every distance between images: the separation of two
    //     sites changes by a lattice vector only.
    std::mt19937 rng(2468);
    std::uniform_real_distribution<double> U(0, 1);
    const int natom = 60;
    const double c8 = std::cos(0.8), s8 = std::sin(0.8), c3 = std::cos(0.3), s3 = std::sin(0.3);
    // rotation: about z by 0.8, then about x by 0.3
    const double rot[9] = {c8, c3 * s8, s3 * s8, -s8, c3 * c8, s3 * c8, 0, -s3, c3};
    // The last two are tilted by more than half of another axis: the
    // triclinic cell above with whole multiples of its vectors added
    // (b + a, c + 2 (b + a) - a), and one where the third vector must
    // be brought back against the second before the first (b = (12,
    // 29, 0), c = (-10, 5, 31) + 2 b). The normal cell must come out
    // with no vector tilted by more than half, also on the first call
    // for a cell (wrapped: how many vectors were brought back).
    struct Case {
      const char* name;
      double cell[9];
      bool cuboid, rotated;
      int wrapped;
      double reduced[9];
    };
    const double a = 28.0;
    Case cases[5] = {{"rectangular cell", {26, 0, 0, 0, 29, 0, 0, 0, 31}, true, false, 0, {}},
                     {"triclinic cell", {26, 0, 0, 3, 29, 0, -4, 5, 31}, false, false, 0, {}},
                     {"rotated cubic cell", {}, false, true, 0, {}},
                     {"cell tilted beyond half", {26, 0, 0, 29, 29, 0, 28, 63, 31}, false, false, 3,
                      {26, 0, 0, 3, 29, 0, -4, 5, 31}},
                     {"cell tilted beyond half, 2", {26, 0, 0, 12, 29, 0, 14, 63, 31}, false, false, 1,
                      {26, 0, 0, 12, 29, 0, -10, 5, 31}}};
    for (int q = 0; q < 9; ++q) cases[2].cell[q] = a * rot[q];

    for (const Case& cs : cases) {
      ermod::NormalCell nc;  // nothing left from another cell
      R cell[9];
      for (int q = 0; q < 9; ++q) cell[q] = R(cs.cell[q]);
      std::vector<R> pos(3 * natom), out(3 * natom, R(-999));
      for (auto& x : pos) x = R(150.0 * (U(rng) - 0.5));
      const ermod::NormalizeReport rep =
          ermod::normalize_periodic(cell, natom, pos.data(), R(12), R(12), nc, out.data());

      bool ok = (rep.rotated == (cs.rotated ? 1 : 0)) && rep.tilt_wrapped == cs.wrapped && !rep.cell_too_small &&
                (nc.is_cuboid == cs.cuboid);
      // no vector tilted by more than half of another axis; and for a
      // cell that was, the cell it is a tilted form of
      if (std::fabs(nc.cell[3]) > 0.5 * nc.cell[0] + 1e-3 || std::fabs(nc.cell[6]) > 0.5 * nc.cell[0] + 1e-3 ||
          std::fabs(nc.cell[7]) > 0.5 * nc.cell[4] + 1e-3)
        ok = false;
      if (cs.wrapped > 0)
        for (int q = 0; q < 9; ++q)
          if (std::fabs(double(nc.cell[q]) - cs.reduced[q]) > 1e-4) ok = false;
      // upper triangular, positive diagonal
      const double small = dbl ? 1e-12 : 1e-4;
      if (std::fabs(nc.cell[1]) > small || std::fabs(nc.cell[2]) > small || std::fabs(nc.cell[5]) > small) ok = false;
      double worst_box = 0, worst_dist = 0;
      for (int i = 0; i < natom; ++i)
        for (int d = 0; d < 3; ++d) {
          const double x = out[3 * i + d], len = nc.cell_len[d];
          if (!std::isfinite(x)) ok = false;
          worst_box = std::max(worst_box, std::max(-x, x - len));
        }
      // shortest distance between images, by search over lattice
      // vectors: in the cell as given, and in the normal cell
      auto shortest = [](const double* cell9, const double* d) {
        double best = 1e300;
        // fractional coordinates by Cramer's rule
        const double* c = cell9;
        const double det = c[0] * (c[4] * c[8] - c[7] * c[5]) - c[3] * (c[1] * c[8] - c[7] * c[2]) +
                           c[6] * (c[1] * c[5] - c[4] * c[2]);
        const double f[3] = {
            (d[0] * (c[4] * c[8] - c[7] * c[5]) - c[3] * (d[1] * c[8] - c[7] * d[2]) + c[6] * (d[1] * c[5] - c[4] * d[2])) / det,
            (c[0] * (d[1] * c[8] - c[7] * d[2]) - d[0] * (c[1] * c[8] - c[7] * c[2]) + c[6] * (c[1] * d[2] - d[1] * c[2])) / det,
            (c[0] * (c[4] * d[2] - d[1] * c[5]) - c[3] * (c[1] * d[2] - d[1] * c[2]) + d[0] * (c[1] * c[5] - c[4] * c[2])) / det};
        for (int n1 = -2; n1 <= 2; ++n1)
          for (int n2 = -2; n2 <= 2; ++n2)
            for (int n3 = -2; n3 <= 2; ++n3) {
              const double g[3] = {f[0] - std::round(f[0]) + n1, f[1] - std::round(f[1]) + n2, f[2] - std::round(f[2]) + n3};
              double r2 = 0;
              for (int k = 0; k < 3; ++k) {
                const double v = c[k] * g[0] + c[k + 3] * g[1] + c[k + 6] * g[2];
                r2 += v * v;
              }
              best = std::min(best, std::sqrt(r2));
            }
        return best;
      };
      double ncell[9];
      for (int q = 0; q < 9; ++q) ncell[q] = nc.cell[q];
      for (int i = 0; i < natom; ++i)
        for (int j = i + 1; j < natom; j += 7) {
          double d0[3], d1[3];
          for (int d = 0; d < 3; ++d) {
            d0[d] = double(pos[3 * i + d]) - double(pos[3 * j + d]);
            d1[d] = double(out[3 * i + d]) - double(out[3 * j + d]);
          }
          worst_dist = std::max(worst_dist, std::fabs(shortest(cs.wrapped > 0 ? cs.reduced : cs.cell, d0) - shortest(ncell, d1)));
        }
      char what[112];
      std::snprintf(what, sizeof(what), "normal coordinates, %s: outside by %.1e, distances off by %.1e", cs.name,
                    std::max(worst_box, 0.0), worst_dist);
      expect(ok && worst_box <= (dbl ? 1e-12 : 1e-5) && worst_dist < (dbl ? 1e-11 : 2e-4), what);

      if (!cs.rotated) {
        // Intramolecular Ewald correction of a 5-site molecule against
        //   - sum_i q_i^2 kappa / sqrt(pi) - sum_{i<j} q_i q_j erf(kappa r_ij) / r_ij
        // with r_ij the shortest distance between images.
        const int ns = 5;
        const double kappa = 0.3;
        std::vector<R> q(ns), mol(3 * ns), molout(3 * ns);
        const double centre[3] = {150 * (U(rng) - 0.5), 150 * (U(rng) - 0.5), 150 * (U(rng) - 0.5)};
        for (int i = 0; i < ns; ++i) {
          q[i] = R(U(rng) - 0.5);
          for (int d = 0; d < 3; ++d) mol[3 * i + d] = R(centre[d] + 3.0 * (U(rng) - 0.5));
        }
        ermod::normalize_periodic(cell, ns, mol.data(), R(12), R(12), nc, molout.data());
        const double got = ermod::real_self_energy(nc, R(kappa), ns, q.data(), molout.data());
        double want = 0;
        for (int i = 0; i < ns; ++i) {
          want -= double(q[i]) * double(q[i]) * kappa / std::sqrt(std::acos(-1.0));
          for (int j = i + 1; j < ns; ++j) {
            double d0[3];
            for (int d = 0; d < 3; ++d) d0[d] = double(mol[3 * i + d]) - double(mol[3 * j + d]);
            const double r = shortest(cs.wrapped > 0 ? cs.reduced : cs.cell, d0);
            want -= double(q[i]) * double(q[j]) * std::erf(kappa * r) / r;
          }
        }
        std::snprintf(what, sizeof(what), "intramolecular Ewald correction, %s: difference %.1e", cs.name, std::fabs(got - want));
        expect(std::isfinite(got) && std::fabs(got - want) < (dbl ? 1e-12 : 2e-5), what);
      }
    }

    // Every site into the cell: normalize_periodic takes a few hundred
    // sites at a time, with every set of instructions the processor
    // has; the bits of the form site by site, for rectangular and
    // triclinic cells, numbers of sites around the block of 256, sites
    // inside, outside and far from the cell, zeros of either sign.
    {
      std::mt19937 rng3(1357);
      std::uniform_real_distribution<double> W(-1, 1);
      int cases3 = 0, differ3 = 0;
      const double cells[3][9] = {{26, 0, 0, 0, 29, 0, 0, 0, 31}, {26, 0, 0, 3, 29, 0, -4, 5, 31}, {26, 0, 0, 12, 29, 0, -10, 5, 31}};
      const int widest3 = static_cast<int>(ermod::host_isa_available());
      for (int isa = 0; isa <= widest3; ++isa)
        for (const auto& cm : cells)
          for (const int ns : {1, 2, 255, 256, 257, 1000}) {
            ermod::host_isa_set(isa);
            R cell[9];
            for (int q = 0; q < 9; ++q) cell[q] = R(cm[q]);
            std::vector<R> pos(3 * std::size_t(ns)), got(pos.size()), want(pos.size());
            for (auto& v : pos) v = R(15 + 150 * W(rng3));
            const R special[] = {R(0), R(-0.0), R(26), R(-26), R(52), R(1e-30), R(-1e-30), R(3e6), R(-3e6), R(25.999998), R(29), R(31)};
            for (std::size_t q = 0; q < pos.size() && q < sizeof(special) / sizeof(special[0]); ++q) pos[(q * 5) % pos.size()] = special[q];
            ermod::NormalCell nc3;
            ermod::normalize_periodic(cell, ns, pos.data(), R(12), R(12), nc3, got.data());
            // an upper triangular cell: the coordinates start as they are
            want = pos;
            ermod::wrap_sites_by_site(nc3, ns, want.data());
            ++cases3;
            if (std::memcmp(got.data(), want.data(), sizeof(R) * got.size()) != 0) ++differ3;
          }
      ermod::host_isa_set(-1);
      char what3[160];
      std::snprintf(what3, sizeof(what3), "sites into the cell, many at a time up to %s: the bits of site by site in %d cases (differ in %d)",
                    ermod::host_isa_name(ermod::host_isa_available()), cases3, differ3);
      expect(differ3 == 0, what3);
    }

    // The intramolecular Ewald correction is summed row by row of
    // the pairs: to the last bit the sum pair by pair, with the
    // program's own error function and with that of the C library
    // (ERMOD_LIBM_ERF); the two functions give sums that are close.
    {
      std::mt19937 rng2(97531);
      std::uniform_real_distribution<double> V(-1, 1);
      long same = 0, same_libm = 0, total = 0;
      double worst = 0;
      const double cells[2][9] = {{26, 0, 0, 0, 29, 0, 0, 0, 31}, {26, 0, 0, 3, 29, 0, -4, 5, 31}};
      // with every set of instructions the processor has (host_isa.hpp)
      const int widest = static_cast<int>(ermod::host_isa_available());
      for (int isa = 0; isa <= widest; ++isa)
      for (int shape = 0; shape < 2; ++shape)
        for (int trial = 0; trial < 40; ++trial) {
          ermod::host_isa_set(isa);
          const int ns = (trial == 0) ? 1 : (trial == 1) ? 2 : 3 + trial * 7;  // up to 276 sites
          const double kappa = 0.2 + 0.2 * (trial % 3);
          R cell[9];
          for (int q = 0; q < 9; ++q) cell[q] = R(cells[shape][q]);
          std::vector<R> q(ns), mol(3 * ns), molout(3 * ns);
          // a compact molecule, some of it across the edge of the cell
          const double centre[3] = {13 + 20 * V(rng2), 14 + 20 * V(rng2), 15 + 20 * V(rng2)};
          for (int i = 0; i < ns; ++i) {
            q[i] = R(0.6 * V(rng2));
            for (int d = 0; d < 3; ++d) mol[3 * i + d] = R(centre[d] + 9.0 * V(rng2));
          }
          ermod::NormalCell nc2;
          ermod::normalize_periodic(cell, ns, mol.data(), R(12), R(12), nc2, molout.data());
          ermod::real_self_energy_libm(0);
          const R own = ermod::real_self_energy(nc2, R(kappa), ns, q.data(), molout.data());
          const R own_by_pairs = ermod::real_self_energy_by_pairs(nc2, R(kappa), ns, q.data(), molout.data());
          ermod::real_self_energy_libm(1);
          const R libm = ermod::real_self_energy(nc2, R(kappa), ns, q.data(), molout.data());
          const R libm_by_pairs = ermod::real_self_energy_by_pairs(nc2, R(kappa), ns, q.data(), molout.data());
          ermod::real_self_energy_libm(-1);
          ++total;
          if (std::memcmp(&own, &own_by_pairs, sizeof(R)) == 0) ++same;
          if (std::memcmp(&libm, &libm_by_pairs, sizeof(R)) == 0) ++same_libm;
          worst = std::max(worst, std::fabs(double(own) - double(libm)) / std::max(1.0, std::fabs(double(libm))));
        }
      ermod::host_isa_set(-1);
      char what[220];
      std::snprintf(what, sizeof(what),
                    "intramolecular Ewald correction, row by row up to %s: the bits of pair by pair in %ld of %ld, with "
                    "the C library in %ld; the two error functions within %.1e",
                    ermod::host_isa_name(ermod::host_isa_available()), same, total, same_libm, worst);
      expect(same == total && same_libm == total && worst < (dbl ? 1e-13 : 2e-6), what);
    }

    // a cutoff longer than half of a cell edge is reported
    ermod::NormalCell nc;
    {
      const R cell[9] = {26, 0, 0, 0, 29, 0, 0, 0, 31};
      std::vector<R> pos(3 * natom, R(1)), out(3 * natom);
      expect(ermod::normalize_periodic(cell, natom, pos.data(), R(13.5), R(14), nc, out.data()).cell_too_small &&
                 !ermod::normalize_periodic(cell, natom, pos.data(), R(12.5), R(14), nc, out.data()).cell_too_small,
             "normal coordinates: a cutoff beyond half a cell edge is reported");
    }

    // parameters of the pair energy
    {
      const ermod::PairParams np = ermod::make_pair_params(ermod::SYS_NONPERIODIC, R(12), R(10), R(12), R(0.3), ermod::LJSWT_FRC_CHM, false, nc);
      const ermod::PairParams pp = ermod::make_pair_params(ermod::SYS_PERIODIC, R(11), R(10), R(12), R(0.3), ermod::LJSWT_FRC_CHM, false, nc);
      const ermod::PairParams bp = ermod::make_pair_params(ermod::SYS_PERIODIC, R(11), R(10), R(12), R(0.3), ermod::LJSWT_POT_CHM, true, nc);
      const double rel = dbl ? 1e-14 : 1e-6;
      bool ok = np.periodic == 0 && np.reelcut > R(1e30) && pp.periodic == 1 && pp.reelcut == R(11) &&
                pp.screen == R(0.3) && bp.screen == R(0) && pp.is_cuboid == 1 && pp.ljswitch == ermod::LJSWT_FRC_CHM;
      for (int d = 0; d < 3; ++d)
        if (pp.half_cell[d] != R(0.5) * nc.cell_len[d] || pp.invcell_normal[d] != nc.invcell[d]) ok = false;
      if (std::fabs(pp.lwljcut3 / 1e3 - 1) > rel || std::fabs(pp.upljcut3 / 1728.0 - 1) > rel ||
          std::fabs(pp.lwljcut6 / 1e6 - 1) > rel || std::fabs(pp.upljcut6 / 2985984.0 - 1) > rel)
        ok = false;
      if (bp.lwljcut3 != R(0) || bp.repA != R(0)) ok = false;
      expect(ok, "parameters of the pair energy");
    }
  }

  // ---------------------------------------------------------- namelist
  {
    int i1 = -1, arr[6] = {-1, -1, -1, -1, -1, -1}, flag[3] = {-1, -1, -1};
    float f = -1;
    double d = -1;
    char str[6] = {'?', '?', '?', '?', '?', '?'};
    ermod::Namelist nml("demo");
    nml.add("i1", &i1);
    nml.add("arr", arr, 6);
    nml.add("f", &f);
    nml.add("d", &d);
    nml.add_logical("flag", flag, 3);
    nml.add_string("str", str, 6);
    const std::string text =
        "text before the group\n"
        "&other  i1 = 99 /\n"
        "  &Demo   ! comment\n"
        "  I1=+42 arr = 2*7, , 4\n"
        "  arr(5:) = 2*   ! two empty items\n"
        "  f = 1.5d0, d = -2.5E-1\n"
        "  flag = .true. F .T.\n"
        "  str = 'it''s'\n"
        "/\n"
        "&demo i1 = 0 /\n";
    bool ok = nml.read(text);
    ok = ok && i1 == 42 && arr[0] == 7 && arr[1] == 7 && arr[2] == -1 && arr[3] == 4 && arr[4] == -1 && arr[5] == -1;
    ok = ok && f == 1.5f && d == -0.25 && flag[0] == 1 && flag[1] == 0 && flag[2] == 1;
    ok = ok && std::memcmp(str, "it's  ", 6) == 0;
    expect(ok, "namelist: forms of input, first group of the name only");

    expect(!nml.read("&other i1 = 1 /\n"), "namelist: a missing group is reported");
    expect(nml.read("&demo i1 = 5\n&end\n") && i1 == 5, "namelist: group closed by &end");

    // input that must be refused, with the line named
    struct Bad {
      const char* text;
      const char* expect_in_message;
    };
    const Bad bad[] = {{"&demo\n i1 = 1\n nosuch = 2\n/\n", "line 3: variable nosuch"},
                       {"&demo\n i1 = 1\n", "not closed"},
                       {"&demo i1 = 1, 2 /\n", "too many values for i1"},
                       {"&demo i1 = 1.5 /\n", "bad value '1.5' for i1"},
                       {"&demo\n\n f = abc /\n", "line 3: bad value 'abc' for f"},
                       {"&demo arr(7) = 1 /\n", "out of range"},
                       {"&demo flag = maybe /\n", "bad value"},
                       {"&demo str = 'open /\n", "not closed"},
                       {"&demo i1 /\n", "= expected"}};
    bool all = true;
    for (const Bad& b : bad) {
      bool refused = false;
      try {
        nml.read(b.text);
      } catch (const ermod::NamelistError& e) {
        refused = std::strstr(e.what(), b.expect_in_message) != nullptr;
        if (!refused) std::printf("  unexpected message: %s\n", e.what());
      }
      if (!refused) all = false;
    }
    expect(all, "namelist: bad input is refused with a message");
  }

  // ---------------------------------------------------------- settings
#ifdef ERMOD_TEST_DATA_DIR
  {
    using S = ermod::ParamStatus;
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    auto load = [&dir](const char* file, ermod::EneParam& p) {
      std::string message;
      const S st = ermod::load_ene_param((dir + file).c_str(), p, message);
      if (!message.empty()) std::printf("  %s: %s\n", file, message.c_str());
      return st;
    };
    auto scr = [](const ermod::EneParam& p, const char* want) {
      char padded[8];
      std::memset(padded, ' ', 8);
      std::memcpy(padded, want, std::strlen(want));
      return std::memcmp(p.scrtype, padded, 8) == 0;
    };
    // the two constants are single precision in the Fortran source
    auto kcal = [](const double kelvin) { return kelvin * double(8.314510e-3f) / double(4.184f); };
    ermod::EneParam p;

    bool ok = load("ok_soln.txt", p) == S::ok;
    ok = ok && p.iseed == 123456789 && p.slttype == 1 && p.boxshp == 1 && p.estype == 2 && p.cltype == 2;
    ok = ok && p.inptemp == 298.15 && p.temp == kcal(298.15);
    ok = ok && p.elecut == R(12) && p.upljcut == R(10) && p.lwljcut == R(9);
    ok = ok && (dbl ? p.screen == R(0.35) : p.screen == 0.35f) && p.splodr == 6;
    ok = ok && p.ms1max == 96 && p.ms2max == 96 && p.ms3max == 96 && p.engdiv == 10;
    // what the file does not set
    ok = ok && p.skpcnf == 1 && p.corrcal == 0 && p.selfcal == 0 && p.wgtslf == 0 && p.wgtsys == 0 && p.wgtins == 0;
    ok = ok && p.maxins == 1 && p.sltspec == 1 && p.ljformat == 1 && p.ljswitch == 0 && p.cmbrule == 0;
    ok = ok && p.insposition == 0 && p.insorigin == 0 && p.insorient == 0 && p.insstructure == 0;
    ok = ok && p.ermax_limit == 15000 && p.force_calculation == 0 && p.zero_solute_charge == 0 && scr(p, "relative");
    ok = ok && p.lwreg == R(-1) && p.upreg == R(-2) && p.lwstr == R(-1) && p.upstr == R(-2);
    for (int k = 0; k < ermod::max_for_spec; ++k) ok = ok && p.hostspec[k] == 0 && p.refspec[k] == 0;
    expect(ok, "settings: solution system");

    ok = load("ok_refs.txt", p) == S::ok;
    ok = ok && p.slttype == 2 && p.corrcal == 1 && p.wgtslf == 1 && p.maxins == 500 && p.skpcnf == 2 && p.engdiv == 5;
    ok = ok && p.ljformat == 2 && p.ljswitch == 3 && p.cmbrule == 1 && p.cltype == 3 && p.splodr == 4;
    ok = ok && p.ms1max == 60 && p.ms2max == 64 && p.ms3max == 72 && p.ermax_limit == 20000;
    ok = ok && p.inptemp == 300.0 && p.temp == kcal(300.0) && p.lwljcut == R(8.5);
    expect(ok, "settings: reference solvent, PPPM");

    ok = load("ok_syntax.txt", p) == S::ok;
    ok = ok && p.iseed == 12345 && p.slttype == 2 && p.cltype == 2;
    ok = ok && p.elecut == R(11) && p.upljcut == R(10.5) && p.lwljcut == R(9.5);
    ok = ok && p.ms1max == 48 && p.ms2max == 54 && p.ms3max == 60 && p.maxins == 50;
    ok = ok && p.hostspec[0] == 1 && p.hostspec[1] == 2 && p.hostspec[2] == 0 && p.hostspec[3] == 4;
    ok = ok && p.hostspec[4] == 0 && p.hostspec[6] == 3 && p.hostspec[7] == 3 && p.hostspec[8] == 0;
    ok = ok && p.refspec[4] == 2 && p.refspec[9] == 1 && p.refspec[10] == 0 && p.refspec[11] == 3;
    ok = ok && p.force_calculation == 1 && p.zero_solute_charge == 1 && scr(p, "distance");
    ok = ok && p.inptemp == 298.15 && (dbl ? p.ewtoler == R(1e-6) : p.ewtoler == 1e-6f);
    expect(ok, "settings: forms of namelist input");

    ok = load("ok_deprecated.txt", p) == S::ok;
    ok = ok && p.sltspec == 2 && p.refspec[0] == 3 && p.insposition == ermod::INSPOS_SPHERE &&
         p.insorigin == ermod::INSORG_AGGCEN && p.insorient == ermod::INSROT_NOCHANGE;
    ok = ok && p.lwreg == R(0) && p.upreg == R(5.5) && p.ms1max == 32 && p.ms2max == 32 && p.ms3max == 32;
    expect(ok, "settings: deprecated variables");

    ok = load("ok_nonperiodic.txt", p) == S::ok;
    ok = ok && p.boxshp == 0 && p.estype == 1 && p.cltype == 0 && p.elecut == R(1000) && p.screen == R(0);
    ok = ok && p.wgtsys == 1 && p.selfcal == 1 && p.upljcut == R(15) && p.lwljcut == R(13);
    expect(ok, "settings: non-periodic system");

    ok = load("ok_ewtoler.txt", p) == S::ok;
    const double tolerance = std::erfc(double(p.screen) * 9.0) / 9.0;
    char what[96];
    std::snprintf(what, sizeof(what), "settings: screening from the tolerance: %.6f gives %.4e", double(p.screen), tolerance);
    expect(ok && std::fabs(tolerance / 1e-6 - 1) < (dbl ? 1e-8 : 1e-3), what);

    ok = load("ok_flex.txt", p) == S::ok;
    ok = ok && p.slttype == 3 && p.insposition == ermod::INSPOS_RMSD && p.insorigin == ermod::INSORG_REFSTR;
    ok = ok && p.refspec[0] == 1 && p.refspec[1] == 2 && p.refspec[2] == 0 && p.insstructure == 1 && p.wgtins == 1;
    ok = ok && p.insorient == 1 && p.maxins == 1000 && p.corrcal == 1 && p.wgtslf == 1 && p.upstr == R(1.5);
    expect(ok, "settings: flexible solute with reference structure");

    // settings that must be refused, each for its own reason
    struct Refused {
      const char* file;
      S status;
    };
    const Refused refused[] = {{"err_no_slttype.txt", S::unknown_slttype}, {"err_ewald.txt", S::set_prs},
                               {"err_maxins.txt", S::set_ins},             {"err_region.txt", S::set_reg},
                               {"err_nonperiodic_pme.txt", S::set_prs},    {"err_ljswitch.txt", S::unknown_ljswitch},
                               {"err_rigid_rmsd.txt", S::set_slt},         {"err_grid.txt", S::set_ewa},
                               {"err_inscfg.txt", S::unknown_inscfg},      {"no_such_file.txt", S::no_file}};
    ok = true;
    for (const Refused& r : refused) {
      const S st = load(r.file, p);
      if (st != r.status) {
        ok = false;
        std::printf("  %s: status %d, expected %d\n", r.file, int(st), int(r.status));
      }
    }
    expect(ok, "settings: inconsistent settings are refused");

    // from text: a variable that is not a setting, and the random seed
    std::string message;
    ok = ermod::init_ene_param("&ene_param\n slttype = 1,\n block_threshold = 7.0\n/\n", p, message) == S::bad_input &&
         message.find("line 3") != std::string::npos && message.find("block_threshold") != std::string::npos;
    ok = ok && ermod::init_ene_param("&hist\n/\n", p, message) == S::bad_input;
    expect(ok, "settings: unknown variable and missing group are reported");
    ok = ermod::init_ene_param("&ene_param slttype = 1, screen = 0.3 /\n", p, message) == S::ok && p.iseed >= 100000 &&
         p.iseed <= 999999;
    // the LJ cutoff does not follow the Coulomb cutoff set in the file
    ok = ok && ermod::init_ene_param("&ene_param iseed = 1, slttype = 1, screen = 0.3, elecut = 10.0 /\n", p, message) == S::ok &&
         p.elecut == R(10) && p.upljcut == R(12) && p.lwljcut == R(10);
    expect(ok, "settings: random seed when none is given; default LJ cutoff");
  }

  // ------------------------------------------------------------ system
  // Molecules and force field from the sample systems of tests/data,
  // against what their files say, with the conversions written out
  // from their definitions in double precision.
  {
    using S = ermod::SetupStatus;
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    auto setup = [&dir](const char* system, ermod::EneParam& p, ermod::Topology& t) {
      std::string message;
      if (ermod::load_ene_param((dir + system + "/parameters_er").c_str(), p, message) != ermod::ParamStatus::ok)
        std::printf("  %s: settings not accepted\n", system);
      const S st = ermod::build_topology(dir + system, p, t, message);
      if (!message.empty()) std::printf("  %s\n", message.c_str());
      return st;
    };
    const double rel = dbl ? 1e-12 : 2e-6;
    auto near = [rel](const double got, const double want) {
      return std::fabs(got - want) <= rel * std::max(1.0, std::fabs(want));
    };
    auto ints = [](const std::vector<int>& got, const std::vector<int>& want) { return got == want; };
    const double chgcnv = double(18.22261721f);  // single precision in the Fortran source
    const double rmin_to_sigma = std::pow(2.0, 5.0 / 6.0);
    ermod::EneParam p;
    ermod::Topology t;

    // two solute molecules and five waters
    bool ok = setup("sys_soln", p, t) == S::ok;
    ok = ok && t.maxcnf == 10 && t.numtype == 2 && t.nummol == 7 && t.numatm == 23 && t.numatm_ext == 23;
    ok = ok && t.ljtype_max == 5 && t.solute_sites == 4 && !t.solute_charge_is_zero;
    ok = ok && ints(t.moltype, {1, 1, 2, 2, 2, 2, 2}) && ints(t.numsite, {4, 4, 3, 3, 3, 3, 3}) &&
         ints(t.sluvid, {1, 1, 0, 0, 0, 0, 0}) && ints(t.mol_begin_index, {1, 5, 9, 12, 15, 18, 21, 24});
    ok = ok && ints(t.ljtype, {1, 2, 2, 3, 1, 2, 2, 3, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5, 4, 5, 5});
    ok = ok && t.belong_to[0] == 1 && t.belong_to[4] == 2 && t.belong_to[8] == 3 && t.belong_to[22] == 7;
    ok = ok && near(t.sitemass[3], 15.9994) && near(t.sitemass[9], 1.008);
    ok = ok && near(t.charge[0], -0.24 * chgcnv) && near(t.charge[8], -0.834 * chgcnv) && near(t.charge[22], 0.417 * chgcnv);
    for (const R q : t.mol_charge) ok = ok && std::fabs(double(q)) < (dbl ? 1e-12 : 1e-5);
    {
      // types: CT, HC, OH, OW, HW; sigma = 2^(5/6) Rmin/2, arithmetic mean
      const double sg[5] = {1.9080, 1.4870, 1.7210, 1.7683, 0.0}, ep[5] = {0.1094, 0.0157, 0.2104, 0.1521, 0.0};
      for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b) {
          const double mean = rmin_to_sigma * (sg[a] + sg[b]) / 2;
          ok = ok && near(t.ljlensq_mat[a + 5 * b], mean * mean) && near(t.ljene_mat[a + 5 * b], std::sqrt(ep[a] * ep[b]));
        }
    }
    // the group of the aggregate is cleared when the insertion does not use it
    ok = ok && p.hostspec[0] == 0;
    expect(ok, "system: solution, two solute molecules");

    // rigid solute to insert; solvent files without a mass column
    ok = setup("sys_refs_rigid", p, t) == S::ok;
    ok = ok && t.numtype == 4 && t.nummol == 7 && t.numatm == 17 && t.numatm_ext == 17 + 6 * 4 && t.solute_sites == 4;
    ok = ok && ints(t.moltype, {1, 1, 1, 2, 2, 3, 4}) && ints(t.sluvid, {0, 0, 0, 0, 0, 0, 2});
    ok = ok && near(t.sitemass[0], 15.9994) && near(t.sitemass[1], 1.00794) && near(t.sitemass[9], 22.989770) &&
         near(t.sitemass[11], 35.4527) && near(t.sitemass[12], 12.0107 + 3 * 1.00794) && near(t.sitemass[16], 35.453);
    {
      const double bf[12] = {0, 0, 0, 0.629, 0.629, 0.629, -0.629, -0.629, 0.629, 1.2, -1.0, -0.5};
      for (int k = 0; k < 12; ++k) ok = ok && near(t.bfcoord[k], bf[k]);
    }
    ok = ok && near(t.mol_charge[3], chgcnv) && near(t.mol_charge[5], -chgcnv);
    expect(ok, "system: reference solvent, rigid solute, masses from atom types");

    // LJ types and their table given directly
    ok = setup("sys_table", p, t) == S::ok;
    ok = ok && t.ljtype_max == 3 && t.ljtype[18] == 3 && t.ljtype[19] == 1 && t.ljtype[0] == 1 && t.ljtype[1] == 2;
    ok = ok && ints(t.sluvid, {0, 0, 0, 0, 0, 0, 1});
    {
      const double sg[9] = {3.15, 2.0, 3.3, 2.0, 1.0, 2.5, 3.3, 2.5, 3.4};  // symmetric: rows are columns
      const double ep[9] = {0.1521, 0.01, 0.129, 0.01, 0.0, 0.0, 0.129, 0.0, 0.1094};
      for (int k = 0; k < 9; ++k) ok = ok && near(t.ljlensq_mat[k], sg[k] * sg[k]) && near(t.ljene_mat[k], ep[k]);
    }
    expect(ok, "system: LJ table read from LJTable");

    // C12 and C6 in kJ/mol and nm, geometric mean, charges of the solute removed
    ok = setup("sys_c12c6", p, t) == S::ok;
    ok = ok && t.solute_charge_is_zero && t.numatm_ext == 15 + 3 * 3 && t.sluvid[5] == 3;
    ok = ok && t.charge[15] == R(0) && t.charge[16] == R(0) && t.charge[17] == R(0) && near(t.charge[0], -0.8476 * chgcnv);
    ok = ok && near(t.sitemass[15], 12.0107 + 3 * 1.00794) && near(t.sitemass[16], 12.0107 + 2 * 1.00794);
    {
      // sigma = (C12 / C6)^(1/6), epsilon = C6^2 / (4 C12); the exponent is
      // single precision in the Fortran source, hence the looser bound
      const double c12[2] = {2.634129e-06, 2.66e-05}, c6[2] = {0.0026171, 0.0088};
      double sg[2], ep[2];
      for (int k = 0; k < 2; ++k) {
        sg[k] = 10 * std::pow(c12[k] / c6[k], 1.0 / 6.0);
        ep[k] = c6[k] * c6[k] / (4 * c12[k]) / 4.184;
      }
      auto close = [](const double got, const double want) { return std::fabs(got / want - 1) < 1e-6; };
      // types: water O, H (no LJ), CH3
      ok = ok && close(t.ljlensq_mat[0], sg[0] * sg[0]) && close(t.ljlensq_mat[2], sg[0] * sg[1]) &&
           close(t.ljene_mat[0], ep[0]) && close(t.ljene_mat[2 + 5 * 2], ep[1]) && t.ljene_mat[1] == R(0);
    }
    expect(ok, "system: C12/C6, geometric mean, zero_solute_charge");

    ok = setup("sys_kj_nm", p, t) == S::ok;
    ok = ok && t.numatm_ext == 17 + 999 && near(t.ljene_mat[0], 0.457730 / 4.184) &&
         near(t.ljlensq_mat[0], 3.39967 * 3.39967) && p.hostspec[0] == 1 && p.hostspec[1] == 2 && p.refspec[0] == 0 &&
         t.solute_charge_is_zero;
    expect(ok, "system: kJ/mol and nm, insertion relative to an aggregate");

    expect(setup("err_sys_hostspec", p, t) == S::set_ins, "system: aggregate of a species that does not exist");

    // files that cannot be used are named
    std::string message;
    ermod::load_ene_param((dir + "sys_soln/parameters_er").c_str(), p, message);
    ok = ermod::build_topology(dir + "no_such_system", p, t, message) == S::bad_file &&
         message.find("MDinfo") != std::string::npos;
    // the settings of another system: its solvent file has a different name
    ermod::load_ene_param((dir + "sys_table/parameters_er").c_str(), p, message);
    ok = ok && ermod::build_topology(dir + "sys_soln", p, t, message) == S::bad_file &&
         message.find("MolPrm1") != std::string::npos;
    expect(ok, "system: a missing file is named");

    // masses from atom types
    R m = R(-1);
    ermod::getmass(m, "Xx");
    ok = (m == R(-1));
    ermod::getmass(m, "Cl");
    ok = ok && near(m, 35.4527);
    ermod::getmass(m, "CA");  // upper case A: carbon, not calcium
    ok = ok && near(m, 12.0107);
    ermod::getmass(m, "HE2 long name");
    ok = ok && near(m, 1.00794);
    expect(ok, "system: masses from atom types");
  }

  // --------------------------------------------------------- insertion
  // Each kind of insertion on the sample systems of tests/data: the
  // solute must come out undistorted and inside the region its kind of
  // insertion allows. (test_insertion.f90 compares the coordinates
  // themselves with the Fortran routines.)
  {
    using S = ermod::InsertStatus;
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    const double cellm[9] = {24, 0, 0, 1.5, 26, 0, -2.0, 2.5, 29};
    R cell[9], celllen[3];
    for (int q = 0; q < 9; ++q) cell[q] = R(cellm[q]);
    for (int i = 0; i < 3; ++i)
      celllen[i] = R(std::sqrt(cellm[3 * i] * cellm[3 * i] + cellm[3 * i + 1] * cellm[3 * i + 1] + cellm[3 * i + 2] * cellm[3 * i + 2]));
    const double tol = dbl ? 1e-10 : 2e-4;

    struct Run {
      ermod::EneParam p;
      ermod::Topology t;
      ermod::RefStructure ref;
      std::vector<R> pos;
      int insml = 0, nsite = 0, first = 0;
    };
    auto prepare = [&](const char* system, Run& run) {
      std::string message;
      if (ermod::load_ene_param((dir + system + "/parameters_er").c_str(), run.p, message) != ermod::ParamStatus::ok) return false;
      if (ermod::build_topology(dir + system, run.p, run.t, message) != ermod::SetupStatus::ok) return false;
      run.insml = run.t.nummol;
      run.nsite = run.t.numsite[run.insml - 1];
      run.first = run.t.mol_begin_index[run.insml - 1] - 1;
      std::mt19937 rng(1357);
      std::uniform_real_distribution<double> U(0, 1);
      run.pos.resize(3 * run.t.numatm_ext);
      for (auto& x : run.pos) x = R(22.0 * U(rng));
      return true;
    };
    // centre of mass of the solute as placed at site first (0-based)
    auto centre = [](const Run& run, const R* pos, const int first, const int n, double c[3]) {
      double m = 0;
      c[0] = c[1] = c[2] = 0;
      for (int a = 0; a < n; ++a) {
        const double w = run.t.sitemass[run.first + a];
        m += w;
        for (int d = 0; d < 3; ++d) c[d] += w * double(pos[3 * (first + a) + d]);
      }
      for (int d = 0; d < 3; ++d) c[d] /= m;
    };
    // the largest change of a distance between two sites of the solute
    auto distortion = [](const Run& run, const R* pos, const int cnt) {
      double worst = 0;
      const R* x = pos + 3 * (run.first + (cnt - 1) * run.nsite);
      for (int a = 0; a < run.nsite; ++a)
        for (int b = a + 1; b < run.nsite; ++b) {
          double d0 = 0, d1 = 0;
          for (int d = 0; d < 3; ++d) {
            d0 += std::pow(double(run.t.bfcoord[3 * a + d]) - double(run.t.bfcoord[3 * b + d]), 2);
            d1 += std::pow(double(x[3 * a + d]) - double(x[3 * b + d]), 2);
          }
          worst = std::max(worst, std::fabs(std::sqrt(d0) - std::sqrt(d1)));
        }
      return worst;
    };

    // anywhere in the cell, any orientation
    {
      Run run;
      bool ok = prepare("ins_random", run);
      ermod::Insertion ins(run.p, run.t, run.ref, run.insml);
      ins.seed(42, 0);
      std::vector<R> first_orientation;
      double worst = 0;
      bool turned = false;
      for (int cnt = 1; cnt <= 3 && ok; ++cnt) {
        R weight = 1;
        ok = ins.place(cnt, run.t.bfcoord.data(), run.pos.data(), cell, celllen, weight, false) == S::ok && weight == R(1);
        worst = std::max(worst, distortion(run, run.pos.data(), cnt));
        // fractional coordinates of the centre of mass lie in [0, 1)
        double c[3];
        centre(run, run.pos.data(), run.first + (cnt - 1) * run.nsite, run.nsite, c);
        const double f3 = c[2] / cellm[8], f2 = (c[1] - cellm[7] * f3) / cellm[4], f1 = (c[0] - cellm[3] * f2 - cellm[6] * f3) / cellm[0];
        if (f1 < -tol || f1 >= 1 + tol || f2 < -tol || f2 >= 1 + tol || f3 < -tol || f3 >= 1 + tol) ok = false;
        // orientations differ from one insertion to the next
        std::vector<R> rel;
        const R* x = run.pos.data() + 3 * (run.first + (cnt - 1) * run.nsite);
        for (int d = 0; d < 3; ++d) rel.push_back(x[3 + d] - x[d]);
        if (cnt == 1) first_orientation = rel;
        else if (std::fabs(double(rel[0]) - double(first_orientation[0])) > 1e-3) turned = true;
      }
      expect(ok && worst < tol && turned, "insertion: random position and orientation");

      // the centre of mass of the first insertion is the cell times the
      // first three random numbers of the sequence
      {
        ermod::Xoshiro256ss g;
        g.seed(42);
        double u[3];
        for (double& x : u) x = double(R(g.next_double()));
        ermod::Insertion one(run.p, run.t, run.ref, run.insml);
        one.seed(42, 0);
        std::vector<R> pos1 = run.pos;
        R w1 = 1;
        one.place(1, run.t.bfcoord.data(), pos1.data(), cell, celllen, w1, false);
        double c[3], worst_c = 0;
        centre(run, pos1.data(), run.first, run.nsite, c);
        for (int d = 0; d < 3; ++d)
          worst_c = std::max(worst_c, std::fabs(c[d] - (cellm[d] * u[0] + cellm[d + 3] * u[1] + cellm[d + 6] * u[2])));
        expect(worst_c < 10 * tol, "insertion: centre of mass at the random point of the cell");
      }

      // the same seed gives the same placement; another process, another one
      ermod::Insertion again(run.p, run.t, run.ref, run.insml), other(run.p, run.t, run.ref, run.insml);
      again.seed(42, 0);
      other.seed(42, 1);
      std::vector<R> pos2 = run.pos, pos3 = run.pos;
      R w = 1;
      for (int cnt = 1; cnt <= 3; ++cnt) {
        again.place(cnt, run.t.bfcoord.data(), pos2.data(), cell, celllen, w, false);
        other.place(cnt, run.t.bfcoord.data(), pos3.data(), cell, celllen, w, false);
      }
      expect(pos2 == run.pos && pos3 != run.pos, "insertion: reproducible from the seed, distinct per process");

      // a non-periodic system has no cell to place the solute in
      run.p.boxshp = ermod::SYS_NONPERIODIC;
      ermod::Insertion np(run.p, run.t, run.ref, run.insml);
      np.seed(1, 0);
      expect(np.place(1, run.t.bfcoord.data(), pos2.data(), cell, celllen, w, false) == S::ins_geo,
             "insertion: random position needs a periodic system");
    }
    // orientation kept
    {
      Run run;
      bool ok = prepare("ins_fixed_orientation", run);
      ermod::Insertion ins(run.p, run.t, run.ref, run.insml);
      ins.seed(7, 0);
      R weight = 1;
      ok = ok && ins.place(2, run.t.bfcoord.data(), run.pos.data(), cell, celllen, weight, false) == S::ok;
      const R* x = run.pos.data() + 3 * (run.first + run.nsite);
      double worst = 0;
      for (int a = 1; a < run.nsite; ++a)
        for (int d = 0; d < 3; ++d)
          worst = std::max(worst, std::fabs((double(x[3 * a + d]) - double(x[d])) -
                                            (double(run.t.bfcoord[3 * a + d]) - double(run.t.bfcoord[d]))));
      expect(ok && worst < tol, "insertion: orientation as in the file");
    }
    // the centre of the aggregate kept for the insertions of a
    // configuration (begin_configuration): the same coordinates, bit
    // for bit, as with the centre worked out for every placement, also
    // after the solvent has moved
    for (const char* system : {"ins_sphere", "ins_slab", "ins_slab_symmetric"}) {
      Run kept, each;
      bool ok = prepare(system, kept) && prepare(system, each);
      ermod::Insertion ins_kept(kept.p, kept.t, kept.ref, kept.insml), ins_each(each.p, each.t, each.ref, each.insml);
      ins_kept.seed(5, 0);
      ins_each.seed(5, 0);
      bool same = ok && kept.pos.size() == each.pos.size();
      for (int conf = 0; conf < 3 && same; ++conf) {
        // another configuration: every site before the solute moved
        for (int q = 0; q < 3 * kept.first; ++q) {
          const R move = R(0.375) * R(conf) * R(1 + q % 3);
          kept.pos[q] = kept.pos[q] + move;
          each.pos[q] = each.pos[q] + move;
        }
        ins_kept.begin_configuration();
        for (int cnt = 1; cnt <= 3 && same; ++cnt) {
          R wk = 1, we = 1;
          same = ins_kept.place(cnt, kept.t.bfcoord.data(), kept.pos.data(), cell, celllen, wk, false) == S::ok &&
                 ins_each.place(cnt, each.t.bfcoord.data(), each.pos.data(), cell, celllen, we, false) == S::ok &&
                 std::memcmp(kept.pos.data(), each.pos.data(), kept.pos.size() * sizeof(R)) == 0 &&
                 std::memcmp(&wk, &we, sizeof(R)) == 0;
        }
      }
      expect(same, (std::string("insertion: the centre of the aggregate kept for a configuration, ") + system).c_str());
    }
    // the centre of the aggregate is, bit for bit, center_of_mass of
    // the sites of its species gathered in their order
    for (const char* system : {"ins_sphere", "ins_slab", "ins_slab_symmetric"}) {
      Run run;
      bool ok = prepare(system, run);
      std::vector<R> mass, site;
      for (int i = 0; ok && i < run.t.nummol; ++i) {
        bool host = false;
        for (int k = 0; k < ermod::max_for_spec; ++k) host = host || run.p.hostspec[k] == run.t.moltype[i];
        if (!host) continue;
        for (int a = run.t.mol_begin_index[i]; a < run.t.mol_begin_index[i + 1]; ++a) {
          mass.push_back(run.t.sitemass[a - 1]);
          for (int d = 0; d < 3; ++d) site.push_back(run.pos[3 * (a - 1) + d]);
        }
      }
      R direct[3] = {0, 0, 0}, gathered[3] = {1, 1, 1};
      if (ok && !mass.empty()) {
        ermod::com_aggregate(run.p, run.t, run.pos.data(), direct);
        ermod::center_of_mass(static_cast<int>(mass.size()), site.data(), mass.data(), gathered);
      }
      expect(ok && !mass.empty() && std::memcmp(direct, gathered, sizeof direct) == 0,
             (std::string("insertion: centre of the aggregate as center_of_mass of its sites, ") + system).c_str());
    }
    // in a shell around the aggregate; in a slab
    for (const char* system : {"ins_sphere", "ins_slab", "ins_slab_symmetric"}) {
      Run run;
      bool ok = prepare(system, run);
      ermod::Insertion ins(run.p, run.t, run.ref, run.insml);
      ins.seed(99, 0);
      double agg[3] = {0, 0, 0};
      {
        R c[3];
        ermod::com_aggregate(run.p, run.t, run.pos.data(), c);
        for (int d = 0; d < 3; ++d) agg[d] = c[d];
      }
      double lowest = 1e300, highest = -1e300, worst = 0;
      bool both_sides[2] = {false, false};
      for (int trial = 0; trial < 40 && ok; ++trial) {
        const int cnt = 1 + trial % 3;
        R weight = 1;
        ok = ins.place(cnt, run.t.bfcoord.data(), run.pos.data(), cell, celllen, weight, false) == S::ok;
        worst = std::max(worst, distortion(run, run.pos.data(), cnt));
        double c[3];
        centre(run, run.pos.data(), run.first + (cnt - 1) * run.nsite, run.nsite, c);
        double measure;
        if (run.p.insposition == ermod::INSPOS_SPHERE) {
          measure = std::sqrt(std::pow(c[0] - agg[0], 2) + std::pow(c[1] - agg[1], 2) + std::pow(c[2] - agg[2], 2));
        } else {
          // along the third cell vector, in units of its length
          measure = (c[2] - agg[2]) / cellm[8] * double(celllen[2]);
          both_sides[measure > 0] = true;
          if (run.p.insposition == ermod::INSPOS_SLAB_SYMMETRIC) measure = std::fabs(measure);
        }
        lowest = std::min(lowest, measure);
        highest = std::max(highest, measure);
      }
      const bool in_range = lowest >= double(run.p.lwreg) - tol && highest <= double(run.p.upreg) + tol;
      const bool spread = highest - lowest > 0.3 * (double(run.p.upreg) - double(run.p.lwreg));
      const bool sides = (run.p.insposition != ermod::INSPOS_SLAB_SYMMETRIC) || (both_sides[0] && both_sides[1]);
      char what[96];
      std::snprintf(what, sizeof(what), "insertion: %s, within %.2f .. %.2f", system + 4, lowest, highest);
      expect(ok && in_range && spread && sides && worst < tol, what);
    }
    // tied to a reference structure
    for (const char* system : {"ins_rmsd", "ins_gauss"}) {
      Run run;
      bool ok = prepare(system, run);
      std::string message;
      ok = ok && ermod::load_refstructure(dir + system + "/RefInfo", run.p, run.t, run.insml, run.ref, message) == S::ok;
      const bool gauss = (run.p.insposition == ermod::INSPOS_GAUSS);
      ok = ok && run.ref.host_natom == (gauss ? 11 : 9) && run.ref.slt_natom == 4;
      // oxygens and heavier count in the fit, hydrogens do not; in the
      // second file the last atom of the solute is excluded by its occupancy
      ok = ok && run.ref.host_weight[0] == R(1) && run.ref.host_weight[1] == R(0) && run.ref.slt_weight[0] == R(1) &&
           run.ref.slt_weight[3] == (gauss ? R(0) : R(1));
      ok = ok && std::fabs(double(run.ref.host_crd[3]) - 3.9) < 1e-6 && std::fabs(double(run.ref.slt_crd[4]) - 6.15) < 1e-6 &&
           run.ref.host_specatm[8] == 9 && run.ref.slt_specatm[0] == run.first + 1;
      ermod::Insertion ins(run.p, run.t, run.ref, run.insml);
      ins.seed(5, 0);
      R weight = 1;
      ok = ok && ins.place(1, run.t.bfcoord.data(), run.pos.data(), cell, celllen, weight, false) == S::ok;
      // the weight changes only where the placement is biased
      ok = ok && (gauss ? (weight != R(1) && weight > R(0)) : weight == R(1));
      expect(ok && distortion(run, run.pos.data(), 1) < tol, gauss ? "insertion: Gaussian placement around the reference" : "insertion: within an RMSD of the reference");
      if (!gauss) {
        std::string m2;
        ermod::RefStructure r2;
        // bare TER and END lines, which the sample files do not have
        // because the Fortran reference of test_insertion.f90 cannot
        // read them, do not disturb the reading
        {
          std::ifstream in(dir + system + "/RefInfo");
          std::ofstream out("refinfo_with_short_lines.tmp");
          int natom = 0;
          for (std::string line; std::getline(in, line);) {
            out << line << "\n";
            if (line.rfind("ATOM", 0) == 0 && ++natom == 9) out << "TER\n";
          }
          out << "END\n";
        }
        const bool short_ok = ermod::load_refstructure("refinfo_with_short_lines.tmp", run.p, run.t, run.insml, r2, m2) == S::ok &&
                              r2.host_crd == run.ref.host_crd && r2.slt_crd == run.ref.slt_crd && r2.slt_weight == run.ref.slt_weight;
        std::remove("refinfo_with_short_lines.tmp");
        expect(short_ok, "insertion: reference file with bare TER and END lines");
        expect(ermod::load_refstructure(dir + "ins_gauss/RefInfo", run.p, run.t, run.insml, r2, m2) == S::ins_str &&
                   ermod::load_refstructure(dir + "no_such_file", run.p, run.t, run.insml, r2, m2) == S::ins_ref,
               "insertion: reference file of the wrong size, or missing");
      }
    }
    // position and orientation as in the file
    {
      Run run;
      bool ok = prepare("ins_nochange", run);
      // a structure of our own: the topology of a flexible solute has none
      std::vector<R> bf(3 * run.nsite);
      for (std::size_t q = 0; q < bf.size(); ++q) bf[q] = R(0.5 * q - 1.0);
      ermod::Insertion ins(run.p, run.t, run.ref, run.insml);
      ins.seed(3, 0);
      R weight = 1;
      ok = ok && ins.place(3, bf.data(), run.pos.data(), cell, celllen, weight, false) == S::ok;
      for (std::size_t q = 0; q < bf.size(); ++q) ok = ok && run.pos[3 * (run.first + 2 * run.nsite) + q] == bf[q];
      expect(ok, "insertion: position and orientation as in the file");
    }
  }

  // ------------------------------------------------- energy coordinate
  // The mesh of the histograms against its definition: regions of
  // equal bins about ecdcen, then equal ratios up to ecdmax; and the
  // look-up of a bin against a plain search for it.
  {
    using S = ermod::MeshStatus;
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    auto setup = [&dir](const char* system, ermod::EneParam& p, ermod::Topology& t, ermod::EnergyMesh& m) {
      std::string message;
      ermod::load_ene_param((dir + system + "/parameters_er").c_str(), p, message);
      ermod::build_topology(dir + system, p, t, message);
      const S st = ermod::build_energy_mesh(dir + system, p, t, m, message);
      if (!message.empty()) std::printf("  %s\n", message.c_str());
      return st;
    };
    // the bin of v by going through the edges one by one
    auto plain = [](const double* edge, const int n, const double v) {
      if (v < edge[0]) return 0;
      int bin = n;
      for (int k = 0; k + 1 < n; ++k)
        if (v >= edge[k] && v <= edge[k + 1]) return k + 1;
      return bin;
    };
    ermod::EneParam p;
    ermod::Topology t;
    ermod::EnergyMesh m;

    bool ok = setup("mesh_refs", p, t, m) == S::ok;
    ok = ok && m.numslt == 1 && m.sltlist[0] == 7 && m.numslv == 3 && m.regular;
    ok = ok && m.uvspec == std::vector<int>({1, 1, 1, 2, 2, 3, 0});
    // 396 + 100 + 200 + 100 + 400 bins of 0.05, 0.002, 0.0002, 0.002 and
    // 0.05, from -20.02 to 20.22, then 100 in equal ratios up to 1e11
    ok = ok && m.esmax == 1196 && m.uvmax == std::vector<int>({1296, 1296, 1296}) &&
         m.uvsoft == std::vector<int>({1196, 1196, 1196}) && m.ermax == 3888;
    double worst = 0;
    const double start[6] = {-20.02, -0.22, -0.02, 0.02, 0.22, 20.22}, width[5] = {0.05, 0.002, 0.0002, 0.002, 0.05};
    const int count[5] = {396, 100, 200, 100, 400};
    int bin = 0;
    for (int r = 0; r < 5 && ok; ++r)
      for (int k = 0; k < count[r]; ++k, ++bin) worst = std::max(worst, std::fabs(m.uvcrd[1296 + bin] - (start[r] + k * width[r])));
    for (int k = 0; k <= 99 && ok; ++k)
      worst = std::max(worst, std::fabs(m.uvcrd[1296 + 1196 + k] / (20.22 * std::pow(1e11 / 20.22, k / 99.0)) - 1));
    ok = ok && worst < 1e-12 && m.uvcrd[1295] == 1e11 && std::fabs(m.escrd[0] + 20.02) < 1e-12;
    expect(ok, "energy mesh: regions of equal bins, then equal ratios");

    // every bin is found, by its regions and by bisection alike
    {
      int ndiff = 0, npoint = 0;
      std::mt19937 rng(8642);
      std::uniform_real_distribution<double> U(0, 1);
      for (int pti = 0; pti <= m.numslv; ++pti) {
        const int n = pti ? m.uvmax[pti - 1] : m.esmax;
        const double* edge = pti ? m.uvcrd.data() + 1296 * (pti - 1) : m.escrd.data();
        for (int k = 0; k < 4000; ++k) {
          const int b = int(U(rng) * (n - 1));
          const R v = R(edge[b] + (edge[b + 1] - edge[b]) * (0.05 + 0.9 * U(rng)));
          // the value as the look-up sees it, which in single precision
          // may have crossed an edge of the finest bins
          const int want = plain(edge, n, double(v));
          int iduv = -1;
          bool top = false;
          const S st = ermod::getiduv(m, p.slttype, pti, v, iduv, top);
          const int offset = pti ? 1296 * (pti - 1) : 0;
          ++npoint;
          if (st != S::ok || iduv != offset + want || ermod::binsearch(edge, n, v) != want) ++ndiff;
        }
      }
      char what[96];
      std::snprintf(what, sizeof(what), "energy mesh: bin of an energy, %d of %d wrong", ndiff, npoint);
      expect(ndiff == 0, what);
      int iduv = -1;
      bool top = false;
      ok = ermod::getiduv(m, p.slttype, 2, R(-25.0), iduv, top) == S::eng_min;
      ok = ok && ermod::getiduv(m, p.slttype, 2, R(3.0e12), iduv, top) == S::ok && iduv == 2 * 1296 && top;
      ok = ok && ermod::getiduv(m, p.slttype, 4, R(0.0), iduv, top) == S::eng_bug;
      expect(ok, "energy mesh: energies below and above the mesh");
    }

    // solution system: an interaction energy must stay in the linear part
    ok = setup("nocore_mesh_soln", p, t, m) == S::ok && m.numslt == 2 && m.numslv == 2 && m.uvmax[0] == 1196 && m.uvsoft[0] == 1196;
    {
      int iduv = -1;
      bool top = false;
      ok = ok && ermod::getiduv(m, p.slttype, 1, R(0.0001), iduv, top) == S::ok && iduv == 597 && !top;
      ok = ok && ermod::getiduv(m, p.slttype, 2, R(-20.0), iduv, top) == S::ok && iduv == 1196 + 1;
      ok = ok && ermod::getiduv(m, p.slttype, 0, R(25.0), iduv, top) == S::ok && iduv == 1196 && top;
    }
    expect(ok, "energy mesh: solution system");
    // This mesh has no logarithmic bins, so that the last region ends
    // with the mesh: every bin of it must still be found
    {
      int ndiff = 0;
      for (int pti = 0; pti <= 2; ++pti) {
        const double* edge = pti ? m.uvcrd.data() + 1196 * (pti - 1) : m.escrd.data();
        for (int b = 780; b < 1195; ++b) {
          const R v = R(edge[b] + 0.4 * (edge[b + 1] - edge[b]));
          int iduv = -1;
          bool top = false;
          if (ermod::getiduv(m, p.slttype, pti, v, iduv, top) != S::ok || iduv != (pti ? 1196 * (pti - 1) : 0) + plain(edge, 1196, double(v))) ++ndiff;
        }
      }
      char what[96];
      std::snprintf(what, sizeof(what), "energy mesh: last region of a mesh without logarithmic bins, %d wrong", ndiff);
      expect(ndiff == 0, what);
    }

    // parameters of single species from EcdInfo
    ok = setup("mesh_ecdinfo", p, t, m) == S::ok && m.esmax == 696 && m.uvmax == std::vector<int>({1296, 1346, 1296}) &&
         m.uvsoft == std::vector<int>({1196, 1296, 1196}) && std::fabs(m.escrd[0] + 30.02) < 1e-12 &&
         std::fabs(m.uvcrd[1296] + 15.02) < 1e-12 && m.uvcrd[1296 + 1345] == 1e10 && m.uvcrd[1295] == 1e11;
    expect(ok, "energy mesh: parameters from EcdInfo");

    // meshes given bin by bin
    ok = setup("mesh_ecdmesh", p, t, m) == S::ok && !m.regular && m.esmax == 6 && m.uvmax == std::vector<int>({10, 6, 8}) &&
         m.uvsoft == std::vector<int>({8, 5, 5}) && m.uvcrd[9] == 100.0 && m.uvcrd[10] == -1.0 && m.uvcrd[23] == 3.0e5 &&
         m.escrd[5] == 2.5;
    {
      int iduv = -1;
      bool top = false;
      ok = ok && ermod::getiduv(m, p.slttype, 3, R(1.0), iduv, top) == S::ok && iduv == 16 + 4;
      ok = ok && ermod::getiduv(m, p.slttype, 1, R(-0.05), iduv, top) == S::ok && iduv == 4;
    }
    expect(ok, "energy mesh: meshes from EcdMesh");

    expect(setup("err_mesh_ecd", p, t, m) == S::eng_ecd, "energy mesh: a region narrower than its bin is refused");
    ok = setup("sys_soln", p, t, m) == S::bad_input;  // no &hist in its parameters_er
    ok = ok && setup("no_such_system", p, t, m) == S::eng_num;  // and no system at all
    expect(ok, "energy mesh: missing histogram settings are reported");
  }

  // ------------------------------------------------------------ output
  // The text of the Fortran edit descriptors, on values whose text is
  // known, and the output files for a small case. (test_format.f90
  // compares the formats with the Fortran run-time library itself.)
  {
    namespace f = ermod::fortran;
    bool ok = f::F(-20.02, 15, 5) == "      -20.02000" && f::F(0.5, 6, 5) == ".50000" && f::F(1.0e11, 15, 5) == "***************" &&
              f::F(7.0, 4, 0) == "  7.";
    ok = ok && f::E(123.456, 20, 8) == "      0.12345600E+03" && f::E(0.0, 20, 8) == "      0.00000000E+00" &&
         f::E(-1.5e-7, 20, 7) == "      -0.1500000E-06";
    ok = ok && f::G(-20.02, 15, 7) == "  -20.02000    " && f::G(0.25, 25, 15) == "    0.250000000000000    " &&
         f::G(1.0e11, 15, 7) == "  0.1000000E+12" && f::G(0.0, 15, 7) == "   0.000000    " &&
         f::G(9999999.0, 15, 7) == "   9999999.    " && f::G(2.0e-4, 15, 7) == "  0.2000000E-03";
    ok = ok && f::I(42, 5) == "   42" && f::I(123456, 5) == "*****" && f::A("spec", 5) == " spec" &&
         f::list_integer(250) == "         250";
    expect(ok, "output: text of the edit descriptors");
  }
  {
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    auto slurp = [](const std::string& path) {
      std::ifstream in(path, std::ios::binary);
      std::ostringstream all;
      all << in.rdbuf();
      return all.str();
    };
    auto lines = [](const std::string& text) {
      std::vector<std::string> out;
      std::istringstream in(text);
      for (std::string line; std::getline(in, line);) out.push_back(line);
      return out;
    };
    std::string message;
    ermod::EneParam p;
    ermod::Topology t;
    ermod::EnergyMesh m;

    // reference solvent, two blocks
    ermod::load_ene_param((dir + "mesh_refs/parameters_er").c_str(), p, message);
    ermod::build_topology(dir + "mesh_refs", p, t, message);
    bool ok = ermod::build_energy_mesh(dir + "mesh_refs", p, t, m, message) == ermod::MeshStatus::ok;
    p.engdiv = 2;
    std::vector<double> edens(m.ermax, 0.0), ecorr(static_cast<std::size_t>(m.ermax) * m.ermax, 0.0), eself(m.esmax, 0.0);
    edens[0] = 0.25;
    edens[1295] = 1.5e-7;  // the last bin of the first species
    ecorr[1] = 3.0;
    eself[0] = 0.5;
    ok = ok && ermod::write_energy_distribution(".", p, m, 1, edens.data()) && ermod::write_correlation(".", p, m, 1, ecorr.data()) &&
         ermod::write_self_distribution(".", p, m, 1, eself.data());
    {
      const std::vector<std::string> eng = lines(slurp("engref.01"));
      ok = ok && int(eng.size()) == m.ermax + 1 &&
           eng[0] == "#      bin_left     bin_middle spec                    ratio                     dens";
      // bin 1: from -20.02, width 0.05; the last bin is open at the top
      // (the density, 0.25 / 0.05, carries the rounding of the width)
      ok = ok && eng[1].substr(0, 60) == "  -20.02000      -19.99500        1    0.250000000000000    " && eng[1].size() == 85 &&
           std::fabs(std::stod(eng[1].substr(60)) - 5.0) < 1e-9;
      ok = ok && eng[1296] == "  0.1000000E+12  0.1000000E+12    1    0.150000000000000E-06     0.00000000000000    ";
      ok = ok && eng[1297].substr(30, 5) == "    2";
      const std::string cor = slurp("corref.01");
      const std::uint64_t bytes = std::uint64_t(m.ermax) * m.ermax * 8;
      std::int32_t head = 0, tail = 0;
      double second = 0;
      ok = ok && cor.size() == bytes + 8;
      if (ok) {
        std::memcpy(&head, cor.data(), 4);
        std::memcpy(&second, cor.data() + 4 + 8, 8);
        std::memcpy(&tail, cor.data() + 4 + bytes, 4);
      }
      ok = ok && head == std::int32_t(bytes) && tail == head && second == 3.0;
      const std::vector<std::string> slf = lines(slurp("slfeng.01"));
      ok = ok && int(slf.size()) == m.esmax && slf[0] == "  -19.99500        0.500000000000000    ";
    }
    for (const char* file : {"engref.01", "corref.01", "slfeng.01"}) std::remove(file);
    expect(ok, "output: files of a block (reference solvent)");

    {
      const double avediv[4] = {0.98, 1.0234567891, -5.5, 6.25};  // (2, 2)
      const R minuv[4] = {R(-12.5), R(-7.25), R(-0.5), std::numeric_limits<R>::max()};
      const R maxuv[4] = {R(3.0), R(2.5e6), R(99999.0), -std::numeric_limits<R>::max()};
      ok = ermod::write_summary(".", p, m, nullptr, avediv, minuv, maxuv);
      const std::vector<std::string> wgt = lines(slurp("weight_refs")), rng = lines(slurp("uvrange.tt"));
      ok = ok && wgt.size() == 2 && wgt[0] == "    1      0.98000000E+00      -0.5500000E+01" &&
           wgt[1] == "    2      0.10234568E+01       0.6250000E+01";
      ok = ok && rng.size() == 5 && rng[0] == " species     minimum        maximum" &&
           rng[1] == "    0      -12.50000        3.00000" && rng[2] == "    1       -7.25000       0.25000E+07" &&
           rng[3] == "    2       -0.50000    99999.00000" && rng[4].substr(0, 20) == "    3***************";
      std::remove("weight_refs");
      std::remove("uvrange.tt");
      expect(ok, "output: weights of the blocks and range of the energies");

      // the list of configurations done; the file must not exist before
      ermod::ProgressFile progress;
      std::remove("progress.tt");
      ok = progress.open(".", p);
      const int steps[3] = {10, 20, 30};
      progress.write_steps(3, steps);
      progress.close();
      ok = ok && slurp("progress.tt") == "          10          20          30\n";
      ermod::ProgressFile again;
      ok = ok && !again.open(".", p);
      std::remove("progress.tt");
      expect(ok, "output: progress.tt, refused when it exists");
    }

    // solution system
    ermod::load_ene_param((dir + "mesh_soln/parameters_er").c_str(), p, message);
    ermod::build_topology(dir + "mesh_soln", p, t, message);
    ok = ermod::build_energy_mesh(dir + "mesh_soln", p, t, m, message) == ermod::MeshStatus::ok;
    {
      p.engdiv = 1;
      const R aveuv[2] = {R(-15.25), R(0.125)};  // (1, 2)
      const double avediv[2] = {1.0, 0.0};
      const R minuv[3] = {R(-1), R(-2), R(-3)}, maxuv[3] = {R(1), R(2), R(3)};
      ok = ok && ermod::write_summary(".", p, m, aveuv, avediv, minuv, maxuv);
      ok = ok && slurp("aveuv.tt") == "    1      -15.25000        0.12500\n" && slurp("weight_soln") == "    1      0.10000000E+01\n";
      ok = ok && ermod::division_suffix(1, 1) == ".tt" && ermod::division_suffix(10, 7) == ".07" && ermod::division_suffix(20, 12) == ".12";
      for (const char* file : {"aveuv.tt", "weight_soln", "uvrange.tt"}) std::remove(file);
      ermod::ProgressFile flcuv;
      std::remove("flcuv.tt");
      ok = ok && flcuv.open(".", p);
      const R flceng[2] = {R(-3.5), R(12.25)};
      flcuv.write_energies(1, 1, 40, 2, flceng);
      flcuv.write_energies(2, 2, 50, 2, flceng);
      flcuv.close();
      ok = ok && slurp("flcuv.tt") == "       40       -3.50000       12.25000\n        2       50       -3.50000       12.25000\n";
      std::remove("flcuv.tt");
    }
    expect(ok, "output: files of a solution system");

    // what a bin stands for
    {
      ermod::load_ene_param((dir + "nocore_mesh_soln/parameters_er").c_str(), p, message);
      ermod::build_topology(dir + "nocore_mesh_soln", p, t, message);
      ok = ermod::build_energy_mesh(dir + "nocore_mesh_soln", p, t, m, message) == ermod::MeshStatus::ok;
      ermod::BinInfo bin;
      ok = ok && ermod::representative_bin_info(m, 2, bin) && bin.species == 1 && std::fabs(bin.left + 19.97) < 1e-12 &&
           std::fabs(bin.middle + 19.945) < 1e-12 && std::fabs(bin.invwidth - 20) < 1e-9;
      // the last bin of a species that ends with the linear part has no upper edge
      ok = ok && ermod::representative_bin_info(m, 1196, bin) && bin.species == 1 && bin.middle == bin.left && bin.invwidth == 0;
      ok = ok && ermod::representative_bin_info(m, 1197, bin) && bin.species == 2;
      ok = ok && ermod::representative_bin_info(m, 2392, bin) && bin.invwidth == 0 && !ermod::representative_bin_info(m, 2393, bin);
      float e = 0;
      ok = ok && ermod::representative_bin_selfenergy(m, 1196, e) && std::fabs(e - 20.17f) < 1e-5f && !ermod::representative_bin_selfenergy(m, 1197, e);
      expect(ok, "output: what a bin stands for");
    }
  }

  // ---------------------------------------------------------- messages
  {
    ermod::EneParam p{};
    p.slttype = ermod::SLT_SOLN;
    bool ok = ermod::error_message("eng_min", p) ==
              " The minimum of the energy coordinate is too high; the ecdmin parameter needs to be lower\n";
    p.slttype = ermod::SLT_REFS_FLEX;
    const std::string flex = ermod::error_message("eng_min", p);
    ok = ok && flex.find("needs to be lower\n If ecdmin seems unphysically negative") != std::string::npos && flex.back() == '\n';
    ok = ok && ermod::error_message("set_trj", p) == " Trajectory is shorter than specified in MDinfo\n" &&
         ermod::error_message("bst_zrw", p) == " Division by zero due to inappropriate setting of mass or weight\n" &&
         ermod::error_message("eng_typ", p) == " The number of solute types is incorrectly set\n" &&
         ermod::error_message("nothing", p) == " Unknown error code passed to halt_with_error: nothing\n";
    bool stops = false;
    p.force_calculation = 0;
    const std::string w = ermod::warning_message("mbin", p, stops);
    ok = ok && stops && w.find(" Warning: the maximum binning energy is too low for this species\nThe program aborts because there is a warning\n") == 0 &&
         w.find("force_calculation = .true.") != std::string::npos;
    p.force_calculation = 1;
    ok = ok && ermod::warning_message("cel2", p, stops).find("wrapping it back by an integer multiple of that axis\n") != std::string::npos && !stops &&
         ermod::warning_message("emax", p, stops).find("The program aborts") == std::string::npos;
    expect(ok, "messages of errors and warnings");
  }

  // ------------------------------------------------- reading the frames
  {
    using S = ermod::TrajStatus;
    auto write = [](const char* name, const char* text) {
      std::ofstream out(name);
      out << text;
    };
    const int natom = 4;
    ermod::EneParam p{};
    p.skpcnf = 3;
    p.wgtsys = ermod::NO;

    // every third frame, in the working precision; the cell as columns
    {
      MemoryFrames frames(natom, 7);
      ermod::SystemReader reader(frames, p, "no_such_weights");
      std::vector<R> pos(3 * natom, R(-1));
      R cell[9], weight = R(-1);
      bool ok = reader.open("HISTORY") == S::ok;
      ok = ok && reader.next(natom, pos.data(), cell, weight) == S::ok && weight == R(1) &&
           pos[0] == R(MemoryFrames::value(2, 0)) && pos[11] == R(MemoryFrames::value(2, 11)) && cell[0] == R(300) && cell[8] == R(308);
      ok = ok && reader.next(natom, pos.data(), cell, weight) == S::ok && pos[5] == R(MemoryFrames::value(5, 5));
      ok = ok && reader.next(natom, pos.data(), cell, weight) == S::set_trj;  // one frame left, three needed
      ok = ok && reader.next(natom + 1, pos.data(), cell, weight) == S::set_trj;
      frames.refuse_open = true;
      ok = ok && reader.open("HISTORY") == S::open_failed;
      expect(ok, "trajectory: every skpcnf-th frame of the system");
    }
    // a weight belongs to every frame of the file; that of the frame analysed is returned
    {
      write("test_syswght", "1 0.5\n2 0.25\n3   2.5\n\n4 1.0\n5 1.0, 99\n6\n 7.5\n7 1.0\n");
      p.wgtsys = ermod::YES;
      MemoryFrames frames(natom, 9);
      ermod::SystemReader reader(frames, p, "test_syswght");
      std::vector<R> pos(3 * natom);
      R cell[9], weight = 0;
      bool ok = reader.next(natom, pos.data(), cell, weight) == S::ok && weight == R(2.5);
      ok = ok && reader.next(natom, pos.data(), cell, weight) == S::ok && weight == R(7.5);  // an item on the following line
      ok = ok && reader.next(natom, pos.data(), cell, weight) == S::weight_ill_formed;       // the file is too short
      reader.close();
      MemoryFrames frames2(natom, 9);
      ermod::SystemReader missing(frames2, p, "no_such_weights");
      ok = ok && missing.next(natom, pos.data(), cell, weight) == S::weight_open_failed;
      write("test_syswght", "1 0.5\n2 abc\n3 1.0\n");
      MemoryFrames frames3(natom, 9);
      ermod::SystemReader malformed(frames3, p, "test_syswght");
      ok = ok && malformed.next(natom, pos.data(), cell, weight) == S::weight_ill_formed;
      expect(ok, "trajectory: weights of the configurations");
    }
    // order of the particles
    {
      ermod::Permutation perm;
      bool found = true;
      std::string message;
      std::vector<R> in(3 * natom), out(3 * natom + 3, R(-7));
      for (int q = 0; q < 3 * natom; ++q) in[q] = R(q);
      bool ok = perm.load("no_such_permutation", natom, found, message) == S::ok && !found && !perm.present();
      perm.apply(natom, in.data(), out.data());
      ok = ok && out[0] == R(0) && out[11] == R(11) && out[12] == R(-7);

      // atom 1 of the file is atom 3 of the program, 3 is 4, 4 is 1; atom 2 stays
      write("test_perm", "1 3\n\n3, 4\n4 1 comment\n");
      ok = ok && perm.load("test_perm", natom, found, message) == S::ok && found && perm.present();
      perm.apply(natom, in.data(), out.data());
      ok = ok && out[3 * 2] == R(0) && out[3 * 2 + 2] == R(2) && out[3 * 3 + 1] == R(7) && out[0] == R(9) && out[3 * 1] == R(3) &&
           out[12] == R(-7);

      write("test_perm", "1 3\n5 2\n");
      ok = ok && perm.load("test_perm", natom, found, message) == S::set_pmt && message.find("Incorrect range") != std::string::npos && !perm.present();
      write("test_perm", "1 3\n2 0\n");
      ok = ok && perm.load("test_perm", natom, found, message) == S::set_pmt && message.find("points to") != std::string::npos;
      write("test_perm", "1 3\n");  // atom 3 twice, atom 1 never
      ok = ok && perm.load("test_perm", natom, found, message) == S::set_pmt && message.find("Atom            1 has            0 entries") != std::string::npos &&
           message.find("Atom            3 has            2 entries") != std::string::npos;
      write("test_perm", "1 3\n3 1\nx 2\n");  // a line that is not two numbers
      ok = ok && perm.load("test_perm", natom, found, message) == S::set_pmt;
      write("test_perm", "1 3\n3 1\n2");  // an unfinished last line ends the file
      ok = ok && perm.load("test_perm", natom, found, message) == S::ok && perm.present();
      expect(ok, "trajectory: order of the particles");
    }
    // structures of a flexible solute
    {
      ermod::RefStructure ref;
      ref.slt_natom = 4;
      ref.slt_crd = {R(0), R(0), R(0), R(1), R(0), R(0), R(0), R(1), R(0), R(0), R(0), R(1)};
      ref.slt_weight = {R(1), R(1), R(1), R(1)};
      p.insstructure = ermod::INSSTR_NOREJECT;
      p.wgtins = ermod::YES;
      write("test_sltwght", "1 0.5\n2 1.5\n");
      R psite[12], weight = 0;
      {
        // three structures and two weights: both files start again when they end
        SoluteFrames frames({1.0f, 2.0f, 3.0f});
        ermod::SoluteReader reader(frames, p, ref, "SltConf", "test_sltwght");
        bool ok = reader.open() == S::ok;
        const float want_f[5] = {1, 2, 3, 1, 2};
        const double want_w[5] = {0.5, 1.5, 0.5, 1.5, 0.5};
        for (int k = 0; k < 5; ++k)
          ok = ok && reader.next(4, psite, weight) == S::ok && psite[3] == R(0.48f * want_f[k] + 5.0f) && weight == R(want_w[k]);
        ok = ok && reader.next(3, psite, weight) == S::reload_failed;  // no frame of that size at all
        reader.close();
        ermod::SoluteReader missing(frames, p, ref, "SltConf", "no_such_weights");
        ok = ok && missing.open() == S::weight_open_failed;
        expect(ok, "trajectory: structures of the solute and their weights");
      }
      {
        // rejection by the distance from the reference: with legs of
        // length f, the structure is 0.75 |f - 1| away; the weights of the
        // structures passed over are used up as well
        p.insstructure = ermod::INSSTR_RMSD;
        p.lwstr = R(0.1);
        p.upstr = R(0.5);
        write("test_sltwght", "1 1.0\n2 2.0\n3 3.0\n4 4.0\n");
        SoluteFrames frames({1.0f, 1.5f, 3.0f, 0.5f});
        ermod::SoluteReader reader(frames, p, ref, "SltConf", "test_sltwght");
        bool ok = reader.open() == S::ok;
        ok = ok && reader.next(4, psite, weight) == S::ok && psite[3] == R(0.48f * 1.5f + 5.0f) && weight == R(2.0);
        ok = ok && reader.next(4, psite, weight) == S::ok && psite[3] == R(0.48f * 0.5f + 5.0f) && weight == R(4.0);
        ok = ok && reader.next(4, psite, weight) == S::ok && psite[3] == R(0.48f * 1.5f + 5.0f) && weight == R(2.0);
        ref.slt_natom = 2;
        ok = ok && reader.next(4, psite, weight) == S::ins_siz;
        ref.slt_natom = 4;
        ref.slt_weight = {R(0), R(0), R(0), R(0)};
        ok = ok && reader.next(4, psite, weight) == S::zero_mass;
        p.insstructure = 99;
        ok = ok && reader.next(4, psite, weight) == S::unknown_insstructure;
        expect(ok, "trajectory: rejection of solute structures");
      }
    }
  }

  // ------------------------------------------------------ accumulation
  {
    // geometry of a triclinic cell
    const double cm[9] = {24, 0, 0, 1.5, 26, 0, -2.0, 2.5, 29};
    R cell[9], invcl[9], celllen[3], volume;
    for (int q = 0; q < 9; ++q) cell[q] = R(cm[q]);
    ermod::cell_geometry(cell, invcl, celllen, volume);
    double worst = std::fabs(double(volume) / (24.0 * 26.0 * 29.0) - 1);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        double sum = 0;  // (inverse * cell)(a, b)
        for (int k = 0; k < 3; ++k) sum += double(invcl[a + 3 * k]) * cm[k + 3 * b];
        worst = std::max(worst, std::fabs(sum - (a == b ? 1.0 : 0.0)));
      }
    worst = std::max(worst, std::fabs(double(celllen[2]) - std::sqrt(4.0 + 6.25 + 841.0)));
    expect(worst < (dbl ? 1e-13 : 1e-5), "accumulation: volume, inverse and edge lengths of the cell");
  }
#ifdef ERMOD_TEST_DATA_DIR
  {
    using S = ermod::AccumulateStatus;
    const std::string dir = std::string(ERMOD_TEST_DATA_DIR) + "/";
    std::string message;
    ermod::EneParam p;
    ermod::Topology t;
    ermod::EnergyMesh m;
    const double pi = std::acos(-1.0);
    const double rel = dbl ? 1e-12 : 2e-5;

    // ---- reference solvent: three waters, two cations, one anion pair, the solute last
    ermod::load_ene_param((dir + "mesh_refs/parameters_er").c_str(), p, message);
    ermod::build_topology(dir + "mesh_refs", p, t, message);
    bool ok = ermod::build_energy_mesh(dir + "mesh_refs", p, t, m, message) == ermod::MeshStatus::ok;
    const R volume = R(18000.0);
    {
      // net charge of the molecules that are there: 2 e - 1 e, in the units of the program
      const double q = double(18.22261721f);
      const double kappa = double(p.screen);
      R weight = R(0.5);
      ermod::volcorrect(p, t, volume, weight);
      const double want = 0.5 * 18000.0 * std::exp(pi * q * q / (kappa * kappa) / 18000.0 / 2.0 / p.temp);
      ok = ok && std::fabs(double(weight) / want - 1) < rel;
      ok = ok && std::fabs(double(ermod::residual_self_energy(p, t, 4, volume)) / (-pi * q * q / (kappa * kappa) / 18000.0 / 2.0) - 1) < rel &&
           ermod::residual_self_energy(p, t, 1, volume) == R(0);
      // a charge on the molecule to be inserted, which is not there, does not count
      ermod::Topology with_ion = t;
      with_ion.mol_charge[t.nummol - 1] = R(7.5);
      R weight2 = R(0.5);
      ermod::volcorrect(p, with_ion, volume, weight2);
      ok = ok && t.sluvid[t.nummol - 1] >= 2 && weight2 == weight;
      expect(ok, "accumulation: corrections for the net charge");
    }
    {
      const int slvmax = 6, tagslt = 7;
      const int tagpt[6] = {1, 2, 3, 4, 5, 6};
      const R uvengy[6] = {R(-3.01), R(-3.07), R(0.0001), R(1.5), R(1.5), R(250.0)};  // species 1 1 1 2 2 3
      std::vector<int> insdst(m.ermax, -1);
      std::vector<R> flceng(m.numslv, R(-9)), minuv(m.numslv + 1, std::numeric_limits<R>::max()),
          maxuv(m.numslv + 1, -std::numeric_limits<R>::max()), unused(1, R(0));
      std::vector<double> edens(m.ermax, 0.0), eself(m.esmax, 0.0);
      ermod::Totals totals{0, 0, 0, 0, 0};
      double engnmfc = 0;
      int where_pti = 0, top_pti = 0;
      R where_engval = 0, top_engval = 0;
      const R w_sys = R(1.25), w_slt = R(0.8), e0 = R(-2.5);

      S st = ermod::update_histogram(p, t, m, w_sys, w_slt, volume, e0, uvengy, slvmax, tagpt, tagslt, insdst.data(),
                                     flceng.data(), unused.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(),
                                     totals, engnmfc, where_pti, where_engval, top_pti, top_engval);
      // the first configuration sets the offset, so its factor of the
      // self-energy is one; the weight is that of the system and the
      // solute, the volume, and the factor for the net charge
      R total_weight = w_sys * w_slt;
      ermod::volcorrect(p, t, volume, total_weight);
      ok = st == S::ok && std::fabs(engnmfc / double(total_weight) - 1) < 1e-14 && totals.voffset == double(e0) &&
           totals.voffset_initialized == 1 && totals.engsmpl == 1.0 && totals.engnorm == engnmfc &&
           totals.avslf == double(total_weight);
      // six molecules in five bins (the two cations share one)
      double sum = 0;
      int filled = 0, molecules = 0;
      for (int q = 0; q < m.ermax; ++q) {
        sum += edens[q];
        if (insdst[q] > 0) ++filled;
        molecules += insdst[q];
      }
      ok = ok && filled == 5 && molecules == 6 && std::fabs(sum / (6 * engnmfc) - 1) < 1e-14;
      int iduv = 0;
      bool top = false;
      ermod::getiduv(m, p.slttype, 2, R(1.5), iduv, top);
      ok = ok && insdst[iduv - 1] == 2 && edens[iduv - 1] == 2 * engnmfc;
      ok = ok && std::fabs(double(flceng[0]) - (-3.01 - 3.07 + 0.0001)) < 1e-5 && flceng[1] == R(3.0) && flceng[2] == R(250.0);
      ok = ok && minuv[0] == e0 && maxuv[0] == e0 && minuv[1] == R(-3.07) && maxuv[1] == R(0.0001) && maxuv[3] == R(250.0);
      ermod::getiduv(m, p.slttype, 0, e0, iduv, top);
      ok = ok && eself[iduv - 1] == engnmfc && top_pti == -1;
      expect(ok, "accumulation: one configuration into the histograms");

      // a second configuration with another self-energy: the factor
      // exp(-(E0 - offset) / kT) of the insertion, the difference taken
      // in single precision
      const R e1 = R(-1.25);
      const double before = totals.engnorm;
      st = ermod::update_histogram(p, t, m, w_sys, w_slt, volume, e1, uvengy, slvmax, tagpt, tagslt, insdst.data(),
                                   flceng.data(), unused.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(),
                                   totals, engnmfc, where_pti, where_engval, top_pti, top_engval);
      const double factor = std::exp(-double(float(double(e1) - double(e0))) / p.temp);
      ok = st == S::ok && std::fabs(engnmfc / (factor * double(total_weight)) - 1) < 1e-14 && totals.engsmpl == 2.0 &&
           std::fabs(totals.engnorm - (before + engnmfc)) < 1e-9 * before &&
           totals.avslf == 2 * double(total_weight) && minuv[0] == e0 && maxuv[0] == e1;
      expect(ok, "accumulation: weight of the solute self-energy");

      // an energy below the mesh is named; one beyond every edge goes
      // to the last bin and is not reported when it is large
      R bad[6];
      std::copy(uvengy, uvengy + 6, bad);
      bad[3] = R(-500.0);
      st = ermod::update_histogram(p, t, m, w_sys, w_slt, volume, e1, bad, slvmax, tagpt, tagslt, insdst.data(), flceng.data(),
                                   unused.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(), totals, engnmfc,
                                   where_pti, where_engval, top_pti, top_engval);
      ok = st == S::eng_min && where_pti == 2 && where_engval == R(-500.0);
      bad[3] = R(5.0e12);
      st = ermod::update_histogram(p, t, m, w_sys, w_slt, volume, e1, bad, slvmax, tagpt, tagslt, insdst.data(), flceng.data(),
                                   unused.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(), totals, engnmfc,
                                   where_pti, where_engval, top_pti, top_engval);
      ok = ok && st == S::ok && top_pti == -1 && insdst[1296 + 1295] == 1;
      expect(ok, "accumulation: energies outside the mesh");
    }

    {
      // ---- the molecules of all the configurations of a frame at once
      // (molecule_sums), against update_histogram going through them
      // one configuration at a time: every number it gives, bit for
      // bit. 613 slots of the six molecules in runs and mixed, one of
      // them the solute; 21 configurations (not a multiple of the 8 and
      // 16 that are done side by side); energies inside the mesh, far
      // above it and in the last bin; the bins known for four in five,
      // for none (with zeros of both signs as the smallest and largest
      // energies), and an energy below the mesh among the unknown.
      const int slvmax = 613, tagslt = 7, nconf = 21;
      std::uint64_t state = 0x9E3779B97F4A7C15ull;
      const auto uniform = [&state]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return double(state >> 11) / 9007199254740992.0;
      };
      std::vector<int> tagpt(slvmax);
      for (int k = 0; k < slvmax; ++k) tagpt[k] = (k < 300) ? 1 + k / 60 : 1 + int(6 * uniform());
      tagpt[417] = tagslt;
      bool same = true;
      int cases = 0;
      for (int variant = 0; variant < 3; ++variant) {
        std::vector<R> uv(std::size_t(slvmax) * nconf);
        std::vector<int> bins(uv.size(), 0);
        for (int c = 0; c < nconf; ++c)
          for (int k = 0; k < slvmax; ++k) {
            const std::size_t at = std::size_t(slvmax) * c + k;
            const double u = uniform();
            R e = R(-3.4 + 4.8 * uniform());
            if (u < 0.02) e = R(5.0e12);
            if (u > 0.98) e = R(400.0 + 500.0 * uniform());
            if (u > 0.45 && u < 0.5) e = R(0);
            uv[at] = e;
            if (tagpt[k] == tagslt) continue;
            int iduv = 0;
            bool top = false;
            const bool fine = ermod::getiduv(m, p.slttype, m.uvspec[tagpt[k] - 1], e, iduv, top) == ermod::MeshStatus::ok;
            if (fine && !top && uniform() < 0.8) bins[at] = iduv;
          }
        if (variant == 2) {
          // below the mesh, in a slot whose bin is not known
          const std::size_t at = std::size_t(slvmax) * 13 + 200;
          uv[at] = R(-500.0);
          bins[at] = 0;
        }
        if (variant == 1) {
          // no bin known; zeros of both signs, as the smallest and the
          // largest energy of a species in some configurations
          std::fill(bins.begin(), bins.end(), 0);
          for (int c = 0; c < nconf; ++c)
            for (int k = 0; k < slvmax; ++k) {
              const std::size_t at = std::size_t(slvmax) * c + k;
              const int species = (tagpt[k] == tagslt) ? 0 : m.uvspec[tagpt[k] - 1];
              if (species == 2 && c % 3 == 0) uv[at] = (uniform() < 0.5) ? R(0) : R(-0.0);
              if (species == 3 && c % 3 == 1) uv[at] = (uv[at] > 0) ? ((k % 2 == 0) ? R(-0.0) : R(0)) : uv[at];
              if (species == 1 && c % 3 == 2) uv[at] = (uv[at] < 0) ? ((k % 2 == 0) ? R(0) : R(-0.0)) : uv[at];
            }
        }
        const int* const known = bins.data();

        struct Sums {
          std::vector<int> insdst;
          std::vector<R> flceng, minuv, maxuv, slnuv;
          std::vector<double> edens, eself;
          ermod::Totals totals{0, 0, 0, 0, 0};
        };
        const auto fresh = [&]() {
          Sums a;
          a.insdst.assign(m.ermax, -1);
          a.flceng.assign(m.numslv, R(-9));
          a.minuv.assign(m.numslv + 1, std::numeric_limits<R>::max());
          a.maxuv.assign(m.numslv + 1, -std::numeric_limits<R>::max());
          a.slnuv.assign(m.numslv, R(0));
          a.edens.assign(m.ermax, 0.0);
          a.eself.assign(m.esmax, 0.0);
          return a;
        };
        const auto same_totals = [](const ermod::Totals& a, const ermod::Totals& b) {
          return std::memcmp(&a.avslf, &b.avslf, sizeof(double)) == 0 &&
                 std::memcmp(&a.engnorm, &b.engnorm, sizeof(double)) == 0 &&
                 std::memcmp(&a.engsmpl, &b.engsmpl, sizeof(double)) == 0 &&
                 std::memcmp(&a.voffset, &b.voffset, sizeof(double)) == 0 &&
                 a.voffset_initialized == b.voffset_initialized;
        };
        Sums one = fresh(), all = fresh(), dev = fresh();
        ermod::MoleculeSums sums, sums_counted;
        const bool usable = ermod::molecule_sums(m, slvmax, tagpt.data(), tagslt, nconf, uv.data(), known, sums);
        same = same && usable;
        // the counting done elsewhere (as a device does): the counts,
        // and the slots without a bin in no order
        std::vector<int> counted(std::size_t(m.ermax) * nconf, 0), open;
        for (int c = 0; c < nconf; ++c)
          for (int k = 0; k < slvmax; ++k) {
            if (tagpt[k] == tagslt) continue;
            const int b = bins[std::size_t(slvmax) * c + k];
            if (b > 0)
              ++counted[std::size_t(m.ermax) * c + (b - 1)];
            else
              open.push_back(c * slvmax + k);
          }
        for (std::size_t q = open.size(); q > 1; --q) std::swap(open[q - 1], open[std::size_t(uniform() * double(q))]);
        same = same && ermod::molecule_sums(m, slvmax, tagpt.data(), tagslt, nconf, uv.data(), nullptr, sums_counted,
                                            counted.data(), open.data(), int(open.size()));
        for (int c = 0; c < nconf && usable; ++c) {
          double w1 = 0, w2 = 0;
          int where1 = 0, where2 = 0, top1 = 0, top2 = 0;
          R wv1 = 0, wv2 = 0, tv1 = 0, tv2 = 0;
          const R e0 = R(-2.5 + 0.1 * c);
          const S s1 = ermod::update_histogram(p, t, m, R(1.25), R(0.8), volume, e0, &uv[std::size_t(slvmax) * c], slvmax,
                                               tagpt.data(), tagslt, one.insdst.data(), one.flceng.data(),
                                               one.slnuv.data(), one.minuv.data(), one.maxuv.data(), one.edens.data(),
                                               one.eself.data(), one.totals, w1, where1, wv1, top1, tv1,
                                               known != nullptr ? known + std::size_t(slvmax) * c : nullptr);
          const S s2 = ermod::update_histogram(p, t, m, R(1.25), R(0.8), volume, e0, &uv[std::size_t(slvmax) * c], slvmax,
                                               tagpt.data(), tagslt, all.insdst.data(), all.flceng.data(),
                                               all.slnuv.data(), all.minuv.data(), all.maxuv.data(), all.edens.data(),
                                               all.eself.data(), all.totals, w2, where2, wv2, top2, tv2,
                                               known != nullptr ? known + std::size_t(slvmax) * c : nullptr, &sums, c);
          double w3 = 0;
          int where3 = 0, top3 = 0;
          R wv3 = 0, tv3 = 0;
          const S s3 = ermod::update_histogram(p, t, m, R(1.25), R(0.8), volume, e0, &uv[std::size_t(slvmax) * c], slvmax,
                                               tagpt.data(), tagslt, dev.insdst.data(), dev.flceng.data(),
                                               dev.slnuv.data(), dev.minuv.data(), dev.maxuv.data(), dev.edens.data(),
                                               dev.eself.data(), dev.totals, w3, where3, wv3, top3, tv3, nullptr,
                                               &sums_counted, c);
          ++cases;
          same = same && s1 == s2 && where1 == where2 && top1 == top2 && std::memcmp(&wv1, &wv2, sizeof(R)) == 0 &&
                 std::memcmp(&tv1, &tv2, sizeof(R)) == 0 && std::memcmp(&w1, &w2, sizeof(double)) == 0;
          same = same && s1 == s3 && where1 == where3 && top1 == top3 && std::memcmp(&wv1, &wv3, sizeof(R)) == 0 &&
                 std::memcmp(&tv1, &tv3, sizeof(R)) == 0 && std::memcmp(&w1, &w3, sizeof(double)) == 0;
          if (variant == 2 && c == 13) {
            same = same && s1 == S::eng_min && where1 == m.uvspec[tagpt[200] - 1] && wv1 == R(-500.0);
            break;  // the program stops here
          }
          same = same && s1 == S::ok && one.insdst == all.insdst &&
                 std::memcmp(one.flceng.data(), all.flceng.data(), one.flceng.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.minuv.data(), all.minuv.data(), one.minuv.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.maxuv.data(), all.maxuv.data(), one.maxuv.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.edens.data(), all.edens.data(), one.edens.size() * sizeof(double)) == 0 &&
                 std::memcmp(one.eself.data(), all.eself.data(), one.eself.size() * sizeof(double)) == 0 &&
                 same_totals(one.totals, all.totals);
          same = same && one.insdst == dev.insdst &&
                 std::memcmp(one.flceng.data(), dev.flceng.data(), one.flceng.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.minuv.data(), dev.minuv.data(), one.minuv.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.maxuv.data(), dev.maxuv.data(), one.maxuv.size() * sizeof(R)) == 0 &&
                 std::memcmp(one.edens.data(), dev.edens.data(), one.edens.size() * sizeof(double)) == 0 &&
                 std::memcmp(one.eself.data(), dev.eself.data(), one.eself.size() * sizeof(double)) == 0 &&
                 same_totals(one.totals, dev.totals);
        }
      }
      // a solvent molecule without a solvent species: not for
      // molecule_sums, and update_histogram says so
      {
        std::vector<R> uv(std::size_t(slvmax), R(0.5));
        ermod::MoleculeSums sums;
        const bool no_species = (m.uvspec[tagslt - 1] <= 0);
        std::vector<int> none(std::size_t(slvmax), 0);
        same = same && (!no_species || !ermod::molecule_sums(m, slvmax, tagpt.data(), 99, 1, uv.data(), none.data(), sums));
      }
      char what[160];
      std::snprintf(what, sizeof(what), "accumulation: the molecules of a frame at once, counted here and elsewhere, %d configurations: same bits", cases);
      expect(same, what);
    }

    // ---- solution: two solute molecules that are a solvent species
    // to each other, five waters
    ermod::load_ene_param((dir + "mesh_soln/parameters_er").c_str(), p, message);
    ermod::build_topology(dir + "mesh_soln", p, t, message);
    ok = ermod::build_energy_mesh(dir + "mesh_soln", p, t, m, message) == ermod::MeshStatus::ok;
    {
      const int slvmax = 7, tagslt = 2;
      const int tagpt[7] = {1, 2, 3, 4, 5, 6, 7};
      const R uvengy[7] = {R(-1.0), R(777.0), R(-4.0), R(-4.5), R(0.5), R(0.25), R(-0.125)};  // the second is the solute itself
      std::vector<int> insdst(m.ermax, -1);
      std::vector<R> flceng(m.numslv, R(-9)), slnuv(m.numslv, R(0)), minuv(m.numslv + 1, std::numeric_limits<R>::max()),
          maxuv(m.numslv + 1, -std::numeric_limits<R>::max());
      std::vector<double> edens(m.ermax, 0.0), eself(m.esmax, 0.0);
      ermod::Totals totals{0, 0, 0, 0, 0};
      double engnmfc = 0;
      int where_pti = 0, top_pti = 0;
      R where_engval = 0, top_engval = 0;
      const R volume2 = R(27000.0);
      S st = ermod::update_histogram(p, t, m, R(1), R(1), volume2, R(-0.75), uvengy, slvmax, tagpt, tagslt, insdst.data(),
                                     flceng.data(), slnuv.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(),
                                     totals, engnmfc, where_pti, where_engval, top_pti, top_engval);
      int molecules = 0;
      for (int q = 0; q < m.ermax; ++q) molecules += insdst[q];
      // no factor of the self-energy in a solution; neutral system, so
      // the weight is the volume
      ok = ok && st == S::ok && engnmfc == 27000.0 && totals.voffset_initialized == 0 && molecules == 6;
      ok = ok && flceng[0] == R(-1.0) && std::fabs(double(flceng[1]) + 7.875) < 1e-5 &&
           std::fabs(double(slnuv[0]) + 27000.0) < 1e-2 && std::fabs(double(slnuv[1]) / (-7.875 * 27000.0) - 1) < 1e-6;
      // an energy in the logarithmic part is refused in a solution
      R bad[7];
      std::copy(uvengy, uvengy + 7, bad);
      bad[4] = R(30.0);
      st = ermod::update_histogram(p, t, m, R(1), R(1), volume2, R(-0.75), bad, slvmax, tagpt, tagslt, insdst.data(), flceng.data(),
                                   slnuv.data(), minuv.data(), maxuv.data(), edens.data(), eself.data(), totals, engnmfc,
                                   where_pti, where_engval, top_pti, top_engval);
      ok = ok && st == S::eng_sft && where_pti == 2 && where_engval == R(30.0);
      expect(ok, "accumulation: solution system");
    }

    // ---- a block of the trajectory, and the small helpers
    {
      using S = ermod::AccumulateStatus;
      // mesh_soln is loaded: two solutes, five waters
      std::vector<int> list(t.nummol, -1);
      ok = ermod::check_sluvid(p, t) == S::ok && ermod::physical_molecules(t, list.data()) == 7 && list[0] == 1 && list[6] == 7;
      ermod::Topology bad = t;
      bad.sluvid[3] = 2;  // a molecule to insert in a solution
      ok = ok && ermod::check_sluvid(p, bad) == S::eng_par && ermod::physical_molecules(bad, list.data()) == 6 && list[3] == 5;
      bad.sluvid[3] = 4;
      ok = ok && ermod::check_sluvid(p, bad) == S::eng_bug;
      bad = t;
      for (auto& kind : bad.sluvid) kind = 0;  // no solute
      ok = ok && ermod::check_sluvid(p, bad) == S::eng_par;
      ermod::EneParam pr = p;
      pr.slttype = ermod::SLT_REFS_RIGID;
      ok = ok && ermod::check_sluvid(pr, t) == S::eng_par;  // a solute in a reference solvent
      bad = t;
      for (auto& kind : bad.sluvid) kind = 2;  // no solvent
      ok = ok && ermod::check_sluvid(pr, bad) == S::eng_par;
      bad.sluvid[0] = 0;
      ok = ok && ermod::check_sluvid(pr, bad) == S::ok;
      expect(ok, "accumulation: kinds of the molecules");

      // the hash: 7-bit rotations and exclusive-ors of the bits
      const R x[3] = {R(1.0), R(-2.5), R(1.0)};
      const std::uint64_t b1 = dbl ? 0x3FF0000000000000ull : 0x3F800000ull;
      const std::uint64_t b2 = dbl ? 0xC004000000000000ull : 0xC0200000ull;
      const std::uint64_t want = std::rotl(std::rotl(b1, 7) ^ b2, 7) ^ b1;
      const R y[3] = {R(1.0), R(1.0), R(-2.5)};
      ok = static_cast<std::uint64_t>(ermod::coordinate_hash(x, 3)) == want && ermod::coordinate_hash(x, 3) != ermod::coordinate_hash(y, 3) &&
           ermod::coordinate_hash(x, 0) == 0;
      expect(ok, "accumulation: hash of coordinates");

      // sums of a block into averages (engdiv blocks; the second one here)
      p.engdiv = 3;
      pr.engdiv = 3;
      const int engdiv = p.engdiv, division = 2;
      std::vector<double> edens(m.ermax, 0.0), eself(m.esmax, 0.0), avediv(2 * engdiv, -1.0);
      std::vector<R> slnuv(m.numslv), aveuv(engdiv * m.numslv, R(-1));
      edens[10] = 6.0;
      edens[m.ermax - 1] = 1.5;
      if (m.esmax > 3) eself[3] = 3.0;
      slnuv[0] = R(-12.0);
      slnuv[1] = R(4.5);
      ermod::Totals totals{2.0, 3.0, 4.0, -0.75, 1};
      ermod::normalize_block(p, m, division, edens.data(), eself.data(), slnuv.data(), aveuv.data(), avediv.data(), totals);
      ok = edens[10] == 2.0 && edens[m.ermax - 1] == 0.5 && edens[11] == 0.0 && totals.avslf == 2.0 / 3.0 &&
           avediv[division - 1] == 0.75 && std::fabs(avediv[division - 1 + engdiv] - (-0.75 - p.temp * std::log(2.0 / 3.0))) < 1e-14 &&
           aveuv[division - 1] == R(-4.0) && aveuv[division - 1 + engdiv] == R(1.5);
      if (p.selfcal == ermod::YES && m.esmax > 3) ok = ok && eself[3] == 1.0;
      if (engdiv > 1) ok = ok && aveuv[division - 2] == R(-1) && avediv[division - 2] == -1.0;
      // a reference solvent: the other sign, and no average energies
      std::fill(aveuv.begin(), aveuv.end(), R(-1));
      totals = ermod::Totals{2.0, 3.0, 4.0, -0.75, 1};
      ermod::normalize_block(pr, m, division, edens.data(), eself.data(), slnuv.data(), aveuv.data(), avediv.data(), totals);
      ok = ok && std::fabs(avediv[division - 1 + engdiv] - (-0.75 + p.temp * std::log(2.0 / 3.0))) < 1e-14 && aveuv[division - 1] == R(-1);
      expect(ok, "accumulation: averages of a block");

      // another offset of the self-energy: every sum by the same factor
      std::fill(edens.begin(), edens.end(), 0.0);
      edens[10] = 6.0;
      double engnorm = 3.0;
      const double f = std::exp((-0.25 - 0.5) / p.temp);
      double scale = ermod::rescale_block(p, m, -0.25, true, 0.5, edens.data(), eself.data(), slnuv.data(), engnorm);
      ok = std::fabs(scale / f - 1) < 1e-15 && edens[10] == 6.0 * scale && engnorm == 3.0 * scale &&
           std::fabs(double(slnuv[0]) / (-12.0 * f) - 1) < (dbl ? 1e-15 : 1e-6);
      scale = ermod::rescale_block(pr, m, -0.25, true, 0.5, edens.data(), eself.data(), slnuv.data(), engnorm);
      ok = ok && std::fabs(scale * f - 1) < 1e-15;
      // a process without an offset of its own is left alone
      scale = ermod::rescale_block(p, m, -1.0e300, false, 0.5, edens.data(), eself.data(), slnuv.data(), engnorm);
      ok = ok && scale == 1.0;

      totals = ermod::Totals{2.0, 3.0, 4.0, -0.75, 1};
      ermod::clear_block(p, m, edens.data(), eself.data(), slnuv.data(), totals);
      ok = ok && edens[10] == 0.0 && slnuv[0] == R(0) && totals.avslf == 0.0 && totals.engnorm == 0.0 && totals.engsmpl == 0.0 &&
           totals.voffset == -0.75 && totals.voffset_initialized == 1;
      expect(ok, "accumulation: offsets of the processes, clearing");
    }

    // ---- is a solute inside the region? What the insertion accepts,
    // the test accepts; moved well away, it is refused
    {
      const double cm[9] = {24, 0, 0, 1.5, 26, 0, -2.0, 2.5, 29};
      R cell[9], invcl[9], celllen[3], volume3;
      for (int q = 0; q < 9; ++q) cell[q] = R(cm[q]);
      ermod::cell_geometry(cell, invcl, celllen, volume3);
      int npass = 0, ncase = 0;
      for (const char* system : {"ins_sphere", "ins_slab", "ins_slab_symmetric", "ins_rmsd", "ins_random"}) {
        ermod::RefStructure ref;
        ermod::load_ene_param((dir + system + "/parameters_er").c_str(), p, message);
        ermod::build_topology(dir + system, p, t, message);
        const int insml = t.nummol;
        if (p.insposition == ermod::INSPOS_RMSD) ermod::load_refstructure(dir + system + "/RefInfo", p, t, insml, ref, message);
        std::mt19937 rng(1357);
        std::uniform_real_distribution<double> U(0, 1);
        std::vector<R> pos(3 * t.numatm_ext);
        for (auto& x : pos) x = R(22.0 * U(rng));
        ermod::Insertion ins(p, t, ref, insml);
        ins.seed(11, 0);
        for (int trial = 0; trial < 20; ++trial) {
          R weight = 1;
          ins.place(1, t.bfcoord.data(), pos.data(), cell, celllen, weight, false);
          bool out = true;
          ++ncase;
          if (ermod::check_mol_configuration(p, t, ref, insml, pos.data(), invcl, celllen, out) == ermod::InsertStatus::ok && !out) ++npass;
        }
        // far away along the third axis
        const int first = t.mol_begin_index[insml - 1] - 1;
        for (int a = 0; a < t.numsite[insml - 1]; ++a) pos[3 * (first + a) + 2] += R(200.0);
        bool out = false;
        ++ncase;
        const bool restricted = (p.insposition != ermod::INSPOS_RANDOM);
        if (ermod::check_mol_configuration(p, t, ref, insml, pos.data(), invcl, celllen, out) == ermod::InsertStatus::ok && out == restricted) ++npass;
      }
      char what[96];
      std::snprintf(what, sizeof(what), "accumulation: region of the solute, %d of %d as expected", npass, ncase);
      expect(npass == ncase, what);
    }
  }
#endif
#else
  std::printf("settings, system, insertion, energy mesh and output: skipped (no test data directory)\n");
#endif

  std::printf("precision: %zu bytes\n", sizeof(R));
  std::printf(nfail ? "FAILED (%d)\n" : "ALL OK\n", nfail);
  return nfail;
}
