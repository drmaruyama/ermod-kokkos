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

// End-to-end check of the reciprocal-space part (kokkos/reciprocal.cpp
// with host/pme.cpp and the kernels of kokkos/recpcal.cpp) through the
// entry points the Fortran code uses, from coordinates to energies.
//
// The reference is computed here in double precision from the formulas
// of smooth PME, sharing no code with the implementation: B-splines from
// their closed form, the Green's function from its definition, and the
// transforms from their defining sums (no FFT library). Compared are the
// reciprocal self-energy of every solute configuration and the
// solute-solvent energies, for the solution and the reference-solvent
// variants, in a triclinic cell, for an even and an odd grid size along
// the first axis and an even and an odd spline order.

#include <Kokkos_Core.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ermod_kokkos.hpp"

using R = ermod::real_t;

extern "C" {
int ermod_recp_init(int order, int ms1, int ms2, int ms3, int nslot, int nummol, int slvmax,
                    const int* tagpt, const int* numsite);
void ermod_recp_spline_greenfunc(const R* invcl, R volume, R screen);
int ermod_recp_prepare_solvent(int slvmax, const int* tagpt, const int* numsite,
                               const int* mol_begin_index, const R* sitepos, const R* invcl);
void ermod_recp_prepare_solute_soln(int maxdst, const int* sltlist, const int* numsite,
                                    const int* mol_begin_index, const R* sitepos, const R* invcl,
                                    int numatm, const int* mol_begin_index_dev, const R* charge_dev);
void ermod_recp_prepare_solute_refs(int tagslt, int maxdst, const int* numsite,
                                    const int* mol_begin_index, const R* sitepos, const R* invcl,
                                    int numatm, const int* mol_begin_index_dev, const R* charge_dev);
R ermod_recp_self_energy(int cnt);
void ermod_recp_set_solute_grids_together(int mode);
int ermod_recp_energy_soln(int maxdst, int slvmax, int numatm, const int* tagpt,
                           const int* sltlist_dev, const int* tagpt_dev,
                           const int* mol_begin_index_dev, const int* numsite_dev,
                           const R* charge_dev, R* uvengy_dev);
int ermod_recp_energy_refs(int maxdst, int slvmax, int numatm, const int* mol_begin_index_dev,
                           const int* numsite_dev, const R* charge_dev, R* uvengy_dev);
}

namespace {

template <class T>
ermod::DeviceView<T*> to_device(const char* name, const std::vector<T>& v) {
  ermod::DeviceView<T*> d(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), v.size());
  Kokkos::deep_copy(d, ermod::FortranView<const T*>(v.data(), v.size()));
  return d;
}

int fmod_pos(int x, int m) { return ((x % m) + m) % m; }

// cardinal B-spline M_n(x) from its closed form
double bspline(const int n, const double x) {
  double fact = 1, sum = 0, binom = 1;
  for (int k = 2; k <= n - 1; ++k) fact *= k;
  for (int k = 0; k <= n; ++k) {
    if (k > 0) binom = binom * (n - k + 1) / k;
    if (x - k > 0) sum += ((k % 2) ? -1.0 : 1.0) * binom * std::pow(x - k, n - 1);
  }
  return sum / fact;
}

// grid points and weights of a charge at x: weight w[m][spi] on grid
// point (g[m] - spi) mod K[m]
struct Stencil {
  int g[3];
  double w[3][8];
};
Stencil stencil(const int order, const int K[3], const double inv[9], const R* x) {
  Stencil s;
  for (int m = 0; m < 3; ++m) {
    double f = inv[m + 0] * double(x[0]) + inv[m + 3] * double(x[1]) + inv[m + 6] * double(x[2]);
    f -= std::floor(f);
    const double gk = f * K[m];
    s.g[m] = int(gk);
    for (int spi = 0; spi < order; ++spi) s.w[m][spi] = bspline(order, gk - s.g[m] + spi);
  }
  return s;
}

}  // namespace

int compared = 0, self_bits_differ = 0, uv_bits_differ = 0;

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  {
    const double pi = std::acos(-1.0);
    std::mt19937 rng(86420);
    std::uniform_real_distribution<double> U(0, 1);

    // triclinic cell: columns are the cell vectors (upper triangular)
    const double cellm[9] = {24, 0, 0, 2, 21, 0, -1.5, 3, 27};
    const double vol = cellm[0] * cellm[4] * cellm[8], kappa = 0.31;
    double inv[9] = {1 / cellm[0], 0, 0, -cellm[3] / (cellm[0] * cellm[4]), 1 / cellm[4], 0, 0,
                     -cellm[7] / (cellm[4] * cellm[8]), 1 / cellm[8]};
    inv[6] = (cellm[3] * cellm[7] - cellm[6] * cellm[4]) / (cellm[0] * cellm[4] * cellm[8]);
    R invcl[9];
    for (int q = 0; q < 9; ++q) invcl[q] = R(inv[q]);

    // molecules: 6 of 3 sites and 2 of 5 sites, then 2 solutes of 4 sites;
    // room after them for the coordinates of further insertions
    const int nummol = 10, stmax = 4, ncnt = 3;
    const std::vector<int> numsite = {3, 3, 3, 3, 3, 3, 5, 5, stmax, stmax};
    std::vector<int> mbi(nummol + 1);
    mbi[0] = 1;
    for (int m = 0; m < nummol; ++m) mbi[m + 1] = mbi[m] + numsite[m];
    const int numatm = mbi[nummol] - 1, numatm_ext = numatm + (ncnt - 1) * stmax;
    std::vector<R> charge(numatm), pos(3 * numatm_ext);
    for (auto& q : charge) q = R(U(rng) - 0.5);
    // positions also outside the cell: they must be folded back
    for (auto& x : pos) x = R(80.0 * U(rng) - 25.0);

    for (const int ms1 : {8, 9})
      for (const int order : {4, 5})
        for (int refs = 0; refs < 2; ++refs) {
          const int K[3] = {ms1, 6, 10};
          const int cc = K[0] / 2 + 1, ngrid = K[0] * K[1] * K[2], nhalf = cc * K[1] * K[2];

          const std::vector<int> sltlist = {nummol - 1, nummol};
          const std::vector<int> tagpt_soln = {1, 2, 3, 4, 5, 6, 7, 8, nummol};  // holds a solute
          std::vector<int> tagpt_refs;
          for (int m = 1; m < nummol; ++m) tagpt_refs.push_back(m);
          const std::vector<int>& tagpt = refs ? tagpt_refs : tagpt_soln;
          const int tagslt = nummol;
          const int maxdst = refs ? ncnt : int(sltlist.size());
          const int slvmax = int(tagpt.size());

          // ---- reference
          // Green's function
          std::vector<double> green(nhalf, 0.0);
          auto b2 = [&](const int k, const int Kn) {
            double re = 0, im = 0;
            for (int j = 0; j <= order - 2; ++j) {
              re += bspline(order, j + 1) * std::cos(2 * pi * j * k / Kn);
              im += bspline(order, j + 1) * std::sin(2 * pi * j * k / Kn);
            }
            return re * re + im * im;
          };
          for (int k3 = 0; k3 < K[2]; ++k3)
            for (int k2 = 0; k2 < K[1]; ++k2)
              for (int k1 = 0; k1 < cc; ++k1) {
                if (k1 == 0 && k2 == 0 && k3 == 0) continue;
                const int kk[3] = {k1, k2, k3};
                bool nyq = false;
                double m[3], m2 = 0;
                for (int i = 0; i < 3; ++i) {
                  if (order % 2 == 1 && 2 * kk[i] == K[i]) nyq = true;
                  m[i] = (kk[i] <= K[i] / 2) ? kk[i] : kk[i] - K[i];
                }
                if (nyq) continue;
                for (int i = 0; i < 3; ++i) {
                  const double v = inv[0 + 3 * i] * m[0] + inv[1 + 3 * i] * m[1] + inv[2 + 3 * i] * m[2];
                  m2 += v * v;
                }
                green[k1 + cc * (k2 + K[1] * k3)] = std::exp(-pi * pi * m2 / (kappa * kappa)) / (pi * vol * m2) /
                                                    (b2(k1, K[0]) * b2(k2, K[1]) * b2(k3, K[2]));
              }

          std::vector<double> ref_self(maxdst), ref_uv(slvmax * maxdst, 0.0), pot(ngrid);
          for (int cnt = 0; cnt < maxdst; ++cnt) {
            const int slt = refs ? tagslt : sltlist[cnt];
            const int shift = refs ? cnt * stmax : 0;
            // charge grid of the solute
            std::vector<double> rho(ngrid, 0.0);
            for (int sid = 0; sid < stmax; ++sid) {
              const int ati = mbi[slt - 1] - 1 + sid;
              const Stencil s = stencil(order, K, inv, &pos[3 * (ati + shift)]);
              for (int c3 = 0; c3 < order; ++c3)
                for (int c2 = 0; c2 < order; ++c2)
                  for (int c1 = 0; c1 < order; ++c1)
                    rho[fmod_pos(s.g[0] - c1, K[0]) + K[0] * (fmod_pos(s.g[1] - c2, K[1]) + K[1] * fmod_pos(s.g[2] - c3, K[2]))] +=
                        double(charge[ati]) * s.w[0][c1] * s.w[1][c2] * s.w[2][c3];
            }
            // forward sum, self-energy, Green's function
            std::vector<std::complex<double>> hat(nhalf);
            double self = 0;
            for (int k3 = 0; k3 < K[2]; ++k3)
              for (int k2 = 0; k2 < K[1]; ++k2)
                for (int k1 = 0; k1 < cc; ++k1) {
                  std::complex<double> sum = 0;
                  for (int j3 = 0; j3 < K[2]; ++j3)
                    for (int j2 = 0; j2 < K[1]; ++j2)
                      for (int j1 = 0; j1 < K[0]; ++j1) {
                        const double ph = -2 * pi * (double(j1 * k1) / K[0] + double(j2 * k2) / K[1] + double(j3 * k3) / K[2]);
                        sum += rho[j1 + K[0] * (j2 + K[1] * j3)] * std::complex<double>(std::cos(ph), std::sin(ph));
                      }
                  const double g = green[k1 + cc * (k2 + K[1] * k3)];
                  const bool single = (k1 == 0) || (K[0] % 2 == 0 && k1 == cc - 1);
                  self += (single ? 0.5 : 1.0) * g * std::norm(sum);
                  hat[k1 + cc * (k2 + K[1] * k3)] = g * sum;
                }
            ref_self[cnt] = self;
            // backward sum over the full grid, written with the stored half
            for (int j3 = 0; j3 < K[2]; ++j3)
              for (int j2 = 0; j2 < K[1]; ++j2)
                for (int j1 = 0; j1 < K[0]; ++j1) {
                  double sum = 0;
                  for (int k3 = 0; k3 < K[2]; ++k3)
                    for (int k2 = 0; k2 < K[1]; ++k2)
                      for (int k1 = 0; k1 < cc; ++k1) {
                        const double ph = 2 * pi * (double(j1 * k1) / K[0] + double(j2 * k2) / K[1] + double(j3 * k3) / K[2]);
                        const bool single = (k1 == 0) || (K[0] % 2 == 0 && k1 == cc - 1);
                        sum += (single ? 1.0 : 2.0) *
                               (hat[k1 + cc * (k2 + K[1] * k3)] * std::complex<double>(std::cos(ph), std::sin(ph))).real();
                      }
                  pot[j1 + K[0] * (j2 + K[1] * j3)] = sum;
                }
            // energy of the solvent molecules in this potential
            for (int k = 0; k < slvmax; ++k) {
              const int i = tagpt[k];
              if (!refs && i == slt) continue;
              double e = 0;
              for (int sid = 0; sid < numsite[i - 1]; ++sid) {
                const int ati = mbi[i - 1] - 1 + sid;
                const Stencil s = stencil(order, K, inv, &pos[3 * ati]);
                for (int c3 = 0; c3 < order; ++c3)
                  for (int c2 = 0; c2 < order; ++c2)
                    for (int c1 = 0; c1 < order; ++c1)
                      e += double(charge[ati]) * s.w[0][c1] * s.w[1][c2] * s.w[2][c3] *
                           pot[fmod_pos(s.g[0] - c1, K[0]) + K[0] * (fmod_pos(s.g[1] - c2, K[1]) + K[1] * fmod_pos(s.g[2] - c3, K[2]))];
              }
              ref_uv[k + slvmax * cnt] = e;
            }
          }

          // ---- implementation under test, driven as the program drives
          // it; the grids of the solute slots made one by one, then many
          // at a time
          std::vector<R> one_uv, one_self;
          for (int together = 0; together <= 1; ++together) {
          ermod_recp_set_solute_grids_together(together);
          const R start = R(0.25);
          std::vector<R> uv(slvmax * maxdst, start);
          auto d_sltlist = to_device("sltlist", sltlist);
          auto d_tagpt = to_device("tagpt", tagpt);
          auto d_mbi = to_device("mol_begin_index", mbi);
          auto d_numsite = to_device("numsite", numsite);
          auto d_charge = to_device("charge", charge);
          auto d_uv = to_device("uvengy", uv);

          int status = ermod_recp_init(order, K[0], K[1], K[2], maxdst, nummol, slvmax, tagpt.data(), numsite.data());
          ermod_recp_spline_greenfunc(invcl, R(vol), R(kappa));
          status += ermod_recp_prepare_solvent(slvmax, tagpt.data(), numsite.data(), mbi.data(), pos.data(), invcl);
          if (refs) {
            ermod_recp_prepare_solute_refs(tagslt, maxdst, numsite.data(), mbi.data(), pos.data(), invcl, numatm,
                                           d_mbi.data(), d_charge.data());
            status += ermod_recp_energy_refs(maxdst, slvmax, numatm, d_mbi.data(), d_numsite.data(), d_charge.data(),
                                             d_uv.data());
          } else {
            ermod_recp_prepare_solute_soln(maxdst, sltlist.data(), numsite.data(), mbi.data(), pos.data(), invcl,
                                           numatm, d_mbi.data(), d_charge.data());
            status += ermod_recp_energy_soln(maxdst, slvmax, numatm, tagpt.data(), d_sltlist.data(), d_tagpt.data(),
                                             d_mbi.data(), d_numsite.data(), d_charge.data(), d_uv.data());
          }
          Kokkos::deep_copy(ermod::FortranView<R*>(uv.data(), uv.size()), d_uv);

          const double rtol = (sizeof(R) == 8 ? 1e-9 : 2e-3);
          double max_self = 0, diff_self = 0, max_uv = 0, diff_uv = 0;
          bool finite = true;
          for (int cnt = 0; cnt < maxdst; ++cnt) {
            const double got = double(ermod_recp_self_energy(cnt + 1));
            if (!std::isfinite(got)) finite = false;
            max_self = std::max(max_self, std::fabs(ref_self[cnt]));
            diff_self = std::max(diff_self, std::fabs(got - ref_self[cnt]));
          }
          int nonzero = 0;
          for (int q = 0; q < slvmax * maxdst; ++q) {
            if (!std::isfinite(double(uv[q]))) finite = false;
            max_uv = std::max(max_uv, std::fabs(ref_uv[q]));
            diff_uv = std::max(diff_uv, std::fabs(double(uv[q]) - double(start) - ref_uv[q]));
            if (ref_uv[q] != 0.0) ++nonzero;
          }
          const bool ok = (status == 0) && finite && nonzero > 0 && diff_self < rtol * max_self && diff_uv < rtol * max_uv;
          if (!ok) ++nfail;
          std::printf("%-4s grid %dx%dx%d order %d %-10s self-energy: max=%.3e diff=%.3e   energies (%2d non-zero): "
                      "max=%.3e diff=%.3e  %s\n",
                      refs ? "refs" : "soln", K[0], K[1], K[2], order, together ? "together" : "one by one", max_self,
                      diff_self, nonzero, max_uv, diff_uv, ok ? "ok" : "FAIL");
          std::vector<R> self(maxdst);
          for (int cnt = 0; cnt < maxdst; ++cnt) self[cnt] = ermod_recp_self_energy(cnt + 1);
          if (together == 0) {
            one_uv = uv;
            one_self = self;
          } else {
            // not required (the transforms of many grids at once may
            // round differently), but worth knowing
            if (std::memcmp(one_self.data(), self.data(), self.size() * sizeof(R)) != 0) ++self_bits_differ;
            if (std::memcmp(one_uv.data(), uv.data(), uv.size() * sizeof(R)) != 0) ++uv_bits_differ;
            ++compared;
          }
          }
          ermod_recp_set_solute_grids_together(-1);
        }

    std::printf("solute grids one by one and together, %d cases: self-energies differ in some bit in %d, energies in %d\n",
                compared, self_bits_differ, uv_bits_differ);

    // a solvent molecule that was not announced at initialization
    {
      const std::vector<int> some = {1, 2, 3}, other = {1, 2, 4};
      ermod_recp_init(4, 8, 6, 10, 1, nummol, 3, some.data(), numsite.data());
      const int st = ermod_recp_prepare_solvent(3, other.data(), numsite.data(), mbi.data(), pos.data(), invcl);
      if (st != 1) ++nfail;
      std::printf("unannounced solvent molecule is reported  %s\n", st == 1 ? "ok" : "FAIL");
    }

    // the object, its grids and its plans hold device memory
    ermod::reciprocal_release();
    ermod::recpcal_release();
    ermod::fft_destroy_all();
  }
  Kokkos::finalize();
  if (nfail)
    std::printf("FAILED (%d cases)\n", nfail);
  else
    std::printf("ALL OK\n");
  return nfail;
}
