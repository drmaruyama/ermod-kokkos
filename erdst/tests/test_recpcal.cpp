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

// Check of the reciprocal-space kernels (kokkos/recpcal.cpp) that needs
// no input files. A small random system goes through the Kokkos kernels
// (on the GPU in a GPU build) and through a plain double-precision
// host implementation that uses no FFT library: the transforms are
// evaluated from their defining sums. Compared are the reciprocal
// self-energy of every solute configuration and the solute-solvent
// energies, for the solution and the reference-solvent variants, on a
// grid with an even and with an odd number of points along the first
// axis (the two cases of the half-plane weighting).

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
using C = Kokkos::complex<R>;

extern "C" {
void* ermod_fft_plan_r2c(int n1, int n2, int n3);
void* ermod_fft_plan_c2r(int n1, int n2, int n3);
void ermod_recpcal_clear_grids(int ms1, int ms2, int ms3, int maxdst, R* cnvslt);
void ermod_recpcal_solute_grids(int first, int nbatch, int stmax, int splodr, int ms1, int ms2, int ms3, int nummol,
                                int numatm, const int* tagslt_host, const R* splval_host, const int* grdval_host,
                                const int* mol_begin_index, const R* charge, R* cnvslt, const R* engfac,
                                R* self_energy_host);
void ermod_recpcal_set_spread_rows(int rows);
R ermod_recpcal_solute_grid(void* plan_r2c, void* plan_c2r, int cnt, int tagslt,
                            int stmax, int splodr, int ms1, int ms2, int ms3,
                            int nummol, int numatm, const R* splval_host,
                            const int* grdval_host, const int* mol_begin_index,
                            const R* charge, R* cnvslt, const R* engfac, void* rcpslt);
void ermod_recpcal_energy_soln(int splodr, int ms1, int ms2, int ms3, int maxdst,
                               int slvmax, int nummol, int numatm, int nsplsite,
                               const int* sltlist, const int* tagpt,
                               const int* mol_begin_index, const int* numsite,
                               const int* slvtag, const R* charge, const R* splslv,
                               const int* grdslv, const R* cnvslt, R* uvengy);
void ermod_recpcal_energy_refs(int splodr, int ms1, int ms2, int ms3, int maxdst,
                               int slvmax, int nummol, int numatm, int nsplsite,
                               const int* mol_begin_index, const int* numsite,
                               const int* slvtag, const R* charge, const R* splslv,
                               const int* grdslv, const R* cnvslt, R* uvengy);
void ermod_recpcal_set_gather(int method);
void ermod_recpcal_long_molecules(int count, const int* places, int most_sites);
void ermod_recpcal_set_long_molecule_pieces(int threshold, int piece);
double ermod_recpcal_cache_megabytes();
void ermod_recpcal_set_cache_megabytes(double megabytes);
void ermod_recpcal_set_spread(int method);
}

namespace {

template <class T>
ermod::DeviceView<T*> to_device(const char* name, const std::vector<T>& v) {
  ermod::DeviceView<T*> d(
      Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), v.size());
  Kokkos::deep_copy(d, ermod::FortranView<const T*>(v.data(), v.size()));
  return d;
}

int fmod_pos(int x, int m) { return ((x % m) + m) % m; }

// the grids with the charges spread in the two ways of a single thread
int spread_cases = 0, spread_differ = 0;
int spread_rows_cases = 0, spread_rows_differ = 0;
int uneven_cases = 0, uneven_differ = 0;

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  {
    const double pi = std::acos(-1.0);
    std::mt19937 rng(97531);
    std::uniform_real_distribution<double> U(0, 1);

    const int splodr = 4, ms2 = 6, ms3 = 10;
    // molecules: 6 of 3 sites and 2 of 5 sites, then 2 solutes of 4 sites
    const int nummol = 10, stmax = 4, ncnt = 3;
    std::vector<int> numsite = {3, 3, 3, 3, 3, 3, 5, 5, stmax, stmax};
    std::vector<int> mbi(nummol + 1), slvtag(nummol);
    mbi[0] = 1;
    for (int m = 0; m < nummol; ++m) mbi[m + 1] = mbi[m] + numsite[m];
    const int numatm = mbi[nummol] - 1;
    for (int m = 0; m < nummol; ++m) slvtag[m] = mbi[m];  // every molecule has spline data
    const int nsplsite = numatm;
    std::vector<R> charge(numatm);
    for (auto& q : charge) q = R(U(rng) - 0.5);

    for (int ms1 : {8, 9})
      for (int refs = 0; refs < 2; ++refs) {
        const int cc = ms1 / 2 + 1, ngrid = ms1 * ms2 * ms3, nhalf = cc * ms2 * ms3;
        const int ms[3] = {ms1, ms2, ms3};

        // spline weights and grid points of every site (solvent side),
        // and of the solute sites for each slot (host side)
        std::vector<R> splslv(splodr * 3 * nsplsite), splval(splodr * 3 * stmax * ncnt);
        std::vector<int> grdslv(3 * nsplsite), grdval(3 * stmax * ncnt);
        for (auto& v : splslv) v = R(U(rng));
        for (auto& v : splval) v = R(U(rng));
        // grid points include the lowest ones, where the stencil wraps
        for (int a = 0; a < nsplsite; ++a)
          for (int d = 0; d < 3; ++d) grdslv[d + 3 * a] = int(U(rng) * ms[d]) % ms[d];
        for (int a = 0; a < stmax * ncnt; ++a)
          for (int d = 0; d < 3; ++d) grdval[d + 3 * a] = (a % 2) ? int(U(rng) * ms[d]) % ms[d] : a % 3;

        // Green's function: any real function of the wave vector that is
        // even under k -> -k, as the real one is
        std::vector<R> engfac(nhalf);
        for (int k3 = 0; k3 < ms3; ++k3)
          for (int k2 = 0; k2 < ms2; ++k2)
            for (int k1 = 0; k1 < cc; ++k1) {
              const double q1 = std::min(k1, ms1 - k1), q2 = std::min(k2, ms2 - k2), q3 = std::min(k3, ms3 - k3);
              const double q = q1 * q1 + 0.7 * q2 * q2 + 0.4 * q3 * q3;
              engfac[k1 + cc * (k2 + ms2 * k3)] = (k1 + k2 + k3 == 0) ? R(0) : R(std::exp(-0.05 * q) / q);
            }

        // which molecules play which part
        const std::vector<int> sltlist = {nummol - 1, nummol};      // soln
        std::vector<int> tagpt = {1, 2, 3, 4, 5, 6, 7, 8, nummol};  // soln; holds a solute
        const int tagslt = nummol;                                  // refs
        const int maxdst = refs ? ncnt : int(sltlist.size());
        const int slvmax = refs ? nummol - 1 : int(tagpt.size());

        // ---- reference
        std::vector<double> ref_self(maxdst), ref_uv(slvmax * maxdst, 0.0);
        std::vector<double> pot(ngrid);
        for (int cnt = 0; cnt < maxdst; ++cnt) {
          const int slt = refs ? tagslt : sltlist[cnt];
          const R* sv = &splval[splodr * 3 * stmax * cnt];
          const int* gv = &grdval[3 * stmax * cnt];
          // 1. spread
          std::vector<double> rho(ngrid, 0.0);
          for (int sid = 0; sid < stmax; ++sid) {
            const double chr = charge[mbi[slt - 1] - 1 + sid];
            for (int c3 = 0; c3 < splodr; ++c3)
              for (int c2 = 0; c2 < splodr; ++c2)
                for (int c1 = 0; c1 < splodr; ++c1) {
                  const int r1 = fmod_pos(gv[0 + 3 * sid] - c1, ms1), r2 = fmod_pos(gv[1 + 3 * sid] - c2, ms2),
                            r3 = fmod_pos(gv[2 + 3 * sid] - c3, ms3);
                  rho[r1 + ms1 * (r2 + ms2 * r3)] += chr * double(sv[c1 + splodr * (0 + 3 * sid)]) *
                                                     double(sv[c2 + splodr * (1 + 3 * sid)]) *
                                                     double(sv[c3 + splodr * (2 + 3 * sid)]);
                }
          }
          // 2.-4. forward sum, self-energy, Green's function
          std::vector<std::complex<double>> hat(nhalf);
          double self = 0;
          for (int k3 = 0; k3 < ms3; ++k3)
            for (int k2 = 0; k2 < ms2; ++k2)
              for (int k1 = 0; k1 < cc; ++k1) {
                std::complex<double> sum = 0;
                for (int j3 = 0; j3 < ms3; ++j3)
                  for (int j2 = 0; j2 < ms2; ++j2)
                    for (int j1 = 0; j1 < ms1; ++j1) {
                      const double ph = -2 * pi * (double(j1 * k1) / ms1 + double(j2 * k2) / ms2 + double(j3 * k3) / ms3);
                      sum += rho[j1 + ms1 * (j2 + ms2 * j3)] * std::complex<double>(std::cos(ph), std::sin(ph));
                    }
                const double g = engfac[k1 + cc * (k2 + ms2 * k3)];
                // each stored plane stands for itself and its mirror image,
                // except the self-conjugate ones
                const bool single = (k1 == 0) || (ms1 % 2 == 0 && k1 == cc - 1);
                self += (single ? 0.5 : 1.0) * g * std::norm(sum);
                hat[k1 + cc * (k2 + ms2 * k3)] = g * sum;
              }
          ref_self[cnt] = self;
          // 5. backward sum over the full grid, written with the stored half
          for (int j3 = 0; j3 < ms3; ++j3)
            for (int j2 = 0; j2 < ms2; ++j2)
              for (int j1 = 0; j1 < ms1; ++j1) {
                double sum = 0;
                for (int k3 = 0; k3 < ms3; ++k3)
                  for (int k2 = 0; k2 < ms2; ++k2)
                    for (int k1 = 0; k1 < cc; ++k1) {
                      const double ph = 2 * pi * (double(j1 * k1) / ms1 + double(j2 * k2) / ms2 + double(j3 * k3) / ms3);
                      const bool single = (k1 == 0) || (ms1 % 2 == 0 && k1 == cc - 1);
                      sum += (single ? 1.0 : 2.0) *
                             (hat[k1 + cc * (k2 + ms2 * k3)] * std::complex<double>(std::cos(ph), std::sin(ph))).real();
                    }
                pot[j1 + ms1 * (j2 + ms2 * j3)] = sum;
              }
          // energy of the solvent molecules in this potential
          for (int k = 0; k < slvmax; ++k) {
            const int i = refs ? k + 1 : tagpt[k];
            if (!refs && i == slt) continue;
            double pairep = 0;
            for (int sid = 0; sid < numsite[i - 1]; ++sid) {
              const int p = slvtag[i - 1] - 1 + sid;
              const double chr = charge[mbi[i - 1] - 1 + sid];
              for (int c3 = 0; c3 < splodr; ++c3)
                for (int c2 = 0; c2 < splodr; ++c2)
                  for (int c1 = 0; c1 < splodr; ++c1) {
                    const int r1 = fmod_pos(grdslv[0 + 3 * p] - c1, ms1), r2 = fmod_pos(grdslv[1 + 3 * p] - c2, ms2),
                              r3 = fmod_pos(grdslv[2 + 3 * p] - c3, ms3);
                    pairep += chr * double(splslv[c3 + splodr * (2 + 3 * p)]) * double(splslv[c2 + splodr * (1 + 3 * p)]) *
                              double(splslv[c1 + splodr * (0 + 3 * p)]) * pot[r1 + ms1 * (r2 + ms2 * r3)];
                  }
            }
            ref_uv[k + slvmax * cnt] = pairep;
          }
        }

        // ---- kernels under test. Everything but splval/grdval lives on
        // the device. The grids start with garbage (clear_grids must
        // zero them), with one slot more than is used (it must survive);
        // uvengy starts non-zero (the kernels must add to it).
        const R garbage = R(123.5), start = R(0.25);
        std::vector<R> uv(slvmax * maxdst, start), self(maxdst);
        auto d_sltlist = to_device("sltlist", sltlist);
        auto d_tagpt = to_device("tagpt", tagpt);
        auto d_mbi = to_device("mol_begin_index", mbi);
        auto d_numsite = to_device("numsite", numsite);
        auto d_slvtag = to_device("slvtag", slvtag);
        auto d_charge = to_device("charge", charge);
        auto d_splslv = to_device("splslv", splslv);
        auto d_grdslv = to_device("grdslv", grdslv);
        auto d_engfac = to_device("engfac", engfac);
        auto d_uv = to_device("uvengy", uv);
        ermod::DeviceView<R*> d_cnvslt("cnvslt", std::size_t(ngrid) * (maxdst + 1));
        ermod::DeviceView<C*> d_rcpslt("rcpslt", nhalf);
        Kokkos::deep_copy(d_cnvslt, garbage);

        void* r2c = ermod_fft_plan_r2c(ms1, ms2, ms3);
        void* c2r = ermod_fft_plan_c2r(ms1, ms2, ms3);
        ermod_recpcal_clear_grids(ms1, ms2, ms3, maxdst, d_cnvslt.data());
        for (int cnt = 1; cnt <= maxdst; ++cnt)
          self[cnt - 1] = ermod_recpcal_solute_grid(
              r2c, c2r, cnt, refs ? tagslt : sltlist[cnt - 1], stmax, splodr, ms1, ms2, ms3, nummol, numatm,
              &splval[splodr * 3 * stmax * (cnt - 1)], &grdval[3 * stmax * (cnt - 1)], d_mbi.data(), d_charge.data(),
              d_cnvslt.data(), d_engfac.data(), d_rcpslt.data());
        if (refs)
          ermod_recpcal_energy_refs(splodr, ms1, ms2, ms3, maxdst, slvmax, nummol, numatm, nsplsite, d_mbi.data(),
                                    d_numsite.data(), d_slvtag.data(), d_charge.data(), d_splslv.data(),
                                    d_grdslv.data(), d_cnvslt.data(), d_uv.data());
        else
          ermod_recpcal_energy_soln(splodr, ms1, ms2, ms3, maxdst, slvmax, nummol, numatm, nsplsite, d_sltlist.data(),
                                    d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_slvtag.data(), d_charge.data(),
                                    d_splslv.data(), d_grdslv.data(), d_cnvslt.data(), d_uv.data());
        Kokkos::deep_copy(ermod::FortranView<R*>(uv.data(), uv.size()), d_uv);
        auto h_cnvslt = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_cnvslt);

        // the grids made together (ermod_recpcal_solute_grids), with
        // the charges spread by rows (as a device does) and by planes:
        // the same bits, in the grids and in the self-energies
        {
          std::vector<int> tags(maxdst);
          for (int cnt = 1; cnt <= maxdst; ++cnt) tags[cnt - 1] = refs ? tagslt : sltlist[cnt - 1];
          std::vector<R> grids_of[2], self_of[2];
          for (int rows = 0; rows < 2; ++rows) {
            ermod::DeviceView<R*> d_together("cnvslt_together", std::size_t(ngrid) * maxdst);
            self_of[rows].assign(maxdst, R(0));
            ermod_recpcal_clear_grids(ms1, ms2, ms3, maxdst, d_together.data());
            ermod_recpcal_set_spread_rows(rows);
            ermod_recpcal_solute_grids(1, maxdst, stmax, splodr, ms1, ms2, ms3, nummol, numatm, tags.data(),
                                       splval.data(), grdval.data(), d_mbi.data(), d_charge.data(), d_together.data(),
                                       d_engfac.data(), self_of[rows].data());
            ermod_recpcal_set_spread_rows(1);
            grids_of[rows].resize(std::size_t(ngrid) * maxdst);
            Kokkos::deep_copy(ermod::FortranView<R*>(grids_of[rows].data(), grids_of[rows].size()), d_together);
          }
          ++spread_rows_cases;
          if (std::memcmp(grids_of[0].data(), grids_of[1].data(), grids_of[0].size() * sizeof(R)) != 0 ||
              std::memcmp(self_of[0].data(), self_of[1].data(), self_of[0].size() * sizeof(R)) != 0)
            ++spread_rows_differ;

          // the grids made in two batches that are smaller than the one
          // above, for which the work arrays were made, and of unequal
          // size (all slots but the last, then the last): the same
          // bits again
          if (maxdst >= 3) {
            const int head = maxdst - 1;
            ermod::DeviceView<R*> d_uneven("cnvslt_uneven", std::size_t(ngrid) * maxdst);
            std::vector<R> self_uneven(maxdst, R(0)), grids_uneven(std::size_t(ngrid) * maxdst);
            ermod_recpcal_clear_grids(ms1, ms2, ms3, maxdst, d_uneven.data());
            ermod_recpcal_solute_grids(1, head, stmax, splodr, ms1, ms2, ms3, nummol, numatm, tags.data(),
                                       splval.data(), grdval.data(), d_mbi.data(), d_charge.data(), d_uneven.data(),
                                       d_engfac.data(), self_uneven.data());
            ermod_recpcal_solute_grids(maxdst, 1, stmax, splodr, ms1, ms2, ms3, nummol, numatm, tags.data() + head,
                                       splval.data() + std::size_t(splodr) * 3 * stmax * head,
                                       grdval.data() + std::size_t(3) * stmax * head, d_mbi.data(), d_charge.data(),
                                       d_uneven.data(), d_engfac.data(), self_uneven.data() + head);
            Kokkos::deep_copy(ermod::FortranView<R*>(grids_uneven.data(), grids_uneven.size()), d_uneven);
            ++uneven_cases;
            if (std::memcmp(grids_uneven.data(), grids_of[1].data(), grids_uneven.size() * sizeof(R)) != 0 ||
                std::memcmp(self_uneven.data(), self_of[1].data(), self_uneven.size() * sizeof(R)) != 0)
              ++uneven_differ;
          }
        }

        // the grids once more with the charges spread by the kernel
        // (with Kokkos Serial the default is a plain loop): the same
        // bits, in the grids and in the self-energies
        {
          ermod::DeviceView<R*> d_again("cnvslt_again", std::size_t(ngrid) * (maxdst + 1));
          std::vector<R> self_again(maxdst);
          ermod_recpcal_clear_grids(ms1, ms2, ms3, maxdst, d_again.data());
          ermod_recpcal_set_spread(1);
          for (int cnt = 1; cnt <= maxdst; ++cnt)
            self_again[cnt - 1] = ermod_recpcal_solute_grid(
                r2c, c2r, cnt, refs ? tagslt : sltlist[cnt - 1], stmax, splodr, ms1, ms2, ms3, nummol, numatm,
                &splval[splodr * 3 * stmax * (cnt - 1)], &grdval[3 * stmax * (cnt - 1)], d_mbi.data(), d_charge.data(),
                d_again.data(), d_engfac.data(), d_rcpslt.data());
          ermod_recpcal_set_spread(0);
          auto h_again = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_again);
          ++spread_cases;
          if (std::memcmp(h_again.data(), h_cnvslt.data(), std::size_t(ngrid) * maxdst * sizeof(R)) != 0 ||
              std::memcmp(self_again.data(), self.data(), maxdst * sizeof(R)) != 0)
            ++spread_differ;
        }

        const double rtol = (sizeof(R) == 8 ? 1e-10 : 2e-4);
        double max_self = 0, diff_self = 0, max_uv = 0, diff_uv = 0;
        bool finite = true;
        for (int cnt = 0; cnt < maxdst; ++cnt) {
          if (!std::isfinite(double(self[cnt]))) finite = false;
          max_self = std::max(max_self, std::fabs(ref_self[cnt]));
          diff_self = std::max(diff_self, std::fabs(double(self[cnt]) - ref_self[cnt]));
        }
        int nonzero = 0;
        for (int q = 0; q < slvmax * maxdst; ++q) {
          if (!std::isfinite(double(uv[q]))) finite = false;
          max_uv = std::max(max_uv, std::fabs(ref_uv[q]));
          diff_uv = std::max(diff_uv, std::fabs(double(uv[q]) - double(start) - ref_uv[q]));
          if (ref_uv[q] != 0.0) ++nonzero;
        }
        bool spare_intact = true;
        for (int q = 0; q < ngrid; ++q)
          if (h_cnvslt(std::size_t(ngrid) * maxdst + q) != garbage) spare_intact = false;

        const bool ok = finite && spare_intact && nonzero > 0 && diff_self < rtol * max_self &&
                        diff_uv < rtol * std::max(1.0, max_uv);
        if (!ok) ++nfail;
        std::printf("%-4s grid %dx%dx%d  self-energy: max=%.3e diff=%.3e   energies (%3d non-zero): max=%.3e diff=%.3e   "
                    "unused grid %s  %s\n",
                    refs ? "refs" : "soln", ms1, ms2, ms3, max_self, diff_self, nonzero, max_uv, diff_uv,
                    spare_intact ? "intact" : "CHANGED", ok ? "ok" : "FAIL");
      }
    std::printf("charges spread by the loop and by the kernel, %d cases: bits differ in %d  %s\n", spread_cases,
                spread_differ, spread_differ == 0 ? "ok" : "FAIL");
    if (spread_differ != 0) ++nfail;
    std::printf("grids made together, charges spread by rows and by planes, %d cases: bits differ in %d  %s\n",
                spread_rows_cases, spread_rows_differ, spread_rows_differ == 0 ? "ok" : "FAIL");
    if (spread_rows_differ != 0) ++nfail;
    std::printf("grids made together, in one batch and in two of unequal size, %d cases: bits differ in %d  %s\n",
                uneven_cases, uneven_differ, uneven_cases > 0 && uneven_differ == 0 ? "ok" : "FAIL");
    if (uneven_cases == 0 || uneven_differ != 0) ++nfail;

    // ---- the ways to gather the energies (ermod_recpcal_set_gather):
    // the kernel with one thread per slot and molecule (1), with
    // Kokkos Serial the two ways for a single thread, for few (2) and
    // for many slots (3), and the kernel with the slots woven 16 at a
    // time (4); 0 is the way chosen for this execution space. Sites outside the range 0 .. m-1 of
    // the grid indices are among them, and molecules that are solutes.
    //
    // The same terms in the same order everywhere. The two ways for a
    // single thread must agree to the last bit. The kernel agrees with
    // them unless the compiler fuses the multiplication and the
    // addition of a term in one and not in the other, which GCC 13
    // does when it tunes for some processors (it avoids the fused
    // instruction in a chain of additions of single numbers): that is
    // reported, not counted as a failure.
    {
      std::mt19937 rng(424242);
      std::uniform_real_distribution<double> U(0, 1);
      int cases = 0, differ = 0, kernel_differs = 0;
      int woven_cases = 0, woven_differ = 0, woven_wrong = 0;
      int long_cases = 0, long_one_piece_differ = 0, long_wrong = 0, long_same = 0;
      int limit_cases = 0, limit_differ = 0;
      for (int shape = 0; shape < 2; ++shape) {
        const int splodr = (shape == 0) ? 4 : 5;
        const int ms1 = (shape == 0) ? 11 : 9, ms2 = (shape == 0) ? 9 : 14, ms3 = (shape == 0) ? 13 : 10;
        const int ngrid = ms1 * ms2 * ms3;
        const int nummol = 83, nsite = 3, numatm = nummol * nsite, nsplsite = numatm;
        std::vector<int> mbi(nummol + 1), numsite(nummol, nsite), slvtag(nummol), grdslv(3 * nsplsite);
        for (int i = 0; i <= nummol; ++i) mbi[i] = 1 + nsite * i;
        for (int i = 0; i < nummol; ++i) slvtag[i] = 1 + nsite * i;
        numsite[5] = 2;  // a molecule with fewer sites
        std::vector<R> charge(numatm), splslv(std::size_t(splodr) * 3 * nsplsite);
        for (auto& v : charge) v = R(U(rng) - 0.5);
        for (auto& v : splslv) v = R(U(rng));
        for (int q = 0; q < nsplsite; ++q) {
          grdslv[3 * q] = int(U(rng) * ms1);
          grdslv[3 * q + 1] = int(U(rng) * ms2);
          grdslv[3 * q + 2] = int(U(rng) * ms3);
        }
        grdslv[3 * 7] = ms1 + 2;  // beyond the cell on either side
        grdslv[3 * 9 + 1] = -3;
        for (const int maxdst : {1, 7, 16, 23, 37, 70}) {
          std::vector<R> cnvslt(std::size_t(ngrid) * maxdst), start(std::size_t(nummol) * maxdst);
          for (auto& v : cnvslt) v = R(U(rng) - 0.5);
          for (auto& v : start) v = R(U(rng) - 0.5);
          std::vector<int> sltlist(maxdst), tagpt;
          for (int c = 0; c < maxdst; ++c) sltlist[c] = 1 + (c * 5) % nummol;
          for (int i = 0; i < nummol; i += 1 + (i % 4 == 0)) tagpt.push_back(i + 1);
          const int slvmax = int(tagpt.size());
          auto d_sltlist = to_device("sltlist", sltlist);
          auto d_tagpt = to_device("tagpt", tagpt);
          auto d_mbi = to_device("mol_begin_index", mbi);
          auto d_numsite = to_device("numsite", numsite);
          auto d_slvtag = to_device("slvtag", slvtag);
          auto d_charge = to_device("charge", charge);
          auto d_splslv = to_device("splslv", splslv);
          auto d_grdslv = to_device("grdslv", grdslv);
          auto d_cnvslt = to_device("cnvslt", cnvslt);
          for (int refs = 0; refs < 2; ++refs) {
            const std::size_t count = std::size_t(refs ? nummol : slvmax) * maxdst;
            std::vector<R> result[5];
            for (int method = 0; method < 5; ++method) {
              std::vector<R> uv(start.begin(), start.begin() + static_cast<std::ptrdiff_t>(count));
              auto d_uv = to_device("uvengy", uv);
              ermod_recpcal_set_gather(method);
              if (refs)
                ermod_recpcal_energy_refs(splodr, ms1, ms2, ms3, maxdst, nummol, nummol, numatm, nsplsite, d_mbi.data(),
                                          d_numsite.data(), d_slvtag.data(), d_charge.data(), d_splslv.data(),
                                          d_grdslv.data(), d_cnvslt.data(), d_uv.data());
              else
                ermod_recpcal_energy_soln(splodr, ms1, ms2, ms3, maxdst, slvmax, nummol, numatm, nsplsite,
                                          d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(),
                                          d_slvtag.data(), d_charge.data(), d_splslv.data(), d_grdslv.data(),
                                          d_cnvslt.data(), d_uv.data());
              ermod_recpcal_set_gather(0);
              result[method].resize(count);
              Kokkos::deep_copy(ermod::FortranView<R*>(result[method].data(), count), d_uv);
            }
            ++cases;
            for (int method = 2; method < 4; ++method)
              if (std::memcmp(result[0].data(), result[method].data(), count * sizeof(R)) != 0) {
                ++differ;
                break;
              }
            if (std::memcmp(result[0].data(), result[1].data(), count * sizeof(R)) != 0) ++kernel_differs;
            // the slots woven 16 at a time against the kernel: the
            // same bits, or their last ones if the compiler fuses the
            // multiplication and addition in one and not in the other
            ++woven_cases;
            if (std::memcmp(result[1].data(), result[4].data(), count * sizeof(R)) != 0) {
              ++woven_differ;
              for (std::size_t q = 0; q < count; ++q)
                if (!(std::fabs(double(result[4][q]) - double(result[1][q])) <=
                      1e-4 * (1.0 + std::fabs(double(result[1][q]))))) {
                  ++woven_wrong;
                  break;
                }
            }

            // The limit of ERMOD_CACHE_MB changed between two calls, as
            // the trial of a run changes it: one block of slots per
            // kernel, then all of them again. The same bits.
            if (maxdst >= 16) {
              const double before = ermod_recpcal_cache_megabytes();
              for (int step = 0; step < 2; ++step) {
                std::vector<R> uv(start.begin(), start.begin() + static_cast<std::ptrdiff_t>(count));
                auto d_uv = to_device("uvengy", uv);
                ermod_recpcal_set_gather(4);
                ermod_recpcal_set_cache_megabytes(step == 0 ? 1e-9 : 0.0);
                if (refs)
                  ermod_recpcal_energy_refs(splodr, ms1, ms2, ms3, maxdst, nummol, nummol, numatm, nsplsite,
                                            d_mbi.data(), d_numsite.data(), d_slvtag.data(), d_charge.data(),
                                            d_splslv.data(), d_grdslv.data(), d_cnvslt.data(), d_uv.data());
                else
                  ermod_recpcal_energy_soln(splodr, ms1, ms2, ms3, maxdst, slvmax, nummol, numatm, nsplsite,
                                            d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(),
                                            d_slvtag.data(), d_charge.data(), d_splslv.data(), d_grdslv.data(),
                                            d_cnvslt.data(), d_uv.data());
                ermod_recpcal_set_gather(0);
                std::vector<R> limited(count);
                Kokkos::deep_copy(ermod::FortranView<R*>(limited.data(), count), d_uv);
                ++limit_cases;
                if (std::memcmp(limited.data(), result[4].data(), count * sizeof(R)) != 0) ++limit_differ;
              }
              ermod_recpcal_set_cache_megabytes(before);
            }

            // Long molecules in pieces, with the slots woven. Here a
            // molecule of three sites counts as long (more than two).
            // In one piece (pieces of four sites) its energy has the
            // bits of the molecule taken whole; in two (pieces of two)
            // the two sums are added, which may move the last bits.
            // The molecule of two sites and the solutes are as before.
            if (maxdst >= 16) {
              std::vector<int> places;
              const int nmol = refs ? nummol : slvmax;
              for (int k = 0; k < nmol; ++k)
                if (numsite[(refs ? k + 1 : tagpt[k]) - 1] > 2) places.push_back(k);
              std::vector<R> pieces[2];
              for (int two = 0; two < 2; ++two) {
                std::vector<R> uv(start.begin(), start.begin() + static_cast<std::ptrdiff_t>(count));
                auto d_uv = to_device("uvengy", uv);
                ermod_recpcal_set_gather(4);
                ermod_recpcal_set_long_molecule_pieces(2, two ? 2 : 4);
                ermod_recpcal_long_molecules(int(places.size()), places.data(), nsite);
                if (refs)
                  ermod_recpcal_energy_refs(splodr, ms1, ms2, ms3, maxdst, nummol, nummol, numatm, nsplsite,
                                            d_mbi.data(), d_numsite.data(), d_slvtag.data(), d_charge.data(),
                                            d_splslv.data(), d_grdslv.data(), d_cnvslt.data(), d_uv.data());
                else
                  ermod_recpcal_energy_soln(splodr, ms1, ms2, ms3, maxdst, slvmax, nummol, numatm, nsplsite,
                                            d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(),
                                            d_slvtag.data(), d_charge.data(), d_splslv.data(), d_grdslv.data(),
                                            d_cnvslt.data(), d_uv.data());
                ermod_recpcal_set_gather(0);
                ermod_recpcal_set_long_molecule_pieces(-1, 0);  // those of the build
                pieces[two].resize(count);
                Kokkos::deep_copy(ermod::FortranView<R*>(pieces[two].data(), count), d_uv);
              }
              ++long_cases;
              if (std::memcmp(pieces[0].data(), result[4].data(), count * sizeof(R)) != 0) ++long_one_piece_differ;
              if (std::memcmp(pieces[1].data(), result[4].data(), count * sizeof(R)) == 0) ++long_same;
              for (std::size_t q = 0; q < count; ++q)
                if (!(std::fabs(double(pieces[1][q]) - double(result[4][q])) <=
                      1e-4 * (1.0 + std::fabs(double(result[4][q]))))) {
                  ++long_wrong;
                  break;
                }
            }
          }
        }
      }
      std::printf("energies gathered in the ways for one thread, %d cases: bits differ in %d  %s\n", cases, differ,
                  differ == 0 ? "ok" : "FAIL");
      std::printf("  (the kernel and the way chosen here: bits differ in %d)\n", kernel_differs);
      if (differ != 0) ++nfail;
      std::printf("energies gathered with the slots woven 16 at a time, %d cases: bits differ from the kernel in %d, "
                  "more than the last bits in %d  %s\n",
                  woven_cases, woven_differ, woven_wrong, woven_wrong == 0 ? "ok" : "FAIL");
      if (woven_wrong != 0) ++nfail;
      std::printf("energies of long molecules gathered in pieces, %d cases: in one piece bits differ from the whole "
                  "molecule in %d, in two pieces more than the last bits in %d (the same bits in %d)  %s\n",
                  long_cases, long_one_piece_differ, long_wrong, long_same,
                  long_cases > 0 && long_one_piece_differ == 0 && long_wrong == 0 ? "ok" : "FAIL");
      if (long_cases == 0 || long_one_piece_differ != 0 || long_wrong != 0) ++nfail;
      std::printf("energies with the limit of ERMOD_CACHE_MB changed between calls, %d cases: bits differ in %d  %s\n",
                  limit_cases, limit_differ, limit_cases > 0 && limit_differ == 0 ? "ok" : "FAIL");
      if (limit_cases == 0 || limit_differ != 0) ++nfail;
    }

    // plans and scratch arrays hold device memory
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
