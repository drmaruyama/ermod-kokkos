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

// Check of the real-space kernels that needs no input files: a small
// random system is evaluated by the Kokkos kernels (on the GPU in a GPU
// build) and by a plain double-precision transliteration of the loops
// of realcal.F90 on the host. Covered: realcal_soln, realcal_refs,
// realcal_bare and realcal_bare_refs, each with every LJ switching
// scheme and with a non-periodic, a rectangular and a triclinic cell.

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "erf_float.hpp"
#include "erf_single.hpp"
#include "pair_energy.hpp"

using R = ermod::real_t;

extern "C" {
void ermod_realcal_set_pretest(int mode);
void ermod_realcal_set_erf(int choice);
void ermod_realcal_set_pick(int method);
void ermod_realcal_set_list(int way);
std::int64_t ermod_realcal_listed();
std::int64_t ermod_realcal_listed_sites();
void ermod_realcal_set_site_limit(std::int64_t n);
int ermod_realcal_last_way();
void ermod_realcal_set_short_pair_list(std::int64_t n);
std::int64_t ermod_realcal_skipped();
void ermod_realcal_soln(const ermod::PairParams*, int maxdst, int slvmax,
                        int ismax, int nummol, int numatm, int numatm_ext,
                        int ljtype_max, const int* sltlist, const int* tagpt,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const R* charge, const R* sitepos,
                        const R* ljene_mat, const R* ljlensq_mat, R* uvengy);
void ermod_realcal_refs(const ermod::PairParams*, int tagslt, int maxdst,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const R* charge, const R* sitepos,
                        const R* ljene_mat, const R* ljlensq_mat, R* uvengy);
void ermod_realcal_bare(const ermod::PairParams*, int tagslt, int cnt,
                        int slvmax, int ismax, int nummol, int numatm,
                        int numatm_ext, int ljtype_max, const int* tagpt,
                        const int* mol_begin_index, const int* numsite,
                        const int* ljtype, const R* charge, const R* sitepos,
                        const R* ljene_mat, const R* ljlensq_mat, R* uvengy);
}

namespace ermod {
void realcal_release();
}

namespace {

enum Kernel { SOLN, REFS, BARE, BARE_REFS };
const char* const kernel_name[] = {"soln", "refs", "bare", "bare_refs"};

template <class T>
ermod::DeviceView<T*> to_device(const char* name, const std::vector<T>& v) {
  ermod::DeviceView<T*> d(
      Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing),
      v.size());
  Kokkos::deep_copy(d, ermod::FortranView<const T*>(v.data(), v.size()));
  return d;
}

// coefficients of the GROMACS force switch (calc_gmx_switching_force_params)
void gmx_switch(int pw, double lw, double up, double& A, double& B, double& C) {
  const double df = up - lw;
  A = -pw * ((pw + 4) * up - (pw + 1) * lw) / (std::pow(up, pw + 2) * df * df) / 3.0;
  B = pw * ((pw + 3) * up - (pw + 1) * lw) / (std::pow(up, pw + 2) * df * df * df) / 4.0;
  C = 1.0 / std::pow(up, pw) - A * df * df * df - B * df * df * df * df;
}

struct System {
  int nummol, numatm, numatm_ext, ntype, ismax;
  std::vector<int> numsite, mbi, ljtype;
  std::vector<R> charge, eps, sg2, pos;
};

// Energy of one pair of sites, written after the Fortran source with
// arrays and pow(), in double precision. "bare" selects q q / r.
double pair_reference(const ermod::PairParams& p, const System& s, int ati,
                      int ati_pos, int atj, bool bare) {
  const double up = p.upljcut, lw = p.lwljcut;
  const int ti = s.ljtype[ati - 1], tj = s.ljtype[atj - 1];
  double x[3];
  for (int d = 0; d < 3; ++d)
    x[d] = double(s.pos[d + 3 * (ati_pos - 1)]) - double(s.pos[d + 3 * (atj - 1)]);
  if (p.periodic) {
    if (p.is_cuboid) {
      for (int d = 0; d < 3; ++d)
        x[d] = p.half_cell[d] - std::fabs(p.half_cell[d] - std::fabs(x[d]));
    } else {
      for (int n = 2; n >= 0; --n) {
        const double sh = std::round(x[n] * double(p.invcell_normal[n]));
        for (int d = 0; d < 3; ++d) x[d] -= double(p.cell_normal[d + 3 * n]) * sh;
      }
    }
  }
  const double dis2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
  const double rst = std::sqrt(dis2);
  double eplj, epcl;
  if (rst > up) {
    eplj = 0;
  } else {
    const double e = s.eps[(ti - 1) + s.ntype * (tj - 1)];
    const double s2 = s.sg2[(ti - 1) + s.ntype * (tj - 1)];
    const double invr2 = s2 / dis2, invr6 = invr2 * invr2 * invr2;
    if (p.ljswitch == 0 || p.ljswitch == 1) {
      eplj = 4.0 * e * invr6 * (invr6 - 1.0);
      if (rst > lw) {
        double swth;
        if (p.ljswitch == 0) {
          swth = (2.0 * dis2 + up * up - 3.0 * lw * lw) *
                 std::pow(dis2 - up * up, 2) / std::pow(up * up - lw * lw, 3);
        } else {
          const double f = (rst - lw) / (up - lw);
          swth = 1.0 - 10.0 * std::pow(f, 3) + 15.0 * std::pow(f, 4) - 6.0 * std::pow(f, 5);
        }
        eplj *= swth;
      }
    } else if (p.ljswitch == 2) {
      const double s6 = s2 * s2 * s2;
      const double l3 = p.lwljcut3, u3 = p.upljcut3, l6 = p.lwljcut6, u6 = p.upljcut6;
      double va, vb;
      if (rst <= lw) {
        va = invr6 * invr6 - s6 * s6 / (l6 * u6);
        vb = invr6 - s6 / (l3 * u3);
      } else {
        va = u6 / (u6 - l6) * std::pow(invr6 - s6 / u6, 2);
        vb = u3 / (u3 - l3) * std::pow(std::sqrt(invr6) - std::sqrt(s6) / u3, 2);
      }
      eplj = 4.0 * e * (va - vb);
    } else {
      const double s6 = s2 * s2 * s2;
      double va, vb;
      if (rst <= lw) {
        va = invr6 * invr6 - s6 * s6 * double(p.repC);
        vb = invr6 - s6 * double(p.attC);
      } else {
        const double f = rst - lw;
        va = invr6 * invr6 - s6 * s6 * (double(p.repA) * std::pow(f, 3) + double(p.repB) * std::pow(f, 4) + double(p.repC));
        vb = invr6 - s6 * (double(p.attA) * std::pow(f, 3) + double(p.attB) * std::pow(f, 4) + double(p.attC));
      }
      eplj = 4.0 * e * (va - vb);
    }
  }
  if (rst >= double(p.reelcut)) {
    epcl = 0;
  } else {
    const double qq = double(s.charge[ati - 1]) * double(s.charge[atj - 1]);
    epcl = bare ? qq / rst : qq * (1.0 - std::erf(double(p.screen) * rst)) / rst;
  }
  return eplj + epcl;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  // The comparisons bit for bit below need one and the same error
  // function everywhere: that of the C library. The faster one of the
  // batches of a single thread (ermod::erf_single) is compared with it
  // within a tolerance.
  ermod_realcal_set_erf(1);
  {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> U(0, 1);

    // 40 solvent molecules of 3 sites, 2 of 5 sites, 2 solute molecules
    // of 7 sites. The last molecule doubles as the inserted solute of
    // the reference-solvent kernels: room for the coordinates of its
    // further insertions follows the regular sites.
    const int nsolv3 = 40, nsolv5 = 2, nslt = 2, ncol = 3;
    System s;
    s.ismax = 7;
    s.ntype = 4;
    s.nummol = nsolv3 + nsolv5 + nslt;
    for (int m = 0; m < nsolv3; ++m) s.numsite.push_back(3);
    for (int m = 0; m < nsolv5; ++m) s.numsite.push_back(5);
    for (int m = 0; m < nslt; ++m) s.numsite.push_back(s.ismax);
    s.mbi.resize(s.nummol + 1);
    s.mbi[0] = 1;
    for (int m = 0; m < s.nummol; ++m) s.mbi[m + 1] = s.mbi[m] + s.numsite[m];
    s.numatm = s.mbi[s.nummol] - 1;
    s.numatm_ext = s.numatm + (ncol - 1) * s.ismax;
    s.ljtype.resize(s.numatm);
    s.charge.resize(s.numatm);
    for (int a = 0; a < s.numatm; ++a) {
      s.ljtype[a] = 1 + int(U(rng) * s.ntype) % s.ntype;
      s.charge[a] = R(U(rng) - 0.5);
    }
    s.eps.resize(s.ntype * s.ntype);
    s.sg2.resize(s.ntype * s.ntype);
    // deliberately non-symmetric, so that a transposed index shows up
    for (int q = 0; q < s.ntype * s.ntype; ++q) {
      s.eps[q] = R(0.05 + 0.1 * U(rng));
      s.sg2[q] = R(std::pow(2.5 + U(rng), 2));
    }

    // soln, bare: the solvent list contains a solute molecule on
    // purpose, to exercise the "solvent is the solute itself" skip.
    const std::vector<int> sltlist = {s.nummol - 1, s.nummol};
    std::vector<int> tagpt;
    for (int m = 1; m <= nsolv3 + nsolv5; ++m) tagpt.push_back(m);
    tagpt.push_back(s.nummol);

    const double L[3] = {22.0, 25.0, 27.0};
    for (int kernel = SOLN; kernel <= BARE_REFS; ++kernel)
      for (int geom = 0; geom < 3; ++geom)
        for (int sw = 0; sw < 4; ++sw) {
          const bool bare = (kernel == BARE || kernel == BARE_REFS);
          const bool refs = (kernel == REFS || kernel == BARE_REFS);

          double cell[9] = {L[0], 0, 0, 0, L[1], 0, 0, 0, L[2]};
          if (geom == 2) { cell[3] = 3.0; cell[6] = -4.0; cell[7] = 5.0; }  // upper triangular
          s.pos.assign(3 * s.numatm_ext, R(0));
          for (int m = 0; m < s.nummol + ncol - 1; ++m) {
            // molecules beyond nummol are the further insertions
            const int a0 = (m < s.nummol) ? s.mbi[m] - 1 : s.numatm + (m - s.nummol) * s.ismax;
            const int na = (m < s.nummol) ? s.numsite[m] : s.ismax;
            const double c[3] = {U(rng) * L[0], U(rng) * L[1], U(rng) * L[2]};
            for (int a = a0; a < a0 + na; ++a)
              for (int d = 0; d < 3; ++d)
                s.pos[d + 3 * a] = R(c[d] + 1.5 * (U(rng) - 0.5) + (geom ? 40.0 * (int(U(rng) * 3) - 1) : 0.0));
          }

          ermod::PairParams p{};
          const double up = 12.0, lw = 10.0;
          p.upljcut = R(up);
          p.lwljcut = R(lw);
          p.screen = (geom && !bare) ? R(0.27) : R(0);
          p.reelcut = geom ? R(12.0) : std::numeric_limits<R>::max();
          p.periodic = geom ? 1 : 0;
          p.is_cuboid = (geom == 1);
          p.ljswitch = sw;
          for (int d = 0; d < 3; ++d) {
            p.half_cell[d] = R(0.5 * L[d]);
            p.invcell_normal[d] = R(1.0 / cell[4 * d]);
          }
          for (int q = 0; q < 9; ++q) p.cell_normal[q] = R(cell[q]);
          double rA, rB, rC, aA, aB, aC;
          gmx_switch(12, lw, up, rA, rB, rC);
          gmx_switch(6, lw, up, aA, aB, aC);
          p.lwljcut3 = R(lw * lw * lw);
          p.upljcut3 = R(up * up * up);
          p.lwljcut6 = p.lwljcut3 * p.lwljcut3;
          p.upljcut6 = p.upljcut3 * p.upljcut3;
          p.repA = R(rA); p.repB = R(rB); p.repC = R(rC);
          p.attA = R(aA); p.attB = R(aB); p.attC = R(aC);

          // ---- shape of this kernel's problem
          const int tagslt = s.nummol;            // refs, bare
          const int bare_cnt = 2;                 // bare: the one column filled
          const int slvmax = refs ? s.nummol - 1 : int(tagpt.size());
          const int maxdst = (kernel == SOLN) ? int(sltlist.size()) : ncol;

          // ---- reference, following the Fortran loops
          std::vector<double> ref(slvmax * ncol, 0.0);
          for (int cnt = 1; cnt <= maxdst; ++cnt) {
            if (kernel == BARE && cnt != bare_cnt) continue;
            for (int k = 1; k <= slvmax; ++k) {
              const int slt = (kernel == SOLN) ? sltlist[cnt - 1] : tagslt;
              const int i = refs ? k : tagpt[k - 1];
              if (!refs && i == slt) continue;
              for (int is = 1; is <= s.ismax; ++is) {
                double pairep = 0;
                for (int js = 1; js <= s.numsite[i - 1]; ++js) {
                  const int ati = s.mbi[slt - 1] + (is - 1);
                  const int ati_pos = refs ? ati + (cnt - 1) * s.ismax : ati;
                  const int atj = s.mbi[i - 1] + (js - 1);
                  pairep += pair_reference(p, s, ati, ati_pos, atj, bare);
                }
                ref[(k - 1) + slvmax * (cnt - 1)] += pairep;
              }
            }
          }

          // ---- kernel under test. It expects addresses in the memory
          // of the execution space, so every array goes to the device
          // first. uvengy starts non-zero: the kernels must add to it
          // and must leave untouched what is not theirs.
          std::vector<R> uv(slvmax * ncol, R(0.25));
          auto d_sltlist = to_device("sltlist", sltlist);
          auto d_tagpt = to_device("tagpt", tagpt);
          auto d_mbi = to_device("mol_begin_index", s.mbi);
          auto d_numsite = to_device("numsite", s.numsite);
          auto d_ljtype = to_device("ljtype", s.ljtype);
          auto d_charge = to_device("charge", s.charge);
          auto d_pos = to_device("sitepos", s.pos);
          auto d_eps = to_device("ljene_mat", s.eps);
          auto d_sg2 = to_device("ljlensq_mat", s.sg2);
          auto d_uv = to_device("uvengy", uv);
          switch (kernel) {
            case SOLN:
              ermod_realcal_soln(&p, maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(),
                                 d_charge.data(), d_pos.data(), d_eps.data(), d_sg2.data(), d_uv.data());
              break;
            case REFS:
            case BARE_REFS:
              ermod_realcal_refs(&p, tagslt, maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_pos.data(),
                                 d_eps.data(), d_sg2.data(), d_uv.data());
              break;
            case BARE:
              ermod_realcal_bare(&p, tagslt, bare_cnt, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(),
                                 d_pos.data(), d_eps.data(), d_sg2.data(), d_uv.data());
              break;
          }
          Kokkos::deep_copy(ermod::FortranView<R*>(uv.data(), uv.size()), d_uv);

          // ---- the same with every pair of sites looked at: the test
          // of the molecules as a whole must not change a single bit;
          // second, with the other error function of the batches of a
          // single thread: the same within the last places; third,
          // with the molecules and sites within reach picked one by
          // one and not several at a time (where the build has that):
          // not a single bit either; fourth, with the error function
          // in single precision: within the last places again
          bool same_bits = true;
          for (int variant = 0; variant < 4; ++variant) {
          std::vector<R> uv_all(slvmax * ncol, R(0.25));
          auto d_uv_all = to_device("uvengy_all", uv_all);
          if (variant == 0)
            ermod_realcal_set_pretest(0);
          else if (variant == 1)
            ermod_realcal_set_erf(0);
          else if (variant == 2)
            ermod_realcal_set_pick(1);
          else
            ermod_realcal_set_erf(2);
          switch (kernel) {
            case SOLN:
              ermod_realcal_soln(&p, maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(),
                                 d_charge.data(), d_pos.data(), d_eps.data(), d_sg2.data(), d_uv_all.data());
              break;
            case REFS:
            case BARE_REFS:
              ermod_realcal_refs(&p, tagslt, maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_pos.data(),
                                 d_eps.data(), d_sg2.data(), d_uv_all.data());
              break;
            case BARE:
              ermod_realcal_bare(&p, tagslt, bare_cnt, slvmax, s.ismax, s.nummol, s.numatm, s.numatm_ext, s.ntype,
                                 d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(),
                                 d_pos.data(), d_eps.data(), d_sg2.data(), d_uv_all.data());
              break;
          }
          ermod_realcal_set_pretest(1);
          ermod_realcal_set_erf(1);
          ermod_realcal_set_pick(0);
          Kokkos::deep_copy(ermod::FortranView<R*>(uv_all.data(), uv_all.size()), d_uv_all);
          if (variant == 0 || variant == 2) {
            same_bits = same_bits && (std::memcmp(uv.data(), uv_all.data(), uv.size() * sizeof(R)) == 0);
          } else {
            for (std::size_t q = 0; q < uv.size(); ++q)
              if (!(std::fabs(double(uv[q]) - double(uv_all[q])) <= 1.0e-4 * (1.0 + std::fabs(double(uv[q])))))
                same_bits = false;
          }
          }

          double maxdiff = 0, maxref = 0;
          int nonzero = 0;
          bool finite = true;
          for (int q = 0; q < slvmax * ncol; ++q) {
            // a NaN would slip through the comparison below
            if (!std::isfinite(double(uv[q]))) finite = false;
            maxdiff = std::max(maxdiff, std::fabs(double(uv[q]) - 0.25 - ref[q]));
            maxref = std::max(maxref, std::fabs(ref[q]));
            if (ref[q] != 0.0) ++nonzero;
          }
          const double tol = (sizeof(R) == 8 ? 1e-11 : 2e-4) * std::max(1.0, maxref);
          const bool ok = finite && (maxdiff < tol) && (nonzero > 0) && same_bits;
          if (!ok) ++nfail;
          std::printf("%-9s cell=%d ljswitch=%d  elements=%4d (non-zero %4d)  max|E|=%.3e  max diff=%.3e  %s\n",
                      kernel_name[kernel], geom, sw, slvmax * ncol, nonzero, maxref, maxdiff, ok ? "ok" : "FAIL");
        }

    // ---- Molecules too far apart are left out as a whole. Larger
    // cells, so that this happens for most pairs; the sites wrapped
    // into the cell one by one, as in the program, so that molecules
    // lie across its edges; a Coulomb term without screening, so that
    // a pair of sites left out by mistake would show. The energies
    // must be the same bit for bit as with every pair looked at.
    for (int trial = 0; trial < 12; ++trial)
      for (int geom = 0; geom < 3; ++geom) {
        // (a solute of more than 32 sites in every fourth trial, for the
        // picking of the sites several at a time)
        const int nsolv = 300, nins = 5, ismax = (trial % 4 == 3) ? 41 : 9;
        System b;
        b.ismax = ismax;
        b.ntype = 2;
        b.nummol = nsolv + 1;
        for (int m = 0; m < nsolv; ++m) b.numsite.push_back(m % 7 == 0 ? 5 : 3);
        b.numsite.push_back(ismax);
        b.mbi.resize(b.nummol + 1);
        b.mbi[0] = 1;
        for (int m = 0; m < b.nummol; ++m) b.mbi[m + 1] = b.mbi[m] + b.numsite[m];
        b.numatm = b.mbi[b.nummol] - 1;
        b.numatm_ext = b.numatm + (nins - 1) * ismax;
        b.ljtype.assign(b.numatm, 1);
        b.charge.resize(b.numatm);
        for (auto& q : b.charge) q = R(0.2 + 0.6 * U(rng));  // never zero
        b.eps.assign(4, R(0.1));
        b.sg2.assign(4, R(9.0));

        const double len[3] = {52.0 + 6 * U(rng), 47.0 + 6 * U(rng), 44.0 + 6 * U(rng)};
        double cell[9] = {len[0], 0, 0, 0, len[1], 0, 0, 0, len[2]};
        if (geom == 2) { cell[3] = 9.0 * (U(rng) - 0.5); cell[6] = 12.0 * (U(rng) - 0.5); cell[7] = 10.0 * (U(rng) - 0.5); }
        // geom 0 is not periodic: no wrapping there
        b.pos.assign(3 * b.numatm_ext, R(0));
        for (int m = 0; m < b.nummol + nins - 1; ++m) {
          const int a0 = (m < b.nummol) ? b.mbi[m] - 1 : b.numatm + (m - b.nummol) * ismax;
          const int na = (m < b.nummol) ? b.numsite[m] : ismax;
          const double size = (m < nsolv) ? 2.0 : 7.0;
          const double c[3] = {U(rng) * len[0], U(rng) * len[1], U(rng) * len[2]};
          for (int a = a0; a < a0 + na; ++a) {
            double x[3];
            for (int d = 0; d < 3; ++d) x[d] = c[d] + size * (U(rng) - 0.5);
            if (geom)
              for (int n = 2; n >= 0; --n) {
                const double sh = std::floor(x[n] / cell[4 * n]);
                for (int d = 0; d < 3; ++d) x[d] -= cell[d + 3 * n] * sh;
              }
            for (int d = 0; d < 3; ++d) b.pos[d + 3 * a] = R(x[d]);
          }
        }

        ermod::PairParams p{};
        p.upljcut = R(trial % 3 == 1 ? 14.0 : 12.0);
        p.lwljcut = R(10.0);
        p.reelcut = R(trial % 3 == 2 ? 14.0 : 12.0);
        p.screen = R(0);
        p.periodic = geom ? 1 : 0;
        p.is_cuboid = (geom == 1);
        p.ljswitch = trial % 2;
        for (int d = 0; d < 3; ++d) {
          p.half_cell[d] = R(0.5 * len[d]);
          p.invcell_normal[d] = R(1.0 / cell[4 * d]);
        }
        for (int q = 0; q < 9; ++q) p.cell_normal[q] = R(cell[q]);

        const int tagslt = b.nummol;
        std::vector<int> tagpt;
        for (int m = 1; m <= b.nummol; ++m) tagpt.push_back(m);  // the solute itself among them
        const std::vector<int> sltlist = {tagslt};
        auto d_sltlist = to_device("sltlist", sltlist);
        auto d_tagpt = to_device("tagpt", tagpt);
        auto d_mbi = to_device("mol_begin_index", b.mbi);
        auto d_numsite = to_device("numsite", b.numsite);
        auto d_ljtype = to_device("ljtype", b.ljtype);
        auto d_charge = to_device("charge", b.charge);
        auto d_pos = to_device("sitepos", b.pos);
        auto d_eps = to_device("ljene_mat", b.eps);
        auto d_sg2 = to_device("ljlensq_mat", b.sg2);

        for (int kernel = SOLN; kernel <= BARE; ++kernel) {
          const bool refs = (kernel == REFS);
          const int slvmax = refs ? nsolv : int(tagpt.size());
          const int ncolumn = refs ? nins : 1;
          // zeros of both signs and other values to start from (a
          // negative zero becomes a positive one also where nothing
          // interacts: the kernel adds zero to it)
          std::vector<R> start(slvmax * ncolumn);
          for (int q = 0; q < slvmax * ncolumn; ++q)
            start[q] = (q % 5 == 0) ? R(-0.0) : (q % 5 == 1) ? R(U(rng) - 0.5) : R(0);
          // pass 0: every pair; 1: with the tests; 2: with the tests,
          // molecules and sites picked one by one
          std::vector<R> got[3];
          std::int64_t skipped = 0;
          for (int pass = 0; pass < 3; ++pass) {
            auto d_uv = to_device("uvengy", start);
            ermod_realcal_set_pretest(pass == 0 ? 0 : 2);
            ermod_realcal_set_pick(pass == 2 ? 1 : 0);
            switch (kernel) {
              case SOLN:
                ermod_realcal_soln(&p, 1, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype, d_sltlist.data(),
                                   d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(),
                                   d_pos.data(), d_eps.data(), d_sg2.data(), d_uv.data());
                break;
              case REFS:
                ermod_realcal_refs(&p, tagslt, nins, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype,
                                   d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_pos.data(),
                                   d_eps.data(), d_sg2.data(), d_uv.data());
                break;
              default:
                ermod_realcal_bare(&p, tagslt, 1, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype,
                                   d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(),
                                   d_pos.data(), d_eps.data(), d_sg2.data(), d_uv.data());
                break;
            }
            if (pass == 1) skipped = ermod_realcal_skipped();
            ermod_realcal_set_pretest(1);
            ermod_realcal_set_pick(0);
            got[pass].resize(start.size());
            Kokkos::deep_copy(ermod::FortranView<R*>(got[pass].data(), got[pass].size()), d_uv);
          }
          int differ = 0, interacting = 0;
          for (std::size_t q = 0; q < start.size(); ++q) {
            if (std::memcmp(&got[0][q], &got[1][q], sizeof(R)) != 0) ++differ;
            if (std::memcmp(&got[0][q], &got[2][q], sizeof(R)) != 0) ++differ;
            if (std::memcmp(&got[0][q], &start[q], sizeof(R)) != 0) ++interacting;
          }
          const std::int64_t pairs = static_cast<std::int64_t>(slvmax) * ncolumn;

          // The forms for a device with many threads: the kernel over
          // all pairs with the test of the spheres (0), the pairs of
          // molecules within reach listed first (1), and the sites
          // listed too (2), and the sites asked for but too many for
          // the list (3: the call is then done with the list of pairs),
          // and the listed pairs with a thread per site of the solute
          // (4), which the program takes by itself when the listed
          // pairs are few (5) and not when they are many (6: the
          // sites are then listed, unless ERMOD_SITE_LIST is 0).
          // Same bits as with every pair looked at; the lists must
          // hold the pairs the kernel does not leave out, and sites
          // only where they are asked for and fit.
          {
            const std::int64_t expect = pairs - skipped - (refs ? 0 : ncolumn);  // less the solute itself
            int list_differ = 0, list_wrong = 0;
            std::int64_t sites = 0;
            for (int way = 0; way <= 6; ++way) {
              auto d_uv = to_device("uvengy", start);
              ermod_realcal_set_list(way == 3 ? 2 : way == 4 ? 3 : way >= 5 ? 1 : way);
              if (way == 3) ermod_realcal_set_site_limit(1);
              // 5 and 6: the choice the program makes when the pairs
              // are listed, through the entry of the listed form
              if (way >= 5) {
                ermod_realcal_set_list(4);  // the lists, with the choice of the program among them
                ermod_realcal_set_short_pair_list(way == 5 ? 1000000000 : 1);
              }
              switch (kernel) {
                case SOLN:
                  ermod_realcal_soln(&p, 1, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype,
                                     d_sltlist.data(), d_tagpt.data(), d_mbi.data(), d_numsite.data(),
                                     d_ljtype.data(), d_charge.data(), d_pos.data(), d_eps.data(), d_sg2.data(),
                                     d_uv.data());
                  break;
                case REFS:
                  ermod_realcal_refs(&p, tagslt, nins, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype,
                                     d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_pos.data(),
                                     d_eps.data(), d_sg2.data(), d_uv.data());
                  break;
                default:
                  ermod_realcal_bare(&p, tagslt, 1, slvmax, ismax, b.nummol, b.numatm, b.numatm_ext, b.ntype,
                                     d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(),
                                     d_charge.data(), d_pos.data(), d_eps.data(), d_sg2.data(), d_uv.data());
                  break;
              }
              ermod_realcal_set_list(-1);
              ermod_realcal_set_site_limit(0);
              ermod_realcal_set_short_pair_list(0);
              if (way >= 1 && ermod_realcal_listed() != expect) ++list_wrong;
              const char* site_list = std::getenv("ERMOD_SITE_LIST");
              const bool sites_by_choice = !(site_list != nullptr && site_list[0] == '0' && site_list[1] == '\0');
              const bool no_sites = (way == 1 || (way >= 3 && way <= 5) || (way == 6 && !sites_by_choice));
              if (no_sites && ermod_realcal_listed_sites() != 0) ++list_wrong;
              if (expect > 0) {
                const int did = ermod_realcal_last_way();
                const int should =
                    (way == 2 || (way == 6 && sites_by_choice)) ? 2 : (way == 4 || way == 5) ? 3 : 1;
                if (way >= 1 && did != should) ++list_wrong;
              }
              if (way == 2) {
                sites = ermod_realcal_listed_sites();
                // every listed pair has at least no site, at most all
                if (sites <= 0 || sites > expect * ismax) ++list_wrong;
              }
              std::vector<R> listed(start.size());
              Kokkos::deep_copy(ermod::FortranView<R*>(listed.data(), listed.size()), d_uv);
              for (std::size_t q = 0; q < start.size(); ++q)
                if (std::memcmp(&listed[q], &got[0][q], sizeof(R)) != 0) ++list_differ;
            }
            const bool list_ok = (list_differ == 0) && (list_wrong == 0);
            if (!list_ok) ++nfail;
            if (!list_ok || trial == 0)
              std::printf("listed    %-5s cell=%d  pairs listed %5lld of %5lld  sites listed %6lld  lists that are "
                          "wrong %d  elements that differ %d  %s\n",
                          kernel_name[kernel], geom, static_cast<long long>(expect), static_cast<long long>(pairs),
                          static_cast<long long>(sites), list_wrong, list_differ, list_ok ? "ok" : "FAIL");
          }
          // in a periodic cell this large most molecules are out of reach
          const bool ok = (differ == 0) && (interacting > 0) && (skipped > 0) && (skipped < pairs) &&
                          (geom == 0 || 2 * skipped > pairs);
          if (!ok) ++nfail;
          if (!ok || trial == 0)
            std::printf("left out  %-5s cell=%d  pairs of molecules=%5lld  left out %5lld  changed by the kernel %5d  "
                        "elements that differ %d  %s\n",
                        kernel_name[kernel], geom, static_cast<long long>(pairs), static_cast<long long>(skipped),
                        interacting, differ, ok ? "ok" : "FAIL");
        }
      }
    ermod::realcal_release();
    std::printf("real=%zu bytes\n", sizeof(R));
  }
  // The error function of the batches: its form for several arguments
  // against its form for one, with the compiler flags of the kernels.
  // Which form the kernels use depends on the instructions the
  // compiler may use, so the line also tells whether this build has
  // the fast one.
  {
    std::vector<float> arg, out;
    long differ = 0, count = 0;
    for (int length = 1; length <= 3000; length += 53) {
      arg.resize(static_cast<std::size_t>(length));
      out.resize(arg.size());
      for (int j = 0; j < length; ++j)
        arg[static_cast<std::size_t>(j)] = static_cast<float>(4.5 * (static_cast<double>(count + j) + 0.61) / 90000.0);
      ermod::erf_single(length, arg.data(), out.data());
      // and the form for arrays with room to spare
      std::vector<float> wide_arg(arg.size() + 8, 0.5f), wide_out(arg.size() + 8, 0.0f);
      std::memcpy(wide_arg.data(), arg.data(), arg.size() * sizeof(float));
      ermod::erf_single_padded(length, wide_arg.data(), wide_out.data());
      for (int j = 0; j < length; ++j) {
        const float one = ermod::erf_single(arg[static_cast<std::size_t>(j)]);
        if (std::memcmp(&one, &out[static_cast<std::size_t>(j)], sizeof(float)) != 0) ++differ;
        if (std::memcmp(&one, &wide_out[static_cast<std::size_t>(j)], sizeof(float)) != 0) ++differ;
      }
      count += length;
    }
    const bool ok = (differ == 0);
    std::printf("erf_single, %d at once: %ld of %ld values differ from one at a time  %s\n", ermod::erf_single_lanes(),
                differ, count, ok ? "ok" : "FAIL");
    if (!ok) ++nfail;
  }
  // The same for the error function in single precision.
  {
    std::vector<float> arg, out;
    long differ = 0, count = 0;
    for (int length = 1; length <= 3000; length += 53) {
      const std::size_t room = (static_cast<std::size_t>(length) + 15) / 16 * 16;
      arg.assign(room, 0.5f);
      out.assign(room, 0.0f);
      for (int j = 0; j < length; ++j)
        arg[static_cast<std::size_t>(j)] = static_cast<float>(4.5 * (static_cast<double>(count + j) + 0.61) / 90000.0);
      ermod::erf_float_padded(length, arg.data(), out.data());
      for (int j = 0; j < length; ++j) {
        const float one = ermod::erf_float(arg[static_cast<std::size_t>(j)]);
        if (std::memcmp(&one, &out[static_cast<std::size_t>(j)], sizeof(float)) != 0) ++differ;
      }
      count += length;
    }
    const bool ok = (differ == 0);
    std::printf("erf_float, %d at once: %ld of %ld values differ from one at a time  %s\n", ermod::erf_float_lanes(),
                differ, count, ok ? "ok" : "FAIL");
    if (!ok) ++nfail;
  }
  Kokkos::finalize();
  if (nfail)
    std::printf("FAILED (%d cases)\n", nfail);
  else
    std::printf("ALL OK\n");
  return nfail;
}
