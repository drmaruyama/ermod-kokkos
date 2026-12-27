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

// Check of the real-space part as a whole, through the entry points the
// Fortran module realcal uses: coordinates and cell as read go in,
// energies come out. The reference shares no code with the
// implementation and does not know of the "normal" coordinate system:
// it takes the coordinates as given, finds the nearest image of each
// pair by a search over lattice vectors, and evaluates the energy from
// the distance in double precision, with the switching functions
// written out from their definitions.
//
// Covered: realcal_soln, realcal_refs, realcal_bare, realcal_bare_refs
// and the intramolecular Ewald correction, each with every LJ switching
// scheme, in a non-periodic system and in a rectangular, a triclinic
// and a rotated (not upper triangular) cubic cell.

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "ermod_kokkos.hpp"

using R = ermod::real_t;

extern "C" {
int ermod_real_prepare(int boxshp, int natom, const R* sitepos, const R* cell, R elecut, R lwljcut,
                       R upljcut, R screen, int ljswitch, int* n_rotated, int* n_wrapped);
void ermod_real_energy_soln(int maxdst, int slvmax, int ismax, int nummol, int numatm,
                            int ljtype_max, const int* sltlist_dev, const int* tagpt_dev,
                            const int* mol_begin_index_dev, const int* numsite_dev,
                            const int* ljtype_dev, const R* charge_dev, const R* ljene_mat_dev,
                            const R* ljlensq_mat_dev, R* uvengy_dev);
void ermod_real_energy_refs(int bare, int tagslt, int maxdst, int slvmax, int ismax, int nummol,
                            int numatm, int ljtype_max, const int* mol_begin_index_dev,
                            const int* numsite_dev, const int* ljtype_dev, const R* charge_dev,
                            const R* ljene_mat_dev, const R* ljlensq_mat_dev, R* uvengy_dev);
void ermod_real_energy_bare(int tagslt, int cnt, int slvmax, int ismax, int nummol, int numatm,
                            int ljtype_max, const int* tagpt_dev, const int* mol_begin_index_dev,
                            const int* numsite_dev, const int* ljtype_dev, const R* charge_dev,
                            const R* ljene_mat_dev, const R* ljlensq_mat_dev, R* uvengy_dev);
R ermod_real_self_energy(int first_site, int nsite, const R* charge);
}

namespace {

enum Kernel { SOLN, REFS, BARE, BARE_REFS };
const char* const kernel_name[] = {"soln", "refs", "bare", "bare_refs"};
enum Geometry { NONPERIODIC, RECTANGULAR, TRICLINIC, ROTATED, OVERTILTED };
const char* const geometry_name[] = {"non-periodic", "rectangular", "triclinic", "rotated", "tilted > half"};

template <class T>
ermod::DeviceView<T*> to_device(const char* name, const std::vector<T>& v) {
  ermod::DeviceView<T*> d(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing),
                          v.size());
  Kokkos::deep_copy(d, ermod::FortranView<const T*>(v.data(), v.size()));
  return d;
}

// Distance between the nearest images of two sites separated by d, in
// the cell whose vectors are the columns of c.
double nearest_image_distance(const double* c, const double* d) {
  const double det = c[0] * (c[4] * c[8] - c[7] * c[5]) - c[3] * (c[1] * c[8] - c[7] * c[2]) +
                     c[6] * (c[1] * c[5] - c[4] * c[2]);
  // fractional coordinates by Cramer's rule
  const double f[3] = {
      (d[0] * (c[4] * c[8] - c[7] * c[5]) - c[3] * (d[1] * c[8] - c[7] * d[2]) + c[6] * (d[1] * c[5] - c[4] * d[2])) / det,
      (c[0] * (d[1] * c[8] - c[7] * d[2]) - d[0] * (c[1] * c[8] - c[7] * c[2]) + c[6] * (c[1] * d[2] - d[1] * c[2])) / det,
      (c[0] * (c[4] * d[2] - d[1] * c[5]) - c[3] * (c[1] * d[2] - d[1] * c[2]) + d[0] * (c[1] * c[5] - c[4] * c[2])) / det};
  double best = 1e300;
  for (int n1 = -2; n1 <= 2; ++n1)
    for (int n2 = -2; n2 <= 2; ++n2)
      for (int n3 = -2; n3 <= 2; ++n3) {
        const double g[3] = {f[0] - std::round(f[0]) + n1, f[1] - std::round(f[1]) + n2,
                             f[2] - std::round(f[2]) + n3};
        double r2 = 0;
        for (int k = 0; k < 3; ++k) {
          const double v = c[k] * g[0] + c[k + 3] * g[1] + c[k + 6] * g[2];
          r2 += v * v;
        }
        best = std::min(best, std::sqrt(r2));
      }
  return best;
}

// Lennard-Jones energy of a pair at distance r: 4 eps (x^12 - x^6) with
// x = sigma / r, cut at rc and switched from r1 on.
//   0 : potential switch, CHARMM     1 : potential switch, GROMACS
//   2 : force switch, CHARMM         3 : force switch, GROMACS
double lj_energy(const int ljswitch, const double eps, const double sigma, const double r,
                 const double r1, const double rc) {
  if (r > rc) return 0;
  const double s6 = std::pow(sigma, 6), s12 = s6 * s6;
  const double plain = 4 * eps * (s12 / std::pow(r, 12) - s6 / std::pow(r, 6));
  switch (ljswitch) {
    case 0: {
      if (r <= r1) return plain;
      const double a = rc * rc - r * r, b = rc * rc - r1 * r1;
      return plain * a * a * (rc * rc + 2 * r * r - 3 * r1 * r1) / (b * b * b);
    }
    case 1: {
      if (r <= r1) return plain;
      const double t = (r - r1) / (rc - r1);
      return plain * (1 - 10 * t * t * t + 15 * t * t * t * t - 6 * t * t * t * t * t);
    }
    case 2: {
      // Steinbach & Brooks: each power of 1/r is shifted by a constant
      // inside r1, and beyond it follows a form that vanishes with
      // zero slope at rc
      auto term = [&](const int n) {  // for r^(-n), n = 12 or 6
        const int h = n / 2;
        const double k = std::pow(rc, h) / (std::pow(rc, h) - std::pow(r1, h));
        if (r <= r1) return std::pow(r, -n) - 1 / (std::pow(r1, h) * std::pow(rc, h));
        const double u = std::pow(r, -h) - std::pow(rc, -h);
        return k * u * u;
      };
      return 4 * eps * (s12 * term(12) - s6 * term(6));
    }
    default: {
      // GROMACS: the force r^(-n-1) gets a cubic added between r1 and
      // rc that takes it and its derivative to zero at rc; the
      // potential is its integral, zero at rc
      auto term = [&](const int n) {
        const double d = rc - r1;
        const double A = -n * ((n + 4) * rc - (n + 1) * r1) / (std::pow(rc, n + 2) * d * d);
        const double B = n * ((n + 3) * rc - (n + 1) * r1) / (std::pow(rc, n + 2) * d * d * d);
        const double C = std::pow(rc, -n) - A / 3 * d * d * d - B / 4 * d * d * d * d;
        if (r <= r1) return std::pow(r, -n) - C;
        const double t = r - r1;
        return std::pow(r, -n) - A / 3 * t * t * t - B / 4 * t * t * t * t - C;
      };
      return 4 * eps * (s12 * term(12) - s6 * term(6));
    }
  }
}

struct System {
  int nummol, numatm, numatm_ext, ntype, ismax;
  std::vector<int> numsite, mbi, ljtype;
  std::vector<R> charge, eps, sg2, pos;
};

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int nfail = 0;
  {
    const bool dbl = (sizeof(R) == 8);
    std::mt19937 rng(97531);
    std::uniform_real_distribution<double> U(0, 1);

    // 40 solvent molecules of 3 sites, 2 of 5 sites, 2 solute molecules
    // of 7 sites. The last molecule doubles as the inserted solute of
    // the reference-solvent case: room for the coordinates of its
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

    auto d_sltlist = to_device("sltlist", sltlist);
    auto d_tagpt = to_device("tagpt", tagpt);
    auto d_mbi = to_device("mol_begin_index", s.mbi);
    auto d_numsite = to_device("numsite", s.numsite);
    auto d_ljtype = to_device("ljtype", s.ljtype);
    auto d_charge = to_device("charge", s.charge);
    auto d_eps = to_device("ljene_mat", s.eps);
    auto d_sg2 = to_device("ljlensq_mat", s.sg2);

    const double up = 12.0, lw = 10.0, elecut = 12.0, kappa = 0.27;
    const double c8 = std::cos(0.8), s8 = std::sin(0.8), c3 = std::cos(0.3), s3 = std::sin(0.3);

    for (int geom = NONPERIODIC; geom <= OVERTILTED; ++geom) {
      // ---- cell (columns are the cell vectors) and coordinates. In a
      // periodic system the sites are scattered over several cells, so
      // that the result depends on their being brought back correctly.
      double cell[9] = {26, 0, 0, 0, 29, 0, 0, 0, 31};
      if (geom == TRICLINIC) { cell[3] = 3.0; cell[6] = -4.0; cell[7] = 5.0; }
      if (geom == ROTATED) {
        // cubic, rotated about z by 0.8 and then about x by 0.3
        const double rot[9] = {c8, c3 * s8, s3 * s8, -s8, c3 * c8, s3 * c8, 0, -s3, c3};
        for (int q = 0; q < 9; ++q) cell[q] = 28.0 * rot[q];
      }
      // The triclinic cell with whole multiples of its vectors added,
      // (b + a, c + 2 (b + a) - a): the same lattice, every vector
      // tilted by more than half of another axis. The program has to
      // bring all three back; the distances it is compared with are
      // found in the cell as it was before.
      double lattice[9];
      if (geom == OVERTILTED) { cell[3] = 3.0; cell[6] = -4.0; cell[7] = 5.0; }
      for (int q = 0; q < 9; ++q) lattice[q] = cell[q];
      if (geom == OVERTILTED) {
        cell[3] = 29.0;
        cell[6] = 28.0;
        cell[7] = 63.0;
      }
      const bool periodic = (geom != NONPERIODIC);
      s.pos.assign(3 * s.numatm_ext, R(0));
      for (int m = 0; m < s.nummol + ncol - 1; ++m) {
        // molecules beyond nummol are the further insertions
        const int a0 = (m < s.nummol) ? s.mbi[m] - 1 : s.numatm + (m - s.nummol) * s.ismax;
        const int na = (m < s.nummol) ? s.numsite[m] : s.ismax;
        const double c[3] = {U(rng) * 26, U(rng) * 26, U(rng) * 26};
        for (int a = a0; a < a0 + na; ++a) {
          double shift[3] = {0, 0, 0};
          if (periodic) {
            const int n[3] = {int(U(rng) * 5) - 2, int(U(rng) * 5) - 2, int(U(rng) * 5) - 2};
            for (int d = 0; d < 3; ++d) shift[d] = cell[d] * n[0] + cell[d + 3] * n[1] + cell[d + 6] * n[2];
          }
          for (int d = 0; d < 3; ++d) s.pos[d + 3 * a] = R(c[d] + 1.5 * (U(rng) - 0.5) + shift[d]);
        }
      }
      std::vector<R> cell_r(9);
      for (int q = 0; q < 9; ++q) cell_r[q] = R(cell[q]);

      // distance between two sites as the energy sees it
      auto distance = [&](const int ati_pos, const int atj) {
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = double(s.pos[k + 3 * (ati_pos - 1)]) - double(s.pos[k + 3 * (atj - 1)]);
        if (periodic) return nearest_image_distance(lattice, d);
        return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      };

      for (int sw = 0; sw < 4; ++sw) {
        int n_rotated = -1, n_wrapped = -1;
        const int status = ermod_real_prepare(periodic ? 1 : 0, s.numatm_ext, s.pos.data(), cell_r.data(), R(elecut),
                                              R(lw), R(up), R(kappa), sw, &n_rotated, &n_wrapped);
        const bool prepared = (status == 0) && (n_rotated == (geom == ROTATED ? 1 : 0)) &&
                              (n_wrapped == (geom == OVERTILTED ? 3 : 0));
        if (!prepared) {
          ++nfail;
          std::printf("prepare   %-12s ljswitch=%d  status=%d rotated=%d wrapped=%d  FAIL\n", geometry_name[geom], sw,
                      status, n_rotated, n_wrapped);
          continue;
        }

        for (int kernel = SOLN; kernel <= BARE_REFS; ++kernel) {
          const bool bare = (kernel == BARE || kernel == BARE_REFS);
          const bool refs = (kernel == REFS || kernel == BARE_REFS);
          const int tagslt = s.nummol;  // refs, bare
          const int bare_cnt = 2;       // bare: the one column filled
          const int slvmax = refs ? s.nummol - 1 : int(tagpt.size());
          const int maxdst = (kernel == SOLN) ? int(sltlist.size()) : ncol;

          // ---- reference
          std::vector<double> ref(slvmax * ncol, 0.0);
          for (int cnt = 1; cnt <= maxdst; ++cnt) {
            if (kernel == BARE && cnt != bare_cnt) continue;
            for (int k = 1; k <= slvmax; ++k) {
              const int slt = (kernel == SOLN) ? sltlist[cnt - 1] : tagslt;
              const int i = refs ? k : tagpt[k - 1];
              if (!refs && i == slt) continue;
              double e = 0;
              for (int is = 1; is <= s.ismax; ++is)
                for (int js = 1; js <= s.numsite[i - 1]; ++js) {
                  const int ati = s.mbi[slt - 1] + (is - 1);
                  const int ati_pos = refs ? ati + (cnt - 1) * s.ismax : ati;
                  const int atj = s.mbi[i - 1] + (js - 1);
                  const int ti = s.ljtype[ati - 1], tj = s.ljtype[atj - 1];
                  const double r = distance(ati_pos, atj);
                  e += lj_energy(sw, s.eps[(ti - 1) + s.ntype * (tj - 1)],
                                 std::sqrt(double(s.sg2[(ti - 1) + s.ntype * (tj - 1)])), r, lw, up);
                  const double qq = double(s.charge[ati - 1]) * double(s.charge[atj - 1]);
                  if (!periodic || r < elecut) e += bare ? qq / r : qq * std::erfc(kappa * r) / r;
                }
              ref[(k - 1) + slvmax * (cnt - 1)] = e;
            }
          }

          // ---- the entry points. uvengy starts non-zero: they must add
          // to it and must leave untouched what is not theirs.
          std::vector<R> uv(slvmax * ncol, R(0.25));
          auto d_uv = to_device("uvengy", uv);
          switch (kernel) {
            case SOLN:
              ermod_real_energy_soln(maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.ntype, d_sltlist.data(),
                                     d_tagpt.data(), d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(),
                                     d_eps.data(), d_sg2.data(), d_uv.data());
              break;
            case REFS:
            case BARE_REFS:
              ermod_real_energy_refs(bare ? 1 : 0, tagslt, maxdst, slvmax, s.ismax, s.nummol, s.numatm, s.ntype,
                                     d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_eps.data(),
                                     d_sg2.data(), d_uv.data());
              break;
            case BARE:
              ermod_real_energy_bare(tagslt, bare_cnt, slvmax, s.ismax, s.nummol, s.numatm, s.ntype, d_tagpt.data(),
                                     d_mbi.data(), d_numsite.data(), d_ljtype.data(), d_charge.data(), d_eps.data(),
                                     d_sg2.data(), d_uv.data());
              break;
          }
          Kokkos::deep_copy(ermod::FortranView<R*>(uv.data(), uv.size()), d_uv);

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
          const double tol = (dbl ? 1e-10 : 3e-4) * std::max(1.0, maxref);
          const bool ok = finite && (maxdiff < tol) && (nonzero > 0);
          if (!ok) ++nfail;
          std::printf("%-9s %-12s ljswitch=%d  non-zero %4d of %4d  max|E|=%.3e  max diff=%.3e  %s\n",
                      kernel_name[kernel], geometry_name[geom], sw, nonzero, slvmax * ncol, maxref, maxdiff,
                      ok ? "ok" : "FAIL");
        }

        // ---- intramolecular Ewald correction of the solute, and of
        // its second insertion
        if (periodic && sw == 0) {
          for (const int cnt : {1, 2}) {
            const int first = s.mbi[s.nummol - 1], pos0 = first + (cnt - 1) * s.ismax;
            double want = 0;
            for (int is = 0; is < s.ismax; ++is) {
              const double qi = s.charge[first - 1 + is];
              want -= qi * qi * kappa / std::sqrt(std::acos(-1.0));
              for (int js = is + 1; js < s.ismax; ++js) {
                // the second argument of distance() is a site of the
                // regular list; here both sites may be inserted ones
                double d[3];
                for (int k = 0; k < 3; ++k)
                  d[k] = double(s.pos[k + 3 * (pos0 - 1 + is)]) - double(s.pos[k + 3 * (pos0 - 1 + js)]);
                const double r = nearest_image_distance(lattice, d);
                want -= qi * double(s.charge[first - 1 + js]) * std::erf(kappa * r) / r;
              }
            }
            const double got = ermod_real_self_energy(pos0, s.ismax, &s.charge[first - 1]);
            const bool ok = std::isfinite(got) && std::fabs(got - want) < (dbl ? 1e-12 : 2e-5);
            if (!ok) ++nfail;
            std::printf("self      %-12s insertion %d  E=%.6f  diff=%.3e  %s\n", geometry_name[geom], cnt, want,
                        std::fabs(got - want), ok ? "ok" : "FAIL");
          }
        }
      }
    }

    // a cutoff longer than half of a cell edge must be reported
    {
      const std::vector<R> cell_r = {26, 0, 0, 0, 29, 0, 0, 0, 31};
      int n_rotated = -1, n_wrapped = -1;
      const int status = ermod_real_prepare(1, s.numatm_ext, s.pos.data(), cell_r.data(), R(13.5), R(lw), R(14.0),
                                            R(kappa), 0, &n_rotated, &n_wrapped);
      if (status != 1) ++nfail;
      std::printf("prepare with too long a cutoff: status %d  %s\n", status, status == 1 ? "ok" : "FAIL");
    }
    std::printf("real=%zu bytes\n", sizeof(R));
  }
  ermod_kokkos_finalize();  // releases the real-space object first
  if (nfail)
    std::printf("FAILED (%d cases)\n", nfail);
  else
    std::printf("ALL OK\n");
  return nfail;
}
