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

// Writes a small trajectory in DCD format for the tests that run the
// whole program: molecules on a coarse grid in a box of 30 Angstrom,
// moving a little from frame to frame.
//   make_trajectory <soln|refs|solute> <file> <frames> <seed>
// soln   : 2 four-site solutes and 5 waters   (tests/data/mesh_soln)
// refs   : 3 waters, 2 ions and a two-site molecule (tests/data/mesh_refs)
// solute : the four-site solute alone (structures of a flexible solute)

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using Point = std::array<double, 3>;

void record(std::FILE* f, const void* data, const std::int32_t bytes) {
  std::fwrite(&bytes, 4, 1, f);
  std::fwrite(data, 1, static_cast<std::size_t>(bytes), f);
  std::fwrite(&bytes, 4, 1, f);
}

Point turned(const Point& p, const double a, const double b) {
  const double x = p[0] * std::cos(a) - p[1] * std::sin(a);
  double y = p[0] * std::sin(a) + p[1] * std::cos(a);
  const double z = y * std::sin(b) + p[2] * std::cos(b);
  y = y * std::cos(b) - p[2] * std::sin(b);
  return {x, y, z};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: make_trajectory <soln|refs|solute> <file> <frames> <seed>\n");
    return 2;
  }
  const std::string kind = argv[1];
  const int nframe = std::atoi(argv[3]);
  std::mt19937 rng(static_cast<unsigned>(std::atoi(argv[4])));
  auto uniform = [&rng](const double lo, const double hi) {
    return lo + (hi - lo) * (static_cast<double>(rng() >> 8) / 16777216.0);
  };

  const std::vector<Point> water = {{0, 0, 0}, {0.9572, 0, 0}, {-0.24, 0.9266, 0}};
  const std::vector<Point> solute = {{0, 0, 0}, {0.629, 0.629, 0.629}, {-0.629, -0.629, 0.629}, {1.2, -1.0, -0.5}};
  const std::vector<Point> ion = {{0, 0, 0}};
  const std::vector<Point> pair = {{0, 0, 0}, {1.8, 0, 0}};
  std::vector<const std::vector<Point>*> mols;
  if (kind == "soln") {
    mols = {&solute, &solute, &water, &water, &water, &water, &water};
  } else if (kind == "refs") {
    mols = {&water, &water, &water, &ion, &ion, &pair};
  } else if (kind == "solute") {
    mols = {&solute};
  } else {
    return 2;
  }

  // grid points in a shuffled order
  std::vector<Point> grid;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) grid.push_back({7.5 * (i + 0.5), 7.5 * (j + 0.5), 7.5 * (k + 0.5)});
  for (std::size_t i = grid.size() - 1; i > 0; --i) std::swap(grid[i], grid[rng() % (i + 1)]);
  std::vector<Point> centre(grid.begin(), grid.begin() + static_cast<std::ptrdiff_t>(mols.size()));
  std::vector<std::array<double, 2>> angle(mols.size());
  for (auto& a : angle) a = {uniform(0, 6.28), uniform(0, 6.28)};

  int natom = 0;
  for (const auto* m : mols) natom += static_cast<int>(m->size());

  std::FILE* f = std::fopen(argv[2], "wb");
  if (!f) return 1;
  {
    char header[84];
    std::memset(header, 0, sizeof(header));
    std::memcpy(header, "CORD", 4);
    std::int32_t ic[20] = {};
    ic[0] = nframe;
    ic[2] = 1;
    ic[3] = nframe;
    ic[10] = 1;   // with the unit cell
    ic[19] = 24;  // CHARMM version
    std::memcpy(header + 4, ic, 36);
    const float delta = 1.0f;
    std::memcpy(header + 40, &delta, 4);
    std::memcpy(header + 44, ic + 10, 40);
    record(f, header, 84);
    char title[84];
    std::memset(title, ' ', sizeof(title));
    const std::int32_t ntitle = 1;
    std::memcpy(title, &ntitle, 4);
    std::memcpy(title + 4, "ermod test", 10);
    record(f, title, 84);
    const std::int32_t n = natom;
    record(f, &n, 4);
  }
  std::vector<float> x(natom), y(natom), z(natom);
  for (int frame = 0; frame < nframe; ++frame) {
    int at = 0;
    for (std::size_t m = 0; m < mols.size(); ++m) {
      for (int d = 0; d < 3; ++d) centre[m][d] += uniform(-0.25, 0.25);
      angle[m][0] += uniform(-0.3, 0.3);
      angle[m][1] += uniform(-0.3, 0.3);
      for (const Point& p : *mols[m]) {
        const Point q = turned(p, angle[m][0], angle[m][1]);
        x[at] = static_cast<float>(centre[m][0] + q[0]);
        y[at] = static_cast<float>(centre[m][1] + q[1]);
        z[at] = static_cast<float>(centre[m][2] + q[2]);
        ++at;
      }
    }
    // A, gamma, B, beta, alpha, C: a box that changes a little
    const double cell[6] = {30.0 + 0.05 * frame, 90.0, 30.0, 90.0, 90.0, 30.0 - 0.03 * frame};
    record(f, cell, 48);
    record(f, x.data(), 4 * natom);
    record(f, y.data(), 4 * natom);
    record(f, z.data(), 4 * natom);
  }
  std::fclose(f);
  return 0;
}
