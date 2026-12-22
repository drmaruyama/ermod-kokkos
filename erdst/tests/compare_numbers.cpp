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

// Compares two text files number by number, for the tests that run
// the whole program: results agree across compilers, FFT libraries
// and Kokkos backends only up to rounding.
//   compare_numbers <file> <reference> <relative tolerance> <absolute tolerance>
// The files must have the same lines and the same words on each; two
// words that are both numbers may differ by
//   absolute + relative * max(|a|, |b|),
// other words must be the same. Returns 0 if they agree, 1 if not
// (the first difference is printed), 2 if a file cannot be read.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool number(const std::string& word, double& value) {
  if (word.empty()) return false;
  char* end = nullptr;
  value = std::strtod(word.c_str(), &end);
  return end != word.c_str() && *end == '\0' && std::isfinite(value);
}

bool lines_of(const char* name, std::vector<std::string>& lines) {
  std::ifstream in(name);
  if (!in) return false;
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: compare_numbers <file> <reference> <relative> <absolute>\n");
    return 2;
  }
  const double rtol = std::atof(argv[3]), atol = std::atof(argv[4]);
  std::vector<std::string> a, b;
  if (!lines_of(argv[1], a) || !lines_of(argv[2], b)) {
    std::fprintf(stderr, "compare_numbers: cannot read %s or %s\n", argv[1], argv[2]);
    return 2;
  }
  if (a.size() != b.size()) {
    std::printf("%s: %zu lines, reference %zu\n", argv[1], a.size(), b.size());
    return 1;
  }
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::istringstream sa(a[i]), sb(b[i]);
    std::string wa, wb;
    for (;;) {
      const bool ha = static_cast<bool>(sa >> wa), hb = static_cast<bool>(sb >> wb);
      if (!ha && !hb) break;
      double xa = 0, xb = 0;
      bool same = (ha && hb);
      if (same) {
        if (number(wa, xa) && number(wb, xb)) {
          const double scale = std::max(std::fabs(xa), std::fabs(xb));
          same = std::fabs(xa - xb) <= atol + rtol * scale;
          if (std::fabs(xa - xb) > atol && scale > 0) worst = std::max(worst, std::fabs(xa - xb) / scale);
        } else {
          same = (wa == wb);
        }
      }
      if (!same) {
        std::printf("%s, line %zu:\n  here      : %s\n  reference : %s\n", argv[1], i + 1, a[i].c_str(), b[i].c_str());
        return 1;
      }
    }
  }
  std::printf("%s: agrees with the reference (largest relative difference beyond the absolute tolerance: %.1e)\n", argv[1], worst);
  return 0;
}
