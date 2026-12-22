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

// Formatted output as Fortran writes it, for the output files of
// erdst: the edit descriptors Iw, Fw.d, Ew.d and Gw.d, right-justified
// character fields, list-directed integers, and the records of an
// unformatted sequential file. The files are read back by slvfe and by
// users' scripts, and are compared with those of the Fortran program,
// so the text is reproduced to the character (as gfortran writes it).

#ifndef ERMOD_HOST_FORTRAN_FORMAT_HPP
#define ERMOD_HOST_FORTRAN_FORMAT_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace ermod {
namespace fortran {

inline std::string right(const std::string& s, const int w) {
  if (static_cast<int>(s.size()) > w) return std::string(static_cast<std::size_t>(w), '*');
  return std::string(static_cast<std::size_t>(w) - s.size(), ' ') + s;
}

// Aw: a character value shorter than the field is right-justified; a
// longer one is cut at the right.
inline std::string A(const std::string& s, const int w) {
  if (static_cast<int>(s.size()) >= w) return s.substr(0, static_cast<std::size_t>(w));
  return std::string(static_cast<std::size_t>(w) - s.size(), ' ') + s;
}

// Iw
inline std::string I(const long long value, const int w) { return right(std::to_string(value), w); }

// "Infinity", "NaN" as Fortran writes them in a field of width w
inline bool non_finite(const double x, const int w, std::string& out) {
  if (std::isnan(x)) {
    out = right("NaN", w);
    return true;
  }
  if (std::isinf(x)) {
    const std::string full = x < 0 ? "-Infinity" : "Infinity";
    const std::string brief = x < 0 ? "-Inf" : "Inf";
    out = right(static_cast<int>(full.size()) <= w ? full : brief, w);
    return true;
  }
  return false;
}

// Fw.d
inline std::string F(const double x, const int w, const int d) {
  std::string out;
  if (non_finite(x, w, out)) return out;
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer), "%.*f", d, x);
  std::string s(buffer);
  if (d == 0) s.push_back('.');  // the point is always written
  // the zero before the point is optional: dropped when the field has
  // no room for it
  if (static_cast<int>(s.size()) > w) {
    const std::size_t zero = s.find("0.");
    if (zero != std::string::npos && (zero == 0 || s[zero - 1] == '-')) s.erase(zero, 1);
  }
  return right(s, w);
}

// Significant digits and decimal exponent of x rounded to d digits:
// x = 0.D1 D2 ... Dd * 10^exponent. Zero has exponent 0.
struct Decimal {
  bool negative;
  std::string digits;
  int exponent;
};

inline Decimal decimal_of(const double x, const int d) {
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer), "%.*e", d - 1, std::fabs(x));
  Decimal r;
  r.negative = std::signbit(x);
  const std::string s(buffer);
  const std::size_t e = s.find('e');
  for (std::size_t k = 0; k < e; ++k)
    if (s[k] != '.') r.digits.push_back(s[k]);
  r.exponent = (x == 0.0) ? 0 : std::atoi(s.c_str() + e + 1) + 1;
  return r;
}

// Ew.d: 0.dddE+ee, or 0.ddd+eee when the exponent needs three digits
inline std::string E(const double x, const int w, const int d) {
  std::string out;
  if (non_finite(x, w, out)) return out;
  const Decimal dec = decimal_of(x, d);
  char exponent[16];
  if (std::abs(dec.exponent) <= 99)
    std::snprintf(exponent, sizeof(exponent), "E%+03d", dec.exponent);
  else
    std::snprintf(exponent, sizeof(exponent), "%+04d", dec.exponent);
  std::string s = std::string(dec.negative ? "-" : "") + "0." + dec.digits + exponent;
  if (static_cast<int>(s.size()) > w) s.erase(s.find("0."), 1);  // optional zero
  return right(s, w);
}

// Gw.d: as Fw.d with the point placed by the magnitude and four blanks
// in place of the exponent, when the value rounded to d digits is at
// least 0.1 and below 10^d; as Ew.d otherwise.
inline std::string G(const double x, const int w, const int d) {
  std::string out;
  if (non_finite(x, w, out)) return out;
  const Decimal dec = decimal_of(x, d);
  // exponent of the leading digit: 0.1 <= value < 1 is -1 here
  const int lead = (x == 0.0) ? 0 : dec.exponent - 1;
  if (lead < -1 || lead > d - 1) return E(x, w, d);
  return F(x, w - 4, d - 1 - lead) + "    ";
}

// One integer of default kind in list-directed output.
inline std::string list_integer(const int value) { return right(std::to_string(value), 12); }

// A record of an unformatted sequential file: the data between two
// markers that hold its length, split into subrecords where it is
// longer than a marker can say.
inline bool write_unformatted_record(std::FILE* file, const void* data, const std::uint64_t bytes) {
  const std::uint64_t max_subrecord = 2147483639u;
  const char* p = static_cast<const char*>(data);
  std::uint64_t left = bytes;
  bool first = true;
  do {
    const std::uint64_t n = left < max_subrecord ? left : max_subrecord;
    const bool more = (left > n);
    // a negative marker in front says that the record goes on, one
    // behind that it began before
    const std::int32_t head = more ? -static_cast<std::int32_t>(n) : static_cast<std::int32_t>(n);
    const std::int32_t tail = first ? static_cast<std::int32_t>(n) : -static_cast<std::int32_t>(n);
    if (std::fwrite(&head, sizeof(head), 1, file) != 1) return false;
    if (n > 0 && std::fwrite(p, 1, n, file) != n) return false;
    if (std::fwrite(&tail, sizeof(tail), 1, file) != 1) return false;
    p += n;
    left -= n;
    first = false;
  } while (left > 0);
  return true;
}

}  // namespace fortran
}  // namespace ermod

#endif  // ERMOD_HOST_FORTRAN_FORMAT_HPP
