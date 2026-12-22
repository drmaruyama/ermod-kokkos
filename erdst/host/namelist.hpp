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

// Reader for Fortran namelist input, as far as ERmod uses it
// (parameters_er): the group "&name ... /" may stand anywhere in the
// file, among other groups; inside it
//
//   name = value [, value ...]      scalars and whole arrays
//   name(i) = value                 one element (1-based)
//   name(i:j) = value, ...          a section
//   r*value                         the value r times;  "r*" skips r elements
//   , ,                             an empty item leaves its element as it is
//   ! ...                           comment to the end of the line
//
// Names and logical values are case-insensitive. Integers, reals (with
// e or d exponent), logicals (.true. / .false., t / f, with or without
// the dots) and character strings in '...' or "..." are understood.
// Not supported: complex values, derived types, strides, and array
// subscripts of rank above one.

#ifndef ERMOD_HOST_NAMELIST_HPP
#define ERMOD_HOST_NAMELIST_HPP

#include <stdexcept>
#include <string>
#include <vector>

namespace ermod {

// Input that the reader cannot accept; what() names the line.
struct NamelistError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Namelist {
 public:
  explicit Namelist(std::string group);

  // Variables of the group. n is the number of elements (1: scalar).
  void add(const char* name, int* p, int n = 1);
  void add(const char* name, float* p, int n = 1);
  void add(const char* name, double* p, int n = 1);
  // logical, stored as 0 / 1
  void add_logical(const char* name, int* p, int n = 1);
  // character(len): blank padded, not terminated
  void add_string(const char* name, char* p, int len);

  // Assigns what the first group of this name in text sets; variables
  // that the group does not mention keep their values. Returns false
  // if text has no such group. Throws NamelistError.
  bool read(const std::string& text) const;

 private:
  enum class Type { integer, real4, real8, logical, string };
  struct Variable {
    std::string name;
    Type type;
    void* p;
    int n;    // elements
    int len;  // characters per element (strings)
  };
  void add(const char* name, Type type, void* p, int n, int len);
  const Variable* find(const std::string& lower_name) const;

  std::string group_;
  std::vector<Variable> variables_;
};

}  // namespace ermod

#endif  // ERMOD_HOST_NAMELIST_HPP
