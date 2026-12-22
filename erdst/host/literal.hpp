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

// Literals as Fortran reads them.

#ifndef ERMOD_HOST_LITERAL_HPP
#define ERMOD_HOST_LITERAL_HPP

#include <type_traits>

#include "real.hpp"

// A literal of the working precision, as "1.0e-5_wp" in Fortran: the
// decimal number rounded once, to the precision in use.
#define ERMOD_WP(x) \
  (std::is_same_v<ermod::real_t, float> ? static_cast<ermod::real_t>(x##f) : static_cast<ermod::real_t>(x))

namespace ermod {

// A default-real literal used in an expression of the working
// precision, as "x = 1.0e-5" in Fortran: single precision first.
constexpr real_t from_single(const float x) { return static_cast<real_t>(x); }

}  // namespace ermod

#endif  // ERMOD_HOST_LITERAL_HPP
