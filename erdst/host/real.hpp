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

// Working precision of erdst, for host code and kernels alike.

#ifndef ERMOD_HOST_REAL_HPP
#define ERMOD_HOST_REAL_HPP

namespace ermod {

// The "wp" of ERmod. Set by the CMake option ERMOD_ENABLE_DOUBLE
// through the macro ERMOD_DOUBLE_PRECISION. (Not the macro DP of the
// Fortran sources: Kokkos' own headers use DP as a template parameter
// name and stop compiling when it is defined as a macro.)
#ifdef ERMOD_DOUBLE_PRECISION
using real_t = double;
#else
using real_t = float;
#endif

}  // namespace ermod

#endif  // ERMOD_HOST_REAL_HPP
