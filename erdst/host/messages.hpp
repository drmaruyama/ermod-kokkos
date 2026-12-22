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

// The messages with which the program stops or warns, by their short
// codes ("eng_min", "mbin", ...). C++ version of the texts of
// mpiproc::halt_with_error and mpiproc::warning.

#ifndef ERMOD_HOST_MESSAGES_HPP
#define ERMOD_HOST_MESSAGES_HPP

#include <string>

#include "ene_param.hpp"

namespace ermod {

// False if this library (the part of the program that runs on the
// host) is known to have been compiled without optimization; then the
// histograms and the set-up take several times as long as they should.
bool host_code_is_optimized();

// What is printed before the program stops with error "code": one or
// two lines, each ending with a newline.
std::string error_message(const std::string& code, const EneParam& p);

// What is printed for warning "code" (empty for an unknown code),
// followed, unless force_calculation is set, by the lines that say
// that the program aborts; stops says which.
std::string warning_message(const std::string& code, const EneParam& p, bool& stops);

}  // namespace ermod

#endif  // ERMOD_HOST_MESSAGES_HPP
