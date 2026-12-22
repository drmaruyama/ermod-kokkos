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

// Frames from the trajectory files, read through the VMD plugins
// (vmdfio.c). Part of the program only: the library of
// this directory and its tests do not depend on the plugins.

#ifndef ERMOD_HOST_VMD_FRAMES_HPP
#define ERMOD_HOST_VMD_FRAMES_HPP

#include <string>

#include "trajectory.hpp"

namespace ermod {

// Loads the plugins (from the directory of the environment variable
// ERMOD_PLUGINS, or the one they were installed to) before the first
// trajectory is opened, and unloads them after the last one is closed.
void vmd_plugins_load();
void vmd_plugins_unload();

class VmdFrames final : public FrameSource {
 public:
  // No closing in the destructor: the object may outlive the plugins,
  // and a file still open could not be closed through them any more.
  ~VmdFrames() override = default;
  bool open(const std::string& name) override;
  void close() override;
  bool read(int natom, float* crd, float* cell) override;

 private:
  void* handle_ = nullptr;
};

}  // namespace ermod

#endif  // ERMOD_HOST_VMD_FRAMES_HPP
