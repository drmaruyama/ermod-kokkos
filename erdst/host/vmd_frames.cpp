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

#include "vmd_frames.hpp"

extern "C" {
// vmdfio.c, with the Fortran calling convention it was written for
void vmdfio_init_traj_(void);
void vmdfio_fini_traj_(void);
void vmdfio_open_traj_(void** handle, char* fname, int* fnamelen, int* status);
void vmdfio_read_traj_step_(void** handle, float* xout, float* box, int* natoms_aux, int* status);
void vmdfio_close_traj_(void** handle);
}

namespace ermod {

void vmd_plugins_load() { vmdfio_init_traj_(); }
void vmd_plugins_unload() { vmdfio_fini_traj_(); }

bool VmdFrames::open(const std::string& name) {
  close();
  std::string buffer = name;
  int length = static_cast<int>(buffer.size()), status = -1;
  vmdfio_open_traj_(&handle_, buffer.data(), &length, &status);
  if (status != 0) handle_ = nullptr;
  return status == 0;
}

void VmdFrames::close() {
  if (handle_) vmdfio_close_traj_(&handle_);
  handle_ = nullptr;
}

bool VmdFrames::read(int natom, float* crd, float* cell) {
  if (!handle_) return false;
  int status = -1;
  vmdfio_read_traj_step_(&handle_, crd, cell, &natom, &status);
  return status == 0;
}

}  // namespace ermod
