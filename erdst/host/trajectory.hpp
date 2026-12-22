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

// Reading the configurations: the frames of the trajectory of the
// system (HISTORY) with their weights (SysWght) and the order of the
// particles (PermIndex), and the structures of a flexible solute
// (SltConf) with their weights (SltWght). C++ version of
// OUTname::OUTconfig, setconf::read_weight, the permutation of
// setconf::getconf_parallel and the reading part of ptinsrt::getsolute.
//
// Where the frames come from is behind the interface FrameSource: the
// program reads them through the VMD plugins (vmd_frames.hpp), the
// tests supply them from memory.

#ifndef ERMOD_HOST_TRAJECTORY_HPP
#define ERMOD_HOST_TRAJECTORY_HPP

#include <fstream>
#include <string>
#include <vector>

#include "ene_param.hpp"
#include "insertion.hpp"
#include "real.hpp"

namespace ermod {

// A file of frames, read one after the other.
class FrameSource {
 public:
  virtual ~FrameSource() = default;
  // false if the file cannot be opened
  virtual bool open(const std::string& name) = 0;
  virtual void close() = 0;
  // The next frame: crd (3, natom) and the cell vectors as the columns
  // of cell (3, 3), in single precision as the plugins deliver them.
  // false at the end of the file, or if the file has another number of
  // atoms; crd and cell are then undefined.
  virtual bool read(int natom, float* crd, float* cell) = 0;
};

enum class TrajStatus : int {
  ok = 0,
  open_failed = 1,           // the trajectory cannot be opened
  weight_open_failed = 2,    // the file of the weights cannot be opened
  unknown_insstructure = 4,
  ins_siz = 205,             // solute and reference structure differ in size
  zero_mass = 301,           // failures of the fit
  fit_not_converged = 302,
  set_trj = 501,             // no further frame in the trajectory
  weight_ill_formed = 502,   // no further weight, or not a weight
  set_pmt = 503,             // permutation file: see message
  reload_failed = 504        // SltConf has no frame even from its start
};

// A file with one weight per configuration: lines "number weight".
class WeightFile {
 public:
  bool open(const std::string& name);
  bool is_open() const { return in_.is_open(); }
  void close();
  void rewind();
  // the weight of the next line; false at the end or if malformed
  bool read(real_t& weight);

 private:
  std::ifstream in_;
};

// The order of the particles: the i-th atom of the trajectory is the
// permutation(i)-th atom of the program. Without the file the order
// is that of the trajectory.
class Permutation {
 public:
  // Reads lines "i permutation(i)" from the file, if it exists (found
  // says so); atoms that are not named stay where they are. set_pmt
  // with what is wrong in message if a number is out of 1..natom, a
  // line cannot be read, or an atom is the target of none or of
  // several.
  TrajStatus load(const std::string& name, int natom, bool& found, std::string& message);
  bool present() const { return !target_.empty(); }
  // pos (3, natom) as read to sitepos (3, at least natom)
  void apply(int natom, const real_t* pos, real_t* sitepos) const;

 private:
  std::vector<int> target_;  // 0-based
};

// The trajectory of the system.
class SystemReader {
 public:
  SystemReader(FrameSource& frames, const EneParam& p, std::string weight_file = "SysWght")
      : frames_(frames), p_(p), weight_file_(std::move(weight_file)) {}
  TrajStatus open(const std::string& name);
  void close();
  // The next configuration to analyse, which is every skpcnf-th of the
  // file: pos (3, natom), cell (3, 3) and its weight (1 without wgtsys).
  TrajStatus next(int natom, real_t* pos, real_t* cell, real_t& weight);

 private:
  FrameSource& frames_;
  const EneParam& p_;  // read when a configuration is asked for, not before
  std::string weight_file_;
  WeightFile weights_;
  std::vector<float> crd_;
};

// The structures of a flexible solute. Both files are read again from
// their start when they end.
class SoluteReader {
 public:
  SoluteReader(FrameSource& frames, const EneParam& p, const RefStructure& ref, std::string trajectory = "SltConf",
               std::string weight_file = "SltWght")
      : frames_(frames), p_(p), ref_(ref), trajectory_(std::move(trajectory)),
        weight_file_(std::move(weight_file)) {}
  TrajStatus open();
  void close();
  // The next structure, psite (3, nsite), and its weight (1 without
  // wgtins). With insstructure = RMSD, structures are passed over
  // until one is within lwstr..upstr of the reference.
  TrajStatus next(int nsite, real_t* psite, real_t& weight);

 private:
  FrameSource& frames_;
  const EneParam& p_;
  const RefStructure& ref_;
  std::string trajectory_, weight_file_;
  WeightFile weights_;
  std::vector<float> crd_;
};

}  // namespace ermod

#endif  // ERMOD_HOST_TRAJECTORY_HPP
