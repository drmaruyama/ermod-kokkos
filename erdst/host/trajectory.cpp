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

#include "trajectory.hpp"

#include "bestfit.hpp"
#include "fortran_format.hpp"
#include "listio.hpp"

namespace ermod {

namespace {

// a frame in single precision into the working precision
void convert(const int natom, const float* crd, const float* cell, real_t* pos, real_t* out_cell) {
  for (int q = 0; q < 3 * natom; ++q) pos[q] = static_cast<real_t>(crd[q]);
  if (out_cell)
    for (int q = 0; q < 9; ++q) out_cell[q] = static_cast<real_t>(cell[q]);
}

}  // namespace

// ---------------------------------------------------------- WeightFile

bool WeightFile::open(const std::string& name) {
  in_.open(name);
  return in_.is_open();
}

void WeightFile::close() {
  if (in_.is_open()) in_.close();
  in_.clear();
}

void WeightFile::rewind() {
  in_.clear();
  in_.seekg(0);
}

bool WeightFile::read(real_t& weight) {
  ListRead r(in_);
  int number = 0;
  real_t value = 0;
  r >> number >> value;
  if (!r.ok()) return false;
  weight = value;
  return true;
}

// --------------------------------------------------------- Permutation

TrajStatus Permutation::load(const std::string& name, const int natom, bool& found, std::string& message) {
  target_.clear();
  message.clear();
  std::ifstream in(name);
  found = in.is_open();
  if (!found) return TrajStatus::ok;

  std::vector<int> target(natom);
  for (int i = 0; i < natom; ++i) target[i] = i;
  for (;;) {
    ListRead r(in);
    int i = 0, j = 0;
    r >> i >> j;
    if (!r.ok()) {
      if (r.at_end()) break;
      return TrajStatus::set_pmt;  // not two numbers
    }
    if (i < 1 || i > natom) {
      message = " Incorrect range of particle number at " + fortran::list_integer(i);
      return TrajStatus::set_pmt;
    }
    if (j < 1 || j > natom) {
      message = fortran::list_integer(i) + " -th permutation points to " + fortran::list_integer(j);
      return TrajStatus::set_pmt;
    }
    target[i - 1] = j - 1;
  }
  // each particle appears once and only once
  std::vector<int> count(natom, 0);
  for (int i = 0; i < natom; ++i) ++count[target[i]];
  for (int i = 0; i < natom; ++i)
    if (count[i] != 1) {
      if (!message.empty()) message += "\n";
      message += " Atom " + fortran::list_integer(i + 1) + " has " + fortran::list_integer(count[i]) + " entries";
    }
  if (!message.empty()) return TrajStatus::set_pmt;
  target_ = std::move(target);
  return TrajStatus::ok;
}

void Permutation::apply(const int natom, const real_t* pos, real_t* sitepos) const {
  if (target_.empty()) {
    for (int q = 0; q < 3 * natom; ++q) sitepos[q] = pos[q];
    return;
  }
  for (int i = 0; i < natom; ++i)
    for (int m = 0; m < 3; ++m) sitepos[3 * target_[i] + m] = pos[3 * i + m];
}

// -------------------------------------------------------- SystemReader

TrajStatus SystemReader::open(const std::string& name) {
  return frames_.open(name) ? TrajStatus::ok : TrajStatus::open_failed;
}

void SystemReader::close() {
  frames_.close();
  weights_.close();
}

TrajStatus SystemReader::next(const int natom, real_t* pos, real_t* cell, real_t& weight) {
  crd_.resize(static_cast<std::size_t>(3) * natom);
  float box[9];
  const bool weighted_ = (p_.wgtsys == YES);
  for (int skip = 0; skip < p_.skpcnf; ++skip) {
    if (!frames_.read(natom, crd_.data(), box)) return TrajStatus::set_trj;
    // a weight belongs to every frame of the file, analysed or not
    if (!weighted_) {
      weight = 1;
    } else {
      if (!weights_.is_open() && !weights_.open(weight_file_)) return TrajStatus::weight_open_failed;
      if (!weights_.read(weight)) return TrajStatus::weight_ill_formed;
    }
  }
  convert(natom, crd_.data(), box, pos, cell);
  return TrajStatus::ok;
}

// -------------------------------------------------------- SoluteReader

TrajStatus SoluteReader::open() {
  if (!frames_.open(trajectory_)) return TrajStatus::open_failed;
  if (p_.wgtins == YES && !weights_.open(weight_file_)) return TrajStatus::weight_open_failed;
  return TrajStatus::ok;
}

void SoluteReader::close() {
  frames_.close();
  weights_.close();
}

TrajStatus SoluteReader::next(const int nsite, real_t* psite, real_t& weight) {
  crd_.resize(static_cast<std::size_t>(3) * nsite);
  float box[9];
  for (;;) {
    if (!frames_.read(nsite, crd_.data(), box)) {
      // wrap around
      frames_.close();
      if (!frames_.open(trajectory_)) return TrajStatus::open_failed;
      if (!frames_.read(nsite, crd_.data(), box)) return TrajStatus::reload_failed;
    }
    convert(nsite, crd_.data(), box, psite, nullptr);

    if (p_.wgtins == YES) {
      if (!weights_.read(weight)) {
        // wrap around
        weights_.rewind();
        if (!weights_.read(weight)) return TrajStatus::weight_ill_formed;
      }
    } else {
      weight = 1;
    }

    switch (p_.insstructure) {
      case INSSTR_NOREJECT:
        return TrajStatus::ok;
      case INSSTR_RMSD: {
        // rejection of the structures away from the reference
        if (nsite != ref_.slt_natom) return TrajStatus::ins_siz;
        real_t rmsd = 0;
        try {
          rmsd = rmsd_bestfit(ref_.slt_natom, ref_.slt_crd.data(), psite, ref_.slt_weight.data());
        } catch (const ZeroMassError&) {
          return TrajStatus::zero_mass;
        } catch (const FitConvergenceError&) {
          return TrajStatus::fit_not_converged;
        }
        if (p_.lwstr <= rmsd && rmsd <= p_.upstr) return TrajStatus::ok;
        break;
      }
      default:
        return TrajStatus::unknown_insstructure;
    }
  }
}

}  // namespace ermod
