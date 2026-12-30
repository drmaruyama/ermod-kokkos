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

// erdst: the main program. It follows the Fortran program of ERmod it
// was written from (enganal.F90 with setconf.F90, engproc.F90,
// insertion.F90, realcal.F90, recpcal.F90 and mpiproc.F90; the comments
// name the routines), in the same order and with the same arithmetic,
// on the parts of this directory: host/ (settings, system, energy
// coordinate, insertion, accumulation, files), kokkos/ (the kernels)
// and parallel/ (the processes).
//
// The arrays live on the host and have copies on the device that are
// kept by kokkos/device_data.cpp.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "accumulate.hpp"
#include "constants.hpp"
#include "fortran_format.hpp"
#include "energy_mesh.hpp"
#include "ene_param.hpp"
#include "insertion.hpp"
#include "messages.hpp"
#include "output.hpp"
#include "parallel.hpp"
#include "topology.hpp"
#include "trajectory.hpp"
#include "vmd_frames.hpp"

#ifndef ERMOD_VERSION
#define ERMOD_VERSION ""
#endif

using ermod::real_t;
namespace par = ermod::par;

extern "C" {
// the kernels and the device copies of the arrays (kokkos/)
void ermod_kokkos_initialize(int device_id, int verbose);
void ermod_kokkos_finalize();
int ermod_kokkos_selftest();
int ermod_kokkos_real_size();
void ermod_dev_create(void* host, std::int64_t bytes);
void ermod_dev_to_device(void* host);
void ermod_dev_to_host(void* host);
void* ermod_dev_ptr(void* host);
void ermod_uvengy_clear(int slvmax, int maxdst, real_t* uvengy);
int ermod_many_thread_paths();
void ermod_energy_bins(int soln, int regular, int numslv, int ermax, int region_stride, const double* uvcrd,
                       const int* uvmax, const int* uvsoft, const int* region_idx, const int* region_pecore,
                       const int* species, int maxdst, int slvmax, const real_t* uvengy, int* bins);
void ermod_ecorr_clear(int ermax, double* ecorr);
void ermod_ecorr_multiply(int ermax, double factor, double* ecorr);
void ermod_ecorr_divide(int ermax, double divisor, double* ecorr);
void ermod_energy_counts(int regular, int numslv, int ermax, int region_stride, const double* uvcrd,
                         const int* uvmax, const int* uvsoft, const int* region_idx, const int* region_pecore,
                         const int* species, int maxdst, int slvmax, const ermod::real_t* uvengy, int* counts,
                         int* open_host, int capacity, int* nopen);
void ermod_ecorr_update(int ermax, int nconf, const double* weight, const int* first, const int* bin,
                        const int* count, double* ecorr);
void ermod_residual_ene_soln(int maxdst, int slvmax, int nummol, real_t screen, real_t volume, const int* sltlist,
                             const int* tagpt, const real_t* mol_charge, real_t* uvengy);
void ermod_residual_ene_refs(int tagslt, int maxdst, int slvmax, int nummol, real_t screen, real_t volume,
                             const real_t* mol_charge, real_t* uvengy);
int ermod_real_prepare(int boxshp, int natom, const real_t* sitepos, const real_t* cell, real_t elecut, real_t lwljcut,
                       real_t upljcut, real_t screen, int ljswitch, int* n_rotated, int* n_wrapped);
void ermod_real_energy_soln(int maxdst, int slvmax, int ismax, int nummol, int numatm, int ljtype_max,
                            const int* sltlist_dev, const int* tagpt_dev, const int* mol_begin_index_dev,
                            const int* numsite_dev, const int* ljtype_dev, const real_t* charge_dev,
                            const real_t* ljene_mat_dev, const real_t* ljlensq_mat_dev, real_t* uvengy_dev);
void ermod_real_energy_refs(int bare, int tagslt, int maxdst, int slvmax, int ismax, int nummol, int numatm,
                            int ljtype_max, const int* mol_begin_index_dev, const int* numsite_dev,
                            const int* ljtype_dev, const real_t* charge_dev, const real_t* ljene_mat_dev,
                            const real_t* ljlensq_mat_dev, real_t* uvengy_dev);
void ermod_real_energy_bare(int tagslt, int cnt, int slvmax, int ismax, int nummol, int numatm, int ljtype_max,
                            const int* tagpt_dev, const int* mol_begin_index_dev, const int* numsite_dev,
                            const int* ljtype_dev, const real_t* charge_dev, const real_t* ljene_mat_dev,
                            const real_t* ljlensq_mat_dev, real_t* uvengy_dev);
real_t ermod_real_self_energy(int first_site, int nsite, const real_t* charge);
int ermod_recp_init(int order, int ms1, int ms2, int ms3, int nslot, int nummol, int slvmax, const int* tagpt,
                    const int* numsite);
void ermod_recp_spline_greenfunc(const real_t* invcl, real_t volume, real_t screen);
int ermod_recp_pppm_greenfunc(const real_t* invcl, const real_t* cell, real_t volume, real_t screen);
int ermod_recp_prepare_solvent(int slvmax, const int* tagpt, const int* numsite, const int* mol_begin_index,
                               const real_t* sitepos, const real_t* invcl);
void ermod_recp_prepare_solute_soln(int maxdst, const int* sltlist, const int* numsite, const int* mol_begin_index,
                                    const real_t* sitepos, const real_t* invcl, int numatm,
                                    const int* mol_begin_index_dev, const real_t* charge_dev);
void ermod_recp_prepare_solute_refs(int tagslt, int maxdst, const int* numsite, const int* mol_begin_index,
                                    const real_t* sitepos, const real_t* invcl, int numatm,
                                    const int* mol_begin_index_dev, const real_t* charge_dev);
real_t ermod_recp_self_energy(int cnt);
int ermod_recp_energy_soln(int maxdst, int slvmax, int numatm, const int* tagpt, const int* sltlist_dev,
                           const int* tagpt_dev, const int* mol_begin_index_dev, const int* numsite_dev,
                           const real_t* charge_dev, real_t* uvengy_dev);
int ermod_recp_energy_refs(int maxdst, int slvmax, int numatm, const int* mol_begin_index_dev,
                           const int* numsite_dev, const real_t* charge_dev, real_t* uvengy_dev);
}

namespace {

using namespace ermod;  // the constants of the settings

constexpr int tag_cell = 11, tag_coord = 12, tag_weight = 13, tag_sltcrd = 22, tag_sltwgt = 23;

// ---------------------------------------------------- ways to stop

// the settings of the run, for the messages
const EneParam* run_settings = nullptr;
const EneParam& settings_for_messages() {
  static const EneParam none{};
  return run_settings ? *run_settings : none;
}

// Ends the run at once, on every process. Nothing is torn down in
// order (Kokkos is still running), so the objects of the program are
// not destroyed either: only the output is flushed.
[[noreturn]] void quit() {
  std::fflush(nullptr);
  if (par::size() > 1) par::abort();
  std::_Exit(1);
}

// The program cannot go on: what a Fortran "stop 'text'" did.
[[noreturn]] void stop(const char* text) {
  std::fflush(stdout);
  std::fprintf(stderr, "%s\n", text);
  quit();
}

// mpiproc::halt_with_error
[[noreturn]] void halt(const char* code) {
  std::fputs(error_message(code, settings_for_messages()).c_str(), stdout);
  quit();
}

// mpiproc::warning: the run goes on only with force_calculation
void warning(const char* code) {
  bool stops = true;
  std::fputs(warning_message(code, settings_for_messages(), stops).c_str(), stdout);
  std::fflush(stdout);
  if (stops) quit();
}

[[noreturn]] void jacobi_failure() {
  std::printf(" error on Jacobi routine\n info =          -1\n");
  stop("");
}

// ------------------------------------------------------ time taken

// Where the time of a run goes. One phase is current at any moment;
// the kernels have finished when their call returns (they end with a
// fence), so that the wall clock is right for a GPU as well.
class Stopwatch {
 public:
  enum Phase {
    startup,     // Kokkos: start of the device, test kernel
    setup,       // settings, system, energy coordinate, reference structure
    read,        // configurations: reading and dealing out to the processes
    insertion,   // placing the solute (and reading its structures)
    region,      // is the solute inside the region of the analysis?
    real,        // real space: coordinates in the normal system, pair energies
    recp_grid,   // reciprocal space: Green function, charge grid of the solvent
    recp_solute, // reciprocal space: potential of every solute copy (charge grid, FFT, Green function, FFT)
    recp,        // reciprocal space: energies with the solvent molecules (interpolation of that potential)
    self,        // self-energy of the solute
    copy,        // energies from the device to the host
    accumulate,  // into the histograms
    correlation, // into the correlation matrix
    output,      // sums over the processes, averages, files
    other,
    nphase
  };
  static const char* name(const int phase) {
    static const char* const names[nphase] = {
        "start of Kokkos",
        "set-up",
        "reading the configurations",
        "insertion of the solute",
        "region of the solute",
        "real space",
        "reciprocal space: solvent grid",
        "reciprocal space: solute grids",
        "reciprocal space: energies",
        "self-energy of the solute",
        "energies to the host",
        "accumulation",
        "correlation matrix",
        "averages and output",
        "other"};
    return names[phase];
  }

  Stopwatch() : start_(clock::now()), since_(start_) {}
  // from now on the time counts for this phase
  void to(const Phase phase) {
    const clock::time_point now = clock::now();
    seconds_[current_] += std::chrono::duration<double>(now - since_).count();
    since_ = now;
    current_ = phase;
  }
  // seconds per phase so far; the last element is the total
  void seconds(double* out) {
    to(current_);
    double total = 0;
    for (int i = 0; i < nphase; ++i) {
      out[i] = seconds_[i];
      total += seconds_[i];
    }
    out[nphase] = total;
  }

 private:
  using clock = std::chrono::steady_clock;
  clock::time_point start_, since_;
  Phase current_ = other;
  double seconds_[nphase] = {};
};

// ------------------------------------------------- device copies

template <class T>
void dev_create(std::vector<T>& v) {
  ermod_dev_create(v.data(), static_cast<std::int64_t>(sizeof(T)) * static_cast<std::int64_t>(v.size()));
}
template <class T>
void dev_to_device(std::vector<T>& v) {
  ermod_dev_to_device(v.data());
}
template <class T>
void dev_to_host(std::vector<T>& v) {
  ermod_dev_to_host(v.data());
}
template <class T>
T* dev(std::vector<T>& v) {
  return static_cast<T*>(ermod_dev_ptr(v.data()));
}

// ============================================================ the run

// Reading ahead: a second thread reads the configurations of the
// trajectory, in their order, while the first one works on those read
// before. Reading and unpacking a configuration is work of the host
// alone (0.8 ms for 30000 atoms of an XTC file), during which a device
// would wait; with this it does not.
//
// The thread reads the given number of configurations, or up to the
// first one that cannot be read, and holds at most "capacity" of them
// at a time. What the first thread takes out is what a call of
// SystemReader::next at that place would have given, the status
// included: the results are the same.
//
// While it reads, the thread holds the mutex "files": whoever reads
// another trajectory through the plugins meanwhile takes it too.
class ReadAhead {
 public:
  struct Frame {
    std::vector<real_t> pos;
    real_t cell[9] = {};
    real_t weight = 0;
    int status = 0;
  };

  ~ReadAhead() { finish(); }
  bool running() const { return started_; }

  void start(SystemReader& reader, std::mutex& files, const int natom, const long total, const int capacity) {
    if (started_) return;
    started_ = true;
    capacity_ = static_cast<std::size_t>(capacity > 1 ? capacity : 1);
    thread_ = std::thread([this, &reader, &files, natom, total] {
      for (long n = 0; n < total; ++n) {
        Frame f;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!spare_.empty()) {
            f.pos.swap(spare_.back());
            spare_.pop_back();
          }
        }
        f.pos.resize(static_cast<std::size_t>(3) * natom);
        {
          std::lock_guard<std::mutex> lock(files);
          const auto t0 = std::chrono::steady_clock::now();
          f.status = static_cast<int>(reader.next(natom, f.pos.data(), f.cell, f.weight));
          const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          std::lock_guard<std::mutex> lock2(mutex_);
          seconds_ += dt;
        }
        const bool last = (f.status != 0);
        {
          std::unique_lock<std::mutex> lock(mutex_);
          room_.wait(lock, [this] { return queue_.size() < capacity_ || stop_; });
          if (stop_) break;
          queue_.push_back(std::move(f));
        }
        filled_.notify_one();
        if (last) break;
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
      }
      filled_.notify_all();
    });
  }

  // The next configuration; waits for it. used: an array the caller
  // has no use for any more, to be filled again (may be empty).
  // False if there is none left to come.
  bool next(Frame& out, std::vector<real_t>& used) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      filled_.wait(lock, [this] { return !queue_.empty() || done_; });
      if (queue_.empty()) return false;
      if (!used.empty()) spare_.push_back(std::move(used));
      used.clear();
      out = std::move(queue_.front());
      queue_.pop_front();
    }
    room_.notify_one();
    return true;
  }

  // The thread is told to stop and waited for.
  void finish() {
    if (!thread_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    room_.notify_all();
    thread_.join();
  }

  // seconds the thread has spent reading
  double seconds() {
    std::lock_guard<std::mutex> lock(mutex_);
    return seconds_;
  }

 private:
  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable filled_, room_;
  std::deque<Frame> queue_;
  std::vector<std::vector<real_t>> spare_;
  std::size_t capacity_ = 2;
  double seconds_ = 0;
  bool started_ = false, done_ = false, stop_ = false;
};

class Erdst {
 public:
  Erdst() { run_settings = &p_; }
  ~Erdst() { run_settings = nullptr; }
  void run();

 private:
  // set-up
  void setparam();
  void enginit();
  void load_reference();
  // a block of the trajectory
  void engclear();
  void engstore(int stnum);
  // a frame
  int getconf_parallel(int maxread);
  void engconst(int stnum);
  void get_uv_energy_soln();
  void get_uv_energy_refs(int stnum);
  void update_histogram(int cnt);
  void realcal_prepare();
  bool check_mol_configuration();
  // insertion of the solute
  void instslt_init();
  void instslt_proc(int cnt);
  void getsolute(int insml);
  int next_solute_structure(int stmax, real_t* psite, real_t& weight);
  void solute_structures_ahead(int stmax, int count);
  [[noreturn]] void solute_structure_failed(int got);

  bool pme() const { return p_.cltype == EL_PME || p_.cltype == EL_PPPM; }
  bool soln() const { return p_.slttype == SLT_SOLN; }

  // settings, system, reference structure, energy coordinate
  EneParam p_{};
  Topology t_;
  RefStructure ref_;
  EnergyMesh m_;

  // input: the trajectory of the system and the structures of a
  // flexible solute, the order of the particles
  VmdFrames history_frames_, solute_frames_;
  SystemReader system_{history_frames_, p_};
  SoluteReader solute_{solute_frames_, p_, ref_};
  Permutation permutation_;
  // Reading ahead (class ReadAhead), on process 0. By default where
  // the kernels run on a device with many threads, where a host
  // processor is free for it; not with one process per processor core
  // on the host. Environment variable ERMOD_READ_AHEAD: 1 or 0 asks
  // for it or against it.
  bool read_ahead_ = [] {
    const char* env = std::getenv("ERMOD_READ_AHEAD");
    if (env != nullptr && env[0] != '\0') return !(env[0] == '0' && env[1] == '\0');
    return ermod_many_thread_paths() != 0;
  }();
  long frames_total_ = 0;      // configurations the run takes from the trajectory
  std::mutex trajectory_files_;  // held while a trajectory is read through the plugins
  ReadAhead reader_;
  std::vector<real_t> frame_pos_, frame_read_;  // a configuration as read, kept between calls
  // flcuv.tt or progress.tt
  ProgressFile progress_;

  int myrank_ = 0, nprocs_ = 1, nactive_ = 1;

  // the configuration at hand
  std::vector<real_t> sitepos_;  // (3, numatm_ext)
  real_t cell_[9] = {}, invcl_[9] = {}, celllen_[3] = {}, volume_ = 0;
  real_t stat_weight_system_ = 0, stat_weight_solute_ = 0;

  // energies of the solutes of the frame
  int maxdst_ = 0, slvmax_ = 0, tagslt_ = 0;
  std::vector<int> tagpt_;          // (slvmax) molecules in the trajectory
  std::vector<real_t> uvengy0_;     // (maxdst) self-energy
  std::vector<real_t> uvengy_;      // (slvmax, maxdst) with each molecule
  // the bins of uvengy found on the device (0: not found there), when
  // the device has many threads; see ermod_energy_bins
  bool device_bins_ = false;
  std::vector<int> bins_;           // (slvmax, maxdst)
  std::vector<int> bin_species_;    // (slvmax) species of the molecule of every slot
  void find_bins();
  std::vector<char> skipcond_;      // (maxdst) solute outside the region
  std::vector<real_t> flceng_;      // (numslv, maxdst) with each species
  std::vector<int> flceng_stored_;  // (maxdst)
  bool frame_arrays_ready_ = false;
  bool pme_initialized_ = false;
  real_t prevcl_[9] = {};

  // histograms and sums
  std::vector<int> insdst_;
  // what the molecules of all the configurations of a frame give
  // (reference solvent; see ermod::molecule_sums)
  ermod::MoleculeSums molecule_sums_;
  bool use_molecule_sums_ = false;
  // reference solvent, bins from the device: the molecules in every
  // bin of every configuration, counted there, and the slots whose bin
  // the host has to find (ermod_energy_counts)
  std::vector<int> counts_;  // (ermax, maxdst)
  std::vector<int> open_;    // (slvmax * maxdst) at most
  int nopen_ = 0;
  bool counted_ = false;
  // Measurement, for developers: with the environment variable
  // ERMOD_ACC_TIMING set, where the time of the accumulation goes is
  // printed at the end of the run (rank 0).
  bool acc_timing_ = [] {
    const char* env = std::getenv("ERMOD_ACC_TIMING");
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
  }();
  // The same for "averages and output", with ERMOD_OUT_TIMING.
  bool out_timing_ = [] {
    const char* env = std::getenv("ERMOD_OUT_TIMING");
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
  }();
  enum OutStep { out_progress, out_reduce, out_divide, out_averages, out_text, out_corr_to_host, out_corr_write, out_nstep };
  double out_seconds_[out_nstep] = {0, 0, 0, 0, 0, 0, 0};
  double out_clock_ = 0;
  long out_blocks_ = 0;
  void out_start() {
    if (out_timing_) out_clock_ = acc_now();
  }
  void out_lap(const OutStep step) {
    if (!out_timing_) return;
    const double now = acc_now();
    out_seconds_[step] += now - out_clock_;
    out_clock_ = now;
  }
  enum AccStep { acc_bins, acc_bins_to_host, acc_molecules, acc_configurations, acc_nstep };
  double acc_seconds_[acc_nstep] = {0, 0, 0, 0};
  double acc_open_ = 0, acc_configurations_ = 0;  // slots left to the host, of how many configurations
  double acc_clock_ = 0;
  void acc_lap(const AccStep step) {
    if (!acc_timing_) return;
    const double now = acc_now();
    acc_seconds_[step] += now - acc_clock_;
    acc_clock_ = now;
  }
  void acc_start() {
    if (acc_timing_) acc_clock_ = acc_now();
  }
  static double acc_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  // correlation matrix: the occupied bins of the solute configurations
  // of the frame, added to ecorr in one go (ermod_ecorr_update)
  std::vector<double> corr_weight_;
  std::vector<int> corr_first_, corr_bin_, corr_count_;
  void correlation_clear();
  void correlation_flush();
  std::vector<double> edens_, eself_, ecorr_, avediv_;
  std::vector<real_t> slnuv_, aveuv_, minuv_, maxuv_;
  Totals totals_{0, 0, 0, 0, 0};
  bool warn_bin_firsttime_ = true;

  // insertion
  std::unique_ptr<Insertion> insertion_;
  bool insertion_ready_ = false;
  // structures of a flexible solute read before they are asked for
  // (solute_structures_ahead): coordinates, weights, and the first
  // that has not been handed out
  std::vector<real_t> solute_ahead_, solute_ahead_weight_;
  std::size_t solute_ahead_next_ = 0;
  int insml_ = 0;
  std::int64_t solute_hash_ = 0;
  real_t usreal_ = 0;
  bool permutation_ready_ = false;
  bool debug_ = (std::getenv("ERMOD_DEBUG") != nullptr);
  // the table of the time spent in each phase, at the end of the run:
  // only with the environment variable ERMOD_TIMING set (to anything
  // but 0)
  bool timing_ = [] {
    const char* env = std::getenv("ERMOD_TIMING");
    return env != nullptr && !(env[0] == '0' && env[1] == '\0');
  }();

  Stopwatch watch_;
  void report_times();
};

// -------------------------------------------------------------- set-up

// setconf::iniparam and setconf::setparam
void Erdst::setparam() {
  std::string message;
  const ParamStatus ps = load_ene_param("parameters_er", p_, message);
  switch (static_cast<int>(ps)) {
    case 0: break;
    case 1: stop("parameters_er file does not exist");
    case 2: stop("Unknown intprm");
    case 3: stop("Unknown slttype");
    case 4: stop("Unknown inscnd");
    case 5: stop("Unknown inscfg");
    case 6: stop("Unknown cltype");
    case 7: stop("Unknown ljformat");
    case 8: stop("Unknown ljswitch");
    case 9: stop("Unknown insposition");
    case 10: stop("Unknown insorigin");
    case 11: stop("Unknown insorient");
    case 12: stop("Unknown insstructure");
    case 13:
      std::fprintf(stderr, " parameters_er: %s\n", message.c_str());
      stop("parameters_er cannot be read");
    case 101: halt("set_ewa");
    case 102: halt("set_prs");
    case 103: halt("set_ins");
    case 104: halt("set_reg");
    case 105: halt("set_bug");
    case 106: halt("set_str");
    case 107: halt("set_slt");
    default: stop("Unknown failure in reading parameters_er");
  }

  const SetupStatus ss = build_topology(".", p_, t_, message);
  switch (static_cast<int>(ss)) {
    case 0: break;
    case 1:
      std::fprintf(stderr, " %s\n", message.c_str());
      stop("An input file is missing or cannot be read");
    case 2: stop("something is wrong in setconf::setparam, numatm");
    case 3: stop("Incorrect cmbrule");
    case 101: halt("set_num");
    case 102: halt("set_slt");
    case 103: halt("set_bug");
    case 104: halt("set_ins");
    default: stop("Unknown failure in setting up the system");
  }

  sitepos_.assign(static_cast<std::size_t>(3) * t_.numatm_ext, real_t(0));

  // the arrays that the kernels read
  dev_create(t_.moltype);
  dev_create(t_.numsite);
  dev_create(t_.sluvid);
  dev_create(t_.charge);
  dev_create(t_.ljtype);
  dev_create(t_.mol_begin_index);
  dev_create(t_.mol_charge);
  dev_create(t_.ljlensq_mat);
  dev_create(t_.ljene_mat);
  dev_to_device(t_.moltype);
  dev_to_device(t_.numsite);
  dev_to_device(t_.sluvid);
  dev_to_device(t_.charge);
  dev_to_device(t_.ljtype);
  dev_to_device(t_.mol_begin_index);
  dev_to_device(t_.mol_charge);
  dev_to_device(t_.ljlensq_mat);
  dev_to_device(t_.ljene_mat);
}

// engproc::enginit
void Erdst::enginit() {
  std::string message;
  const MeshStatus ms = build_energy_mesh(".", p_, t_, m_, message);
  switch (static_cast<int>(ms)) {
    case 0: break;
    case 1:
      std::fprintf(stderr, " %s\n", message.c_str());
      stop("parameters_er, EcdInfo or EcdMesh cannot be read");
    case 401: halt("eng_typ");
    case 402: halt("eng_num");
    case 403: halt("eng_ins");
    case 404: halt("eng_bug");
    case 405: halt("eng_per");
    case 406: halt("eng_eci");
    case 407: halt("eng_pcr");
    case 408: halt("eng_ecd");
    case 409: halt("eng_siz");
    case 410: halt("eng_ecm");
    case 411: halt("eng_emf");
    default: stop("Unknown failure in setting up the energy coordinate");
  }

  // the list of solute molecules is read by the kernels
  dev_create(m_.sltlist);
  dev_to_device(m_.sltlist);

  edens_.assign(m_.ermax, 0.0);
  eself_.assign(m_.esmax, 0.0);
  if (p_.corrcal == YES) {
    if (m_.ermax > p_.ermax_limit) warning("emax");
    ecorr_.assign(static_cast<std::size_t>(m_.ermax) * m_.ermax, 0.0);
    dev_create(ecorr_);
  }
  aveuv_.assign(static_cast<std::size_t>(p_.engdiv) * m_.numslv, real_t(0));
  slnuv_.assign(m_.numslv, real_t(0));
  avediv_.assign(static_cast<std::size_t>(p_.engdiv) * 2, 0.0);
  const real_t infty = std::numeric_limits<real_t>::max();  // essentially equal to infinity
  minuv_.assign(m_.numslv + 1, infty);
  maxuv_.assign(m_.numslv + 1, -infty);
  totals_.voffset = static_cast<double>(-infty);
  totals_.voffset_initialized = 0;

  engclear();

  // flcuv.tt for a solution, progress.tt for a reference solvent
  if (myrank_ == 0 && !progress_.open(".", p_)) stop("flcuv.tt or progress.tt cannot be created: it must not exist yet");
}

// ptinsrt::load_refstructure
void Erdst::load_reference() {
  std::string message;
  const InsertStatus st = load_refstructure("RefInfo", p_, t_, m_.sltlist[0], ref_, message);
  switch (static_cast<int>(st)) {
    case 0: break;
    case 1: stop("Unknown insorigin in set_solute_origin");
    case 2: stop("Unknown insposition in set_shift_com");
    case 3: stop("Unknown insorient in apply_orientation");
    case 4:
      std::fprintf(stderr, " %s\n", message.c_str());
      stop("RefInfo cannot be read");
    case 201: halt("ins_geo");
    case 202: halt("ins_bug");
    case 203: halt("ins_ref");
    case 204: halt("ins_str");
    case 301: halt("bst_zrw");
    case 302: jacobi_failure();
    default: stop("Unknown failure in the insertion of the solute");
  }
}

// ------------------------------------------ a block of the trajectory

// engproc::engclear
void Erdst::engclear() {
  if (p_.corrcal == YES) ermod_ecorr_clear(m_.ermax, dev(ecorr_));
  clear_block(p_, m_, edens_.data(), eself_.data(), slnuv_.data(), totals_);
}

// engproc::engstore
void Erdst::engstore(const int stnum) {
  const bool several = (par::size() > 1);
  out_start();
  ++out_blocks_;

  // one offset of the self-energy for all processes
  if (p_.wgtslf == YES && several) {
    const double voffset_local = totals_.voffset;
    totals_.voffset = par::allreduce_max(voffset_local);
    // scale histograms according to the maximum voffset
    const double scale = rescale_block(p_, m_, voffset_local, totals_.voffset_initialized != 0, totals_.voffset,
                                       edens_.data(), eself_.data(), slnuv_.data(), totals_.engnorm);
    if (p_.corrcal == YES) ermod_ecorr_multiply(m_.ermax, scale, dev(ecorr_));
  }

  // gather all information to process 0
  if (several) {
    par::reduce(&totals_.avslf, 1, par::Op::sum, 0);
    par::reduce(&totals_.engnorm, 1, par::Op::sum, 0);
    par::reduce(&totals_.engsmpl, 1, par::Op::sum, 0);
    if (p_.selfcal == YES) par::reduce(eself_.data(), m_.esmax, par::Op::sum, 0);
    if (soln()) par::reduce(slnuv_.data(), m_.numslv, par::Op::sum, 0);
    par::reduce(edens_.data(), m_.ermax, par::Op::sum, 0);
    if (p_.corrcal == YES) {
      dev_to_host(ecorr_);
      par::reduce(ecorr_.data(), m_.ermax * m_.ermax, par::Op::sum, 0);
      dev_to_device(ecorr_);
    }
  }

  // index for the division of the trajectory
  const int division = stnum / (t_.maxcnf / p_.skpcnf / p_.engdiv);
  if (division == p_.engdiv && several) {
    par::reduce(minuv_.data(), m_.numslv + 1, par::Op::min, 0);
    par::reduce(maxuv_.data(), m_.numslv + 1, par::Op::max, 0);
  }

  out_lap(out_reduce);
  if (myrank_ != 0) return;
  // data to be stored; only process 0 matters

  if (p_.corrcal == YES) ermod_ecorr_divide(m_.ermax, totals_.engnorm, dev(ecorr_));
  out_lap(out_divide);
  normalize_block(p_, m_, division, edens_.data(), eself_.data(), slnuv_.data(), aveuv_.data(), avediv_.data(),
                  totals_);
  out_lap(out_averages);

  // after the last block: aveuv.tt (solution only), weight_soln or
  // weight_refs, uvrange.tt
  if (division == p_.engdiv) {
    if (!write_summary(".", p_, m_, aveuv_.data(), avediv_.data(), minuv_.data(), maxuv_.data()))
      stop("aveuv.tt, weight_soln/weight_refs or uvrange.tt cannot be written");
  }
  // engsln.NN or engref.NN
  if (!write_energy_distribution(".", p_, m_, division, edens_.data())) stop("engsln/engref cannot be written");
  // slfeng.NN
  if (p_.selfcal == YES) {
    if (!write_self_distribution(".", p_, m_, division, eself_.data())) stop("slfeng cannot be written");
  }
  out_lap(out_text);
  // corsln.NN or corref.NN
  if (p_.corrcal == YES) {
    dev_to_host(ecorr_);
    out_lap(out_corr_to_host);
    if (!write_correlation(".", p_, m_, division, ecorr_.data())) stop("corsln/corref cannot be written");
    out_lap(out_corr_write);
  }
}

// ------------------------------------------------------------ a frame

// setconf::getconf_parallel: process 0 reads up to maxread
// configurations and deals them out, one per process. Returns how many.
int Erdst::getconf_parallel(const int maxread) {
  // sites of solvent and solute in the trajectory; no test particle
  int natom = 0;
  for (int i = 0; i < t_.nummol; ++i)
    if (t_.sluvid[i] == 0 || t_.sluvid[i] == 1) natom += t_.numsite[i];

  if (!permutation_ready_) {
    permutation_ready_ = true;
    // PermIndex, if there is one
    bool found = false;
    std::string message;
    const TrajStatus st = permutation_.load("PermIndex", natom, found, message);
    if (found && myrank_ == 0) std::printf(" Reading permutation information\n");
    if (!message.empty()) std::printf("%s\n", message.c_str());
    std::fflush(stdout);
    if (st != TrajStatus::ok) halt("set_pmt");
  }

  const int nread = std::min(nprocs_, maxread);
  if (myrank_ >= nread) return nread;

  std::vector<real_t>& pos = frame_pos_;
  pos.resize(static_cast<std::size_t>(3) * natom);
  real_t cell[9] = {}, weight[1] = {0};
  if (myrank_ == 0) {
    if (read_ahead_ && !reader_.running())
      reader_.start(system_, trajectory_files_, natom, frames_total_, 2 * nprocs_);
    // The structures of a flexible solute for the insertions into the
    // configurations taken below, read now: the thread that reads
    // ahead waits for room at this moment, and starts to read the next
    // configuration when the first is taken from it.
    if (read_ahead_ && insertion_ready_ && p_.slttype == SLT_REFS_FLEX)
      solute_structures_ahead(t_.numsite[insml_ - 1], maxdst_ * nread);
    std::vector<real_t>& readpos = frame_read_;
    real_t readcell[9] = {}, readweight[1] = {0};
    ReadAhead::Frame ahead;
    for (int iproc = 1; iproc <= nread; ++iproc) {
      // every skpcnf-th frame of HISTORY, with its weight
      int status = 501;
      if (read_ahead_) {
        if (reader_.next(ahead, readpos)) {
          status = ahead.status;
          readpos.swap(ahead.pos);
          for (int q = 0; q < 9; ++q) readcell[q] = ahead.cell[q];
          readweight[0] = ahead.weight;
        }
      } else {
        readpos.resize(static_cast<std::size_t>(3) * natom);
        status = static_cast<int>(system_.next(natom, readpos.data(), readcell, readweight[0]));
      }
      switch (status) {
        case 0: break;
        case 501: halt("set_trj");
        case 2: stop("SysWght cannot be opened");
        default:
          std::printf("  The weight file (SysWght) is ill formed or its length does not match with that of HISTORY\n");
          stop("");
      }
      if (iproc != 1) {  // send the data to the other process
        par::send(readpos.data(), 3 * natom, iproc - 1, tag_coord);
        par::send(readcell, 9, iproc - 1, tag_cell);
        par::send(readweight, 1, iproc - 1, tag_weight);
      } else {  // process 0 uses the data as read
        pos.swap(readpos);
        for (int q = 0; q < 9; ++q) cell[q] = readcell[q];
        weight[0] = readweight[0];
      }
    }
  } else {
    par::recv(pos.data(), 3 * natom, 0, tag_coord);
    par::recv(cell, 9, 0, tag_cell);
    par::recv(weight, 1, 0, tag_weight);
  }

  // into the order of the program
  permutation_.apply(natom, pos.data(), sitepos_.data());
  for (int q = 0; q < 9; ++q) cell_[q] = cell[q];
  stat_weight_system_ = weight[0];
  return nread;
}

// realcal::realcal_prepare
void Erdst::realcal_prepare() {
  int n_rotated = 0, n_wrapped = 0;
  const int ierr = ermod_real_prepare(p_.boxshp, t_.numatm_ext, sitepos_.data(), cell_, p_.elecut, p_.lwljcut,
                                      p_.upljcut, p_.screen, p_.ljswitch, &n_rotated, &n_wrapped);
  for (int i = 0; i < n_rotated; ++i) warning("cell");
  for (int i = 0; i < n_wrapped; ++i) warning("cel2");
  if (ierr != 0)
    stop("One of axis in periodic cell is too small. This is either the box is too small compared to the cell, "
         "or the periodic cell is too skewed.");
}

// engproc::check_mol_configuration
bool Erdst::check_mol_configuration() {
  bool out_of_range = false;
  const InsertStatus st =
      ermod::check_mol_configuration(p_, t_, ref_, tagslt_, sitepos_.data(), invcl_, celllen_, out_of_range);
  switch (static_cast<int>(st)) {
    case 0: break;
    case 2: stop("Unknown insposition in check_mol_configuration");
    case 4: stop("Unknown insstructure in check_mol_configuration");
    case 201: halt("eng_slb");
    case 301: halt("bst_zrw");
    case 302: jacobi_failure();
    default: halt("eng_bug");
  }
  return out_of_range;
}

// engproc::engconst
void Erdst::engconst(const int stnum) {
  if (!par::active_begin(nactive_)) stop("failed @ mpi_init_active_group");

  switch (check_sluvid(p_, t_)) {
    case AccumulateStatus::ok: break;
    case AccumulateStatus::eng_par: halt("eng_par");
    default: halt("eng_bug");
  }

  // for soln: maxdst is number of solute molecules
  // for refs: maxdst is number of insertions
  maxdst_ = soln() ? m_.numslt : p_.maxins;

  // the particles that exist in the trajectory (not a test particle)
  std::vector<int> tplst(t_.nummol);
  slvmax_ = physical_molecules(t_, tplst.data());
  if (!frame_arrays_ready_) {
    tagpt_.assign(slvmax_, 0);
    uvengy0_.assign(maxdst_, real_t(0));
    uvengy_.assign(static_cast<std::size_t>(slvmax_) * maxdst_, real_t(0));
    skipcond_.assign(maxdst_, 0);
    insdst_.assign(m_.ermax, 0);
    dev_create(tagpt_);
    dev_create(uvengy_);
    device_bins_ = (ermod_many_thread_paths() != 0);
    if (device_bins_) {
      bins_.assign(static_cast<std::size_t>(slvmax_) * maxdst_, 0);
      bin_species_.assign(slvmax_, 0);
      dev_create(bins_);
      if (!soln()) {
        counts_.assign(static_cast<std::size_t>(m_.ermax) * maxdst_, 0);
        open_.assign(static_cast<std::size_t>(slvmax_) * maxdst_, 0);
        dev_create(counts_);
      }
    }
    frame_arrays_ready_ = true;
  }
  for (int k = 0; k < slvmax_; ++k) tagpt_[k] = tplst[k];
  dev_to_device(tagpt_);

  flceng_stored_.assign(maxdst_, 0);
  flceng_.assign(static_cast<std::size_t>(m_.numslv) * maxdst_, real_t(0));

  if (myrank_ < nactive_) {
    // geometry of the cell; reciprocal space: grid and charges
    watch_.to(Stopwatch::recp_grid);
    cell_geometry(cell_, invcl_, celllen_, volume_);
    if (pme()) {
      if (!pme_initialized_) {
        const int nslot = soln() ? m_.numslt : p_.maxins;
        if (ermod_recp_init(p_.splodr, p_.ms1max, p_.ms2max, p_.ms3max, nslot, t_.nummol, slvmax_, tagpt_.data(),
                            t_.numsite.data()) != 0)
          stop("recpcal_init: unsupported spline order");
      }
      // the Green function is made again only when the cell differs
      bool cell_changed = false;
      for (int q = 0; q < 9; ++q) cell_changed = cell_changed || (prevcl_[q] != cell_[q]);
      if (!pme_initialized_ || cell_changed) {
        if (p_.cltype == EL_PME) {
          ermod_recp_spline_greenfunc(invcl_, volume_, p_.screen);
        } else {
          const int ierr = ermod_recp_pppm_greenfunc(invcl_, cell_, volume_, p_.screen);
          if (ierr == 1) stop("cannot set range of m vectors for the Green function correctly");
          if (ierr != 0) stop("interpolation order for PPPM must be even");
        }
      }
      for (int q = 0; q < 9; ++q) prevcl_[q] = cell_[q];
      pme_initialized_ = true;

      if (ermod_recp_prepare_solvent(slvmax_, tagpt_.data(), t_.numsite.data(), t_.mol_begin_index.data(),
                                     sitepos_.data(), invcl_) != 0)
        halt("rcp_cns");
    }

    watch_.to(Stopwatch::other);
    ermod_uvengy_clear(slvmax_, maxdst_, dev(uvengy_));
    if (soln()) {
      get_uv_energy_soln();
      watch_.to(Stopwatch::copy);
      dev_to_host(uvengy_);
      watch_.to(Stopwatch::accumulate);
      find_bins();
      correlation_clear();
      for (int cnt = 1; cnt <= maxdst_; ++cnt) {
        if (skipcond_[cnt - 1]) continue;
        // the solute molecule whose energies are added: it is the one
        // left out among the molecules it interacts with
        tagslt_ = m_.sltlist[cnt - 1];
        update_histogram(cnt);
      }
      acc_lap(acc_configurations);
    } else {
      get_uv_energy_refs(stnum);
      watch_.to(Stopwatch::copy);
      dev_to_host(uvengy_);
      watch_.to(Stopwatch::accumulate);
      find_bins();
      correlation_clear();
      // the molecules of all the configurations at once, several
      // configurations side by side
      // (where the bins come from a kernel; where the host has to
      // find them, that search is most of the work)
      use_molecule_sums_ =
          device_bins_ && ermod::molecule_sums(m_, slvmax_, tagpt_.data(), tagslt_, maxdst_, uvengy_.data(),
                                               bins_.data(), molecule_sums_, counted_ ? counts_.data() : nullptr,
                                               open_.data(), nopen_);
      acc_lap(acc_molecules);
      for (int cnt = 1; cnt <= maxdst_; ++cnt) update_histogram(cnt);
      use_molecule_sums_ = false;
      acc_lap(acc_configurations);
    }
    watch_.to(Stopwatch::correlation);
    correlation_flush();
    watch_.to(Stopwatch::output);
    out_start();

    if (soln()) {
      // flcuv.tt: the energies of every active process, on process 0
      const std::size_t na = static_cast<std::size_t>(nactive_);
      std::vector<int> stored_g(maxdst_ * na, 0);
      std::vector<real_t> flceng_g(flceng_.size() * na, real_t(0));
      par::gather_active(flceng_stored_.data(), maxdst_, stored_g.data());
      par::gather_active(flceng_.data(), m_.numslv * maxdst_, flceng_g.data());
      if (myrank_ == 0) {
        for (int irank = 1; irank <= nactive_; ++irank)
          for (int cnt = 1; cnt <= maxdst_; ++cnt)
            if (stored_g[(cnt - 1) + maxdst_ * static_cast<std::size_t>(irank - 1)] != 0)
              progress_.write_energies(maxdst_, cnt, (stnum + irank - 1) * p_.skpcnf, m_.numslv,
                                &flceng_g[static_cast<std::size_t>(m_.numslv) *
                                          ((cnt - 1) + maxdst_ * static_cast<std::size_t>(irank - 1))]);
      }
    } else if (myrank_ == 0) {
      // progress.tt
      std::vector<int> steps_done(nactive_);
      for (int irank = 1; irank <= nactive_; ++irank) steps_done[irank - 1] = (stnum + irank - 1) * p_.skpcnf;
      progress_.write_steps(nactive_, steps_done.data());
    }
    if (myrank_ == 0) progress_.flush();
    out_lap(out_progress);
  }

  par::active_end();
  watch_.to(Stopwatch::other);
}

// engproc::get_uv_energy_soln
void Erdst::get_uv_energy_soln() {
  for (auto& s : skipcond_) s = 0;
  const bool do_recp = pme() && !t_.solute_charge_is_zero;
  const int ismax = t_.numsite[m_.sltlist[0] - 1];

  // real space and, when applicable, reciprocal space for every solute
  // molecule at once
  if (pme()) {
    watch_.to(Stopwatch::real);
    realcal_prepare();
    ermod_real_energy_soln(maxdst_, slvmax_, ismax, t_.nummol, t_.numatm, t_.ljtype_max, dev(m_.sltlist),
                           dev(tagpt_), dev(t_.mol_begin_index), dev(t_.numsite), dev(t_.ljtype), dev(t_.charge),
                           dev(t_.ljene_mat), dev(t_.ljlensq_mat), dev(uvengy_));
    if (do_recp) {
      watch_.to(Stopwatch::recp_solute);
      ermod_recp_prepare_solute_soln(maxdst_, m_.sltlist.data(), t_.numsite.data(), t_.mol_begin_index.data(),
                                     sitepos_.data(), invcl_, t_.numatm, dev(t_.mol_begin_index), dev(t_.charge));
      watch_.to(Stopwatch::recp);
      if (ermod_recp_energy_soln(maxdst_, slvmax_, t_.numatm, tagpt_.data(), dev(m_.sltlist), dev(tagpt_),
                                 dev(t_.mol_begin_index), dev(t_.numsite), dev(t_.charge), dev(uvengy_)) != 0)
        halt("rcp_cns");
      ermod_residual_ene_soln(maxdst_, slvmax_, t_.nummol, p_.screen, volume_, dev(m_.sltlist), dev(tagpt_),
                              dev(t_.mol_charge), dev(uvengy_));
    }
  }

  for (int cnt = 1; cnt <= maxdst_; ++cnt) {
    tagslt_ = m_.sltlist[cnt - 1];
    stat_weight_solute_ = real_t(1);
    watch_.to(Stopwatch::region);
    skipcond_[cnt - 1] = check_mol_configuration() ? 1 : 0;
    if (skipcond_[cnt - 1]) continue;

    // The coordinates in the cell, for what follows. With PME they
    // are those made above for all the solute molecules at once and
    // need not be made again (nothing has changed the coordinates
    // since); the Fortran source made them again here, once per solute
    // molecule.
    if (!pme()) {
      watch_.to(Stopwatch::real);
      realcal_prepare();
    }

    real_t uvrecp = 0;
    if (pme()) {
      watch_.to(Stopwatch::self);
      if (do_recp) uvrecp = ermod_recp_self_energy(cnt);
    } else {
      if (p_.cltype != EL_COULOMB) stop("cannot happen: realcal_bare is called only when cltype is 'bare coulomb'.");
      ermod_real_energy_bare(tagslt_, cnt, slvmax_, t_.numsite[tagslt_ - 1], t_.nummol, t_.numatm, t_.ljtype_max,
                             dev(tagpt_), dev(t_.mol_begin_index), dev(t_.numsite), dev(t_.ljtype), dev(t_.charge),
                             dev(t_.ljene_mat), dev(t_.ljlensq_mat), dev(uvengy_));
    }

    // self-energy of the solute
    watch_.to(Stopwatch::self);
    real_t pairep = 0;
    const int first = t_.mol_begin_index[tagslt_ - 1];
    if (p_.cltype != EL_COULOMB) pairep = ermod_real_self_energy(first, t_.numsite[tagslt_ - 1], &t_.charge[first - 1]);
    const real_t residual = real_t(0) + residual_self_energy(p_, t_, tagslt_, volume_);
    uvengy0_[cnt - 1] = uvrecp + pairep + residual;
  }
}

// engproc::get_uv_energy_refs
void Erdst::get_uv_energy_refs(const int stnum) {
  if (!insertion_ready_) {
    instslt_init();
    insertion_ready_ = true;
  }

  // determine / pick solute structure
  watch_.to(Stopwatch::insertion);
  tagslt_ = m_.sltlist[0];
  // the solvent is that of another configuration than at the last call
  if (insertion_) insertion_->begin_configuration();
  for (int cnt = 1; cnt <= maxdst_; ++cnt) instslt_proc(cnt);
  if (stnum == t_.maxcnf / p_.skpcnf) {
    // closing the file for coordinate of flexible solute
    if (p_.slttype == SLT_REFS_FLEX && myrank_ == 0) solute_.close();
  }

  // at this moment all coordinates in the system are determined
  watch_.to(Stopwatch::real);
  realcal_prepare();

  const bool do_recp = pme() && !t_.solute_charge_is_zero;
  const int nsite = t_.numsite[tagslt_ - 1];

  if (pme()) {
    ermod_real_energy_refs(0, tagslt_, maxdst_, slvmax_, nsite, t_.nummol, t_.numatm, t_.ljtype_max,
                           dev(t_.mol_begin_index), dev(t_.numsite), dev(t_.ljtype), dev(t_.charge),
                           dev(t_.ljene_mat), dev(t_.ljlensq_mat), dev(uvengy_));
    if (do_recp) {
      watch_.to(Stopwatch::recp_solute);
      ermod_recp_prepare_solute_refs(tagslt_, maxdst_, t_.numsite.data(), t_.mol_begin_index.data(), sitepos_.data(),
                                     invcl_, t_.numatm, dev(t_.mol_begin_index), dev(t_.charge));
      watch_.to(Stopwatch::recp);
      if (t_.sluvid[tagslt_ - 1] == 0) stop("");
      if (ermod_recp_energy_refs(maxdst_, slvmax_, t_.numatm, dev(t_.mol_begin_index), dev(t_.numsite),
                                 dev(t_.charge), dev(uvengy_)) != 0)
        halt("rcp_cns");
      ermod_residual_ene_refs(tagslt_, maxdst_, slvmax_, t_.nummol, p_.screen, volume_, dev(t_.mol_charge),
                              dev(uvengy_));
    }
  } else {
    if (p_.cltype != EL_COULOMB) stop("cannot happen: realcal_bare is called only when cltype is 'bare coulomb'.");
    ermod_real_energy_refs(1, tagslt_, maxdst_, slvmax_, nsite, t_.nummol, t_.numatm, t_.ljtype_max,
                           dev(t_.mol_begin_index), dev(t_.numsite), dev(t_.ljtype), dev(t_.charge),
                           dev(t_.ljene_mat), dev(t_.ljlensq_mat), dev(uvengy_));
  }

  watch_.to(Stopwatch::self);
  const int first = t_.mol_begin_index[tagslt_ - 1];
  for (int cnt = 1; cnt <= maxdst_; ++cnt) {
    const real_t uvrecp = do_recp ? ermod_recp_self_energy(cnt) : real_t(0);

    // self-energy of the solute: it does not change with the position
    // and orientation of the insertion, so it is used again when the
    // structure is the same
    real_t pairep = 0;
    const std::int64_t hash =
        coordinate_hash(&sitepos_[static_cast<std::size_t>(3) * (first - 1 + (cnt - 1) * nsite)], nsite * 3);
    const bool reused = (hash == solute_hash_ || (p_.slttype == SLT_REFS_RIGID && solute_hash_ != 0));
    if (reused) {
      pairep = usreal_;
    } else {
      if (p_.cltype != EL_COULOMB)
        pairep = ermod_real_self_energy(first + (cnt - 1) * nsite, nsite, &t_.charge[first - 1]);
      usreal_ = pairep;
    }
    solute_hash_ = hash;
    const real_t residual = real_t(0) + residual_self_energy(p_, t_, tagslt_, volume_);
    uvengy0_[cnt - 1] = uvrecp + pairep + residual;
    // with the environment variable ERMOD_DEBUG set: the terms of the
    // self-energy of every insertion
    if (debug_)
      std::fprintf(stderr, "DBG%6d%6d%6d %c%17.9E%17.9E%17.9E%17.9E%17.9E\n", myrank_, stnum, cnt, reused ? 'T' : 'F',
                   static_cast<double>(uvrecp), static_cast<double>(pairep), static_cast<double>(residual),
                   static_cast<double>(uvengy0_[cnt - 1]), static_cast<double>(stat_weight_solute_));
  }
}

// The bins of all the energies of the frame, on the device; the host
// then only counts (update_histogram).
void Erdst::find_bins() {
  acc_start();
  counted_ = false;
  if (!device_bins_) return;
  for (int k = 0; k < slvmax_; ++k) bin_species_[k] = m_.uvspec[tagpt_[k] - 1];
  // reference solvent: counted on the device, unless a slot has no
  // solvent species (the host then reports that)
  bool countable = !soln();
  for (int k = 0; k < slvmax_ && countable; ++k) countable = (bin_species_[k] > 0 && tagpt_[k] != tagslt_);
  if (countable) {
    ermod_energy_counts(m_.regular ? 1 : 0, m_.numslv, m_.ermax, EnergyMesh::regions + 2, m_.uvcrd.data(),
                        m_.uvmax.data(), m_.uvsoft.data(), m_.region_idx.data(), m_.region_pecore.data(),
                        bin_species_.data(), maxdst_, slvmax_, dev(uvengy_), dev(counts_), open_.data(),
                        static_cast<int>(open_.size()), &nopen_);
    acc_lap(acc_bins);
    dev_to_host(counts_);
    acc_lap(acc_bins_to_host);
    counted_ = true;
    acc_open_ += nopen_;
    acc_configurations_ += maxdst_;
    return;
  }
  ermod_energy_bins(soln() ? 1 : 0, m_.regular ? 1 : 0, m_.numslv, m_.ermax, EnergyMesh::regions + 2,
                    m_.uvcrd.data(), m_.uvmax.data(), m_.uvsoft.data(), m_.region_idx.data(),
                    m_.region_pecore.data(), bin_species_.data(), maxdst_, slvmax_, dev(uvengy_), dev(bins_));
  acc_lap(acc_bins);
  dev_to_host(bins_);
  acc_lap(acc_bins_to_host);
}

// engproc::update_histogram
void Erdst::update_histogram(const int cnt) {
  double engnmfc = 0;
  int where_pti = -1, top_pti = -1;
  real_t where_engval = 0, top_engval = 0;
  flceng_stored_[cnt - 1] = 1;

  const AccumulateStatus st = ermod::update_histogram(
      p_, t_, m_, stat_weight_system_, stat_weight_solute_, volume_, uvengy0_[cnt - 1],
      &uvengy_[static_cast<std::size_t>(slvmax_) * (cnt - 1)], slvmax_, tagpt_.data(), tagslt_, insdst_.data(),
      &flceng_[static_cast<std::size_t>(m_.numslv) * (cnt - 1)], slnuv_.data(), minuv_.data(), maxuv_.data(),
      edens_.data(), eself_.data(), totals_, engnmfc, where_pti, where_engval, top_pti, top_engval,
      (device_bins_ && !counted_) ? &bins_[static_cast<std::size_t>(slvmax_) * (cnt - 1)] : nullptr,
      use_molecule_sums_ ? &molecule_sums_ : nullptr, cnt - 1);

  auto show = [](const real_t engval, const int pti) {
    std::printf("  energy of %s for %s-th species\n", fortran::G(static_cast<double>(engval), 12, 4).c_str(),
                fortran::I(pti, 3).c_str());
  };
  switch (st) {
    case AccumulateStatus::ok: break;
    case AccumulateStatus::unknown_wgtslf: stop("Unknown wgtslf");
    case AccumulateStatus::eng_min:
      show(where_engval, where_pti);
      halt("eng_min");
    case AccumulateStatus::eng_sft:
      show(where_engval, where_pti);
      halt("eng_sft");
    case AccumulateStatus::eng_cns: halt("eng_cns");
    default: halt("eng_bug");
  }

  // warning if the energy exceeds the maximum binning region and pecore = 0
  if (top_pti >= 0 && warn_bin_firsttime_) {
    show(top_engval, top_pti);
    warning("mbin");
    warn_bin_firsttime_ = false;
  }

  if (p_.corrcal == YES) {
    // ecorr(iduvp, iduv) += engnmfc * insdst(iduv) * insdst(iduvp),
    // done for the whole frame in correlation_flush
    // (every bin is written to the end of the lists, and the end moves
    // on only if the bin is occupied: no branch to be guessed wrong)
    const std::size_t before = corr_bin_.size();
    corr_bin_.resize(before + static_cast<std::size_t>(m_.ermax));
    corr_count_.resize(before + static_cast<std::size_t>(m_.ermax));
    int* const bin_out = corr_bin_.data() + before;
    int* const count_out = corr_count_.data() + before;
    std::size_t occupied = 0;
    for (int iduv = 0; iduv < m_.ermax; ++iduv) {
      bin_out[occupied] = iduv;
      count_out[occupied] = insdst_[iduv];
      occupied += (insdst_[iduv] != 0) ? 1 : 0;
    }
    corr_bin_.resize(before + occupied);
    corr_count_.resize(before + occupied);
    if (corr_bin_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) halt("eng_bug");
    corr_weight_.push_back(engnmfc);
    corr_first_.push_back(static_cast<int>(corr_bin_.size()));
  }
}

// The solute configurations of the frame start anew.
void Erdst::correlation_clear() {
  corr_weight_.clear();
  corr_bin_.clear();
  corr_count_.clear();
  corr_first_.assign(1, 0);
}

// The solute configurations of the frame into the correlation matrix.
void Erdst::correlation_flush() {
  if (p_.corrcal != YES || corr_weight_.empty()) return;
  ermod_ecorr_update(m_.ermax, static_cast<int>(corr_weight_.size()), corr_weight_.data(), corr_first_.data(),
                     corr_bin_.data(), corr_count_.data(), dev(ecorr_));
  correlation_clear();
}

// --------------------------------------------- insertion of the solute

// ptinsrt::instslt('init'), urand_init and getsolute('init')
void Erdst::instslt_init() {
  // the solute to insert is the last molecule of the system
  if (m_.numslt != 1 || m_.sltlist[0] != t_.nummol) halt("ins_set");
  insml_ = m_.sltlist[0];

  // random numbers of the insertion: every process takes the seed of
  // process 0 and its own stream
  std::int64_t seed = p_.iseed;
  if (p_.iseed == 0)
    seed = static_cast<std::int64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  if (par::size() > 1) {
    if (myrank_ != 0) seed = 0;
    seed = par::allreduce_sum_active(seed);
  }
  insertion_ = std::make_unique<Insertion>(p_, t_, ref_, insml_);
  insertion_->seed(seed, myrank_);

  // the file for the coordinates of a flexible solute
  if (p_.slttype == SLT_REFS_FLEX && myrank_ == 0) {
    int opened = 0;
    {
      std::lock_guard<std::mutex> lock(trajectory_files_);
      opened = static_cast<int>(solute_.open());
    }
    switch (opened) {
      case 0: break;
      case 2: stop("SltWght cannot be opened");
      default: stop("vmdfio_open_traj: unable to open trajectory. HISTORY must be a symlink");
    }
  }
}

// ptinsrt::getsolute('proc'): the next structure of a flexible solute
// and its weight, read on process 0 for every active process
// What a failed read of a structure of the solute stops with.
void Erdst::solute_structure_failed(const int got) {
  switch (got) {
    case 1: stop("vmdfio_open_traj: unable to open trajectory. HISTORY must be a symlink");
    case 4: stop("Unknown insstructure in getsolute");
    case 205: halt("ins_siz");
    case 301: halt("bst_zrw");
    case 302: jacobi_failure();
    case 502:
      std::printf("  The weight file (SltWght) is ill-formed\n");
      stop("");
    default: stop("Failed to reload solute trajectory");
  }
}

// Reads structures of the flexible solute until count of them are kept
// for next_solute_structure, under one hold of the lock of the
// plugins.
//
// Every insertion takes a structure, and reading it needs the lock
// that the thread reading the configurations ahead holds while it
// reads one. That thread starts on the next configuration when the
// first process takes one from it, which is when the insertions
// begin: with 37200 sites a configuration the first insertion then
// waited about a millisecond for it, 168 s in a run of 100000
// configurations with 100 insertions each, against 15 s for the same
// insertions without the reading ahead. Called before a configuration
// is taken, this reads while that thread waits for room.
//
// The structures come from the file in the same order and are handed
// out in it, so the insertions get the same ones as without.
void Erdst::solute_structures_ahead(const int stmax, const int count) {
  const std::size_t width = static_cast<std::size_t>(3) * stmax;
  // what has been handed out goes
  if (solute_ahead_next_ > 0) {
    solute_ahead_.erase(solute_ahead_.begin(),
                        solute_ahead_.begin() + static_cast<std::ptrdiff_t>(solute_ahead_next_ * width));
    solute_ahead_weight_.erase(solute_ahead_weight_.begin(),
                               solute_ahead_weight_.begin() + static_cast<std::ptrdiff_t>(solute_ahead_next_));
    solute_ahead_next_ = 0;
  }
  std::size_t kept = solute_ahead_weight_.size();
  const std::size_t wanted = count > 0 ? static_cast<std::size_t>(count) : 0;
  if (kept >= wanted) return;
  solute_ahead_.resize(wanted * width);
  solute_ahead_weight_.resize(wanted);
  int got = 0;
  {
    std::lock_guard<std::mutex> lock(trajectory_files_);
    for (; kept < wanted; ++kept) {
      got = static_cast<int>(solute_.next(stmax, solute_ahead_.data() + kept * width, solute_ahead_weight_[kept]));
      if (got != 0) break;
    }
  }
  if (got != 0) solute_structure_failed(got);
}

// The next structure of the flexible solute: one read ahead if there
// is one, otherwise from the file.
int Erdst::next_solute_structure(const int stmax, real_t* psite, real_t& weight) {
  const std::size_t width = static_cast<std::size_t>(3) * stmax;
  if (solute_ahead_next_ < solute_ahead_weight_.size() &&
      solute_ahead_.size() == solute_ahead_weight_.size() * width) {
    const real_t* from = solute_ahead_.data() + solute_ahead_next_ * width;
    for (std::size_t q = 0; q < width; ++q) psite[q] = from[q];
    weight = solute_ahead_weight_[solute_ahead_next_];
    ++solute_ahead_next_;
    return 0;
  }
  std::lock_guard<std::mutex> lock(trajectory_files_);
  return static_cast<int>(solute_.next(stmax, psite, weight));
}

void Erdst::getsolute(const int insml) {
  if (myrank_ >= nactive_) halt("ins_bug");
  const int stmax = t_.numsite[insml - 1];
  std::vector<real_t> crd(static_cast<std::size_t>(3) * stmax);
  real_t wgt[1] = {0};

  if (myrank_ == 0) {
    if (static_cast<std::size_t>(3) * stmax != t_.bfcoord.size()) halt("ins_siz");
    std::vector<real_t> psite(static_cast<std::size_t>(3) * stmax);
    real_t weight[1] = {0};
    for (int iproc = 1; iproc <= nactive_; ++iproc) {
      const int got = next_solute_structure(stmax, psite.data(), weight[0]);
      if (got != 0) solute_structure_failed(got);
      if (iproc != 1) {
        par::send(psite.data(), 3 * stmax, iproc - 1, tag_sltcrd);
        par::send(weight, 1, iproc - 1, tag_sltwgt);
      } else {
        crd = psite;
        wgt[0] = weight[0];
      }
    }
  } else {
    par::recv(crd.data(), 3 * stmax, 0, tag_sltcrd);
    par::recv(wgt, 1, 0, tag_sltwgt);
  }

  for (std::size_t q = 0; q < crd.size(); ++q) t_.bfcoord[q] = crd[q];
  stat_weight_solute_ = wgt[0];
}

// ptinsrt::instslt('proc')
void Erdst::instslt_proc(const int cnt) {
  if (p_.slttype == SLT_REFS_FLEX) {
    // the configuration and structure-specific weight of a flexible solute
    getsolute(insml_);
  } else {
    stat_weight_solute_ = real_t(1);
  }

  // origin, position and orientation of the solute
  if (!insertion_) halt("ins_bug");
  const int st = static_cast<int>(insertion_->place(cnt, t_.bfcoord.data(), sitepos_.data(), cell_, celllen_,
                                                    stat_weight_solute_, myrank_ == 0));
  switch (st) {
    case 0: break;
    case 1: stop("Unknown insorigin in set_solute_origin");
    case 2: stop("Unknown insposition in set_shift_com");
    case 3: stop("Unknown insorient in apply_orientation");
    case 4: stop("RefInfo cannot be read");
    case 201: halt("ins_geo");
    case 202: halt("ins_bug");
    case 203: halt("ins_ref");
    case 204: halt("ins_str");
    case 301: halt("bst_zrw");
    case 302: jacobi_failure();
    default: stop("Unknown failure in the insertion of the solute");
  }
}

// ---------------------------------------------------- the main program

void Erdst::run() {
  myrank_ = par::rank();
  nprocs_ = par::size();

  // Kokkos: with several processes on one node, each takes the GPU
  // numbered by its rank within the node
  watch_.to(Stopwatch::startup);
  ermod_kokkos_initialize(par::local_rank(), myrank_ == 0 ? 1 : 0);
  if (ermod_kokkos_real_size() != static_cast<int>(sizeof(real_t))) {
    std::printf(" Kokkos: the parts of the program were built with different precision\n");
    stop("failed @ kokkos_start");
  }
  if (const int ierr = ermod_kokkos_selftest(); ierr != 0) {
    std::printf(ierr == 2 ? " Kokkos: failed to start\n" : " Kokkos: the test kernel returned a wrong result\n");
    stop("failed @ kokkos_start");
  }
  watch_.to(Stopwatch::other);

  if (myrank_ == 0) {
    std::printf(" ERmod %s, Copyright (C) 2000- ERmod-Kokkos authors \n", ERMOD_VERSION);
    std::printf(" ERmod comes with ABSOLUTELY NO WARRANTY.\n");
    std::printf(" This is free software, and you can redistribute it\n");
    std::printf(" and/or modify it under certain conditions.\n");
    std::printf(" See LICENSE file for details.\n");
    if (!host_code_is_optimized())
      std::printf(" Warning: this erdst was compiled without optimization and is slower than it should be;\n"
                  "          build it again in a new, empty build directory\n");
    std::fflush(stdout);
    vmd_plugins_load();
    if (system_.open("HISTORY") != TrajStatus::ok) stop("vmdfio_open_traj: unable to open trajectory. HISTORY must be a symlink");
  }

  watch_.to(Stopwatch::setup);
  setparam();
  enginit();
  if (p_.insorigin == INSORG_REFSTR || p_.insstructure == INSSTR_RMSD) load_reference();
  watch_.to(Stopwatch::other);

  int stnum = 0;
  const int frames_per_div = t_.maxcnf / p_.skpcnf / p_.engdiv;
  if (frames_per_div <= 0) halt("eng_par");
  frames_total_ = static_cast<long>(frames_per_div) * p_.engdiv;

  for (int idiv = 1; idiv <= p_.engdiv; ++idiv) {
    engclear();
    for (int iframe = 1; iframe <= frames_per_div; iframe += nprocs_) {
      watch_.to(Stopwatch::read);
      const int nread = getconf_parallel(frames_per_div - iframe + 1);
      watch_.to(Stopwatch::other);
      nactive_ = nread;
      engconst(stnum + myrank_ + 1);
      stnum += nread;
    }
    watch_.to(Stopwatch::output);
    engstore(stnum);
    watch_.to(Stopwatch::other);
  }

  if (myrank_ == 0) {
    reader_.finish();
    progress_.close();
    solute_.close();
    system_.close();
    vmd_plugins_unload();
  }
  report_times();
  std::fflush(stdout);
  ermod_kokkos_finalize();
}

// Where the time went: per phase, the mean over the processes and the
// largest value among them, in seconds of wall-clock time.
void Erdst::report_times() {
  double mean[Stopwatch::nphase + 1], most[Stopwatch::nphase + 1];
  watch_.seconds(mean);
  for (int i = 0; i <= Stopwatch::nphase; ++i) most[i] = mean[i];
  par::reduce(mean, Stopwatch::nphase + 1, par::Op::sum, 0);
  par::reduce(most, Stopwatch::nphase + 1, par::Op::max, 0);
  // ERMOD_ACC_TIMING: the accumulation of this process, step by step
  if (myrank_ == 0 && acc_timing_) {
    static const char* const names[acc_nstep] = {"bins found, or counted (kernel)", "bins or counts to the host",
                                                 "molecules of the frame at once", "configuration by configuration"};
    double total = 0;
    for (int i = 0; i < acc_nstep; ++i) total += acc_seconds_[i];
    std::fprintf(stderr, "\nAccumulation (ERMOD_ACC_TIMING), seconds\n");
    for (int i = 0; i < acc_nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], acc_seconds_[i],
                   total > 0 ? 100.0 * acc_seconds_[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
    if (acc_configurations_ > 0)
      std::fprintf(stderr, "   counted on the device; slots whose bin the host found: %.1f a configuration\n",
                   acc_open_ / acc_configurations_);
  }

  // ERMOD_OUT_TIMING: averages and output of this process, step by step
  if (myrank_ == 0 && out_timing_) {
    static const char* const names[out_nstep] = {"progress file, every frame",
                                                 "sums of the processes",
                                                 "correlation matrix divided (kernel)",
                                                 "averages of the block",
                                                 "text files",
                                                 "correlation matrix to the host",
                                                 "correlation matrix written"};
    double total = 0;
    for (int i = 0; i < out_nstep; ++i) total += out_seconds_[i];
    const double megabytes = (p_.corrcal == YES) ? 8.0e-6 * static_cast<double>(m_.ermax) * m_.ermax : 0.0;
    std::fprintf(stderr, "\nAverages and output (ERMOD_OUT_TIMING): %ld blocks, correlation matrix of %.1f MB each; seconds\n",
                 out_blocks_, megabytes);
    for (int i = 0; i < out_nstep; ++i)
      std::fprintf(stderr, "   %-38s %8.3f  %5.1f %%\n", names[i], out_seconds_[i],
                   total > 0 ? 100.0 * out_seconds_[i] / total : 0.0);
    std::fprintf(stderr, "   %-38s %8.3f\n", "sum", total);
  }

  // Process 0 decides whether the table is printed: the environment
  // variable need not reach the other processes, which have taken
  // part in the two sums in any case.
  if (myrank_ != 0 || !timing_) return;

  std::printf("\n Time in seconds (wall clock)");
  if (nprocs_ > 1) std::printf(": mean over the %d processes, and the largest", nprocs_);
  std::printf("\n");
  for (int i = 0; i <= Stopwatch::nphase; ++i) {
    const char* what = (i == Stopwatch::nphase) ? "total" : Stopwatch::name(i);
    const double total = mean[Stopwatch::nphase];
    std::printf("   %-32s%12.3f", what, mean[i] / nprocs_);
    if (nprocs_ > 1) std::printf("%12.3f", most[i]);
    std::printf("%7.1f %%\n", total > 0 ? 100.0 * mean[i] / total : 0.0);
  }
  if (reader_.running())
    std::printf("   The configurations were read ahead by a second thread, which took %.3f s for it;\n"
                "   \"reading the configurations\" is the time the first one waited for them.\n",
                reader_.seconds());
}

}  // namespace

int main() {
  par::init();
  {
    Erdst erdst;
    erdst.run();
  }
  par::finalize();
  return 0;
}
