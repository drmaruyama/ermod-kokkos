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

// The processes of a run: one per CPU core, or one per GPU. With MPI
// (macro ERMOD_USE_MPI) these functions are thin layers over it;
// without, there is one process and they do what is left to do then.
// (The MPI part of mpiproc.F90 of ERmod, and the MPI calls that were
// spread over setconf.F90, insertion.F90 and engproc.F90.)
//
// "Active" processes: the frames of the trajectory are dealt out one
// per process, and at the end of a block there may be fewer frames
// than processes. The processes that got a frame are the active ones,
// 0 .. nactive - 1.

#ifndef ERMOD_PARALLEL_HPP
#define ERMOD_PARALLEL_HPP

#include <cstdint>

namespace ermod::par {

void init();      // before anything else
void finalize();  // at the very end
[[noreturn]] void abort();  // stops every process

int size();        // number of processes
int rank();        // of this process, from 0
int local_size();  // processes on this node
int local_rank();  // of this process among them: which GPU to take

// The group of the active processes, for gather_active and
// allreduce_sum_active. Returns false if that could not be set up.
bool active_begin(int nactive);
void active_end();

enum class Op : int { sum = 1, min = 2, max = 3 };

// Combines data (n) over all processes; the result replaces data on
// process root. On the others data is set to zero and must not be
// used any more.
void reduce(float* data, int n, Op op, int root);
void reduce(double* data, int n, Op op, int root);

// the maximum of value over all processes, on every process
double allreduce_max(double value);
// the sum of value over the active processes, on each of them
std::int64_t allreduce_sum_active(std::int64_t value);

// n numbers to process dest / from process source, with a tag that
// both sides agree on
void send(const float* data, int n, int dest, int tag);
void send(const double* data, int n, int dest, int tag);
void recv(float* data, int n, int source, int tag);
void recv(double* data, int n, int source, int tag);

// The n numbers of every active process, in the order of the
// processes, into all (n * nactive) on process 0.
void gather_active(const float* mine, int n, float* all);
void gather_active(const double* mine, int n, double* all);
void gather_active(const int* mine, int n, int* all);

}  // namespace ermod::par

#endif  // ERMOD_PARALLEL_HPP
