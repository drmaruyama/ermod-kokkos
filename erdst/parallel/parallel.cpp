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

#include "parallel.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef ERMOD_USE_MPI
#include <mpi.h>
#endif

namespace ermod::par {

#ifdef ERMOD_USE_MPI

namespace {

MPI_Comm active_comm = MPI_COMM_NULL;
int nprocs = 1, myrank = 0, node_size = 1, node_rank = 0;

MPI_Op mpi_op(const Op op) { return op == Op::sum ? MPI_SUM : op == Op::min ? MPI_MIN : MPI_MAX; }

template <class T>
void reduce_impl(T* data, const int n, const MPI_Datatype type, const Op op, const int root) {
  std::vector<T> buf(static_cast<std::size_t>(n > 0 ? n : 0), T(0));
  MPI_Reduce(data, buf.data(), n, type, mpi_op(op), root, MPI_COMM_WORLD);
  for (int i = 0; i < n; ++i) data[i] = buf[i];
}

template <class T>
void gather_impl(const T* mine, const int n, T* all, const MPI_Datatype type) {
  if (active_comm == MPI_COMM_NULL) return;
  MPI_Gather(mine, n, type, all, n, type, 0, active_comm);
}

}  // namespace

void init() {
  MPI_Init(nullptr, nullptr);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  MPI_Comm_size(node, &node_size);
  MPI_Comm_rank(node, &node_rank);
  MPI_Comm_free(&node);
}

void finalize() { MPI_Finalize(); }

void abort() {
  std::fflush(stdout);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::_Exit(1);
}

int size() { return nprocs; }
int rank() { return myrank; }
int local_size() { return node_size; }
int local_rank() { return node_rank; }

bool active_begin(const int nactive) {
  if (myrank < nactive) {
    MPI_Comm_split(MPI_COMM_WORLD, 1, myrank, &active_comm);
    return true;
  }
  MPI_Comm_split(MPI_COMM_WORLD, MPI_UNDEFINED, 0, &active_comm);
  return active_comm == MPI_COMM_NULL;
}

void active_end() {
  if (active_comm != MPI_COMM_NULL) MPI_Comm_free(&active_comm);
  active_comm = MPI_COMM_NULL;
}

void reduce(float* data, const int n, const Op op, const int root) { reduce_impl(data, n, MPI_FLOAT, op, root); }
void reduce(double* data, const int n, const Op op, const int root) { reduce_impl(data, n, MPI_DOUBLE, op, root); }

double allreduce_max(const double value) {
  double result = value;
  MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return result;
}

std::int64_t allreduce_sum_active(const std::int64_t value) {
  if (active_comm == MPI_COMM_NULL) return value;
  std::int64_t result = value;
  MPI_Allreduce(&value, &result, 1, MPI_INT64_T, MPI_SUM, active_comm);
  return result;
}

void send(const float* data, const int n, const int dest, const int tag) {
  MPI_Send(data, n, MPI_FLOAT, dest, tag, MPI_COMM_WORLD);
}
void send(const double* data, const int n, const int dest, const int tag) {
  MPI_Send(data, n, MPI_DOUBLE, dest, tag, MPI_COMM_WORLD);
}
void recv(float* data, const int n, const int source, const int tag) {
  MPI_Recv(data, n, MPI_FLOAT, source, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}
void recv(double* data, const int n, const int source, const int tag) {
  MPI_Recv(data, n, MPI_DOUBLE, source, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

void gather_active(const float* mine, const int n, float* all) { gather_impl(mine, n, all, MPI_FLOAT); }
void gather_active(const double* mine, const int n, double* all) { gather_impl(mine, n, all, MPI_DOUBLE); }
void gather_active(const int* mine, const int n, int* all) { gather_impl(mine, n, all, MPI_INT); }

#else  // one process

namespace {

template <class T>
void copy(const T* from, const int n, T* to) {
  if (n > 0 && to != from) std::memcpy(to, from, sizeof(T) * static_cast<std::size_t>(n));
}

[[noreturn]] void no_partner() {
  std::fprintf(stderr, "ermod: a message between processes in a run with one process\n");
  std::exit(1);
}

}  // namespace

void init() {}
void finalize() {}
void abort() {
  std::fflush(stdout);
  std::_Exit(1);
}

int size() { return 1; }
int rank() { return 0; }
int local_size() { return 1; }
int local_rank() { return 0; }

bool active_begin(int) { return true; }
void active_end() {}

void reduce(float*, int, Op, int) {}
void reduce(double*, int, Op, int) {}
double allreduce_max(const double value) { return value; }
std::int64_t allreduce_sum_active(const std::int64_t value) { return value; }

void send(const float*, int, int, int) { no_partner(); }
void send(const double*, int, int, int) { no_partner(); }
void recv(float*, int, int, int) { no_partner(); }
void recv(double*, int, int, int) { no_partner(); }

void gather_active(const float* mine, const int n, float* all) { copy(mine, n, all); }
void gather_active(const double* mine, const int n, double* all) { copy(mine, n, all); }
void gather_active(const int* mine, const int n, int* all) { copy(mine, n, all); }

#endif

}  // namespace ermod::par
