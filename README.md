# ermod-kokkos

ERmod (Energy Representation Module) calculates solvation free energies
by the energy representation method. This repository holds its program
`erdst`, which computes the energy distribution functions from
molecular-dynamics trajectories, written in C++ with
[Kokkos](https://kokkos.org): one source runs on NVIDIA GPUs, on AMD
GPUs and on CPUs (one MPI process per core), and should run on the
other devices Kokkos supports.

The solvation free energy is obtained from the output of `erdst` with
[pyslvfe](https://github.com/drmaruyama/pyslvfe). For the method, the
input files and the way to use the programs, see the documentation of
ERmod at https://sourceforge.net/projects/ermod/.

## Directories

- `erdst/` : the program (C++), its build files and its tests
- `vmdplugins/` : the plugins through which trajectories are read
  (those of VMD), with ready-built ones for DCD, GROMACS and NetCDF
  files in `vmdplugins/libexec/`
- `tools/` : the scripts of ERmod that prepare the input of `erdst`
  from the files of AMBER, CHARMM, GENESIS, GROMACS, LAMMPS and NAMD

`ChangeLog` lists what has changed, and which corrections change
results.

## Requirements

- A C++20 compiler (GCC 10.4 or later) and a C compiler
- CMake 3.22 or later
- [Kokkos](https://github.com/kokkos/kokkos) 5.0 or later and
  [Kokkos-FFT](https://github.com/kokkos/kokkos-fft) 2.0 or later;
  the steps below install Kokkos 5.3.1 and Kokkos-FFT 2.0.0, the
  versions this program was developed with
- For NVIDIA GPUs: the CUDA toolkit, 12.2 or later (cuFFT comes with it)
- For AMD GPUs: ROCm, with its compilers (`amdclang`, `amdclang++`)
  and hipFFT (run with ROCm 7.2.0)
- For CPUs: FFTW 3, with both its single- and its double-precision
  library (`libfftw3f`, `libfftw3`)
- MPI with its C++ compiler wrapper, to run several processes (one per
  GPU, or one per core). Optional.

No Fortran compiler is needed.

## Installation

Kokkos is built for one kind of device at a time, and Kokkos-FFT and
`erdst` are built against that Kokkos. To run on GPUs and on CPUs,
follow the steps twice, with different directories. The directories
under `$HOME/opt` below are examples.

### 1. Kokkos

```
git clone https://github.com/kokkos/kokkos.git
cd kokkos
git checkout 5.3.1
```

For NVIDIA GPUs (the CUDA toolkit must be in the environment):

```
cmake -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DKokkos_ENABLE_CUDA=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-cuda
cmake --build build-cuda -j
cmake --install build-cuda
```

For AMD GPUs (ROCm must be in the environment), with the C++ compiler
of ROCm:

```
cmake -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=amdclang++ \
  -DKokkos_ENABLE_HIP=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ARCH_NATIVE=ON \
  -DKokkos_ARCH_AMD_GFX942_APU=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-hip
cmake --build build-hip -j
cmake --install build-hip
```

These are the options of the build that was run, on an MI300A.
`Kokkos_ARCH_AMD_GFX942_APU` names that kind of GPU, on which the host
and the device share their memory; a program built with it has to be
run with `HSA_XNACK=1` in its environment (see "Running"). For other
GPUs name theirs instead (`Kokkos_ARCH_AMD_GFX942` for the MI300X,
`Kokkos_ARCH_AMD_GFX90A` for the MI200 series; the Kokkos
documentation lists the names); builds for those have not been tried.

For CPUs:

```
cmake -B build-serial \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ARCH_NATIVE=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-serial
cmake --build build-serial -j
cmake --install build-serial
```

Enable the Serial backend only on the host side. `erdst` uses one
process per core, not threads; and with a threaded host backend
Kokkos-FFT asks for the threaded FFTW libraries as well. This is also
the Kokkos for runs with MPI on CPUs: Kokkos itself is not built with
MPI, which comes in only when `erdst` is built (step 3; "On CPUs with
MPI, from start to finish" below has all the commands in one place).

`Kokkos_ARCH_NATIVE=ON` lets the compiler use every instruction of
the processor of the machine Kokkos is built on (AVX2, AVX-512, fused
multiply-add), in Kokkos and in the programs built with it, `erdst`
among them. The real-space part of `erdst` is several times faster
with these instructions than without. The programs then run only on
processors that have them: for a cluster whose nodes differ from the
machine of the build, name the processor of the nodes instead (for
example `-DKokkos_ARCH_ZEN3=ON` or `-DKokkos_ARCH_SKX=ON`; the Kokkos
documentation lists the names). The last digits of the results depend
on this choice, as they do on the compiler.

### 2. Kokkos-FFT

```
git clone https://github.com/kokkos/kokkos-fft.git
cd kokkos-fft
git checkout v2.0.0
```

For NVIDIA GPUs (uses cuFFT):

```
cmake -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_PREFIX_PATH=$HOME/opt/kokkos-cuda \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-fft-cuda
cmake --build build-cuda -j
cmake --install build-cuda
```

For AMD GPUs (uses hipFFT of ROCm; `ROCM_PATH` is the directory ROCm
is installed in, usually set with its module):

```
cmake -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=amdclang++ \
  -DKokkosFFT_ENABLE_HIPFFT=ON \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-hip;$ROCM_PATH" \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-fft-hip
cmake --build build-hip -j
cmake --install build-hip
```

For CPUs (uses FFTW; `FFTW_ROOT` is the directory FFTW is installed
in, needed when it is not in a standard place):

```
cmake -B build-serial \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_PREFIX_PATH=$HOME/opt/kokkos-serial \
  -DFFTW_ROOT=/path/to/fftw \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-fft-serial
cmake --build build-serial -j
cmake --install build-serial
```

### 3. erdst

From the top of this repository. For NVIDIA GPUs:

```
cmake -S erdst -B build \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DERMOD_ENABLE_MPI=ON \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-cuda;$HOME/opt/kokkos-fft-cuda" \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos
cmake --build build -j
ctest --test-dir build --output-on-failure    # on a machine with a GPU
cmake --install build
```

For AMD GPUs, with the compilers of ROCm; `ROCM_PATH` is among the
directories CMake searches, so that the libraries of ROCm that Kokkos
and Kokkos-FFT ask for are found:

```
cmake -S erdst -B build-hip \
  -DCMAKE_C_COMPILER=amdclang \
  -DCMAKE_CXX_COMPILER=amdclang++ \
  -DERMOD_ENABLE_MPI=ON \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-hip;$HOME/opt/kokkos-fft-hip;$ROCM_PATH" \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos-hip
cmake --build build-hip -j
ctest --test-dir build-hip --output-on-failure    # on a machine with a GPU
cmake --install build-hip
```

For CPUs:

```
cmake -S erdst -B build-cpu \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DERMOD_ENABLE_MPI=ON \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-serial;$HOME/opt/kokkos-fft-serial" \
  -DFFTW_ROOT=/path/to/fftw \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos-cpu
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
cmake --install build-cpu
```

Use the C++ compiler Kokkos was built with, and a separate build
directory per machine and per kind of device.

All are builds with MPI, for several processes on one trajectory: one
process per GPU, or one per core. `ERMOD_ENABLE_MPI=ON` is the default
and is written out above only to show it. With
`-DERMOD_ENABLE_MPI=OFF` the same commands build a program for a
single process, which needs no MPI library. "Building with MPI" below
says what a build with MPI needs and how to check it.

Options of the `erdst` build:

| Option | Default | Meaning |
|---|---|---|
| `ERMOD_ENABLE_MPI` | `ON` | build with MPI: one process per GPU, or per core. `OFF` builds a program for a single process, without MPI. |
| `ERMOD_ENABLE_DOUBLE` | `OFF` | double precision instead of single |

The program is installed as `bin/erdst`, and the trajectory plugins of
`vmdplugins/libexec/` next to it, in `libexec/erdst/`.

#### Building with MPI

The same holds for GPUs and for CPUs:

- An MPI library is needed, with its C++ compiler wrapper (`mpicxx`)
  and its launcher (`mpiexec`), in the environment when `cmake` is
  run. On a cluster, load the module of the MPI the jobs will run
  with before configuring; the program must later be started by the
  launcher of that same MPI.
- `CMAKE_CXX_COMPILER` stays the compiler Kokkos was built with (`g++`
  or `amdclang++` above). The MPI wrapper is not put in its place: CMake looks MPI up
  by itself and links it to the one part of the program that calls it.
- Kokkos and Kokkos-FFT are the installations of steps 1 and 2 as they
  are. Neither is built with MPI, and one installation serves builds
  of `erdst` with and without it. On CPUs, FFTW is used without its
  MPI and thread libraries.
- On GPUs, the MPI library does not have to be built for CUDA or for
  ROCm ("GPU-aware"): only memory of the host is handed to MPI.

When `mpicxx` is not in `PATH`, or when several MPI libraries are
installed, name the wrapper of the one to use by adding

```
  -DMPI_CXX_COMPILER=/path/to/mpi/bin/mpicxx
```

to the `cmake` command (a variable of the `FindMPI` module of CMake).
The configuration reports the MPI it found and, at its end, what is
being built:

```
-- Found MPI_CXX: /path/to/mpi/lib/libmpi.so (found version "...")
-- erdst: MPI ON, double precision OFF, Kokkos 5.3.1 (...)
```

With `ERMOD_ENABLE_MPI=ON` and no MPI to be found, the configuration
stops with an error. A build directory keeps the MPI it was first
configured with: to change the MPI library, start from a new build
directory.

To check a build with MPI:

- `ctest` starts the tests of the whole program (`run_...`) and
  `parallel` with two processes, through the `mpiexec` found at the
  configuration, and has one test more, `run_soln_processes`: the
  solution system with two processes and with one, which must give the
  same result. On a machine with one GPU the two processes share it.
  Under a batch system the job needs two slots for this; with one,
  the launcher refuses ("not enough slots") and these tests fail
  before the program starts. On an MI300A set `HSA_XNACK=1` for
  `ctest` as for a run.
- `ldd build/erdst | grep mpi` shows the MPI library the program
  loads.

A build with MPI and one without can be kept side by side, in two
build directories with two installation directories.

#### On CPUs with MPI, from start to finish

The three steps for a CPU cluster, one process per core. Have the
compiler, the MPI library the jobs will run with, and FFTW (single and
double precision) in the environment first, for example through the
modules of the cluster; `/path/to/fftw` is the directory FFTW is
installed in.

```
# 1. Kokkos: the Serial backend, without MPI
git clone https://github.com/kokkos/kokkos.git
cd kokkos
git checkout 5.3.1
cmake -B build-serial \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ARCH_NATIVE=ON \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-serial
cmake --build build-serial -j
cmake --install build-serial
cd ..

# 2. Kokkos-FFT: with FFTW, without MPI
git clone https://github.com/kokkos/kokkos-fft.git
cd kokkos-fft
git checkout v2.0.0
cmake -B build-serial \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_PREFIX_PATH=$HOME/opt/kokkos-serial \
  -DFFTW_ROOT=/path/to/fftw \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-fft-serial
cmake --build build-serial -j
cmake --install build-serial
cd ..

# 3. erdst: with MPI (from the top of this repository)
cmake -S erdst -B build-cpu-mpi \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DERMOD_ENABLE_MPI=ON \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-serial;$HOME/opt/kokkos-fft-serial" \
  -DFFTW_ROOT=/path/to/fftw \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos-cpu-mpi
cmake --build build-cpu-mpi -j
ctest --test-dir build-cpu-mpi --output-on-failure
cmake --install build-cpu-mpi

# a run with eight processes on eight cores
mpirun -np 8 $HOME/opt/ermod-kokkos-cpu-mpi/bin/erdst
```

- Where the nodes of the cluster have another processor than the
  machine of the build, put the option that names theirs in the place
  of `Kokkos_ARCH_NATIVE=ON` (see step 1).
- The configuration of step 3 must report `erdst: MPI ON`, and the
  `mpirun` of the run must be the one of the MPI it found. When the
  first line the program prints appears once per process and every
  process runs the whole trajectory, it is the launcher of another
  MPI: give the full path of the right one.
- The Kokkos and the Kokkos-FFT of steps 1 and 2 also serve a build
  for a single process (`-DERMOD_ENABLE_MPI=OFF`, another build
  directory).

## Running

`erdst` is run in the directory that holds the input (`parameters_er`,
`MDinfo`, `SltInfo`, `MolPrm*`, the link `HISTORY` to the trajectory,
...), in the same way as the `erdst` of ERmod:

```
erdst                      # a single process
mpirun -np 8 erdst         # eight processes
```

- The frames of the trajectory are dealt out to the processes, one
  frame per process at a time.
- On GPUs, start as many processes as there are GPUs to be used. Each
  process takes the GPU numbered by its rank within its node,
  wrapping around when a node has more processes than GPUs.
- On an AMD GPU whose memory is shared with the host (MI300A; Kokkos
  built with `Kokkos_ARCH_AMD_GFX942_APU`), set `HSA_XNACK=1` for the
  run: `HSA_XNACK=1 erdst`.
- On CPUs, start as many processes as there are cores to be used.
  Each process computes on one core; there are no threads.
- Several processes need a build with MPI ("Building with MPI"
  above), started by the launcher of the MPI it was built with. Under
  the launcher of another MPI the processes do not see each other, and
  each takes itself for the only one and runs the whole trajectory;
  so do the copies of a build without MPI under any launcher.
- An installed program finds the trajectory plugins by itself. One
  run from the build directory finds them through the environment
  variable `ERMOD_PLUGINS`, which names the directory of the plugins
  (`vmdplugins/libexec`).

`parameters_er.example` at the top of this repository is an example of
the file `parameters_er`. The scripts in `tools/` write the input
files. Their `gen_input` (one for every MD program) writes
`parameters_er` and `parameters_fe` from the log of the simulation,
with the energy mesh of "The energy mesh" below and, in
`parameters_fe`, `numprm = 2` and `pickgr = 1`, which make pyslvfe use
the bins of that mesh as they are. With `--original-mesh` and
`--original-fe` it writes what the scripts of ERmod write: the mesh of
ERmod, and a `parameters_fe` without the two lines, for bins merged by
three. The two options belong together, and `--original-mesh` to both
runs of `gen_input`, for the solution and for the reference solvent,
which need the same mesh. `--fine-mesh` writes a mesh with narrower
bins, also for bins used as they are; it too belongs to both runs.

The free energy is then calculated with pyslvfe, in the directory that
holds the two directories of the `erdst` runs, `soln/` and `refs/`, and
the file `parameters_fe`; `parameters_fe.example` is an example of
that file.

### The energy mesh

The group `&hist` of `parameters_er` sets the bins of the energy
coordinate. Their number decides the size of the correlation matrix
(the square of it, per pair of solvent species) and with it a part of
the time of `erdst` and most of the time of the free-energy
calculation; pyslvfe can merge neighbouring bins afterwards (`pickgr`,
3 by default).

The `&hist` of `parameters_er.example`, which is also the one
`gen_input` writes, is meant to be used without merging (`pickgr = 1`
in `parameters_fe`). Its bins are 0.002 kcal/mol
wide within 0.25 of zero, 0.05 from there to 1.25 and 0.2 beyond,
down to -20.25 and up to 21.25, followed by 200 logarithmic bins up to
1e6: 685 bins for a solvent species (the example of ERmod has 2596).
A protein, a charged solute, ions in the solvent or zwitterions need a
wider range (see `ecdmin` and `eccore` below); with `ecdmin = -50` and
`eccore = 30` there are
885 bins.

This mesh was chosen by comparing four, with the same configurations,
the same insertions (the same `iseed`) and the bins as they are
(pyslvfe with `functional = 'mpyhnc'`):

- fine: 0.001 within 0.25 of zero, 0.025 to 1.25, 0.05 beyond (1560
  bins, 2360 with the wider range), the widths ERmod recommends for
  proteins: `eclbin = 0.05, ecfbin = 0.025, ec0bin = 0.001,
  finfac = 10`, the rest as in the example. `gen_input --fine-mesh`
  writes it;
- a: 0.001 within 0.1, 0.01 to 0.3, 0.2 beyond (639 bins);
- b: the mesh of the example (685 bins);
- c: 0.001 within 0.1, 0.02 to 1.1, 0.2 beyond (695 bins).

The table has their free energy minus that of the fine mesh, in
kcal/mol. The small molecule is one of the FreeSolv set in 3000 water
molecules; the protein is the example under "Performance", with the
range to -50 and 30 for every mesh and 300 logarithmic bins in the
fine one (2460 bins, the mesh of the paper on ERmod-OpenACC). The
error pyslvfe gives is 0.4 for the small molecule and 1.0 for the
protein. The value of a for the protein is from an earlier set of
runs, in which b came out at -0.02. On an AMD MI300A the fine mesh
and b differ by 0.00 as well (-262.02741 and -262.02636), and the two
devices by less than 0.001.

| Solute | a | b | c | Fine mesh, merged by two |
|---|---|---|---|---|
| mobley_2518989 | +0.01 | +0.00 | -0.01 | -0.01 |
| protein of 272 sites | (+0.12) | +0.00 | -0.02 | +0.03 |

- For the small molecule the meshes agree within 0.02. (For another,
  mobley_3053621, a, b and c agreed within 0.004; the fine mesh was
  not run.)
- With a, whose bins are 0.2 wide from 0.3 on, the free energy of the
  protein comes out 0.12 too high. b and c, with narrower bins up to
  1.25 and 1.1, do not show that: b agrees with the fine mesh within
  0.01 and c within 0.02.
- b has a fifth of the elements of the correlation matrix of the fine
  mesh (the files `corref` grow with the square of the number of
  bins), a seventh with the wider range.
- Merged by two, the free energy with b changes by -0.01 for the
  small molecule and by -0.03 for the protein; that is the mesh error
  pyslvfe reports with `numprm = 2`.
- The seed of the insertions matters more than the mesh. With another
  seed (two million insertions) the free energy of the protein changed
  by 0.10, and that of small molecules by about 0.05 (a million
  insertions). The error pyslvfe gives comes from the blocks of the
  solution and does not contain that. Two meshes can therefore be
  compared only with the same `iseed` in the `parameters_er` of the
  reference solvent; `gen_input` writes none. `tools/mesh_compare`
  makes, from the directory of a system, one directory per mesh with a
  `parameters_er` that has that mesh and the same seed.
- The time: for the small molecule, on a GeForce RTX 4080 SUPER, the run of
  the reference solvent (a million insertions) took 42.0 s with the
  fine mesh and 36.9 s with b, the difference being the accumulation
  and the correlation matrix. For the protein (two million
  insertions) it took 118 s with 2460 bins and
  97 s with 885 on the same GPU, 25 s and 19 s against 17 s and 6 s
  for these two steps. On an AMD MI300A it took 83 s with 2460 bins
  and 72 s with 885 (94 s and 86 s with `ERMOD_SITE_LIST=0`). pyslvfe
  takes 3 s with 1560 bins.
- No solute with a net charge and no solvent with ions was part of the
  comparison. Where the mesh is in doubt, run the system with the fine
  mesh too (`tools/mesh_compare`) and compare.

- With `pickgr = 1`, let pyslvfe compare with the bins merged by two
  only: `numprm = 2`. With its default of up to five it compares with
  bins wider than the thermal energy, and warns of a mesh error that
  is not one of the mesh in use. (This is for
  `infchk = "not"`, the default of pyslvfe and of `slvfe`. With
  `infchk = "yes"` the first four results are for the bins as they
  are, and the bins merged by two are the fifth: `numprm = 5`.)
- `ecdmin` must lie below every energy that occurs: `erdst` stops with
  a message when one is below the mesh. For a solute with a net charge
  q that includes its self-energy in the periodic cell, about
  -470 q^2 / L kcal/mol for a cubic cell of edge L in Angstrom: -8 for
  q = 1 and L = 60, -71 for q = 3. The energy of an ion with a solvent
  molecule can lie below -20 as well.
- `eccore` is where the bins of constant width end. They reach to
  `eccore` + 1.25 with the mesh above, and the logarithmic bins from
  there to `ecdmax` are for the solute overlapping a solvent molecule
  in the reference solvent. The solution must have no energy there:
  the run of the solution stops with "The eccore parameter is too
  small" and the first energy that was beyond. That energy need not
  come from an overlap. Two zwitterions, neutral but with their
  charged groups of the same sign facing each other, repel as strongly:
  alanine at the surface of a glycine crystal in water had a pair
  energy of 21.96 with a glycine molecule, above the 21.25 of
  `eccore = 20`; with `ecdmin = -70` and `eccore = 30` the run of
  100000 configurations went through. Raising `eccore` by 10 adds 50
  bins a solvent species. Both runs need the same `&hist`.

### Environment variables

All are optional. "Set" means set to anything but `0`.

| Variable | Effect |
|---|---|
| `ERMOD_PLUGINS` | the directory of the trajectory plugins, for a program that is not installed (see above) |
| `ERMOD_TIMING` | set: at its end the program prints the wall-clock time of each phase of the calculation (reading, insertion, real space, reciprocal space, accumulation, output, ...); with several processes, the mean over the processes and the largest value among them |
| `ERMOD_FAST_ERF` | set: on a CPU, a faster error function in real space, for production runs; the results differ in the last digits, and can be checked against a run without it (see below) |
| `ERMOD_LIBM_ERF` | set: the error function of the C library, in real space on a CPU and in the self-energy of the solute on every device; slower (see below) |
| `ERMOD_SITE_LIST` | `0`: on a GPU, the real-space part does not list the sites of the solute within reach of each solvent molecule, which it does otherwise; the list is faster for a large solute and takes memory on the device; same results (see below) |
| `ERMOD_READ_AHEAD` | `1` or `0`: a second thread reads the configurations of the trajectory ahead, or not. By default it does on a GPU and does not on a CPU (see "Reading ahead" below). Same results |
| `ERMOD_CACHE_MB` | a number: on a GPU, with many insertions a configuration, the megabytes of grids that the kernels of the reciprocal-space part work on at a time (`0`: no limit). Unset: no limit with Kokkos HIP (on an AMD MI300A 60 was slower); with Kokkos CUDA 60, and a run of the reference solvent with 16 insertions a configuration or more does its first eight configurations with 60 and with no limit in turn and goes on with the faster, since a GeForce RTX 4080 SUPER wants 60 and an H100 no limit. `tune`: that trial on any device. With `ERMOD_GRID_TIMING` a line tells what the trial found. See "A system with a larger grid" under "Performance". Same results |
| `ERMOD_HOST_ISA` | `generic`, `avx2` or `avx512`: the instructions the loops of the host side use, if the processor has them. By default the widest it has, named in the first line the program prints (`host loops: ...`). Same results with all three; for comparisons |
| `ERMOD_LONG_MOLECULE`, `ERMOD_PIECE_SITES` | numbers: on a GPU, with 16 insertions a configuration or more, a solvent molecule of more than the first number of sites has its reciprocal-space energy summed in pieces of the second number of sites, each by a thread of its own, and the pieces are added in order. Without them: more than 4 sites in pieces of 2 with Kokkos CUDA, where short threads are faster, more than 64 sites in pieces of 16 with Kokkos HIP. `ERMOD_LONG_MOLECULE=0`: no molecule is summed in pieces. The last digits of the energy of such a molecule depend on the two numbers |
| `ERMOD_DEBUG` | set: the terms of the self-energy of every insertion are printed to standard error |

### The error function on a CPU

In real space the Coulomb term needs the error function for every pair
of sites within the cutoff; on a CPU (Kokkos Serial, single precision)
it is the largest single piece of that part. There are three ways to
work it out, which differ in the last place of single precision and so
in the last digits of the results:

- by default, with polynomials in double precision, rounded: the
  nearest single-precision number in all but a few cases in a million;
- with `ERMOD_FAST_ERF`, in single precision throughout: the nearest
  number for three arguments in four and the one next to it for the
  others. This is a quarter of the work. On the example under
  "Performance" (on a CPU) the real-space part took 34 s instead of
  40 s, and the solvation free energy changed by 0.005 kcal/mol, with
  a statistical error of 4 kcal/mol;
- with `ERMOD_LIBM_ERF`, with the function of the C library, pair by
  pair, as the Fortran program does it: off by one step for about two
  arguments in a hundred, and the slowest of the three.

Use the same one for the solution and the reference solvent. On a GPU
these variables have no effect on the energies with the solvent.

The self-energy of the solute (the Ewald correction within the solute,
all pairs of its sites) is worked out on the host on every device, in
single precision with the first of these functions. With
`ERMOD_LIBM_ERF` it is worked out with the function of the C library,
which gives the values of the Fortran program; `ERMOD_FAST_ERF` does
not change it. For a solute of 272 sites the two differed by 3e-5
kcal/mol in the self-energy. In a solution run this term is needed for
every configuration, and with the C library it takes 1.8 times as
long.

#### When to use `ERMOD_FAST_ERF`

It is the fastest way to run on a CPU and is meant for production
runs; it is not the default only because it changes the last digits of
the output, so that a run cannot be compared digit by digit with one
made without it.

    export ERMOD_FAST_ERF=1
    mpirun -np 4 erdst

The change it makes was measured on one system only (the example under
"Performance", on a CPU). If in doubt for a system of your own, check it before
relying on it: run the same input once with the variable and once
without, each for the solution and for the reference solvent, work
out the free energy of both with pyslvfe, and compare. The two values
should differ by far less than the statistical error that pyslvfe
prints; if they do, use the variable for the rest of the runs. A part
of the trajectory is enough for this check, as both runs read the same
frames.

### The list of sites on a GPU

On a GPU the real-space part first lists the pairs of a solute
configuration and a solvent molecule that are within reach of each
other. It then lists, for every such pair, the sites of the solute
within reach of the solvent molecule, and gives one thread to each
listed site. The threads then all have the same amount of work, which
is what a GPU does fastest. With

    export ERMOD_SITE_LIST=0

the second list is left out, and each listed pair gets a thread.

- The results are the same, to the last digit: the variable can be
  set or not from one run to the next, and for the solution and the
  reference solvent independently.
- It needs memory on the device: 12 bytes for every listed site, on
  top of the 6 bytes per pair of a solute configuration and a solvent
  molecule that the list of pairs takes. A step (the insertions of one
  frame) that would list more than 96 million sites, about 1.2 GB, is
  done without the list of sites, silently.
- What it saves depends on the solute. Measured on one GPU:

  | Solute, in water | Run | Real-space part, without / with | Memory of the lists, without / with |
  |---|---|---|---|
  | 272 sites (Trp-cage), 10000 molecules | reference solvent, 10000 frames of 200 insertions | 33 s / 24.5 s | 12 MB / 0.3 GB |
  | the same, on an AMD MI300A | the same | 34 s / 20 s | |
  | 12 sites (benzene), 3000 molecules | reference solvent, 100 frames | 0.005 s / 0.005 s | |

  The lines without a device are of an NVIDIA GPU. In the first line
  the energies themselves take 6.7 s with the list
  instead of 28.8 s, and making the list and adding up over it 13.5 s.
  So it pays for a large solute in the reference solvent and makes no
  difference for a small one. Whole runs of the reference solvent,
  without / with the list, in seconds:

  | Solute (sites) | MI300A | H100 |
  |---|---|---|
  | Trp-cage in water (272) | 92.2 / 80.1 | 131.7 / 116.5 |
  | a molecule in a lipid membrane (34) | 53.8 / 49.2 | 70.9 / 66.8 |
  | alanine at the slab of glycine (13) | 617.6 / 620.7 | 1340.8 / 1347.7 |
  | water in the polymer (3) | 431.9 / 432.9 | 895.0 / 895.6 |

  (The two devices with different energy meshes.) The list was made
  on request (`ERMOD_SITE_LIST=1`) until these runs; it is left out
  with `ERMOD_SITE_LIST=0`, for a device short of memory.
- When few pairs are listed, as in a solution system with its one
  solute molecule, the program takes a third way by itself, whatever
  the variable says: one thread for every site of the solute in a
  listed pair. It does so up to 4 million of these (listed pairs times
  sites of the solute), which takes 16 MB at most. Same results. In
  a solution run the variable therefore makes no difference.
- On a CPU (Kokkos Serial) the variable has no effect.

### Reading ahead

Reading a configuration from the trajectory and unpacking it is work
of the host alone, 0.8 ms for the 30000 atoms of a frame of an XTC
file, during which a GPU would wait. On a GPU a second thread of the
first process therefore reads the configurations ahead, at most two
for every process, while the calculation goes on with those read
before. The results are the same. For the 10000 configurations of the
example under "Performance" it took a solution run from 19.3 s to
11.8 s, and the reference solvent from 108 s to 100 s (as measured
when it was introduced).

A flexible solute (`slttype = 3`) takes a structure from its own
trajectory for every insertion, and the two threads must not read
through the plugins at the same time. The structures for the
insertions into a configuration are therefore read together, before
the configuration is taken from the second thread, which reads the
next one from that moment on. Read one by one, the first of them
waited for that thread to finish a configuration: 168 s in place of
15 s in the run of "A system with a larger grid".

On a CPU, where every core has a process of its own to run, it is off.
`ERMOD_READ_AHEAD=1` and `ERMOD_READ_AHEAD=0` ask for it or against
it. With `ERMOD_TIMING`, "reading the configurations" is then the time
the calculation waited for a configuration, and a line under the table
gives the time the second thread took.

## Performance

### On a GPU

A solute of 272 sites (Trp-cage) in 10000 water molecules, 10000
configurations each of the solution and of the reference solvent,
PME on a grid of 42 x 42 x 42, the mesh of "The energy mesh" above with
the range to -50 and 30 (885 bins), single precision, one process on
one GPU:

| Run | GeForce RTX 4080 SUPER | AMD MI300A |
|---|---|---|
| solution | 11.5 s | 17 s |
| reference solvent, 200 insertions a configuration | 97 s | 72 s |

The first three points are about the NVIDIA GPU. With the mesh of 2460
bins of the paper on ERmod-OpenACC, which reports about 2450 s for
this run of the reference solvent on the same kind of GPU (read off
its Figure 5), the run takes 118 s, and 127 s with
`ERMOD_SITE_LIST=0`.

- Of the 11.5 s, 3.4 s go into what is made once per configuration
  for reciprocal space (Green's function for the cell of the
  configuration and the spline weights of the solvent, both on the
  host), 1.9 s into the potential grid of the solute, 1.9 s into the
  real-space part, 1.7 s into the self-energy of the solute (host),
  0.8 s into the histograms and 0.6 s into the start of Kokkos and
  CUDA, which is the same for a run of any length.
- Of the 97 s, 24 s are the real-space part (33 s with
  `ERMOD_SITE_LIST=0`; see "The list of sites on a GPU"), 20 s the
  reciprocal-space energies, 16 s the potential grids of the solute,
  17 s the histograms, 6 s the correlation matrix and 5 s the transfer
  of the energies to the host.
- The configurations are read ahead by a second thread (see "Reading
  ahead"); read between the steps of the calculation they add 7.5 s
  to either run.
- On the MI300A, of the 72 s, 20 s are the real-space part (34 s
  with `ERMOD_SITE_LIST=0`), 15 s the potential grids of the solute,
  12 s the reciprocal-space energies, 12 s the histograms and 3 s the
  correlation matrix; the energies need not be brought to the host,
  which shares its memory with the device. In the solution run the
  potential grid of the solute takes 5.8 s there (2.0 s on the NVIDIA
  GPU), which has not been looked into yet.
- The parts of the calculation that run on the host are compiled for
  AVX2 and AVX-512 as well and use what the processor has, whatever
  the program was built for; the first line of the output names it
  (`host loops: AVX-512`).

`ERMOD_TIMING` prints such a table for any run.

#### A system with a larger grid

Alanine at the surface of a slab of glycine in water: 1920 glycine
molecules of ten sites, the aggregate of the insertion (`insposition
= 3`, `hostspec = 1`), and 6000 water molecules, 37200 sites of the
solvent; a flexible solute of 13 sites; PME on a grid of 72 x 72 x 72
with splines of order 6; 100000 configurations of the reference
solvent with 100 insertions each; two solvent species with 985 bins
each (the mesh of "The energy mesh" with the range to -70 and 30).
Seconds:

| | 8 processes on a CPU | GeForce RTX 4080 SUPER | AMD MI300A |
|---|---|---|---|
| reference solvent | about 7500 | 1019 | 641 |
| potential grids of the solute | 4735 | 205 | 142 |
| reciprocal-space energies | 2048 | 523 | 291 |
| real-space part | 269 | 22 | 27 |
| histograms and correlation matrix | 195 | 164 | 108 |

(The CPU, Sapphire Rapids with MPI, was measured with 1000
configurations, 78 s, and is given a hundredfold.)

- With a small solute and a large grid the time is that of reciprocal
  space on every machine; the real-space part, the largest for the
  protein above, is 2 to 4 %.
- The two GPUs want opposite settings of `ERMOD_CACHE_MB`, here as
  for the small molecule of 3000 water molecules. Run of the reference
  solvent, and its reciprocal-space energies alone, in seconds:

  | `ERMOD_CACHE_MB` | RTX 4080 SUPER | | MI300A | |
  |---|---|---|---|---|
  | 30 | 1720 | 1062 | | |
  | 60 | 1307 | 748 | 1495 | 790 |
  | 120 | 1445 | 874 | 1409 | 441 |
  | 200 | 2006 | 1299 | | |
  | 0 (no limit) | 2036 | 1298 | 649 | 279 |

  (Before two later changes, to the self-energy on a device and to
  the sums of the energies with Kokkos CUDA, for which see below; the
  MI300A with 120 also before the work arrays kept their room, which
  cost it some 380 s.)
  60 on the RTX 4080 SUPER and no limit on the MI300A are the best of
  each column for both grids measured, 48 x 48 x 48 and 72 x 72 x 72.
- Another NVIDIA GPU, an H100, wants no limit, like the MI300A: the
  potential grids of the solute and the reciprocal-space energies
  together take 89 s with 60 and 64 s without a limit for a tenth of
  this run (RTX 4080 SUPER: 73 s and 109 s), and 735 s and 495 s for
  the polymer below (RTX 4080 SUPER, a tenth of the run: 66 s and
  148 s). With Kokkos CUDA the program therefore tries both on the
  first eight configurations of a run of the reference solvent, three
  of them timed for each, and goes on with the faster; the results do
  not depend on the limit. Setting `ERMOD_CACHE_MB` fixes it.
- With Kokkos CUDA the reciprocal-space energy of a molecule of more
  than 4 sites, here glycine, is summed in pieces of 2 sites, each by
  a thread of its own (`ERMOD_LONG_MOLECULE`, `ERMOD_PIECE_SITES`):
  on the RTX 4080 SUPER short threads are faster, and the energies
  went from 748 s to 523 s, the run from 1244 s to 1019 s. The free
  energy of solvation moved by 0.00001 kcal/mol. On the MI300A
  molecules of up to 64 sites are summed whole.
- When this system was first run, the reference solvent took 5124 s
  on the MI300A, of which 4461 s were "insertion of the solute": the
  centre of mass of the aggregate, a sum over its 19200 sites, was
  worked out for every insertion. It is now worked out once per
  configuration (4 s for the insertions, and 11 s more under "reading
  the configurations" for the structures of the solute).

#### A solvent of long molecules

Water in a polymer: 16 chains of 722 sites as the solvent, a rigid
water molecule as the solute; PME on a grid of 64 x 64 x 64 with
splines of order 6; 20000 configurations of the reference solvent
with 1000 insertions each. Seconds:

| | GeForce RTX 4080 SUPER | AMD MI300A |
|---|---|---|
| reference solvent, every molecule summed whole | 29117 | 9636 |
| reference solvent | 754 | 432 |
| potential grids of the solute | 274 | 162 |
| reciprocal-space energies | 391 | 186 |
| of which the grids woven | 114 | 86 |
| of which the energies of the solvent molecules | 276 | 100 |
| real-space part | 13 | 26 |

- The reciprocal-space energy of a solvent molecule is a sum over its
  sites of the potential grids of the insertions, and a kernel with
  one thread per molecule has 16 threads for each block of grids
  here, each with 722 sites to go through: 97 % and 99 % of the first
  line. A long molecule is therefore summed in pieces, each by a
  thread of its own, and the pieces are added in order
  (`ERMOD_LONG_MOLECULE`, `ERMOD_PIECE_SITES`; the first line was
  measured with `ERMOD_LONG_MOLECULE=0`, on the MI300A before the
  change).
- The two GPUs want different pieces. Energies of the solvent
  molecules on the RTX 4080 SUPER with pieces of 1, 2, 4, 8 and 16
  sites: 335, 276, 274, 461 and 879 s; on the MI300A with 4 and 16:
  119 and 100 s. The defaults are 2 with Kokkos CUDA and 16 with
  Kokkos HIP.
- The sum of a long molecule is made in another order than before,
  and the last digits of its energy differ. With the same seed the
  free energy of solvation was 12.22515 kcal/mol with the molecules
  summed whole and 12.22517 in pieces of 2 (RTX 4080 SUPER).

### On a CPU

On a CPU most of the time goes into loops that the compiler turns into
vector instructions, and three pieces are written for those
instructions by hand (the error function, the choice of the molecules
and sites within reach in real space, and the sums of the
reciprocal-space energies). What the program can use is decided when
Kokkos is built:

- with `Kokkos_ARCH_NATIVE=ON` (or the option that names the
  processor) on a processor with AVX-512 or AVX2, all of it is used;
- without, the program is built for any x86-64 processor, and the
  real-space part was measured to take about three times as long;
- on other processors (ARM, with or without SVE) the program should
  run, with the loops left to the compiler and the three hand-written
  pieces in their plain form; this has not been tried.

The same system, reference solvent with 100 frames of 200 insertions
each, on a Sapphire Rapids processor (GCC 11, `Kokkos_ARCH_NATIVE`):

| | Wall-clock time |
|---|---|
| one process, with `ERMOD_FAST_ERF` | 54 s |
| four processes (MPI), with `ERMOD_FAST_ERF` | 15 s |
| for comparison: ERmod 1.0.5 (Intel compiler, MKL), one process | 185 s |

Of the 54 s, 34 s are the real-space part, 10 s the potential grids of
the solute (mostly the two Fourier transforms per insertion) and 4 s
the reciprocal-space energies.

Without `ERMOD_FAST_ERF` the real-space part takes 40 s instead of
34 s. See "When to use `ERMOD_FAST_ERF`" above for what the variable
changes and how to check it.

These times on a CPU were measured with an energy mesh of 1735 bins
and before the last changes to the host side (the self-energy of the
solute, Green's function, the coordinates of a configuration); they
have not been repeated since.

## Reproducibility

A run repeated with the same executable on the same kind of device
gives the same output, to the last digit. For the reference solvent
this needs a seed for the random insertions in `parameters_er`
(`iseed`, not zero); without one every run draws a seed of its own.
Runs on two machines can be compared only with the same seed and the
same number of processes. The last digits depend on:

- the device: a GPU and a CPU add in different orders;
- the instructions the program is built for: with a fused multiply-add
  (`Kokkos_ARCH_NATIVE` on current processors) a product and a sum are
  rounded once, without it twice;
- the compiler and its version, which decides where products and sums
  are fused (GCC 13, for one, decides differently from GCC 11);
- the mathematical library the program is linked with (`erf`, `erfc`,
  `exp`, `log`): an executable linked by an Intel compiler, for
  instance, takes them from Intel's library;
- the choice of the error function on a CPU (above).

These differences are of the order of the last place of single
precision in an energy. In the histograms they can show up as changes
of a tenth of a percent in single bins, because a molecule whose energy
lies at the edge of a bin moves to the next one; the free energy
changes far less than its statistical error.

## Trajectory plugins

`erdst` reads the trajectory through the plugins of VMD, choosing the
plugin by the extension of the file that `HISTORY` links to.

- `vmdplugins/libexec/` holds ready-built plugins for Linux on x86-64:
  `dcdplugin.so` (DCD files of CHARMM, NAMD and others),
  `gromacsplugin.so` (the trajectory files of GROMACS) and
  `netcdfplugin.so` (NetCDF files of AMBER). These are what
  `cmake --install` installs.
- On another kind of machine, or for another format, build the plugins
  from the sources in `vmdplugins/`: `make` in that directory builds
  all of them into `vmdplugins/compile/` (the NetCDF plugin needs the
  NetCDF library), and for instance
  `mkdir -p compile; make dcdplugin.so gromacsplugin.so` only those
  named. Copy the plugins you need to `vmdplugins/libexec/` before
  installing, or name their directory in `ERMOD_PLUGINS`.

## Status

Tested so far, all in single precision: NVIDIA GPU (Kokkos CUDA) with
a single process; CPU (Kokkos Serial) with a single process and with
MPI. On the same input, the results agree with those of the Fortran
program this one was written from, up to the last digits (see
"Reproducibility"). Double precision, several GPUs with MPI, PPPM and
bare Coulomb interaction have been run only in the tests of this
repository, not on real systems.

AMD GPU (Kokkos HIP): run on an MI300A with ROCm 7.2.0, a single
process, on the example under "Performance" (PME, single precision).
With the same seed for the insertions the solvation free energy agrees
with that from the NVIDIA GPU within 0.0004 kcal/mol, block by block
within 0.001, and the average solute-solvent energy within 0.0001.
Nothing else has been run there. Other devices, and processors other
than x86-64, have not been tried.

The `extensions/` variants of ERmod have not been carried over.

## Differences from ERmod

The C++ follows the Fortran of ERmod operation by operation. Where the
Fortran looks wrong, the line is either corrected and listed here, or
kept and marked `NOTE` in the source. (The files named below are in
`erdst/`.)

Not available:

- Settings of `parameters_er`: `block_threshold`, `solute_self_calc`,
  `solute_LatticeSum`, `solute_cut_ele`, `solute_cut_lwlj` and
  `solute_cut_uplj` of ERmod are not settings of this program. A
  `parameters_er` that has one of them is rejected, with a message
  that names the variable; remove the line.

Corrected:

- PPPM influence function (`host/pme.cpp`): the third component of the
  aliasing vector used the grid size of the second axis
  (`mN(3) = mz*ms2max`). Results change only for PPPM with different
  grid sizes along the second and third axes, when (screening
  parameter) x (grid spacing) exceeds about 1.57.

- Screening parameter from the Ewald tolerance (`getscrn` in
  `host/ene_param.cpp`): the bisection stops when its interval can no
  longer shrink. Without that the loop does not end in single
  precision, so that a run without `screen` in `parameters_er` hangs.
  ERmod has the same correction since its commit 64c3e604, together
  with the validation of both numbers of a line of the permutation
  file before they are used (`setconf.F90`), which is taken over here.

- Best fit of two structures (`jacobi` in `host/bestfit.cpp`), used
  for the insertion relative to a reference structure and for the
  RMSD conditions. ERmod finds the rotation with LAPACK; the
  eigenvalue routine that replaced it in the GPU version this program
  was written from (ermod-gpu) (a) orders the
  eigenvalues by their absolute value, so that for sites in a plane --
  any three sites, a ring -- the worst fit is taken as often as the
  best one, and (b) does not converge ("error on Jacobi routine") when
  a structure is fitted onto an unrotated copy of itself. Here the
  eigenvalues are ordered by their value and the iteration passes over
  single elements only, which gives the fit of ERmod. Results change
  for runs with planar reference structures or planar solutes under
  an RMSD condition.

- Solution system with several solute molecules (`driver/erdst.cpp`).
  ermod-gpu calculates the energies of all solute molecules first and
  adds them to the histograms afterwards; in that second step it left
  out, as "the solute itself", the last solute molecule for every one
  of them. For each solute molecule but the last, the energy with the
  last solute molecule was dropped and the molecule's pair with itself
  entered the histogram of the solute species at energy zero. Here, as
  in ERmod, each solute molecule leaves out itself. Systems with one
  solute molecule are not affected.

- Bin of an energy (`direct_bin_lookup` in `host/energy_mesh.cpp`): a
  mesh that ends with its linearly graduated part -- a species with
  `pecore = 0`, and always the self-energy of the solute -- has no edge
  at the upper end of its last region. The Fortran routine reads past
  the end of the mesh there and puts the energies of that region
  (between `ecdcen + ecfmns` mirrored and `eccore`) into wrong bins;
  here the region ends with the mesh. Meshes with logarithmic bins
  (`pecore > 0`, as `gen_input` writes them) are not affected, except
  for the histogram of the self-energy (`selfcal = 1`).
- Output of a bin that is open at the top (`host/output.cpp`): the
  last bin of a species has no upper edge, so its representative
  energy is its lower edge and its density is not defined (written as
  zero). The Fortran routine did that in the logarithmic part only;
  for a species with `pecore = 0` it took the entry after the last edge
  of the species as the upper edge. This changes the columns
  `bin_middle` and `dens` of that one line per species.
- Reference structure (`RefInfo`, `host/insertion.cpp`): lines shorter
  than six characters, such as a bare `TER` or `END`, are skipped like
  any other line that is not an atom record. The Fortran routine stops
  on them with an end-of-record error.

Kept as in ERmod (`host/insertion.cpp`):

- Insertion tied to a reference structure (`insposition` 5 and 6): the
  fitted solute is written to, and the acceptance tested on, the place
  of the first insertion, whichever of the insertions of a
  configuration is being made.

Kept as in ERmod (`host/realspace.cpp`), both on paths that a
simulation cell written by current MD programs does not take:

- A cell that is not upper triangular is rotated by a Gram-Schmidt
  step that divides every column by the length of the first one. The
  result is right only when the three orthogonalized cell vectors have
  the same length (a rotated cubic cell).
- The sign of every cell vector is decided from element (1, 1).

## For developers

`erdst/README.md` describes the layout of the sources, which part of
the program is where, and the tests.

## License

ERmod is distributed under the GNU General Public License; see
`LICENSE`. The VMD plugins under `vmdplugins/` are developed by the
Theoretical and Computational Biophysics Group, University of Illinois
at Urbana-Champaign, and come under their own license; see
`vmdplugins/LICENSE`.
