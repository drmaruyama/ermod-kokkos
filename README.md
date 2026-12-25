# ermod-kokkos

ERmod (Energy Representation Module) calculates solvation free energies
by the energy representation method. This repository holds its program
`erdst`, which computes the energy distribution functions from
molecular-dynamics trajectories, written in C++ with
[Kokkos](https://kokkos.org): one source runs on NVIDIA GPUs and on
CPUs (one MPI process per core), and should run on the other devices
Kokkos supports.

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
Kokkos-FFT asks for the threaded FFTW libraries as well.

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
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-cuda;$HOME/opt/kokkos-fft-cuda" \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos
cmake --build build -j
ctest --test-dir build --output-on-failure    # on a machine with a GPU
cmake --install build
```

For CPUs:

```
cmake -S erdst -B build-cpu \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_PREFIX_PATH="$HOME/opt/kokkos-serial;$HOME/opt/kokkos-fft-serial" \
  -DFFTW_ROOT=/path/to/fftw \
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/ermod-kokkos-cpu
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
cmake --install build-cpu
```

Use the C++ compiler Kokkos was built with, and a separate build
directory per machine and per kind of device.

Options of the `erdst` build:

| Option | Default | Meaning |
|---|---|---|
| `ERMOD_ENABLE_MPI` | `ON` | build with MPI: one process per GPU, or per core. `OFF` builds a program for a single process, without MPI. |
| `ERMOD_ENABLE_DOUBLE` | `OFF` | double precision instead of single |

The program is installed as `bin/erdst`, and the trajectory plugins of
`vmdplugins/libexec/` next to it, in `libexec/erdst/`.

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
- On GPUs, each process takes the GPU numbered by its rank within its
  node, wrapping around when a node has more processes than GPUs.
- An installed program finds the trajectory plugins by itself. One
  run from the build directory finds them through the environment
  variable `ERMOD_PLUGINS`, which names the directory of the plugins
  (`vmdplugins/libexec`).
- With the environment variable `ERMOD_TIMING` set (to anything but
  `0`), the program prints at its end where the time went: seconds of
  wall-clock time per phase of the calculation (reading, insertion,
  real space, reciprocal space, accumulation, output, ...). With
  several processes, the mean over the processes and the largest value
  among them.
- On a CPU (Kokkos Serial, single precision) the error function of
  the Coulomb term in real space is worked out by `erdst` itself and
  no longer by the C library: for 8 or 4 pairs at once where the
  compiler may use AVX-512 or AVX2 (as with `Kokkos_ARCH_NATIVE` on
  such a processor), else pair by pair, with the same values. These
  values and those of the C library agree to within the last place of
  single precision. With the
  environment variable `ERMOD_LIBM_ERF` set (to anything but `0`) the
  function of the C library is used; the run is slower and its results
  are those of earlier versions to the last digit.
- With the environment variable `ERMOD_FAST_ERF` set (to anything but
  `0`) that error function is worked out in single precision
  throughout, which is a quarter of the work: the real-space part of a
  run takes about a quarter less time. Its values are the nearest
  single-precision number or the one next to it, so the results differ
  from those of the default in the last digits. This choice is there
  to be tried: use the same one for the solution and the reference
  solvent.
- With the environment variable `ERMOD_DEBUG` set, the terms of the
  self-energy of every insertion are printed to standard error.

`parameters_er.example` at the top of this repository is an example of
the file `parameters_er`. The scripts in `tools/` write the other input
files.

The free energy is then calculated with pyslvfe, in the directory that
holds the two directories of the `erdst` runs, `soln/` and `refs/`, and
the file `parameters_fe`; `parameters_fe.example` is an example of
that file.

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
program this one was written from. Double precision, several GPUs with
MPI, PPPM and bare Coulomb interaction have been run only in the tests
of this repository, not on real systems. Other devices have not been
tried.

The `extensions/` variants of ERmod have not been carried over.

Results are reproducible bit for bit on a CPU with one compiler and
mathematical library. Between builds they can differ in the last
place: an executable linked by an Intel compiler, for instance, takes
`erf` and `erfc` from Intel's library instead of the system's.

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

Kept as in ERmod (`host/realspace.cpp`), all three on paths that a
simulation cell written by current MD programs does not take:

- A cell that is not upper triangular is rotated by a Gram-Schmidt
  step that divides every column by the length of the first one. The
  result is right only when the three orthogonalized cell vectors have
  the same length (a rotated cubic cell).
- The sign of every cell vector is decided from element (1, 1).
- A cell vector tilted by more than half of another axis is wrapped
  back with the inverse lengths of the previous configuration; on the
  first configuration nothing is wrapped.

## For developers

`erdst/README.md` describes the layout of the sources, which part of
the program is where, and the tests.

## License

ERmod is distributed under the GNU General Public License; see
`LICENSE`. The VMD plugins under `vmdplugins/` are developed by the
Theoretical and Computational Biophysics Group, University of Illinois
at Urbana-Champaign, and come under their own license; see
`vmdplugins/LICENSE`.
