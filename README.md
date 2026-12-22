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
  -DCMAKE_INSTALL_PREFIX=$HOME/opt/kokkos-serial
cmake --build build-serial -j
cmake --install build-serial
```

Enable the Serial backend only on the host side. `erdst` uses one
process per core, not threads; and with a threaded host backend
Kokkos-FFT asks for the threaded FFTW libraries as well.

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
- With the environment variable `ERMOD_DEBUG` set, the terms of the
  self-energy of every insertion are printed to standard error.

## Status

| Part | Where (in `erdst/`) |
|---|---|
| Real-space energy, cell normalization, intramolecular Ewald correction (`realcal`) | C++ throughout: Kokkos, `host/realspace.cpp` |
| PME / PPPM reciprocal space, 3D FFT | C++ throughout: Kokkos, Kokkos-FFT, `host/pme.cpp` |
| Energy array, correlation histogram, residual term (`engproc`) | Kokkos |
| Arrays on the device (allocation, transfers) | C++ (`kokkos/device_data.cpp`) |
| Random numbers, B-splines, rigid-body fitting, PME tables | C++ (`host/`) |
| Settings: `&ene_param` of `parameters_er`, defaults, consistency checks | C++ (`host/ene_param.cpp`, `host/namelist.cpp`) |
| Molecules and force field: `MDinfo`, `SltInfo`, `MolPrm*`, `LJTable` | C++ (`host/topology.cpp`, `host/listio.hpp`) |
| Insertion of the solute: position, orientation, acceptance, reference structure (`RefInfo`) | C++ (`host/insertion.cpp`) |
| Energy coordinate: solute and solvent species, mesh of the histograms (`&hist`, `EcdInfo`, `EcdMesh`), bin of an energy | C++ (`host/energy_mesh.cpp`) |
| One solute configuration: weight, binning and sums of the histograms, cell geometry, correction for the net charge, test of the region of the solute; averages of a block of the trajectory | C++ (`host/accumulate.cpp`) |
| Reading the configurations: frames of `HISTORY` and `SltConf` (through the VMD plugins), weights (`SysWght`, `SltWght`), order of the particles (`PermIndex`), rejection of solute structures | C++ (`host/trajectory.cpp`, `host/vmd_frames.cpp`) |
| Processes of a run (MPI: start and end, dealing out the frames, sums over the processes); messages of errors and warnings | C++ (`parallel/parallel.cpp`, `host/messages.cpp`) |
| Output files (`engsln`/`engref`, `corsln`/`corref`, `slfeng`, `aveuv.tt`, `weight_*`, `uvrange.tt`, `flcuv.tt`, `progress.tt`) | C++ (`host/output.cpp`, `host/fortran_format.hpp`) |
| Main program: the order of the calls for a frame and for a block of the trajectory | C++ (`driver/erdst.cpp`) |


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
kept and marked `NOTE` in the source.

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

### Arrays on the host and on the device

The arrays that the kernels use live on the host, in the main program,
and each has a counterpart in the memory of the Kokkos backend that is
found through the address of the host array
(`erdst/kokkos/device_data.cpp`):

| Function | What it does |
|---|---|
| `ermod_dev_create(x, bytes)` | makes the counterpart of `x` on the device |
| `ermod_dev_to_device(x)` | copies `x` to its counterpart |
| `ermod_dev_to_host(x)` | copies the counterpart back to `x` |
| `ermod_dev_ptr(x)` | the address of the counterpart, to pass to a kernel |

With a CPU backend the counterpart is the array itself: nothing is
allocated or copied. Turning these arrays into Kokkos views owned by
the parts that use them is left for the work on performance.

### Layout of `erdst/`

- `driver/erdst.cpp` : the main program. It follows the Fortran program
  it was written from, routine by routine (the comments name them).
- `kokkos/` : the kernels and what belongs to the device.
  `ermod_kokkos.hpp` (view types), `ermod_kokkos.cpp` (start-up,
  shut-down and self-test), `device_data.cpp` (device copies of the
  host arrays), `pair_energy.hpp` (energy of one pair of sites),
  `realcal.cpp` (real-space kernels), `realspace.cpp` (the real-space
  part as one object: it owns the coordinates in the normal system and
  drives the kernels), `recpcal.cpp` (reciprocal-space kernels),
  `reciprocal.cpp` (the reciprocal-space part as one object: it owns
  the grids and tables as Kokkos views), `fft.cpp` (3D FFT through
  Kokkos-FFT), `engproc.cpp` (kernels on the energy array and the
  correlation histogram).
- `host/` : everything else, without Kokkos. `randgen.hpp`
  (xoshiro256**), `spline.hpp` (B-splines), `bestfit.cpp` (centre of
  mass, quaternion rotation, best fit), `pme.cpp` (spline weights of a
  site, Green's function of PME and PPPM), `realspace.cpp` (normal
  coordinates, parameters of the pair energy, intramolecular Ewald
  correction), `pair_params.hpp`, `namelist.cpp` (reader for Fortran
  namelist input), `ene_param.cpp` (the settings of `parameters_er`),
  `constants.hpp` (their numeric codes), `listio.hpp` (list-directed
  input as Fortran reads it), `topology.cpp` (molecules and force
  field), `insertion.cpp` (insertion of the solute, reference
  structure), `energy_mesh.cpp` (mesh of the energy histograms, bin of
  an energy), `accumulate.cpp` (one configuration into the histograms,
  averages of a block), `trajectory.cpp` (reading the configurations),
  `vmd_frames.cpp` and `vmdfio.c` (its connection to the VMD plugins;
  part of the program only), `output.cpp` (the output files), `fortran_format.hpp`
  (formatted output as Fortran writes it), `messages.cpp` (errors and
  warnings), `literal.hpp`, `real.hpp` (working precision).
- `parallel/parallel.cpp` : the processes of a run; the layer over MPI.
- `tests/` : `test_realcal`, `test_realspace`, `test_fft`,
  `test_recpcal`, `test_reciprocal`, `test_engproc`, `test_device_data`
  (the kernels against plain host code), `test_parallel` (the process
  layer), `test_host` (the host-side parts against known answers and
  properties, on the sample files and systems of `tests/data/`), and
  the tests `run_*`, which run the whole program on small systems
  (`run_erdst.cmake`; trajectories from `make_trajectory.cpp`) and
  compare its averages with `tests/reference/` (`compare_numbers.cpp`).
