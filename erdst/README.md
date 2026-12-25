# erdst: notes for developers

How to build and run the program is described in the `README.md` at
the top of the repository. This file is about the sources.

The program was written from the Fortran program `erdst` of ERmod, part
by part, each part checked against the Fortran it replaced. The C++
follows that Fortran operation by operation, in the same order, so
that results could be compared bit for bit; the comments in the
sources name the Fortran routines. The points where it deliberately
differs are listed in the top-level `README.md` ("Differences from
ERmod").

## Parts

| Part | Where |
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

The Kokkos backend decides where the kernels run. `host/` is plain
C++20 without Kokkos, compiled without fused multiply-add
(`-ffp-contract=off`), so that its results do not depend on the
machine it is built on. MPI is used in `parallel/parallel.cpp` only;
built without MPI, the same functions serve a single process.

## Layout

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

## Arrays on the host and on the device

The arrays that the kernels use live on the host, in the main program,
and each has a counterpart in the memory of the Kokkos backend that is
found through the address of the host array
(`kokkos/device_data.cpp`):

| Function | What it does |
|---|---|
| `ermod_dev_create(x, bytes)` | makes the counterpart of `x` on the device |
| `ermod_dev_to_device(x)` | copies `x` to its counterpart |
| `ermod_dev_to_host(x)` | copies the counterpart back to `x` |
| `ermod_dev_ptr(x)` | the address of the counterpart, to pass to a kernel |

With a CPU backend the counterpart is the array itself: nothing is
allocated or copied. Turning these arrays into Kokkos views owned by
the parts that use them is left for the work on performance.

## Tests

`ctest --test-dir <build directory> --output-on-failure` runs them: 23
tests, 24 with MPI.

- `test_realcal`, `test_realspace`, `test_fft`, `test_recpcal`,
  `test_reciprocal`, `test_engproc`, `test_device_data` : the kernels
  against a plain host implementation of the same loops.
- `test_parallel` : the process layer; with MPI it runs with two
  processes.
- `test_host` : the host-side parts against known answers and
  properties, on the sample files and systems of `tests/data/`.
- `run_soln`, `run_refs`, `run_wsys`, `run_perm`, `run_fsol`,
  `run_wins`, `run_flex` : the whole program on small systems
  (`tests/run_erdst.cmake`). The trajectories are written by
  `tests/make_trajectory.cpp` and read through the DCD plugin. The
  averages the program writes are compared with those kept in
  `tests/reference/` (`np1` for one process, `np2` for two: the
  insertion draws other random numbers with two processes), to a
  tolerance that covers the differences between compilers, FFT
  libraries, Kokkos backends and working precisions
  (`tests/compare_numbers.cpp`). The histograms are not compared with
  a reference, because a change in the last place of one energy can
  move it to the next bin.
- `run_soln_processes` (with MPI) : the solution system must give the
  same result with one process and with two.
- `run_<system>_device_paths` : the same runs with the environment
  variable `ERMOD_DEVICE_PATHS=1`. Three steps exist in two forms that
  give the same result, one for a single thread on the host and one
  for a device with many threads: the correlation matrix (by columns,
  or by pairs of bins), the potential grids of the solute
  configurations (one by one, or in batches), and the histograms of
  the energies (bins found and molecules counted on the host, or by
  kernels). Kokkos Serial uses the
  first forms and everything else the second; `ERMOD_DEVICE_PATHS`
  (0 or 1) overrides the choice, so that the forms meant for a GPU are
  run where there is none.

After a change that is meant to alter results, the references are
renewed by copying `aveuv.tt`, `weight_*`, `uvrange.tt` and `flcuv.tt`
from `<build directory>/run_<system>/run/` to
`tests/reference/<np1 or np2>/<system>/`.
