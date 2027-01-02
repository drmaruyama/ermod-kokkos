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

## Two forms of a step

A kernel written for a device with thousands of threads is not what a
single core runs fastest, and the other way round. Several steps
therefore exist in two forms, which give the same result: one for a
single thread on the host (Kokkos Serial) and one for a device with
many threads.

| Step | Single thread | Many threads |
|---|---|---|
| Real-space energies (`kokkos/realcal.cpp`) | `real_space_energy_one_thread`: batches of pairs in loops over plain arrays, molecules and sites within reach picked several at a time | `real_space_energy_listed`: the pairs of molecules within reach put into a list, then the sites within reach listed too and one thread per listed site (with `ERMOD_SITE_LIST=0`, one thread per listed pair); with few listed pairs (a solution system), one thread per site of the solute in a listed pair |
| Potential grids of the solute (`kokkos/recpcal.cpp`, `reciprocal.cpp`) | one by one, the charges spread by a plain loop | all those of a block together, the charges spread by one thread per row of a grid |
| Reciprocal-space energies (`kokkos/recpcal.cpp`) | `gather_energy_serial`: 32 solute configurations side by side, molecules in the order of the grid | `gather_energy_woven`: the grids of 16 configurations woven into one array, one thread per molecule and 16 configurations (fewer than 16: the kernel, one thread per molecule and configuration) |
| Correlation matrix (`kokkos/engproc.cpp`) | by whole columns | by blocks of rows: one thread per column and 16 rows, from a table of the molecules in every occupied bin of every configuration |
| Bins of the energies (`kokkos/engproc.cpp`) | found on the host | found by a kernel; in the reference solvent also counted by it, so that the host fetches one number per bin and configuration |

`ermod::many_thread_paths()` makes the choice (false for Kokkos Serial
only); the environment variable `ERMOD_DEVICE_PATHS` (0 or 1) overrides
it for all but the reciprocal-space energies, so that the forms meant
for a GPU can be run where there is none.

Rules these forms follow, learned the hard way:

- The same terms in the same order. A sum in single precision depends
  on the order of its terms; a form that adds in another order gives
  other last digits, and a histogram turns that into visible
  differences. Adding zero, and leaving out what is certainly zero, is
  free.
- On a GPU nothing is added to one place by several threads unless the
  result cannot depend on their order (whole numbers; never
  floating-point sums): that made runs differ from each other.
- On a GPU no thread walks through a long array step by step: it is
  far slower there than on the host. Many threads with little to do
  each are what it does fastest: spreading the charges of the solute
  took a fifth of the time with one thread per row of a grid in place
  of one per plane (`spread_on_row`).
- On a GPU threads next to each other should have the same to do. A
  GPU runs its threads in groups of 32 that take as long as their
  busiest thread; where most threads of a group end early or skip
  what the others work on, most of the group idles. Putting the work
  into a list first, and giving a thread to each entry, made the
  real-space part 2.7 times faster (`real_space_energy_listed`).
  Sorting the solvent molecules into cells to make that list was tried
  as well and brought nothing: testing every pair of molecules is a
  small part of the time.
- On a GPU it counts that threads next to each other read the same
  memory, more than that none of them idles. In the real-space part,
  the listed pairs of molecules were put in the order of their number
  of sites within reach, so that every thread of a group had a site
  to work on in every step where before one in six had: the energies
  took longer than before, for a sixth of the steps. The list of
  sites, where neighbours work on consecutive sites of one solute
  configuration against one solvent molecule, takes a quarter of the
  time for the same pair energies (comment at `real_timing` in
  `kokkos/realcal.cpp`).
- On a GPU, too, a thread should use all of what it fetches and work
  out once what several results share. The reciprocal-space energies
  became 3.5 times faster when one thread took a molecule and 16
  solute configurations, with the 16 grids woven into one array, in
  place of one thread per molecule and configuration
  (`gather_energy_woven`), and the additions of the correlation matrix
  1.6 times faster with one thread per column and 16 rows in place of
  one per element (`ecorr_by_blocks`).
- What the host does between the kernels counts as much as the
  kernels. Once these were fast, the spline weights worked out on the
  host were half of the time of the potential grids of the solute, and
  the lists the host made and sent for the correlation matrix a third
  of its time. The first were made faster on the host
  (`site_splines`); the second are no longer needed, the kernel reads
  what they held from a table made on the device.
- On a GPU the remainder (`%`) stays in the kernels that bring a grid
  index into the cell. Both forms without division that were tried,
  one with a branch and one without, were slower there, by a third
  and by a half; on a CPU it is the other way round.
- A product and a sum may be fused into one operation by the compiler
  where the processor has it, and compilers differ in where they do so
  (GCC 13 decides differently from GCC 11, and differently for the
  same line in two places). Where two forms must agree to the last
  bit and the compiler's choice was seen to differ, the operation is
  written out (`host/erf_float.hpp`) or fusing is switched off for the
  function (`spread_one_thread` in `kokkos/recpcal.cpp`). The tests
  compare the forms bit for bit and report where the kernel and the
  single-thread form differ for this reason.
- Code written with the instructions of one processor family
  (`host/erf_single.hpp`, `host/erf_float.hpp`, `pick_sites_lanes` and
  `near_molecules_lanes` in `kokkos/realcal.cpp`, for AVX-512 and
  AVX2) always has a plain form next to it, used elsewhere and
  compared with it in the tests.

## Host loops for several sets of instructions

The host side (`host/`) is compiled without the options Kokkos brings
along, so that it gives the same numbers whatever machine it is built
on; a build for a GPU, or one with a Kokkos built for no processor in
particular, would run its host loops in the instructions every x86-64
processor has. Loops that take a share of the time are therefore
compiled three times in the same source file, for those instructions
and again for AVX2 and AVX-512, and the program picks at its start
what the processor it runs on has (`host/host_isa.hpp`, which also
says how such a routine is written). The three give the same values to
the last bit, and the tests compare them for every set the processor
of the test has.

| Routine | Gain with AVX-512 where it was tried |
|---|---|
| spline weights of many sites (`site_splines`, `host/pme.cpp`) | 1.9 times for order 4 with GCC 13; order 6 is not turned into vector instructions by GCC, with or without |
| self-energy of the solute (`host/realspace.cpp`) | 2.9 times in a rectangular cell, 1.5 times in a triclinic one |
| all sites into the cell (`normalize_periodic`, `host/realspace.cpp`) | 2.1 times |

Green's function (`pme_greens_function`) is not among them: the
exponential, a call of the C library for every point, is most of its
time; AVX2 gained nothing and AVX-512 lost a third.

The environment variable `ERMOD_HOST_ISA` (`generic`, `avx2`,
`avx512`) asks for less than the processor has, for comparisons.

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
  an energy), `erf_single.hpp` and `erf_float.hpp` (the error function
  of the real-space part on a CPU: rounded from double precision, and
  in single precision throughout),
  `accumulate.cpp` (one configuration into the histograms,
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

`ctest --test-dir <build directory> --output-on-failure` runs them: 25
tests, 26 with MPI.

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
  variable `ERMOD_DEVICE_PATHS=1`, that is with the forms meant for a
  device with many threads (see "Two forms of a step").
- `run_soln_pair_list`, `run_refs_pair_list` : the same again with
  `ERMOD_SITE_LIST=0` in addition, that is without the list of sites
  that the runs above make in real space.

The kernel tests also compare the two forms of a step, and the ways a
form can be compiled (several pairs at once or one by one), bit for
bit; functions named `ermod_..._set_...` choose among them for that
purpose only.

With the environment variable `ERMOD_GRID_TIMING` set, the making of
the potential grids of the solute on a device reads the clock after
each of its steps (spline weights, spreading, the two transforms and
the rest), waiting for the device first, and prints the sums to
standard error at the end of the run; and likewise what is made once
per configuration of the trajectory: Green's function and the spline
weights of the solvent, each on the host and on its way to the
device; and the two kernels of the reciprocal-space energies of many
insertions (the potential grids woven 16 at a time, and the energies
taken from them). `ERMOD_CORR_TIMING` does the
same for the update of the correlation matrix (lists on the host,
lists to the device, table, additions) and prints the sizes that
decide its work, `ERMOD_REAL_TIMING` for the real-space part
(the coordinates brought into the cell on the host and sent to the
device; spheres, list of pairs, list of sites, energies, sums), with the
numbers of pairs and sites listed, `ERMOD_ACC_TIMING` for the
accumulation (bins found or counted by the kernel, what the host
fetches, the molecules of the frame, configuration by configuration),
and `ERMOD_OUT_TIMING` for the averages and the output (progress
file, sums of the processes, the correlation matrix divided, fetched
and written, the text files). It is how the largest steps were found;
the results are the same with and without them.

After a change that is meant to alter results, the references are
renewed by copying `aveuv.tt`, `weight_*`, `uvrange.tt` and `flcuv.tt`
from `<build directory>/run_<system>/run/` to
`tests/reference/<np1 or np2>/<system>/`.
