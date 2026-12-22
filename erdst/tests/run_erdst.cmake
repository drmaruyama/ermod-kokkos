# Runs erdst on a small system and checks what it writes.
#
#   cmake -DEXE=<erdst> -DGEN=<make_trajectory> -DCMP=<compare_numbers>
#         -DDATA=<tests/data> -DKIND=<system> -DWORK=<directory>
#         [-DREFERENCE=<directory>]
#         [-DMPIEXEC=<mpiexec> -DNUMPROC_FLAG=-n -DNPROC=2 [-DNPROC_B=1]]
#         -P run_erdst.cmake
#
# With MPIEXEC the program is started with NPROC processes.
#
# Systems (trajectories are written by make_trajectory and read through
# the DCD plugin):
#   soln : solution system (tests/data/mesh_soln)
#   refs : insertion of a rigid solute (tests/data/mesh_refs)
#   wsys : refs with weights of the configurations (SysWght)
#   perm : refs with a permutation of the particles (PermIndex)
#   fsol : insertion of a flexible solute (SltConf)
#   wins : fsol with weights of the solute structures (SltWght)
#   flex : fsol with SysWght, SltWght and PermIndex
#
# With REFERENCE, the short files of averages (aveuv.tt, weight_*,
# uvrange.tt, flcuv.tt) are compared with those kept in that directory,
# to a relative tolerance of 1e-4 plus an absolute one (the last
# printed place where a file gives five decimals; 2e-6 kcal/mol for the
# weight files), which covers the differences between compilers, FFT
# libraries, Kokkos backends and working precisions. The histograms are
# not compared with a reference: a change in the last place of one
# energy can move it to the next bin.
#
# With NPROC_B, the program is run a second time with that number of
# processes and every text file of the two runs is compared closely. Used for the
# solution system, whose result must not depend on the number of
# processes.

foreach(v EXE GEN CMP DATA KIND WORK)
  if(NOT DEFINED ${v})
    message(FATAL_ERROR "run_erdst.cmake: ${v} is not set")
  endif()
endforeach()

# ---- the input
if(KIND STREQUAL "soln")
  set(system mesh_soln)
  set(traj_kind soln)
  set(frames 10)
else()
  set(system mesh_refs)
  set(traj_kind refs)
  set(frames 5)
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}/input")
file(GLOB inputs "${DATA}/${system}/*")
file(COPY ${inputs} DESTINATION "${WORK}/input")
execute_process(COMMAND "${GEN}" ${traj_kind} "${WORK}/input/traj.dcd" ${frames} 11 RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "the trajectory could not be written")
endif()
set(flexible FALSE)
set(settings "slttype = 2")
if(KIND MATCHES "^(flex|wins|fsol)$")
  set(flexible TRUE)
  set(settings "slttype = 3")
  execute_process(COMMAND "${GEN}" solute "${WORK}/input/slt.dcd" 3 12 RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "the solute structures could not be written")
  endif()
endif()
if(KIND MATCHES "^(flex|wins)$")
  string(APPEND settings ", wgtins = 1")
  file(WRITE "${WORK}/input/SltWght" "1 1.0\n2 0.5\n3 2.0\n4 1.5\n")
endif()
if(KIND MATCHES "^(flex|wsys)$")
  string(APPEND settings ", wgtsys = 1")
  file(WRITE "${WORK}/input/SysWght" "1 1.0\n2 1.25\n3 0.75\n4 1.0\n5 1.5\n")
endif()
if(KIND MATCHES "^(flex|perm)$")
  # the two ions change places, the two sites of the last molecule too
  file(WRITE "${WORK}/input/PermIndex" "10 11\n11 10\n12 13\n13 12\n")
endif()
if(NOT KIND MATCHES "^(soln|refs)$")
  file(READ "${WORK}/input/parameters_er" text)
  string(REPLACE "slttype = 2" "${settings}" text "${text}")
  file(WRITE "${WORK}/input/parameters_er" "${text}")
endif()
file(GLOB inputs RELATIVE "${WORK}/input" "${WORK}/input/*")

# ---- the runs
function(run_in dir)
  file(MAKE_DIRECTORY "${WORK}/${dir}")
  foreach(f ${inputs})
    file(COPY "${WORK}/input/${f}" DESTINATION "${WORK}/${dir}")
  endforeach()
  file(CREATE_LINK traj.dcd "${WORK}/${dir}/HISTORY" SYMBOLIC)
  if(flexible)
    file(CREATE_LINK slt.dcd "${WORK}/${dir}/SltConf" SYMBOLIC)
  endif()
  execute_process(COMMAND ${ARGN} "${EXE}"
    WORKING_DIRECTORY "${WORK}/${dir}"
    RESULT_VARIABLE rc
    OUTPUT_FILE "${WORK}/${dir}.log" ERROR_FILE "${WORK}/${dir}.err")
  if(NOT rc EQUAL 0)
    file(READ "${WORK}/${dir}.log" log)
    file(READ "${WORK}/${dir}.err" err)
    message(FATAL_ERROR "${EXE} failed (${rc}) in ${WORK}/${dir}\n${log}\n${err}")
  endif()
endfunction()

set(launch "")
set(launch_b "")
if(DEFINED MPIEXEC AND NOT MPIEXEC STREQUAL "")
  set(launch "${MPIEXEC}" ${NUMPROC_FLAG} ${NPROC})
  if(DEFINED NPROC_B)
    set(launch_b "${MPIEXEC}" ${NUMPROC_FLAG} ${NPROC_B})
  endif()
endif()

run_in(run ${launch})
file(GLOB written RELATIVE "${WORK}/run" "${WORK}/run/*")
list(REMOVE_ITEM written ${inputs} HISTORY SltConf)
if(KIND STREQUAL "soln")
  set(expected aveuv.tt engsln.tt flcuv.tt slfeng.tt uvrange.tt weight_soln)
else()
  set(expected corref.tt engref.tt progress.tt slfeng.tt uvrange.tt weight_refs)
endif()
foreach(f ${expected})
  if(NOT EXISTS "${WORK}/run/${f}")
    message(FATAL_ERROR "${KIND}: ${f} was not written (written: ${written})")
  endif()
endforeach()

set(failed "")
set(report "")

# ---- solution system: the two solute molecules are a solvent species
# to each other, and the energy of the pair is the same seen from
# either (third column of flcuv.tt: solute molecule, configuration,
# energy with the solute species, energy with water)
if(KIND STREQUAL "soln")
  file(STRINGS "${WORK}/run/flcuv.tt" lines)
  set(nonzero FALSE)
  foreach(line ${lines})
    string(REGEX MATCHALL "[^ ]+" w "${line}")
    list(GET w 0 mol)
    list(GET w 1 step)
    list(GET w 2 e)
    if(mol EQUAL 1)
      set(e1_${step} "${e}")
    elseif(DEFINED e1_${step})
      if(NOT e STREQUAL "${e1_${step}}")
        list(APPEND failed "flcuv.tt (configuration ${step}: ${e1_${step}} and ${e} for the same pair)")
      endif()
      if(NOT e MATCHES "^-?0\\.0+$")
        set(nonzero TRUE)
      endif()
    endif()
  endforeach()
  if(NOT nonzero)
    list(APPEND failed "flcuv.tt (no energy between the solute molecules)")
  endif()
endif()

# ---- against the reference
if(DEFINED REFERENCE)
  foreach(f aveuv.tt weight_soln weight_refs uvrange.tt flcuv.tt)
    if(EXISTS "${REFERENCE}/${f}")
      if(f MATCHES "^weight")
        # the self-energy is a small difference of large terms: in
        # single precision it is good to a few 1e-7 kcal/mol only
        set(absolute 2e-6)
      else()
        set(absolute 1.5e-5)  # five decimals
      endif()
      execute_process(COMMAND "${CMP}" "${WORK}/run/${f}" "${REFERENCE}/${f}" 1e-4 ${absolute}
        RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out)
      string(APPEND report "${out}")
      if(NOT rc EQUAL 0)
        list(APPEND failed "${f}")
      endif()
    endif()
  endforeach()
endif()

# ---- against a second run
if(DEFINED NPROC_B)
  run_in(run_b ${launch_b})
  foreach(f ${written})
    if(f MATCHES "^cor")
      continue()  # not a text file
    endif()
    execute_process(COMMAND "${CMP}" "${WORK}/run/${f}" "${WORK}/run_b/${f}" 1e-9 1e-12
      RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE out)
    string(APPEND report "${out}")
    if(NOT rc EQUAL 0)
      list(APPEND failed "${f} (second run)")
    endif()
  endforeach()
endif()

if(failed)
  message(FATAL_ERROR "${KIND}: differs in ${failed}\n${report}(the files are in ${WORK})")
endif()
message(STATUS "${KIND}: wrote ${written}\n${report}")
