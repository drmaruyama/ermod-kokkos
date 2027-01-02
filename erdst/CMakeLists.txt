# erdst of ERmod in C++ with Kokkos.
#
# The kernels run in Kokkos (kokkos/), so that one source serves GPUs
# (CUDA, HIP, ...) and CPUs (Serial, one MPI process per core); the rest
# of the program is plain C++ (host/, parallel/, driver/). From
# elsewhere in this repository it takes the VMD plugins that read the
# trajectories and their headers (../vmdplugins); the C code that loads
# them, host/vmdfio.c, is a copy of erdst-common/vmdfio.c.

cmake_minimum_required(VERSION 3.22)
project(erdst VERSION 1.0.0 LANGUAGES C CXX)

include(GNUInstallDirs)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# A build directory keeps the build type and the compiler flags it was
# first configured with, also when the compiler is changed later. A GPU
# build without optimization looks fine at first sight -- the kernels
# are as fast as ever -- but its host side is several times slower.
if(NOT CMAKE_CONFIGURATION_TYPES)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" ERMOD_BUILD_TYPE_UPPER)
  set(ERMOD_CXX_FLAGS_IN_USE "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${ERMOD_BUILD_TYPE_UPPER}}")
  message(STATUS "erdst: build type ${CMAKE_BUILD_TYPE}, C++ flags:${ERMOD_CXX_FLAGS_IN_USE}")
  if(NOT ERMOD_CXX_FLAGS_IN_USE MATCHES "(^| )[-/](O[1-9sxz]|Ofast|fast)")
    message(WARNING "erdst: no optimization among the C++ compiler flags "
                    "(build type ${CMAKE_BUILD_TYPE}, flags \"${ERMOD_CXX_FLAGS_IN_USE}\"). "
                    "The host side of the program will be several times slower. "
                    "A build directory keeps the build type and the flags it was first "
                    "configured with: configure in a new, empty build directory, or give "
                    "-DCMAKE_BUILD_TYPE=Release and -DCMAKE_CXX_FLAGS_RELEASE=\"-O3 -DNDEBUG\".")
  endif()
endif()

# The installed program finds the shared libraries it was linked with
# (FFTW, MPI, CUDA, ...) where they were at build time, also when they
# are not in a standard place.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

option(ERMOD_ENABLE_MPI "Build with MPI (one GPU, or one core, per process)" ON)
option(ERMOD_ENABLE_DOUBLE "Use double precision instead of single" OFF)

# Kokkos-FFT 2.0 requires Kokkos 5.0. It picks the FFT library that
# belongs to the Kokkos backend (cuFFT, hipFFT, FFTW, ...).
find_package(Kokkos 5.0 REQUIRED)
find_package(KokkosFFT REQUIRED)

set(ERMOD_TOP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(ERMOD_VMDPLUGIN_DIR "${ERMOD_TOP_DIR}/vmdplugins")
set(ERMOD_PLUGIN_DIR "${CMAKE_INSTALL_FULL_LIBEXECDIR}/${PROJECT_NAME}")

# Working precision ("real_t" in host/real.hpp).
if(ERMOD_ENABLE_DOUBLE)
  add_compile_definitions("$<$<COMPILE_LANGUAGE:CXX>:ERMOD_DOUBLE_PRECISION>")
endif()

# vmdfio.c includes config.h.
configure_file(config.h.cmake.in config.h @ONLY)

# ---------------------------------------------------------------------
# Host-side C++ (host/): settings, system, energy coordinate, insertion,
# accumulation, input and output. Plain C++20, no Kokkos, so that it is
# compiled without the options Kokkos brings along (-march=native,
# CUDA, ...).
add_library(ermod_host STATIC
  host/accumulate.cpp
  host/bestfit.cpp
  host/ene_param.cpp
  host/energy_mesh.cpp
  host/host_isa.cpp
  host/insertion.cpp
  host/messages.cpp
  host/namelist.cpp
  host/output.cpp
  host/pme.cpp
  host/realspace.cpp
  host/topology.cpp
  host/trajectory.cpp)
target_include_directories(ermod_host PUBLIC host)
target_compile_features(ermod_host PUBLIC cxx_std_20)
# No fusing of multiply and add: this code follows the arithmetic of
# the Fortran program it replaces, operation by operation, and its
# results should not depend on the machine it is built on.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-ffp-contract=off ERMOD_HAVE_FP_CONTRACT_OFF)
if(ERMOD_HAVE_FP_CONTRACT_OFF)
  target_compile_options(ermod_host PRIVATE -ffp-contract=off)
endif()

# ---------------------------------------------------------------------
# The processes of a run (parallel/): the layer over MPI. Built without
# MPI, the same functions serve a single process.
add_library(ermod_parallel STATIC parallel/parallel.cpp)
target_include_directories(ermod_parallel PUBLIC parallel)
target_compile_features(ermod_parallel PUBLIC cxx_std_20)
if(ERMOD_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_compile_definitions(ermod_parallel PRIVATE ERMOD_USE_MPI)
  target_link_libraries(ermod_parallel PUBLIC MPI::MPI_CXX)
endif()

# ---------------------------------------------------------------------
# Kokkos kernels (kokkos/). Kokkos is linked PRIVATE so that its compile
# options reach these sources only.
add_library(ermod_kokkos STATIC
  kokkos/device_data.cpp
  kokkos/engproc.cpp
  kokkos/ermod_kokkos.cpp
  kokkos/fft.cpp
  kokkos/realcal.cpp
  kokkos/realspace.cpp
  kokkos/reciprocal.cpp
  kokkos/recpcal.cpp)
target_link_libraries(ermod_kokkos PRIVATE Kokkos::kokkos KokkosFFT::fft)
# the kernels use host/ for the working precision and the host-side
# arithmetic of the real-space and reciprocal parts
target_link_libraries(ermod_kokkos PUBLIC ermod_host)

# ---------------------------------------------------------------------
# erdst itself (driver/erdst.cpp).
add_executable(erdst
  driver/erdst.cpp
  host/vmd_frames.cpp
  host/vmdfio.c)
# the second thread that reads the configurations ahead
find_package(Threads REQUIRED)
target_link_libraries(erdst PRIVATE Threads::Threads)
# config.h for vmdfio.c, and the headers of the plugins
target_include_directories(erdst PRIVATE
  "${CMAKE_CURRENT_BINARY_DIR}" "${ERMOD_VMDPLUGIN_DIR}")
target_compile_definitions(erdst PRIVATE
  HAVE_CONFIG_H ERMOD_VERSION="${PROJECT_VERSION}")
set_source_files_properties(host/vmdfio.c PROPERTIES
  COMPILE_DEFINITIONS "INSTALL_PLUGIN_PATH=\"${ERMOD_PLUGIN_DIR}\"")
if(ERMOD_HAVE_FP_CONTRACT_OFF)
  target_compile_options(erdst PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
endif()
target_link_libraries(erdst PRIVATE
  ermod_kokkos ermod_host ermod_parallel ${CMAKE_DL_LIBS} m)
set_target_properties(erdst PROPERTIES LINKER_LANGUAGE CXX)

install(TARGETS erdst RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
file(GLOB ERMOD_VMD_PLUGINS "${ERMOD_VMDPLUGIN_DIR}/libexec/*.so")
install(PROGRAMS ${ERMOD_VMD_PLUGINS} DESTINATION "${ERMOD_PLUGIN_DIR}")

# ---------------------------------------------------------------------
# Tests.
enable_testing()

# Kokkos kernels against a plain host implementation of the same loops.
foreach(name realcal realspace fft recpcal reciprocal engproc device_data)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_include_directories(test_${name} PRIVATE kokkos)
  target_link_libraries(test_${name} PRIVATE ermod_kokkos Kokkos::kokkos)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()

# The process layer: with MPI, two processes.
add_executable(test_parallel tests/test_parallel.cpp)
target_link_libraries(test_parallel PRIVATE ermod_parallel)
if(ERMOD_ENABLE_MPI)
  set(ERMOD_TEST_LAUNCH ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2)
  set(ERMOD_TEST_MPI -DMPIEXEC=${MPIEXEC_EXECUTABLE} -DNUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG} -DNPROC=2)
  set(ERMOD_TEST_REFERENCE np2)
else()
  set(ERMOD_TEST_LAUNCH "")
  set(ERMOD_TEST_MPI "")
  set(ERMOD_TEST_REFERENCE np1)
endif()
add_test(NAME parallel COMMAND ${ERMOD_TEST_LAUNCH} $<TARGET_FILE:test_parallel>)

# The host-side parts: settings, system, energy coordinate, insertion,
# accumulation, formats, files, reading of the configurations.
add_executable(test_host tests/test_host.cpp)
target_link_libraries(test_host PRIVATE ermod_host)
target_compile_definitions(test_host PRIVATE
  "ERMOD_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/data\"")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test_host_work")
add_test(NAME host COMMAND test_host
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test_host_work")

# The whole program on small systems (tests/run_erdst.cmake): it must
# run and write its files, and the averages must agree with those kept
# in tests/reference/. The insertion draws other random numbers with
# two processes than with one, hence a reference for each.
add_executable(make_trajectory tests/make_trajectory.cpp)
target_compile_features(make_trajectory PRIVATE cxx_std_20)
add_executable(compare_numbers tests/compare_numbers.cpp)
target_compile_features(compare_numbers PRIVATE cxx_std_20)
set(ERMOD_RUN_TEST ${CMAKE_COMMAND}
  -DEXE=$<TARGET_FILE:erdst>
  -DGEN=$<TARGET_FILE:make_trajectory>
  -DCMP=$<TARGET_FILE:compare_numbers>
  -DDATA=${CMAKE_CURRENT_SOURCE_DIR}/tests/data
  ${ERMOD_TEST_MPI})
set(ERMOD_RUN_TESTS "")
foreach(kind soln refs wsys perm fsol wins flex)
  add_test(NAME run_${kind}
    COMMAND ${ERMOD_RUN_TEST} -DKIND=${kind}
      -DWORK=${CMAKE_CURRENT_BINARY_DIR}/run_${kind}
      -DREFERENCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/${ERMOD_TEST_REFERENCE}/${kind}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_erdst.cmake)
  list(APPEND ERMOD_RUN_TESTS run_${kind})
endforeach()
# The same with the forms of the algorithms that are meant for a GPU
# (kokkos/ermod_kokkos.hpp, many_thread_paths), so that these are
# tested where there is none.
set(ERMOD_RUN_TESTS_DEVICE_PATHS "")
foreach(kind soln refs wsys perm fsol wins flex)
  add_test(NAME run_${kind}_device_paths
    COMMAND ${ERMOD_RUN_TEST} -DKIND=${kind}
      -DWORK=${CMAKE_CURRENT_BINARY_DIR}/run_${kind}_device_paths
      -DREFERENCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/${ERMOD_TEST_REFERENCE}/${kind}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_erdst.cmake)
  list(APPEND ERMOD_RUN_TESTS_DEVICE_PATHS run_${kind}_device_paths)
endforeach()
set_tests_properties(${ERMOD_RUN_TESTS_DEVICE_PATHS} PROPERTIES
  ENVIRONMENT "ERMOD_PLUGINS=${ERMOD_VMDPLUGIN_DIR}/libexec;ERMOD_DEVICE_PATHS=1")
# And without the list of the sites of the real-space part
# (ERMOD_SITE_LIST=0), which the runs above make.
set(ERMOD_RUN_TESTS_SITE_LIST "")
foreach(kind soln refs)
  add_test(NAME run_${kind}_pair_list
    COMMAND ${ERMOD_RUN_TEST} -DKIND=${kind}
      -DWORK=${CMAKE_CURRENT_BINARY_DIR}/run_${kind}_pair_list
      -DREFERENCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/reference/${ERMOD_TEST_REFERENCE}/${kind}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_erdst.cmake)
  list(APPEND ERMOD_RUN_TESTS_SITE_LIST run_${kind}_pair_list)
endforeach()
set_tests_properties(${ERMOD_RUN_TESTS_SITE_LIST} PROPERTIES
  ENVIRONMENT "ERMOD_PLUGINS=${ERMOD_VMDPLUGIN_DIR}/libexec;ERMOD_DEVICE_PATHS=1;ERMOD_SITE_LIST=0")

if(ERMOD_ENABLE_MPI)
  # the solution system must not depend on the number of processes
  add_test(NAME run_soln_processes
    COMMAND ${ERMOD_RUN_TEST} -DKIND=soln
      -DWORK=${CMAKE_CURRENT_BINARY_DIR}/run_soln_processes
      -DNPROC_B=1
      -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_erdst.cmake)
  list(APPEND ERMOD_RUN_TESTS run_soln_processes)
endif()
set_tests_properties(${ERMOD_RUN_TESTS} PROPERTIES
  ENVIRONMENT "ERMOD_PLUGINS=${ERMOD_VMDPLUGIN_DIR}/libexec")

message(STATUS "erdst: MPI ${ERMOD_ENABLE_MPI}, "
  "double precision ${ERMOD_ENABLE_DOUBLE}, "
  "Kokkos ${Kokkos_VERSION} (${Kokkos_DEVICES})")
