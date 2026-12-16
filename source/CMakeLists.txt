cmake_minimum_required(VERSION 3.20.2)

if(NOT DEFINED CONFIG)
    message(FATAL_ERROR "Required config (-DCONFIG=): gnuReleaseMPI, gnuDebugMPI, intelReleaseMPI, intelDebugMPI, gnuRelease, gnuDebug, intelRelease, intelDebug")
endif()

include(${CMAKE_SOURCE_DIR}/../config/parse_arguments.cmake)
include(${CMAKE_SOURCE_DIR}/../config/set_compilers.cmake)
include(${CMAKE_SOURCE_DIR}/../config/compiler_flags.cmake)
include(${CMAKE_SOURCE_DIR}/../config/mixed.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_static_library.cmake)

set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(RICH_MONTECARLO_POLARIZATION "Enable Monte Carlo linear polarization packet state" OFF)
if(RICH_MONTECARLO_POLARIZATION)
    add_compile_definitions(MONTECARLO_POLARIZATION)
endif()

message(STATUS "CXX Standard: " ${CMAKE_CXX_STANDARD})
message(STATUS "Build Type: " ${CMAKE_BUILD_TYPE})

string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type_upper)
message(STATUS "CXX flags:     ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type_upper}}")
message(STATUS "Fortran flags: ${CMAKE_Fortran_FLAGS} ${CMAKE_Fortran_FLAGS_${build_type_upper}}")

project(rich)
enable_testing()

set(EXE_NAME ${CMAKE_PROJECT_NAME}_${CONFIG})
enable_language(Fortran CXX)


# ADDING PROFILER
if (${PROF})
    message(STATUS "Compiling with GProf")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -pg")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -pg")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -g -pg")
else()
    message(STATUS "Compiling without GProf")
endif()

if(NOT TEST_DIR)
    message(FATAL_ERROR "TEST_DIR is not set. Please set it (using '-DTEST_DIR=XX') to a test directory under 'runs/' or a repo-relative directory.")
endif()

if(EXISTS "${PROJECT_SOURCE_DIR}/../runs/${TEST_DIR}")
    set(TEST_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../runs/${TEST_DIR}")
elseif(EXISTS "${PROJECT_SOURCE_DIR}/../${TEST_DIR}")
    set(TEST_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../${TEST_DIR}")
else()
    message(FATAL_ERROR "Could not find test directory. Checked: ${PROJECT_SOURCE_DIR}/../runs/${TEST_DIR} and ${PROJECT_SOURCE_DIR}/../${TEST_DIR}")
endif()

# =============================================
# Submodule directory definitions
# =============================================
set(MADVORO_DIR      "${PROJECT_SOURCE_DIR}/3D/tessellation/voronoi")
set(MADCART_DIR      "${PROJECT_SOURCE_DIR}/3D/tessellation/cartesian")
set(STORM_DIR        "${PROJECT_SOURCE_DIR}/monte")
set(MPI_UTILS_DIR    "${PROJECT_SOURCE_DIR}/utils/mpi_utils")
set(SPATIAL_DS_DIR   "${PROJECT_SOURCE_DIR}/utils/spatial_ds")
set(MESH_DECOMP_DIR  "${PROJECT_SOURCE_DIR}/3D/tessellation/MeshDecomposer3D")
add_compile_definitions(RICH_IMC_DDMC_ENABLED)

# =============================================
# Source collection
# =============================================
# RICH sources are discovered recursively so adding a new RICH directory does
# not require editing this file. Dependency projects are excluded before the
# executable is created; their native CMake files below own their sources.
file(GLOB_RECURSE RICH_SRC
     "${PROJECT_SOURCE_DIR}/*.cpp"
     "${PROJECT_SOURCE_DIR}/*.c")

set(RICH_EXTERNAL_SOURCE_DIRS
    "${PROJECT_SOURCE_DIR}/monte"
    "${PROJECT_SOURCE_DIR}/3D/tessellation/voronoi"
    "${PROJECT_SOURCE_DIR}/3D/tessellation/cartesian"
    "${PROJECT_SOURCE_DIR}/3D/tessellation/MeshDecomposer3D"
    "${PROJECT_SOURCE_DIR}/utils/mpi_utils"
    "${PROJECT_SOURCE_DIR}/utils/spatial_ds"
    "${PROJECT_SOURCE_DIR}/utils/VOLT"
    "${PROJECT_SOURCE_DIR}/utils/rma"
)
foreach(_external_source_dir IN LISTS RICH_EXTERNAL_SOURCE_DIRS)
    list(FILTER RICH_SRC EXCLUDE REGEX "^${_external_source_dir}(/|$)")
endforeach()

file(GLOB_RECURSE TEST_SRC CONFIGURE_DEPENDS
     "${TEST_SOURCE_DIR}/*.cpp"
     "${TEST_SOURCE_DIR}/*.c")
include(${CMAKE_SOURCE_DIR}/../config/find_HDF5.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_VTK.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_JSON.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_Boost.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_cgal.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_vtune.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_ParMETIS.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_ibverbs.cmake)
include(${CMAKE_SOURCE_DIR}/../config/include_3rdparty.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_python.cmake)
include(${CMAKE_SOURCE_DIR}/../config/find_pybind11.cmake)
include(${CMAKE_SOURCE_DIR}/../config/set_placeholders.cmake)

if(DEFINED PYBIND11_DIRECTORY)
    find_package(pybind11 QUIET CONFIG PATHS ${PYBIND11_DIRECTORY} NO_DEFAULT_PATH)
else()
    find_package(pybind11 QUIET CONFIG)
endif()

if(pybind11_FOUND)
    message(STATUS "pybind11 directory: ${pybind11_DIR}")
else()
    message(STATUS "pybind11 not found -- Python embedding disabled")
endif()

# HDF5
if(DEFINED DYNAMIC_LIBS)
    find_library(HDF5 hdf5 PATHS ${HDF5_LIB_DIRECTORY})
    find_library(HDF5_HL hdf5_hl PATHS ${HDF5_LIB_DIRECTORY})
    find_library(HDF5_CPP hdf5_cpp PATHS ${HDF5_LIB_DIRECTORY})
else()
    find_static_library(HDF5 hdf5 PATHS ${HDF5_LIB_DIRECTORY})
    find_static_library(HDF5_HL hdf5_hl PATHS ${HDF5_LIB_DIRECTORY})
    find_static_library(HDF5_CPP hdf5_cpp PATHS ${HDF5_LIB_DIRECTORY})
endif()
set(HDF5_LIBS ${HDF5_CPP} ${HDF5_HL} ${HDF5})

if (NOT HDF5_CPP)
    message(FATAL_ERROR "NO HDF5_CPP")
endif()
if (NOT HDF5_HL)
    message(FATAL_ERROR "NO HDF5_HL")
endif()
if (NOT HDF5)
    message(FATAL_ERROR "NO HDF5")
endif()


# Static HDF5 needs its transitive deps linked explicitly
if(NOT DEFINED DYNAMIC_LIBS)
    # Szip (compression filter used by this HDF5 build)
    if(DEFINED ENV{EBROOTSZIP})
        find_library(SZIP_LIB sz PATHS "$ENV{EBROOTSZIP}/lib" NO_DEFAULT_PATH)
    else()
        find_library(SZIP_LIB sz)
    endif()
    if(SZIP_LIB)
        list(APPEND HDF5_LIBS ${SZIP_LIB})
        message(STATUS "Szip for static HDF5: ${SZIP_LIB}")
    endif()
endif()

# If HDF5 was built with parallel support its headers include <mpi.h> and
# its library references MPI symbols.  Provide the MPI include path and
# link target even for serial builds so that compilation and linking succeed.
if(EXISTS "${HDF5_INCLUDE}/H5pubconf.h")
    file(STRINGS "${HDF5_INCLUDE}/H5pubconf.h" _h5_parallel
         REGEX "^#define H5_HAVE_PARALLEL ")
else()
    set(_h5_parallel "")
endif()

if(_h5_parallel)
    if(NOT DEFINED MPI)
        find_package(MPI QUIET)
        if(MPI_C_FOUND)
            include_directories(${MPI_C_INCLUDE_DIRS})
            if(NOT DEFINED DYNAMIC_LIBS)
                list(APPEND HDF5_LIBS MPI::MPI_C)
            endif()
            message(STATUS "HDF5 is parallel-enabled; adding MPI for serial build: ${MPI_C_INCLUDE_DIRS}")
        else()
            message(WARNING "HDF5 requires MPI headers (H5_HAVE_PARALLEL) but MPI was not found")
        endif()
    else()
        # Only MPI::MPI_C is used here. A bare find_package(MPI) would also
        # require Fortran MPI, which fails when the Fortran compiler cannot read
        # the MPI suite's module files (ifx with a gfortran-built OpenMPI).
        find_package(MPI REQUIRED COMPONENTS C)
        if(NOT DEFINED DYNAMIC_LIBS)
            list(APPEND HDF5_LIBS MPI::MPI_C)
        endif()
    endif()
endif()

# MPI (discovered in set_compilers.cmake via mpicxx wrapper)

# VTK (found and validated in config/find_VTK.cmake)

include_directories(${PROJECT_SOURCE_DIR})
include_directories("${PROJECT_SOURCE_DIR}/..") # TODO: REMOVE!
include_directories("${PROJECT_SOURCE_DIR}/utils")
include_directories("${PROJECT_SOURCE_DIR}/3D/tessellation")
include_directories("${BOOST_DIR}/include")
include_directories(${HDF5_INCLUDE})


# json
if(JSONCPP_INCLUDE AND JSONCPP_LIB_DIRECTORY)
    include_directories(${JSONCPP_INCLUDE})
    if(DEFINED DYNAMIC_LIBS)
        find_library(JSONCPP_LIB jsoncpp PATHS ${JSONCPP_LIB_DIRECTORY})
    else()
        # static library
        find_static_library(JSONCPP_LIB jsoncpp PATHS ${JSONCPP_LIB_DIRECTORY})
    endif()
endif()

# parmetis
if(PARMETIS_INCLUDE AND PARMETIS_LIB_DIRECTORY)
    include_directories(${PARMETIS_INCLUDE})
    if(DEFINED DYNAMIC_LIBS)
        find_library(PARMETIS_LIB parmetis PATHS ${PARMETIS_LIB_DIRECTORY})
    else()
        find_static_library(PARMETIS_LIB parmetis PATHS ${PARMETIS_LIB_DIRECTORY})
    endif()
endif()

# metis
if(METIS_INCLUDE AND METIS_LIB_DIRECTORY)
    include_directories(${METIS_INCLUDE})
    find_library(METIS_LIB metis PATHS ${METIS_LIB_DIRECTORY})
endif()

# gklib
if(GKLIB_INCLUDE AND GKLIB_LIB_DIRECTORY)
    include_directories(${GKLIB_INCLUDE})
    if(DEFINED DYNAMIC_LIBS)
        find_library(GKLIB_LIB GKlib PATHS ${GKLIB_LIB_DIRECTORY})
    else()
        find_static_library(GKLIB_LIB GKlib PATHS ${GKLIB_LIB_DIRECTORY})
    endif()
endif()

# cgal
if(CGAL_DIRECTORY)
    # TODO Later: crashes (MPFR)
    # find_package(CGAL QUIET PATHS ${CGAL_DIRECTORY} NO_DEFAULT_PATH)
endif()

# vtune
if(DEFINED VTUNE_INCLUDE)
    # target json_cpp
    include_directories(${VTUNE_INCLUDE})
endif()

# =============================================
# Parse MPI flags (reused for submodule targets)
# =============================================
if(DEFINED MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# =============================================
# Dependency library targets
# =============================================
if(DEFINED MPI)
    set(MADVORO_WITH_MPI ON)
    set(MADCART_WITH_MPI ON)
    set(STORM_WITH_MPI ON)
else()
    set(MADVORO_WITH_MPI OFF)
    set(MADCART_WITH_MPI OFF)
    set(STORM_WITH_MPI OFF)
endif()
set(MADVORO_BUILD_EXAMPLES OFF)
set(MADCART_BUILD_EXAMPLES OFF)
option(STORM_BUILD_EXAMPLES "Build STORM standalone example programs" OFF)
find_package(ZLIB REQUIRED)
set(STORM_WITH_COMPTON ON)
set(STORM_COMPTON_HDF5_INCLUDE_DIRS "${HDF5_INCLUDE}")
if(_h5_parallel AND NOT DEFINED MPI AND MPI_C_FOUND)
    list(APPEND STORM_COMPTON_HDF5_INCLUDE_DIRS ${MPI_C_INCLUDE_DIRS})
endif()
set(STORM_COMPTON_HDF5_LIBRARIES "${HDF5}")
if(NOT DEFINED DYNAMIC_LIBS)
    if(SZIP_LIB)
        list(APPEND STORM_COMPTON_HDF5_LIBRARIES "${SZIP_LIB}")
    endif()
    list(APPEND STORM_COMPTON_HDF5_LIBRARIES ZLIB::ZLIB ${CMAKE_DL_LIBS})
    if(_h5_parallel AND TARGET MPI::MPI_C)
        list(APPEND STORM_COMPTON_HDF5_LIBRARIES MPI::MPI_C)
    endif()
endif()
set(STORM_DEFAULT_COMPTON_MASTER_TABLE "${PROJECT_SOURCE_DIR}/../data/compton/mace_compton_master_128g_64T_12a.h5")

set(MADVORO_DEPS_DIR "${PROJECT_SOURCE_DIR}/utils")
set(MADCART_DEPS_DIR "${PROJECT_SOURCE_DIR}/utils")
set(STORM_DEPS_DIR "${PROJECT_SOURCE_DIR}/utils")
set(STORM_POINT_HEADER "3D/elementary/Vector3D.hpp" CACHE STRING "The header of STORM's particles' point type" FORCE)
set(STORM_MADVORO_DIR "${MADVORO_DIR}")
set(STORM_MADCART_DIR "${MADCART_DIR}")
set(STORM_MESH_DECOMPOSER_DIR "${MESH_DECOMP_DIR}")

# VOLT runs the loops of RICH, MadVoro and STORM serially, on host threads or (with Kokkos) on a GPU, as each
# feature is configured at run time (VOLT_CONFIG). Kokkos is in the build only with VOLT_WITH_KOKKOS=ON
# (build_rich.sh --with-gpu).
if(NOT DEFINED VOLT_WITH_KOKKOS)
    set(VOLT_WITH_KOKKOS OFF CACHE STRING "The GPU backend of VOLT, through Kokkos: ON or OFF")
endif()
# Find Kokkos here, before VOLT, MadVoro and STORM, so that they share this Kokkos::kokkos target and the HIP
# adjustments below reach them.
if(VOLT_WITH_KOKKOS)
    find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)
endif()
if(VOLT_WITH_KOKKOS AND Kokkos_FOUND)
    # launch_compiler hands every compile and link that depends on Kokkos to
    # hipcc. hipcc (clang) otherwise picks the newest GCC it finds for its
    # libstdc++ headers and libraries, which need not be the host g++'s; with
    # -static-libstdc++ a mismatch fails at link time or mixes two libstdc++.
    # nvcc already uses the host g++, so CUDA needs nothing here.
    if("HIP" IN_LIST Kokkos_DEVICES AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
            OUTPUT_VARIABLE _rich_libgcc OUTPUT_STRIP_TRAILING_WHITESPACE)
        get_filename_component(_rich_gcc_install_dir "${_rich_libgcc}" DIRECTORY)
        message(STATUS "hipcc uses the host GCC installation: ${_rich_gcc_install_dir}")
        set_property(TARGET Kokkos::kokkos APPEND PROPERTY
            INTERFACE_COMPILE_OPTIONS "--gcc-install-dir=${_rich_gcc_install_dir}")
        set_property(TARGET Kokkos::kokkos APPEND PROPERTY
            INTERFACE_LINK_OPTIONS "--gcc-install-dir=${_rich_gcc_install_dir}")
    endif()
    # hipcc's -fopenmp links LLVM's libomp, which also serves the GOMP_* calls
    # of g++-compiled objects. A second runtime (the static libgomp from
    # compiler_flags.cmake) would give Kokkos' threads the wrong omp_get_thread_num().
    # Run with the libomp of that hipcc: without a runpath, the loader may pick
    # another one first (on Frontier ld.so.conf lists CCE's).
    if("HIP" IN_LIST Kokkos_DEVICES)
        string(REPLACE "-Wl,-Bstatic -lgomp -Wl,-Bdynamic" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        get_filename_component(_rich_hip_bin "${Kokkos_CXX_COMPILER}" DIRECTORY)
        find_path(RICH_HIP_LIBOMP_DIR libomp.so
            HINTS "${_rich_hip_bin}/../lib/llvm/lib" "${_rich_hip_bin}/../llvm/lib"
            NO_DEFAULT_PATH)
        if(RICH_HIP_LIBOMP_DIR)
            message(STATUS "HIP OpenMP runtime: ${RICH_HIP_LIBOMP_DIR}/libomp.so")
            set_property(TARGET Kokkos::kokkos APPEND PROPERTY
                INTERFACE_LINK_OPTIONS "-Wl,-rpath,${RICH_HIP_LIBOMP_DIR}")
        endif()
        # The link driver (hipcc) adds that runtime only when it is told -fopenmp; the libgomp that g++'s
        # FindOpenMP gives the dependencies' OpenMP::OpenMP_CXX is dropped below, after they are added
        set_property(TARGET Kokkos::kokkos APPEND PROPERTY INTERFACE_LINK_OPTIONS "-fopenmp")
        set(RICH_HIP_ONE_OPENMP ON)
    endif()
endif()

add_subdirectory("${PROJECT_SOURCE_DIR}/utils/VOLT" "${CMAKE_BINARY_DIR}/dependencies/VOLT"
                 EXCLUDE_FROM_ALL)
add_subdirectory("${MPI_UTILS_DIR}" "${CMAKE_BINARY_DIR}/dependencies/mpi_utils"
                 EXCLUDE_FROM_ALL)
add_subdirectory("${MADVORO_DIR}" "${CMAKE_BINARY_DIR}/dependencies/madvoro"
                 EXCLUDE_FROM_ALL)
add_subdirectory("${MADCART_DIR}" "${CMAKE_BINARY_DIR}/dependencies/madcart"
                 EXCLUDE_FROM_ALL)
add_subdirectory("${STORM_DIR}" "${CMAKE_BINARY_DIR}/dependencies/storm"
                 EXCLUDE_FROM_ALL)
if(RICH_HIP_ONE_OPENMP AND TARGET OpenMP::OpenMP_CXX)
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES "")
endif()

# STORM's Compton tables (MACE) are OpenMP code inside static libraries, so the
# final link must bring in the OpenMP runtime after them. FindOpenMP does not
# always name the runtime library (OpenMP_CXX_LIB_NAMES lacked gomp while
# CMAKE_CXX_FLAGS carried -lgomp, and is empty for the Intel compilers); the
# imported target then carries only the compile flag, and with GCC nothing links
# libgomp, leaving GOMP_* symbols unresolved. Passing the OpenMP flag to the link driver
# makes it append the runtime (libgomp for GCC, libiomp5 for the Intel
# compilers) after every object and archive.
if(NOT VOLT_WITH_KOKKOS)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()
function(rich_link_openmp target)
    if(NOT VOLT_WITH_KOKKOS)
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
        target_link_options(${target} PRIVATE "SHELL:${OpenMP_CXX_FLAGS}")
    endif()
endfunction()

# Header-only dependencies do not currently define targets in their native
# CMake files, so expose their include trees as local interface targets.
add_library(spatial_ds INTERFACE)
target_include_directories(spatial_ds INTERFACE "${SPATIAL_DS_DIR}")

add_library(mesh_decomposer INTERFACE)
target_include_directories(mesh_decomposer INTERFACE "${MESH_DECOMP_DIR}")

message(STATUS "Dependency targets: madvoro madcart storm mpi_utils spatial_ds mesh_decomposer")

# =============================================
# RICH executable
# =============================================
# The files that run VOLT stages (those that include VOLT/VOLT.hpp; headers include VOLT/Host.hpp) are compiled
# with VOLT::volt, so with a CUDA or HIP Kokkos they alone go through Kokkos' compiler; the others see VOLT::volt_host.
# A file this misses (its include came after the configure, or through a header) does not compile in a device build:
# VOLT/VOLT.hpp checks that it is compiled with VOLT::volt.
set(RICH_STAGE_SRC "")
foreach(_source IN LISTS RICH_SRC TEST_SRC)
    file(STRINGS "${_source}" _runs_stages REGEX "^[ \t]*#[ \t]*include[ \t]*[\"<]VOLT/VOLT\\.hpp[\">]" LIMIT_COUNT 1)
    if(_runs_stages)
        list(APPEND RICH_STAGE_SRC "${_source}")
    endif()
endforeach()
if(RICH_STAGE_SRC)
    list(REMOVE_ITEM RICH_SRC ${RICH_STAGE_SRC})
    list(REMOVE_ITEM TEST_SRC ${RICH_STAGE_SRC})
endif()
set(RICH_LIBRARIES madvoro madcart storm mpi_utils spatial_ds mesh_decomposer)
add_library(rich_stages OBJECT ${RICH_STAGE_SRC})
target_link_libraries(rich_stages PRIVATE VOLT::volt ${RICH_LIBRARIES})
if(DEFINED MPI)
    target_link_libraries(rich_stages PRIVATE MPI::MPI_CXX)
endif()
message(STATUS "RICH files that run VOLT stages: ${RICH_STAGE_SRC}")

add_executable(${EXE_NAME} ${TEST_SRC} ${RICH_SRC})

if(${MIXED_BUILD})
    message(STATUS "Mixed build: marking some files for debug")
    mark_debug_sources("${EXE_NAME}")
endif()

# ======================= LINKING =======================

if(CGAL_DIRECTORY)
    # TODO: at least this line
    # target_link_libraries(${EXE_NAME} PRIVATE CGAL::CGAL)

    # # Optionally: if you use CGAL Core
    # if(TARGET CGAL::CGAL_Core)
    #     target_link_libraries(my_program PRIVATE CGAL::CGAL_Core)
    # endif()
endif()

target_link_libraries(
    ${EXE_NAME} 
    PRIVATE
    rich_stages VOLT::volt_host ${RICH_LIBRARIES}
    ZLIB::ZLIB
    ${HDF5_LIBS} 
    ${VTK_LIBRARIES}
    ${CMAKE_DL_LIBS}
)
target_link_options(${EXE_NAME} PRIVATE -rdynamic)
rich_link_openmp(${EXE_NAME})

# ROCTx is AMD-only; Kokkos_DEVICES comes from find_package(Kokkos) in STORM
if(VOLT_WITH_KOKKOS AND "HIP" IN_LIST Kokkos_DEVICES)
    set(_rocm_root "$ENV{ROCM_PATH}")
    if(NOT _rocm_root)
        set(_rocm_root "/opt/rocm")
    endif()
    find_library(ROCTX_LIBRARY rocprofiler-sdk-roctx
        HINTS "${_rocm_root}/lib")
    if(ROCTX_LIBRARY)
        target_link_libraries(${EXE_NAME} PRIVATE ${ROCTX_LIBRARY})
        message(STATUS "ROCTx: ${ROCTX_LIBRARY}")
    else()
        message(WARNING "librocprofiler-sdk-roctx not found; --profile-cycle will not link")
    endif()
endif()

if(DEFINED MPI)
    target_link_libraries(${EXE_NAME} PRIVATE MPI::MPI_CXX)
    add_executable(rich_particle_mpi_dtype_test EXCLUDE_FROM_ALL
        "${PROJECT_SOURCE_DIR}/../regression_tests/mpi_particle_dtype/test.cpp")
    target_include_directories(rich_particle_mpi_dtype_test PRIVATE
        $<TARGET_PROPERTY:${EXE_NAME},INCLUDE_DIRECTORIES>)
    target_link_libraries(rich_particle_mpi_dtype_test PRIVATE
        MPI::MPI_CXX storm VOLT::volt_host mpi_utils mesh_decomposer)
    rich_link_openmp(rich_particle_mpi_dtype_test)
    add_test(NAME rich_particle_mpi_dtype_test COMMAND ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:rich_particle_mpi_dtype_test>)
    set_tests_properties(rich_particle_mpi_dtype_test PROPERTIES TIMEOUT 30 PROCESSORS 2)
    add_executable(rich_particle_mpi_dtype_extended_test EXCLUDE_FROM_ALL
        "${PROJECT_SOURCE_DIR}/../regression_tests/mpi_particle_dtype/test.cpp")
    target_include_directories(rich_particle_mpi_dtype_extended_test PRIVATE
        $<TARGET_PROPERTY:${EXE_NAME},INCLUDE_DIRECTORIES>)
    target_compile_definitions(rich_particle_mpi_dtype_extended_test PRIVATE
        STORM_DEBUG=1 STORM_WITH_TRACING_HISTORY=3 MONTECARLO_POLARIZATION)
    target_link_libraries(rich_particle_mpi_dtype_extended_test PRIVATE
        MPI::MPI_CXX storm VOLT::volt_host mpi_utils mesh_decomposer)
    rich_link_openmp(rich_particle_mpi_dtype_extended_test)
    add_test(NAME rich_particle_mpi_dtype_extended_test COMMAND ${MPIEXEC_EXECUTABLE}
        ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:rich_particle_mpi_dtype_extended_test>)
    set_tests_properties(rich_particle_mpi_dtype_extended_test PROPERTIES TIMEOUT 30 PROCESSORS 2)
endif()

if(DEFINED JSONCPP_LIB)
    target_link_libraries(${EXE_NAME} PRIVATE ${JSONCPP_LIB})
endif()

if(DEFINED PARMETIS_LIB)
    target_link_libraries(${EXE_NAME} PRIVATE ${PARMETIS_LIB})
    # define "WITH_PARMETIS"
    add_compile_definitions("WITH_PARMETIS")
endif()

if(DEFINED METIS_LIB)
    target_link_libraries(${EXE_NAME} PRIVATE ${METIS_LIB})
endif()

if(DEFINED GKLIB_LIB)
    target_link_libraries(${EXE_NAME} PRIVATE ${GKLIB_LIB})
endif()

# link boost
if(DEFINED BOOST_DIR)
    target_link_directories(${EXE_NAME} PRIVATE ${BOOST_DIR}/lib)
endif()

# link pybind11 (includes Python automatically)
if(pybind11_FOUND)
    target_link_libraries(${EXE_NAME} PRIVATE pybind11::embed)
endif()

# link vtune
if((DEFINED VTUNE_INCLUDE) AND (DEFINED VTUNE_LIB_DIRECTORY))
    set(VTUNE_LIB ${VTUNE_LIB_DIRECTORY}/libittnotify.a)
    target_link_libraries(${EXE_NAME} PRIVATE "${VTUNE_LIB}")
    add_compile_definitions("WITH_VTUNE")
endif()

if(DEFINED IBV)
    target_link_libraries(${EXE_NAME} PRIVATE ${IBVERBS_LIB})
    target_include_directories(${EXE_NAME} PRIVATE ${IBVERBS_INCLUDE})
endif()

vtk_module_autoinit(
  TARGETS ${EXE_NAME}
  MODULES ${VTK_LIBRARIES}
)
