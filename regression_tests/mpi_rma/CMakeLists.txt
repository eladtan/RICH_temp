cmake_minimum_required(VERSION 3.14)
project(RichMPIRMARegression LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(MPI 3.0 REQUIRED COMPONENTS CXX)
get_filename_component(RICH_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
# As RICH's compiler flags: no fused multiply-adds, which break MadVoro's exact-arithmetic Delaunay predicates (with
# -march flags that have FMA, the Crooked Pipe's mesh build then fails depending on how the compiler inlines them)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

add_executable(mpi_rma_agent agent.cpp)
target_compile_definitions(mpi_rma_agent PRIVATE __WITH_MPI OMPI_SKIP_MPICXX)
target_include_directories(mpi_rma_agent PRIVATE "${RICH_ROOT}/source/utils")
target_link_libraries(mpi_rma_agent PRIVATE MPI::MPI_CXX)

# Build the existing benchmark without writing generated files or binaries
# into STORM. Regression defaults keep native backends disabled.
option(BUILD_CROOKED_PIPE "Build STORM's unchanged Crooked Pipe benchmark" ON)
option(ENABLE_OFI_BACKEND "Enable OFI for backend timing comparisons" OFF)
option(AUDIT_MPI_RMA "Count MPI RMA calls through PMPI (disable for timing)" ON)
option(BUILD_MARSHAK "Build the external parallel Marshak comparison driver" OFF)
# A GPU (Kokkos) build: as RICH's source/CMakeLists.txt, Kokkos is found first so that STORM and VOLT share it, hipcc
# uses the host GCC's libstdc++, and the executables link with the runtime of hipcc's OpenMP
if(VOLT_WITH_KOKKOS AND NOT VOLT_WITH_KOKKOS STREQUAL "OFF")
  find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)
  if("HIP" IN_LIST Kokkos_DEVICES)
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
                    OUTPUT_VARIABLE _libgcc OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(_gcc_install_dir "${_libgcc}" DIRECTORY)
    set_property(TARGET Kokkos::kokkos APPEND PROPERTY INTERFACE_COMPILE_OPTIONS "--gcc-install-dir=${_gcc_install_dir}")
    set_property(TARGET Kokkos::kokkos APPEND PROPERTY INTERFACE_LINK_OPTIONS "--gcc-install-dir=${_gcc_install_dir}")
    get_filename_component(_hip_bin "${Kokkos_CXX_COMPILER}" DIRECTORY)
    find_path(MPI_RMA_HIP_LIBOMP_DIR libomp.so HINTS "${_hip_bin}/../lib/llvm/lib" "${_hip_bin}/../llvm/lib" NO_DEFAULT_PATH)
    if(MPI_RMA_HIP_LIBOMP_DIR)
      set_property(TARGET Kokkos::kokkos APPEND PROPERTY INTERFACE_LINK_OPTIONS "-Wl,-rpath,${MPI_RMA_HIP_LIBOMP_DIR}")
    endif()
    # One OpenMP runtime: hipcc's -fopenmp links LLVM's libomp, which also serves the g++ objects' GOMP_* calls; the
    # libgomp g++'s FindOpenMP would add is left out (found here first, VOLT then reuses this target)
    # (cleared at the end: every find_package(OpenMP) of the subprojects sets it again)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    set_property(TARGET Kokkos::kokkos APPEND PROPERTY INTERFACE_LINK_OPTIONS "-fopenmp")
    set(MPI_RMA_ONE_OPENMP ON)
  endif()
endif()

if(BUILD_CROOKED_PIPE)
  set(STORM_WITH_MPI ON CACHE BOOL "" FORCE)
  set(STORM_NO_IBV ON CACHE BOOL "" FORCE)
  if(ENABLE_OFI_BACKEND)
    set(STORM_NO_OFI OFF CACHE BOOL "" FORCE)
  else()
    set(STORM_NO_OFI ON CACHE BOOL "" FORCE)
  endif()
  set(STORM_WITH_COMPTON OFF CACHE BOOL "" FORCE)
  set(STORM_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(STORM_DEPS_DIR "${RICH_ROOT}/source/utils")
  set(STORM_MADVORO_DIR "${RICH_ROOT}/source/3D/tessellation/voronoi")
  set(STORM_MADCART_DIR "${RICH_ROOT}/source/3D/tessellation/cartesian")
  set(STORM_MESH_DECOMPOSER_DIR "${RICH_ROOT}/source/3D/tessellation/MeshDecomposer3D")
  add_subdirectory("${RICH_ROOT}/source/monte" storm)
  get_target_property(storm_definitions storm INTERFACE_COMPILE_DEFINITIONS)
  if(ENABLE_OFI_BACKEND AND NOT "__WITH_OFI" IN_LIST storm_definitions)
    message(FATAL_ERROR "The requested OFI backend was not found")
  endif()
  file(GLOB exception_sources "${STORM_MADVORO_DIR}/exception/*.cpp")
  file(GLOB madvoro_geometry_sources "${STORM_MADVORO_DIR}/geometry/*.cpp")
  if(madvoro_geometry_sources)
    add_library(mpi_rma_madvoro_geometry OBJECT ${madvoro_geometry_sources})
    target_link_libraries(mpi_rma_madvoro_geometry PRIVATE storm VOLT::volt)
    list(APPEND exception_sources $<TARGET_OBJECTS:mpi_rma_madvoro_geometry>)
  endif()
  add_executable(crooked_pipe_mpi_rma
    "${RICH_ROOT}/source/monte/examples/crooked_pipe/main.cpp"
    ${exception_sources})
  if(AUDIT_MPI_RMA)
    target_sources(crooked_pipe_mpi_rma PRIVATE mpi_audit.cpp)
  endif()
  target_include_directories(crooked_pipe_mpi_rma PRIVATE
    "${RICH_ROOT}/source/utils"
    "${RICH_ROOT}/source/monte/deps/CMMC/src")
  target_compile_definitions(crooked_pipe_mpi_rma PRIVATE OMPI_SKIP_MPICXX)
  target_link_libraries(crooked_pipe_mpi_rma PRIVATE storm)
  if(TARGET Kokkos::kokkos)
    target_link_libraries(crooked_pipe_mpi_rma PRIVATE Kokkos::kokkos) # so that hipcc/nvcc links it
  endif()

  if(BUILD_MARSHAK)
    add_executable(marshak_mpi_rma marshak/main.cpp ${exception_sources})
    target_include_directories(marshak_mpi_rma PRIVATE
      "${RICH_ROOT}/source/utils" "${RICH_ROOT}/source/monte/deps/CMMC/src")
    target_compile_definitions(marshak_mpi_rma PRIVATE OMPI_SKIP_MPICXX
      MARSHAK_REFERENCE="${RICH_ROOT}/source/monte/examples/marshak_wave_2/reference.txt")
    target_link_libraries(marshak_mpi_rma PRIVATE storm)
  endif()

  add_executable(reallocation_cleanup reallocation_cleanup.cpp)
  target_include_directories(reallocation_cleanup PRIVATE "${RICH_ROOT}/source/utils")
  target_link_libraries(reallocation_cleanup PRIVATE storm)
endif()

if(MPI_RMA_ONE_OPENMP)
  set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES "")
endif()

enable_testing()
add_test(NAME mpi_rma_agent
  COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_rma_agent> ${MPIEXEC_POSTFLAGS})
set_tests_properties(mpi_rma_agent PROPERTIES TIMEOUT 60 PROCESSORS 2)
if(BUILD_CROOKED_PIPE)
  add_test(NAME reallocation_cleanup
    COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:reallocation_cleanup> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(reallocation_cleanup PROPERTIES TIMEOUT 60 PROCESSORS 2)
endif()
