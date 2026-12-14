# Build System

RICH uses `build_rich.sh` as the canonical build interface, wrapping CMake (`source/CMakeLists.txt` and `config/*.cmake`) and Make with per-configuration build directories, automatic change detection, and parallel compilation.

## Quick Reference

```bash
./build_rich.sh <config> --test_name=<path> [options]
```

**Example:**

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

Enable Bash tab-completion for configurations, flags, and `runs/` targets:

```bash
source ./build_rich.sh --completions
```

## Build Configurations

Configuration names are composed from tokens parsed by `config/parse_arguments.cmake`:

| Token | Meaning |
|-------|---------|
| `gnu` | GNU compiler toolchain (`gcc`, `g++`, `gfortran`) |
| `intel` | Intel OneAPI compiler toolchain (`icx`, `icpx`, `ifx`) |
| `Release` | Optimized build (`${RICH_CXX_OPTIMIZATION}`, default `-O2`, `-DNDEBUG` unless `--assert`) |
| `Debug` | Debug build (`-O0`, `-gdwarf-3`, `-D_GLIBCXX_ASSERTIONS`, `-DDEBUG`) |
| `Mixed` | Release build with selected source files compiled with debug flags (requires `--debug_files=<path>`) |
| `MPI` | MPI-enabled build (coherent MPI wrappers selected by `config/select_mpi.cmake`) |

### Available Configurations

| Compiler | Serial | MPI |
|----------|--------|-----|
| GNU | `gnuRelease`, `gnuDebug`, `gnuMixed` | `gnuReleaseMPI`, `gnuDebugMPI`, `gnuMixedMPI` |
| Intel | `intelRelease`, `intelDebug`, `intelMixed` | `intelReleaseMPI`, `intelDebugMPI`, `intelMixedMPI` |

> **Note on `Prof`:** `config/parse_arguments.cmake` parses a `Prof` token into `Prof=1`, while `source/CMakeLists.txt` checks uppercase `${PROF}` for `-g -pg`. Use `--timing`, VTune (`EBROOTVTUNE`), ROCTx (HIP), or pass `-DPROF=1` directly to CMake if you specifically need `gprof` instrumentation.

## Command-Line Options

| Option | CMake Variable / Define | Description | Default |
|--------|-------------------------|-------------|---------|
| `<config>` | `-DCONFIG=<config>` | Build configuration (required first positional argument) | — |
| `--test_name=<path>` | `-DTEST_DIR=<path>` | Run or test directory containing `main.cpp` or `test.cpp`; searches `runs/<path>` first, then repo-relative `<path>` (required) | — |
| `--with_asan` | `-DASAN=1` | Enable AddressSanitizer, UBSan, and bounds checks (`-fsanitize=address,undefined,bounds -shared-libasan`) | Off |
| `--energy_groups_num=<N>` | `-DENERGY_GROUPS_NUM=<N>` | Set compile-time `ENERGY_GROUPS_NUM` for multigroup radiation | `1` |
| `--debug_files=<path>` | `-DDEBUG_FILES=<path>` | Text file listing source paths/globs to compile in debug mode (required for `Mixed` configs) | — |
| `--mc_debug` | `-DMC_DEBUG=1` | Enable STORM debug mode (`-DSTORM_DEBUG`) | Off |
| `--mc_trace_debug=<N>` | `-DMC_TRACE_DEBUG=<N>` | Enable STORM packet tracing history of depth `N` (`-DSTORM_WITH_TRACING_HISTORY=N`) | Off |
| `--shared` | `-DDYNAMIC_LIBS=1` | Link shared libraries for HDF5, jsoncpp, ParMETIS, and GKlib instead of static archives | Off |
| `--high-res` | `-DHIGH_RES=1` | Define `-DHIGH_RES` | Off |
| `--memory_debug` | `-DMEMORY_DEBUG=1` | Define `-DMEMORY_DEBUG` | Off |
| `--memory_profile` | `-DMEMORY_PROFILE=1` | Define `-DMEMORY_PROFILE` | Off |
| `--assert` | `-DFORCE_ASSERT=1` | Keep `assert()` enabled in Release builds (omits `-DNDEBUG`) | Off |
| `--timing` | `-DTIMING=1` | Define `-DTIMING` for detailed internal timing output | Off |
| `--montecarlo-polarization` | `-DRICH_MONTECARLO_POLARIZATION=ON` | Enable linear polarization state in Monte Carlo packets (`-DMONTECARLO_POLARIZATION`) | Off |
| `--with-gpu` | `-DVOLT_WITH_KOKKOS=ON` | Enable VOLT's Kokkos GPU device backend (requires Kokkos via `Kokkos_ROOT`); `VOLT_CONFIG` chooses per-feature CPU vs GPU execution at run time | Off |
| `--build-subdir=<name>` | — | Build into `build/<config>/<name>/` so multiple binaries coexist; excluded from change detection | `build/<config>/` |
| `--jobs=<N>` | — | Number of parallel `make` jobs; excluded from change detection | `$(nproc)` |
| `--completions` | — | Special first argument: registers Bash tab-completion when sourced | — |

Set `VERBOSE=1` in the environment (`VERBOSE=1 ./build_rich.sh ...`) to stream full `make VERBOSE=1` compiler commands instead of the compact progress bar.

### Examples

```bash
# Serial GNU release build of the public Sedov example
./build_rich.sh gnuRelease --test_name=sedov_3d

# MPI release build in an isolated subdirectory
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --build-subdir=sedov-mpi

# GPU-capable MPI build (with Kokkos_ROOT exported)
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=sedov-gpu

# Multigroup polarized build with timing enabled
./build_rich.sh gnuReleaseMPI --test_name=regression_tests/cases/imc_postprocess_weight_split_mpi \
  --energy_groups_num=4 --montecarlo-polarization --timing --build-subdir=pp-4g-pol

# Debug build of a regression test with AddressSanitizer
./build_rich.sh gnuDebug --test_name=regression_tests/cases/sod_1d --with_asan
```

## Build Artifacts

After a successful build:

```text
build/<config>/               # or build/<config>/<subdir>/ with --build-subdir
├── rich_<config>             # The compiled binary
├── rich -> rich_<config>     # Convenience symlink
├── compile_commands.json     # Compilation database (also symlinked at repo root)
├── <config>_cmake.out        # CMake configuration stdout
├── <config>_cmake.err        # CMake configuration stderr
├── <config>_build.out        # Make stdout
├── <config>_build.err        # Make stderr
├── .build_cmd                # Normalized build command for change detection
├── .source_files             # Tracked source list (.cpp, .c, .cxx, .f90)
├── .cmake_mtimes             # Tracked CMake file modification times
├── .env_paths                # Sorted PATH and LD_LIBRARY_PATH snapshot
├── .debug_files              # Copy of --debug_files list (Mixed builds)
└── ... (CMake/Make generated files and dependencies/)
```

## How the Build Script Works

1. **Directory setup:** Creates `build/<config>/` (or `build/<config>/<subdir>/`).
2. **Change detection:** Stores the build command (excluding `--build-subdir` and `--jobs`) in `.build_cmd`. If build-affecting arguments change, the build directory is cleaned while preserving any nested `--build-subdir` directories (entries containing their own `.build_cmd`). For `Mixed` builds, changing the contents of `--debug_files` also triggers a clean rebuild.
3. **Source tracking:** Scans `source/` and the resolved test directory for `*.cpp`, `*.c`, `*.cxx`, and `*.f90` files. Adding or removing a source file triggers a CMake re-run.
4. **CMake & environment tracking:** Watches all `CMakeLists.txt` and `*.cmake` files under `source/` and `config/`, as well as sorted `PATH` and `LD_LIBRARY_PATH` entries. Any change triggers a CMake re-run.
5. **Environment sanitization:** Sets `CCACHE_CPP2=yes` and unsets `CPATH` before invoking CMake so vendor headers (such as Intel OneAPI's Intel MPI headers) cannot shadow the selected OpenMPI `mpi.h`.
6. **Zero-byte object recovery & compilation:** Removes any truncated zero-byte `.o` files left by an interrupted build, then runs `make -j<MAKE_JOBS> --output-sync=target`.
7. **Symlinks:** Updates `build/<config>/rich -> rich_<config>` and `<repo>/compile_commands.json -> <build_dir>/compile_commands.json`.

## VOLT and Kokkos GPU Builds

RICH uses the [VOLT](../source/utils/VOLT/README.md) submodule (`source/utils/VOLT`) as its single loop and array execution layer across RICH hydrodynamics/gravity, MadVoro, and STORM:

- **Default CPU builds (`VOLT_WITH_KOKKOS=OFF`):** VOLT compiles its `Serial` and `OpenMP` backends without requiring Kokkos. Any feature configured for `gpu` at run time falls back to host OpenMP threads. `source/CMakeLists.txt` finds OpenMP (`find_package(OpenMP REQUIRED COMPONENTS CXX)`) and passes the OpenMP link flag so VOLT and STORM's MACE Compton tables link `libgomp` (GNU) or `libiomp5` (Intel).
- **GPU-capable builds (`--with-gpu` / `-DVOLT_WITH_KOKKOS=ON`):** `source/CMakeLists.txt` requires Kokkos (`find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)` — point `Kokkos_ROOT` or `CMAKE_PREFIX_PATH` at your CUDA or HIP Kokkos install).
- **Host vs. device compilation split:** `source/CMakeLists.txt` scans `RICH_SRC` and `TEST_SRC` for files that directly `#include "VOLT/VOLT.hpp"` (headers and host-only files include `VOLT/Host.hpp`). Only those stage files are placed in the `rich_stages` object library linking `VOLT::volt` (compiled through Kokkos' `launch_compiler`, i.e., `nvcc_wrapper` or `hipcc`), while all other files link `VOLT::volt_host` and stay on the host C++ compiler — keeping VTK, HDF5, and host-only headers out of the GPU compiler.
- **MPI with GPU builds:** When `VOLT_WITH_KOKKOS=ON` and `MPI` is active, `config/set_compilers.cmake` keeps `CMAKE_CXX_COMPILER` as the plain host compiler (rather than `mpicxx`) so Kokkos wraps the plain host compiler while MPI flags and libraries come explicitly from `MPI::MPI_CXX`.
- **HIP / ROCm adjustments:** On AMD HIP builds with GNU host compilers, `source/CMakeLists.txt` forwards `--gcc-install-dir=<host-gcc>` to `Kokkos::kokkos` so `hipcc` matches the host `libstdc++`, removes static `libgomp` flags in favor of `hipcc`'s `libomp.so` (adding its `rpath`), and links `librocprofiler-sdk-roctx` (from `ROCM_PATH` or `/opt/rocm`) when available.
- **Standalone VOLT CMake options:** `VOLT_WITH_OPENMP` (default `ON`), `VOLT_WITH_KOKKOS` (`OFF` default in RICH; `AUTO` standalone), `VOLT_STRICT_FP` (default `OFF`; disables GPU FMA contraction via `--fmad=false` on CUDA or `-ffp-contract=off` on HIP).

At run time, per-feature backend selection (`serial`, `openmp`, or `gpu`) is controlled via `VOLT_CONFIG` (see [Running Simulations](running-simulations.md#cpu-threading-and-gpu-offload-volt)).

## CMake Details

The build is defined in `source/CMakeLists.txt` with modular helpers in `config/`.

### Required CMake Variables

| Variable | Set By | Description |
|----------|--------|-------------|
| `CONFIG` | `build_rich.sh` | Build configuration name (e.g., `gnuReleaseMPI`) |
| `TEST_DIR` | `build_rich.sh` (`--test_name`) | Path to the simulation or test directory |

### Optional CMake Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RICH_CXX_OPTIMIZATION` | `-O2` | Release C++ optimization level (`-O2` or `-O3`; fast-math modes are rejected) |
| `RICH_INTEL_ARCH_FLAG` | `-march=core-avx2` on x86-64; empty elsewhere | Optional Intel Release architecture flag; pass `-DRICH_INTEL_ARCH_FLAG=""` to disable |
| `RICH_MPI_IMPLEMENTATION` | `AUTO` | Explicit MPI family (`AUTO`, `OpenMPI`, `IntelMPI`, or `MPICH`) |
| `RICH_MPI_WRAPPER_DIR` | Empty | Explicit directory containing one coherent MPI wrapper suite |
| `VOLT_WITH_KOKKOS` | `OFF` | Enable VOLT Kokkos GPU backend (`--with-gpu`) |
| `VOLT_WITH_OPENMP` | `ON` | Enable VOLT OpenMP host-thread backend |
| `VOLT_STRICT_FP` | `OFF` | Disable GPU floating-point contraction (`--fmad=false` / `-ffp-contract=off`) |
| `RICH_MONTECARLO_POLARIZATION` | `OFF` | Enable linear polarization state in MC packets (`--montecarlo-polarization`) |
| `ENERGY_GROUPS_NUM` | `1` | Number of radiation energy groups (`--energy_groups_num`) |
| `DYNAMIC_LIBS` | Undefined | Link shared HDF5/jsoncpp/ParMETIS/GKlib (`--shared`) |
| `ASAN` | Undefined | Enable AddressSanitizer/UBSan/bounds (`--with_asan`) |
| `FORCE_ASSERT` | Undefined | Keep assertions in Release builds (`--assert`) |
| `MC_DEBUG` | Undefined | Define `STORM_DEBUG` (`--mc_debug`) |
| `MC_TRACE_DEBUG` | Undefined | Define `STORM_WITH_TRACING_HISTORY=<N>` (`--mc_trace_debug`) |
| `HIGH_RES` | Undefined | Define `HIGH_RES` (`--high-res`) |
| `MEMORY_DEBUG` | Undefined | Define `MEMORY_DEBUG` (`--memory_debug`) |
| `MEMORY_PROFILE` | Undefined | Define `MEMORY_PROFILE` (`--memory_profile`) |
| `TIMING` | Undefined | Define `TIMING` (`--timing`) |
| `DEBUG_FILES` | Undefined | Source list for `Mixed` builds (`--debug_files`) |
| `STORM_BUILD_EXAMPLES` | `OFF` | Build standalone STORM example executables |

### Compiler Flags and Preprocessor Defines

| Scope | Flags / Defines |
|-------|-----------------|
| Common C++17 | `-Wextra -Wshadow -Wunused-value -Wunused-variable -Wunused-function -Wunused-macros -Werror=return-type -g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fno-common -fstack-protector-all` |
| Always defined | `-DENERGY_GROUPS_NUM=<N> -DRICH_IMC_DDMC_ENABLED` |
| Release | `${RICH_CXX_OPTIMIZATION}` (default `-O2`), `-DNDEBUG` (unless `FORCE_ASSERT`), `-DOMPI_SKIP_MPICXX` |
| Debug | `-O0 -gdwarf-3 -D_GLIBCXX_ASSERTIONS -DDEBUG` |
| GNU C++ | `-static-libgcc -static-libstdc++ -rdynamic -fstrict-aliasing -ffp-contract=off -fno-math-errno -Wno-deprecated-copy -Wno-double-promotion -Wno-shadow` (`-ffp-contract=off` preserves exact Delaunay predicates on x86-64 and aarch64) |
| GNU Fortran | `-std=f2018 -fdefault-real-8 -fdefault-double-8 -ffpe-trap=invalid,zero,overflow` plus `-mcmodel=medium` on x86-64/AMD64 only (aarch64-safe) |
| Intel C++ | `-fp-model precise -Wall -qopenmp -ansi-alias -fimf-arch-consistency=true` plus `${RICH_INTEL_ARCH_FLAG}` in Release |
| MPI builds | `-DRICH_MPI -D__WITH_MPI -DSTORM_WITH_MPI -DMADVORO_WITH_MPI -DSPATIAL_DS_WITH_MPI` (and `-D__WITH_IBV` when `libibverbs` is found) |
| ASAN | `-fsanitize=address,undefined,bounds -shared-libasan` |

### Dependency Discovery

| Dependency | Discovery Method | Notes |
|------------|-----------------|-------|
| Boost | `-DBOOST_DIR`, `BOOST_DIR`, or `BOOST_ROOT` | Required |
| HDF5 | `HDF5_DIRECTORY` or `LD_LIBRARY_PATH` (`/hdf5` or `/HDF5`) | Static by default (`--shared` for dynamic); auto-links `sz` (`EBROOTSZIP`) and `MPI::MPI_C` when `H5_HAVE_PARALLEL` is set |
| VTK | `VTK_DIRECTORY` or `LD_LIBRARY_PATH` (`/vtk` or `/VTK`) | Validates VTK/OpenMPI shared-library compatibility under MPI; strips transitive MPI targets in serial builds |
| MPI | `config/select_mpi.cmake` scanning `PATH` (or `RICH_MPI_WRAPPER_DIR`) | Requires one coherent wrapper suite matching compiler family; validates header/library coherence |
| Kokkos | `find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)` | Required only with `--with-gpu`; set `Kokkos_ROOT` |
| OpenMP | `find_package(OpenMP REQUIRED COMPONENTS CXX)` | Required for CPU builds and VOLT OpenMP backend |
| ZLIB | `find_package(ZLIB REQUIRED)` | Required |
| ParMETIS / METIS / GKlib | `PARMETIS_DIRECTORY` / `METIS_DIRECTORY` / `GKLIB_DIRECTORY` or `LD_LIBRARY_PATH` | Optional; defines `WITH_PARMETIS` when found (`ParMETISLoadBalancer.hpp` is currently an unimplemented stub; active MPI runs use `MeshDecomposer3D` Hilbert/1D balancers) |
| jsoncpp | `JSON_DIRECTORY` or `LD_LIBRARY_PATH` (`/jsoncpp`) | Optional |
| Python 3 & pybind11 | `python3` on `PATH`; `PYBIND11_DIRECTORY` or `LD_LIBRARY_PATH` | Optional embedded Python (`pybind11::embed`) |
| libibverbs | `find_library(ibverbs)` & `infiniband/verbs.h` (MPI only) | Optional; defines `__WITH_IBV` |
| Intel VTune | `EBROOTVTUNE` or `PATH` (`/vtune`) | Optional; links `libittnotify.a` and defines `WITH_VTUNE` |
| ROCTx | `ROCM_PATH` or `/opt/rocm` (HIP builds only) | Optional; links `librocprofiler-sdk-roctx` |
| CGAL | Scanned in `PATH` (`/cgal`) | Currently disabled in `source/CMakeLists.txt` |

Note that `LD_LIBRARY_PATH`-based finders (`find_HDF5.cmake`, `find_VTK.cmake`, `find_JSON.cmake`, `find_ParMETIS.cmake`) fail with a fatal error if multiple distinct installations of the same library appear in `LD_LIBRARY_PATH`.

### Submodules and Bundled Libraries

`source/CMakeLists.txt` builds native CMake targets for the embedded submodules (`VOLT`, `mpi_utils`, `madvoro`, `madcart`, `storm` with `STORM_WITH_COMPTON=ON`) and exposes header-only targets (`spatial_ds`, `mesh_decomposer`). Bundled third-party headers in `source/opt/`:

| Library | Location | Purpose |
|---------|----------|---------|
| VCL (submodule) | `source/opt/vcl` | Vector Class Library (x86-64/AMD64 only; defines `USE_VCL_VECTORIZATION`; scalar fallback on aarch64) |
| Clipper | `source/opt/clipper` | 2D polygon clipping (defines `USE_CLIPPER`) |

Under MPI builds, `source/CMakeLists.txt` also registers two CTest targets (`rich_particle_mpi_dtype_test` and `rich_particle_mpi_dtype_extended_test`, `EXCLUDE_FROM_ALL`) verifying STORM particle MPI datatype layouts across standard and debug/tracing/polarization compile flags.

## Config Module Files

| File | Purpose |
|------|---------|
| `config/parse_arguments.cmake` | Parses `CONFIG` into compiler family, build type, MPI, and mixed-build flags |
| `config/set_compilers.cmake` | Locates C/C++/Fortran compilers and applies coherent MPI wrappers |
| `config/select_mpi.cmake` | Selects and validates a coherent OpenMPI/IntelMPI/MPICH wrapper suite |
| `config/compiler_flags.cmake` | Warning, optimization, architecture, MPI, ASAN, and debug/release flags |
| `config/mixed.cmake` | Per-file debug compilation for `Mixed` configurations |
| `config/find_static_library.cmake` | Helper to locate `.a` static archives |
| `config/find_Boost.cmake` | Boost discovery via `BOOST_DIR` / `BOOST_ROOT` |
| `config/find_HDF5.cmake` | HDF5 discovery via `HDF5_DIRECTORY` / `LD_LIBRARY_PATH` |
| `config/find_VTK.cmake` | VTK component discovery and OpenMPI ABI compatibility check |
| `config/find_ParMETIS.cmake` | Optional ParMETIS, METIS, and GKlib discovery |
| `config/find_JSON.cmake` | Optional jsoncpp discovery |
| `config/find_python.cmake` | Python 3 interpreter, include, and library discovery |
| `config/find_pybind11.cmake` | Optional pybind11 discovery |
| `config/find_ibverbs.cmake` | Optional `libibverbs` discovery for MPI builds |
| `config/find_vtune.cmake` | Optional Intel VTune ITT library discovery |
| `config/find_cgal.cmake` | Optional CGAL path lookup |
| `config/include_3rdparty.cmake` | VCL (x86-64 only) and Clipper include/define setup |
| `config/set_placeholders.cmake` | Placeholder hook |
