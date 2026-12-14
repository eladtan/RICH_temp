# Build System

RICH uses `build_rich.sh` as the canonical build interface, wrapping CMake (`source/CMakeLists.txt`) and Make with per-configuration build directories, automatic change detection, tab completion, and parallel compilation.

## Quick Reference

```bash
./build_rich.sh <config> --test_name=<run_dir> [options]
```

**Example:**

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

Enable bash tab completion for configurations, flags, and `runs/` targets:

```bash
source ./build_rich.sh --completions
```

## Build Configurations

Configuration names are parsed from tokens in `config/parse_arguments.cmake`:

| Token | Meaning |
|-------|---------|
| `gnu` | GNU compiler toolchain (`gcc`, `g++`, `gfortran`) |
| `intel` | Intel oneAPI compiler toolchain (`icx`, `icpx`, `ifx`) |
| `Release` | Optimized build (`RICH_CXX_OPTIMIZATION`, default `-O2`) |
| `Debug` | Debug build (`-O0`, `-gdwarf-3`, `-D_GLIBCXX_ASSERTIONS`, `-DDEBUG`) |
| `Mixed` | Release build with selected files compiled in debug mode (`--debug_files`) |
| `MPI` | MPI-enabled build (discovers MPI toolchain via `config/select_mpi.cmake`) |

> **Note on `Prof`:** `config/parse_arguments.cmake` parses a `Prof` token into `Prof=1`, while `source/CMakeLists.txt` checks uppercase `${PROF}` for `-g -pg`. Use `--timing`, VTune (`EBROOTVTUNE`), ROCTx (HIP), or pass `-DPROF=1` directly to CMake if you need `gprof` instrumentation.

### Available Configurations

| Compiler | Serial | MPI |
|----------|--------|-----|
| GNU | `gnuRelease`, `gnuDebug`, `gnuMixed` | `gnuReleaseMPI`, `gnuDebugMPI`, `gnuMixedMPI` |
| Intel | `intelRelease`, `intelDebug`, `intelMixed` | `intelReleaseMPI`, `intelDebugMPI`, `intelMixedMPI` |

## Command-Line Options

Every option supported by `build_rich.sh`:

| Option | CMake Variable / Define | Description | Default |
|--------|-------------------------|-------------|---------|
| `<config>` | `-DCONFIG=<config>` | Build configuration (required, first positional argument) | -- |
| `--test_name=<name>` | `-DTEST_DIR=<name>` | Run directory under `runs/<name>` or repo-relative `<name>` (required) | -- |
| `--with_asan` | `-DASAN=1` | Enable AddressSanitizer, UBSan, and bounds sanitizer (`-fsanitize=address,undefined,bounds -shared-libasan`) | Off |
| `--energy_groups_num=<N>` | `-DENERGY_GROUPS_NUM=<N>` | Compile-time number of multigroup radiation energy groups | `1` |
| `--debug_files=<path>` | `-DDEBUG_FILES=<path>` | File list for `Mixed` builds | -- |
| `--mc_debug` | `-DMC_DEBUG=1` (`-DSTORM_DEBUG`) | Enable STORM Monte Carlo debug checks | Off |
| `--mc_trace_debug=<N>` | `-DMC_TRACE_DEBUG=<N>` (`-DSTORM_WITH_TRACING_HISTORY=<N>`) | Enable STORM packet tracing history of length `N` | Off |
| `--shared` | `-DDYNAMIC_LIBS=1` | Link shared HDF5/JSON/ParMETIS libraries instead of static archives | Off (static) |
| `--high-res` | `-DHIGH_RES=1` (`-DHIGH_RES`) | Enable high-resolution mode | Off |
| `--memory_debug` | `-DMEMORY_DEBUG=1` (`-DMEMORY_DEBUG`) | Log per-cycle RSS memory usage checkpoints to stderr | Off |
| `--memory_profile` | `-DMEMORY_PROFILE=1` (`-DMEMORY_PROFILE`) | Enable memory profiling instrumentation | Off |
| `--assert` | `-DFORCE_ASSERT=1` | Keep assertions active (`NDEBUG` not defined) in Release builds | Off |
| `--timing` | `-DTIMING=1` (`-DTIMING`) | Enable built-in timing instrumentation | Off |
| `--montecarlo-polarization` | `-DRICH_MONTECARLO_POLARIZATION=ON` (`-DMONTECARLO_POLARIZATION`) | Enable linear polarization packet state in Monte Carlo transport | Off |
| `--with-gpu` | `-DVOLT_WITH_KOKKOS=ON` | Enable Kokkos GPU device offload through VOLT (requires `Kokkos_ROOT`) | Off |
| `--build-subdir=<name>` | -- | Build into `build/<config>/<name>/` (isolated from other builds) | `build/<config>/` |
| `--jobs=<N>` | -- | Parallel `make -j<N>` job count | `$(nproc)` |

Set `VERBOSE=1` in the environment to stream raw `make VERBOSE=1` compiler commands instead of the compact progress bar.

### Examples

```bash
# Basic serial release build
./build_rich.sh gnuRelease --test_name=sedov_3d

# MPI release build in an isolated subdirectory
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --build-subdir=sedov-mpi

# Debug build with AddressSanitizer for a regression test
./build_rich.sh gnuDebug --test_name=regression_tests/cases/sod_1d --with_asan --build-subdir=sod-asan

# GPU-enabled MPI build (CUDA or HIP Kokkos)
export Kokkos_ROOT=/path/to/kokkos
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=sedov-gpu

# Multigroup build with polarization and Release assertions
./build_rich.sh intelReleaseMPI --test_name=sedov_3d \
    --energy_groups_num=16 --montecarlo-polarization --assert --jobs=8
```

## Build Artifacts

After a successful build:

```text
build/<config>/               # or build/<config>/<subdir>/ with --build-subdir
├── rich_<config>             # Compiled executable
├── rich -> rich_<config>     # Convenience symlink
├── compile_commands.json     # Also symlinked at repository root for clangd/IDE
├── <config>_cmake.out        # CMake stdout
├── <config>_cmake.err        # CMake stderr
├── <config>_build.out        # Make stdout
├── <config>_build.err        # Make stderr
├── .build_cmd                # Comparable build command for change detection
├── .source_files             # Tracked source file list
├── .cmake_mtimes             # Tracked CMake file timestamps
└── .env_paths                # Tracked PATH and LD_LIBRARY_PATH snapshot
```

## How `build_rich.sh` Works

1. **Directory isolation:** Creates `build/<config>/` (or `build/<config>/<subdir>/`). Cleaning a parent directory preserves nested `--build-subdir` builds that contain their own `.build_cmd`.
2. **Change detection:** Compares build-affecting arguments (ignoring `--build-subdir` and `--jobs`) against `.build_cmd`, and cleans the build directory if they changed.
3. **Source, CMake, and environment tracking:** Automatically re-runs CMake whenever `.cpp`/`.c`/`.cxx`/`.f90` files are added/removed under `source/` or the test directory, whenever any `CMakeLists.txt` or `*.cmake` file under `source/` or `config/` is modified, or whenever `PATH` or `LD_LIBRARY_PATH` changes.
4. **Intel CPATH guard:** Unsets `CPATH` before CMake/Make so Intel oneAPI MPI headers cannot shadow OpenMPI headers under `icpx`.
5. **Recovery & build:** Removes any zero-byte `.o` files left by interrupted builds, runs `make -j<N> --output-sync=target`, symlinks `compile_commands.json` to the repo root, and creates the `rich -> rich_<config>` symlink.

## CMake Details

The root CMake configuration is `source/CMakeLists.txt` (requires CMake >= 3.20.2, C++17, and Fortran) with modules under `config/`.

### Additional CMake Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RICH_CXX_OPTIMIZATION` | `-O2` | Non-debug optimization level (`-O2` or `-O3`; fast-math modes are rejected) |
| `RICH_INTEL_ARCH_FLAG` | `-march=core-avx2` on x86_64/AMD64, empty otherwise | Architecture flag for Intel Release builds; pass `-DRICH_INTEL_ARCH_FLAG=""` to disable |
| `RICH_MPI_IMPLEMENTATION` | `AUTO` | Explicit MPI family (`AUTO`, `OpenMPI`, `IntelMPI`, or `MPICH`) |
| `RICH_MPI_WRAPPER_DIR` | Empty | Explicit directory containing one coherent MPI wrapper suite |
| `VOLT_WITH_OPENMP` | `ON` | Enable VOLT host OpenMP backend |
| `VOLT_WITH_KOKKOS` | `OFF` | Enable VOLT Kokkos GPU backend (`--with-gpu` sets `ON`) |
| `VOLT_STRICT_FP` | `OFF` | Disable GPU FMA contraction (`--fmad=false` / `-ffp-contract=off`) |
| `STORM_BUILD_EXAMPLES` | `OFF` | Build standalone STORM example targets |

### VOLT / Kokkos Stage Split

To avoid passing VTK/HDF5/CGAL code through GPU device compilers (`nvcc_wrapper`/`hipcc`), `source/CMakeLists.txt` scans `RICH_SRC` and `TEST_SRC` for `#include "VOLT/VOLT.hpp"`:

- Files running `VOLT::Stage` kernels are compiled in the `rich_stages` OBJECT library linked against `VOLT::volt` (which triggers Kokkos' launch compiler when `VOLT_WITH_KOKKOS=ON`).
- Remaining host files link `VOLT::volt_host` and compile with the plain host C++ compiler.

See [GPU and Threading](GPU-and-Threading) for runtime configuration with `VOLT_CONFIG`.

### Compiler Flags (`config/compiler_flags.cmake`)

| Scope | Flags / Defines |
|-------|-----------------|
| Standard & common warnings | `-std=c++17 -Wextra -Wshadow -Wunused-value -Wunused-variable -Wunused-function -Wunused-macros -Werror=return-type` |
| Common diagnostics | `-g3 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fno-common -fstack-protector-all` |
| Release | `${RICH_CXX_OPTIMIZATION}` (`-O2` default), `-DNDEBUG` (unless `FORCE_ASSERT`), `-DOMPI_SKIP_MPICXX` |
| Debug | `-O0 -gdwarf-3 -D_GLIBCXX_ASSERTIONS -DDEBUG` |
| GNU C++ | `-static-libgcc -static-libstdc++ -rdynamic -fstrict-aliasing -ffp-contract=off -fno-math-errno` (`-ffp-contract=off` preserves exact Delaunay predicates in MadVoro, including on aarch64) |
| Intel C++ | `-fp-model precise -qopenmp -ansi-alias -fimf-arch-consistency=true` plus `${RICH_INTEL_ARCH_FLAG}` in Release |
| MPI | `-DRICH_MPI -D__WITH_MPI -DSTORM_WITH_MPI -DMADVORO_WITH_MPI -DSPATIAL_DS_WITH_MPI` |
| Always defined | `-DENERGY_GROUPS_NUM=<N> -DRICH_IMC_DDMC_ENABLED` |

### Submodules (`.gitmodules`)

RICH links its core library dependencies as Git submodules (built natively via `add_subdirectory` or header-only interface targets):

| Submodule Path | Upstream Repository | Branch | Role |
|----------------|---------------------|--------|------|
| `source/utils/VOLT` | `maormizrachi/VOLT` | `main` | Portable Serial/OpenMP/Kokkos-GPU loops & vectors |
| `source/3D/tessellation/voronoi` | `maormizrachi/MadVoro` | `master` | 3D Voronoi tessellation & Delaunay/Clipping builders |
| `source/3D/tessellation/cartesian` | `maormizrachi/MadCart` | default | 3D Cartesian mesh |
| `source/3D/tessellation/MeshDecomposer3D` | `maormizrachi/MeshDecomposer3D` | `master` | Domain decomposition, Hilbert & 1D slab load balancing |
| `source/monte` | `maormizrachi/STORM` | `main` | Monte Carlo IMC/DDMC & WaveTransport engine |
| `source/utils/mpi_utils` | `maormizrachi/mpi_utils` | `main` | MPI serialization, exchanges, collectives |
| `source/utils/spatial_ds` | `maormizrachi/spatial_ds` | `master` | OctTree, KDTree, RangeTree |
| `source/utils/rma` | `maormizrachi/EasyRMA` | default | One-sided RDMA/OFI/RMA transport |
| `source/utils/hdf5` | `maormizrachi/EasyHDF5` | default | HDF5 helper utilities |
| `source/opt/vcl` | `maormizrachi/vcl_rich` | default | Vector Class Library (SIMD) |
| `source/Radiation/planck_integral` | `ItamarShmelo/planck_integral` | default | Planck function numerical integrals |
| `regression_tests/THUNDER` | `maormizrachi/THUNDER` | `main` | Regression test orchestration & SLURM runner |

### Dependency Discovery & Config Modules

| File | Purpose |
|------|---------|
| `config/parse_arguments.cmake` | Parse `CONFIG` string into compiler/mode flags |
| `config/set_compilers.cmake` | Locate GNU/Intel compilers and wrap MPI compilers |
| `config/select_mpi.cmake` | Select matching MPI toolchain and wrappers |
| `config/compiler_flags.cmake` | C++/Fortran compiler flags, warning/FP policy, defines |
| `config/mixed.cmake` | Per-file debug flags for `Mixed` builds |
| `config/find_HDF5.cmake` | HDF5 C++/HL library discovery (static or shared; detects parallel HDF5) |
| `config/find_VTK.cmake` | VTK 9.x discovery and `vtk_module_autoinit` |
| `config/find_Boost.cmake` | Boost (`BOOST_DIR` / `BOOST_ROOT`) discovery |
| `config/find_ParMETIS.cmake` | Optional ParMETIS / METIS / GKlib discovery (`WITH_PARMETIS`; `ParMETISLoadBalancer.hpp` is currently an unimplemented stub) |
| `config/find_JSON.cmake` | Optional jsoncpp discovery |
| `config/find_ibverbs.cmake` | Optional libibverbs discovery (`__WITH_IBV`) |
| `config/find_python.cmake` | Python discovery |
| `config/find_pybind11.cmake` | Optional pybind11 discovery |
| `config/find_vtune.cmake` | Optional Intel VTune ITT instrumentation (`WITH_VTUNE`) |
| `config/find_cgal.cmake` | Optional CGAL path lookup (currently disabled in `source/CMakeLists.txt`) |
| `config/find_static_library.cmake` | Static archive lookup helper |
| `config/include_3rdparty.cmake` | Bundled third-party includes: VCL (`x86_64`/`AMD64` only, `USE_VCL_VECTORIZATION`) and Clipper (`USE_CLIPPER`) |
| `config/set_placeholders.cmake` | Placeholder variable setup |

Under MPI builds, `source/CMakeLists.txt` also registers two CTest targets (`rich_particle_mpi_dtype_test` and `rich_particle_mpi_dtype_extended_test`, `EXCLUDE_FROM_ALL`) verifying STORM `Particle3D` MPI datatype layouts.

## See Also

- [Getting Started](Getting-Started) -- Prerequisites and initial setup
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos GPU builds and `VOLT_CONFIG`
- [Running Simulations](Running-Simulations) -- Executing builds in serial, MPI, OpenMP, and GPU modes
- [Troubleshooting](Troubleshooting) -- Common build and link issues
