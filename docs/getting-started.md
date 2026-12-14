# Getting Started

This guide walks you through installing RICH, setting up your environment, and building and running your first simulation.

## Prerequisites

### Required

| Dependency | Version | Notes |
|------------|---------|-------|
| C++ and Fortran compilers | C++17 support | GNU (`gcc`, `g++`, `gfortran`) or Intel (`icx`, `icpx`, `ifx`) |
| CMake | >= 3.20.2 | Build system |
| Boost | >= 1.74.0 | Headers and libraries (`BOOST_DIR` or `BOOST_ROOT`) |
| HDF5 | Any recent | C, HL, and C++ components for snapshot/checkpoint I/O |
| VTK | 9.x recommended | Visualization output (`CommonCore`, `IOXML`, etc.) |
| OpenMP | Compiler-provided | Required for CPU threading (VOLT and STORM MACE Compton tables) |
| ZLIB | Any recent | Required by CMake (`find_package(ZLIB)`) |
| Make | Any recent | Build tool |

### Recommended or Optional

| Dependency | Notes |
|------------|-------|
| MPI | OpenMPI, Intel MPI, or MPICH for distributed-memory parallel runs |
| Parallel HDF5 | HDF5 built with MPI support (`H5_HAVE_PARALLEL`) |
| Parallel VTK | VTK built with `IOParallelXML` and `ParallelMPI` (must match MPI implementation) |
| Kokkos | Built with CUDA or HIP (`Kokkos_ROOT`) for `--with-gpu` GPU offload via VOLT |
| UCX / UCC / libfabric (OFI) / libibverbs | High-performance MPI and STORM native RDMA transport |
| Python 3 | With `numpy`, `matplotlib`, `scipy`, `h5py` for checks/analysis; 3.8+ for `runner/rich-runner`, 3.7+ for `submit/rich-submit` |
| ParMETIS (+ METIS, GKlib) | Optional CMake dependency (`WITH_PARMETIS`; `ParMETISLoadBalancer.hpp` is currently an unimplemented stub — active MPI runs use `MeshDecomposer3D`'s Hilbert/1D balancers) |
| jsoncpp / pybind11 / VTune / ROCTx | Optional JSON, embedded Python, and profiler support |
| `pdflatex` | For generating PDF regression test reports |

## Installation

### Clone the Repository

```bash
git clone --recursive https://gitlab.com/eladtan/RICH.git
cd RICH
```

All 12 submodules use SSH GitHub URLs, so configure GitHub SSH access before cloning or initializing submodules. Verify that every submodule is initialized:

```bash
git submodule status
```

If any submodule is uninitialized (prefixed with `-`):

```bash
git submodule update --init --recursive
```

## Setting Up the Compiler Environment

RICH supports both GNU and Intel compiler toolchains. On HPC clusters, load modules providing a matching compiler, Boost, HDF5, VTK, and (for parallel builds) MPI.

> **Note:** The module names below are site-specific examples from the HUJI ICPL cluster. Adapt them to the module names installed on your machine or cluster.

### Example: GNU Compiler Environment (HUJI ICPL)

```bash
ml purge
ml boost/1.78.0
ml hdf5/1.14.2/gcc/12.3.0_cxx
ml vtk/9.3.0/gcc/12.3.0/with_mesa
ml openmpi/4.1.6/gcc/12.3.0
ml gcc/15.1.0
```

Save and restore the collection with Lmod:

```bash
ml save rich
ml restore rich
```

### Example: Intel Compiler Environment (HUJI ICPL)

```bash
ml purge
ml Intel/OneApi/2024.2.1
ml boost/1.78.0
ml hdf5/1.14.2/Intel/OneApi-2023.2.0_cxx
ml gcc/15.1.0
ml vtk/9.3.0/Intel/OneApi/2024.2.1/with_X
```

Save and restore:

```bash
ml save rich_intel
ml restore rich_intel
```

Note that `build_rich.sh` automatically unsets `CPATH` before invoking CMake so Intel OneAPI MPI headers do not shadow an OpenMPI `mpi.h`.

### GPU Builds (Optional)

To compile with `--with-gpu` (`VOLT_WITH_KOKKOS=ON`), load your CUDA or ROCm/HIP toolchain and export `Kokkos_ROOT` pointing at a matching Kokkos installation (configured with CUDA or HIP and `launch_compiler`). See [Build System](build-system.md#volt-and-kokkos-gpu-builds) for details.

### Verifying the Environment

```bash
# Compilers
g++ --version       # or icpx --version for Intel
gfortran --version  # or ifx --version for Intel

# MPI (for MPI configs)
mpirun --version

# CMake & Python
cmake --version
python3 --version
```

## Your First Build

The public repository tracks `runs/sedov_3d/main.cpp` as a self-contained 3D Sedov blast wave example. Build it in serial mode:

```bash
./build_rich.sh gnuRelease --test_name=sedov_3d
```

This will:
1. Create a build directory at `build/gnuRelease/`
2. Run CMake to configure RICH and its submodules (and symlink `compile_commands.json` to the repository root)
3. Compile in parallel with `make -j$(nproc)` (override with `--jobs=<N>`)
4. Produce `build/gnuRelease/rich_gnuRelease` and the convenience symlink `build/gnuRelease/rich`

### Build with MPI

Ensure an MPI module matching your compiler family is loaded, then use an MPI configuration:

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

The binary is at `build/gnuReleaseMPI/rich`. Use `--build-subdir=<name>` to keep separate executables side by side (e.g., `--build-subdir=sedov-gpu --with-gpu`).

## Your First Run

### Serial

```bash
cd runs/sedov_3d
../../build/gnuRelease/rich
```

### MPI (via SLURM)

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=4 \
  --wrap "mpirun -np 4 ../../build/gnuReleaseMPI/rich"
```

Replace `<partition>` with your cluster's SLURM partition name, or use [`runner/rich-runner`](../runner/README.md) / [`submit/rich-submit`](../submit/README.md) to validate partitions, modules, MPI settings, and VOLT CPU/GPU feature assignments automatically.

`runs/sedov_3d/main.cpp` prints cycle progress to stdout and writes a 500-bin volume-weighted radial profile (`r`, `density`, `pressure`, `v_r`) to `sedov_profile.txt` in the working directory. (In serial mode it initializes $10^5$ cells; in multi-rank MPI mode it initializes $5 \times 10^6$ cells.)

## Running Regression Tests

Verify your installation using the THUNDER regression runner:

```bash
# Inspect the 104 unified tests (RICH, STORM, MadVoro)
./regression_tests/run_all.sh --list-tests

# Run serial tests (the default mode; add --local to run outside SLURM)
./regression_tests/run_all.sh --mode serial

# Run a single quick test
./regression_tests/run_all.sh --test sod_1d --local --verbose

# Run both serial and MPI suites (includes large 128-512 rank cluster tests)
./regression_tests/run_all.sh --mode serial_then_mpi
```

See [Running Tests](regression-tests/running-tests.md) for all CLI options and [Test Catalog](regression-tests/test-catalog.md) for test requirements.

## Next Steps

- [Build System](build-system.md) — all `build_rich.sh` flags, CMake options, and VOLT/Kokkos GPU builds
- [Running Simulations](running-simulations.md) — serial, OpenMP, GPU (`VOLT_CONFIG`), MPI, and SLURM execution
- [Job Runner (`rich-runner`)](../runner/README.md) & [Job Submitter (`rich-submit`)](../submit/README.md) — checked SLURM job planners
- [Simulation Setup](user-guide/simulation-setup.md) — writing your own `main.cpp`
- [Individual Timesteps](user-guide/individual-timesteps.md) — power-of-two per-cell time stepping
- [Radiation Transport](user-guide/radiation.md) — diffusion, STORM IMC/DDMC, MACE Compton, and polarization
- [Examples](examples/sedov-blast-wave.md) — step-by-step problem walkthroughs
