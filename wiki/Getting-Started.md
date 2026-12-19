# Getting Started

This guide walks through installing RICH, configuring your compiler environment, building your first simulation, and verifying the installation with the regression suite.

## Prerequisites

### Required

| Dependency | Version | Notes |
|------------|---------|-------|
| C++ compiler | C++17 | GNU (`g++`) or Intel oneAPI (`icpx`) |
| Fortran compiler | Fortran 2018 / F90 | GNU (`gfortran`) or Intel oneAPI (`ifx`), required by CMake |
| OpenMP | Standard | Used by VOLT host-thread backend and STORM/MACE Compton tables |
| Boost | >= 1.74.0 | Headers and libraries (`BOOST_ROOT` or `BOOST_DIR`) |
| HDF5 | Recent (C++ & HL) | Snapshot and restart I/O (`libhdf5`, `libhdf5_hl`, `libhdf5_cpp`) |
| VTK | 9.x (9.3+ recommended) | Visualization and unstructured grid support |
| ZLIB | Standard | Compression for HDF5 / VTK |
| CMake | >= 3.20.2 | Build configuration |
| Make | Standard | Build execution |

### Recommended / Optional

| Dependency | Notes |
|------------|-------|
| MPI | OpenMPI or Intel MPI for distributed-memory (`*MPI`) builds |
| Parallel HDF5 & VTK | Required when building with MPI |
| Kokkos | Optional; enables GPU offload (CUDA or HIP) via `--with-gpu` (`Kokkos_ROOT`) |
| libfabric (OFI) / UCX | Recommended for high-performance RDMA in STORM and MPI communication |
| Python 3 (>= 3.8) | Required for THUNDER regression tests, `rich-runner`/`rich-submit`, and analysis (`numpy`, `matplotlib`, `scipy`, `h5py`) |
| ParMETIS / METIS / GKlib | Optional CMake dependency (`WITH_PARMETIS`; note `ParMETISLoadBalancer.hpp` is currently an unimplemented stub and active MPI runs use `MeshDecomposer3D`'s Hilbert or 1D balancers) |
| jsoncpp / pybind11 / VTune | Optional configuration, Python embedding, and profiling support |
| pdflatex | Optional, for generating PDF regression test reports |

## Installation

### Clone the Repository with Submodules

RICH uses Git submodules for its core libraries (`VOLT`, `MadVoro`, `MadCart`, `MeshDecomposer3D`, `STORM`, `THUNDER`, `mpi_utils`, `spatial_ds`, `EasyRMA`, `EasyHDF5`, `vcl_rich`, and `planck_integral`). All submodules use GitHub SSH URLs (configure SSH access first). Clone recursively:

```bash
git clone --recursive https://gitlab.com/eladtan/RICH.git
cd RICH
```

Verify that all submodules are initialized:

```bash
git submodule status
```

If you cloned without `--recursive`, initialize submodules afterward:

```bash
git submodule update --init --recursive
```

## Setting Up the Compiler Environment

On HPC clusters using Lmod/Environment Modules, load a consistent compiler, MPI, Boost, HDF5, and VTK toolchain. For example, on a typical Linux cluster with GNU or Intel oneAPI modules:

```bash
# Example GNU toolchain
ml purge
ml gcc/12.3.0               # or newer GNU compiler
ml boost/1.78.0
ml hdf5/1.14.2/gcc/12.3.0_cxx
ml vtk/9.3.0/gcc/12.3.0/with_mesa
ml openmpi/4.1.6/gcc/12.3.0 # required for MPI configs
ml save rich                # optional: save for later `ml restore rich`
```

```bash
# Example Intel oneAPI toolchain
ml purge
ml Intel/OneApi/2024.2.1
ml boost/1.78.0
ml hdf5/1.14.2/Intel/OneApi-2023.2.0_cxx
ml vtk/9.3.0/Intel/OneApi/2024.2.1/with_X
ml openmpi/4.1.6/Intel/OneApi/2024.2.1
ml save rich_intel
```

Adjust module names to match your cluster. Verify the toolchain before building:

```bash
g++ --version       # or icpx --version
gfortran --version  # or ifx --version
mpirun --version    # for MPI builds
cmake --version
python3 --version
```

## Your First Build

The public repository tracks `runs/sedov_3d/main.cpp` as a self-contained 3D Sedov blast wave example. Build it in serial mode:

```bash
./build_rich.sh gnuRelease --test_name=sedov_3d
```

This creates `build/gnuRelease/`, runs CMake, compiles in parallel with `make -j$(nproc)`, and links `build/gnuRelease/rich -> rich_gnuRelease`.

### Build with MPI

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

The executable is created at `build/gnuReleaseMPI/rich`.

### Build with GPU Support (Optional)

With a CUDA or HIP Kokkos installation pointed to by `Kokkos_ROOT`:

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=gpu
```

See [GPU and Threading](GPU-and-Threading) for runtime `VOLT_CONFIG` setup and GPU binding.

## Your First Run

### Serial

```bash
cd runs/sedov_3d
../../build/gnuRelease/rich
```

In serial mode `sedov_3d` runs with 100,000 mesh points to $t = 0.0075$ and writes a 500-bin radial profile to `sedov_profile.txt` (radius, density, pressure, radial velocity).

### MPI (via SLURM)

When run with multiple MPI ranks, `sedov_3d` scales up to 5,000,000 mesh points; launch it on an appropriately sized compute allocation rather than a login node:

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=128 \
  --wrap "mpirun -np 128 ../../build/gnuReleaseMPI/rich"
```

For interactive SLURM planning, OpenMP thread placement, and GPU/VOLT configuration, use `runner/rich-runner` or `submit/rich-submit` (see [Running Simulations](Running-Simulations) and [GPU and Threading](GPU-and-Threading)).

## Running Regression Tests

List all 108 unified regression tests (default mode runs the 52 serial-tagged tests; pass `--with-mpi` to run all 108):

```bash
./regression_tests/run_all.sh --list-tests
./regression_tests/run_all.sh --test sod_1d --local --verbose
```

See [Running Regression Tests](Running-Regression-Tests) for full THUNDER CLI options, MPI testing, and SLURM flags.

## Next Steps

- [Build System](Build-System) -- All `build_rich.sh` flags, CMake options, and submodules
- [Running Simulations](Running-Simulations) -- Serial, MPI, OpenMP/GPU, SLURM, `rich-runner`, and `rich-submit`
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos hybrid execution and `VOLT_CONFIG`
- [Simulation Setup](Simulation-Setup) -- Writing your own `main.cpp`
- [Individual Timesteps](Individual-Timesteps) -- Power-of-two per-cell timestepping
- [Examples](Example-Sedov-Blast-Wave) -- Step-by-step physics walkthroughs
