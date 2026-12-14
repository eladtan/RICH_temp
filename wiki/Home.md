# RICH — Compressible Hydrodynamics on a Moving Mesh

RICH is a C++17 astrophysical simulation code for compressible hydrodynamics on moving 3D Voronoi (and static Cartesian) meshes. It supports serial execution, OpenMP CPU threading, GPU offloading (CUDA/HIP through VOLT and Kokkos), MPI distributed-memory parallelism, power-of-two individual timesteps, adaptive mesh refinement, self-gravity (Barnes-Hut octree and Fast Multipole Method), radiation transport (grey/multigroup flux-limited diffusion and STORM IMC/DDMC Monte Carlo), and multiple equations of state.

## Quick Start

```bash
# Clone with all 12 submodules (requires GitHub SSH access)
git clone --recursive https://gitlab.com/eladtan/RICH.git
cd RICH

# Load your cluster's compiler, Boost, HDF5, VTK (and optional MPI/Kokkos) modules

# Build the public 3D Sedov example (serial)
./build_rich.sh gnuRelease --test_name=sedov_3d

# Run (writes sedov_profile.txt)
cd runs/sedov_3d && ../../build/gnuRelease/rich

# List all 104 unified regression tests (and run a serial check)
cd ../..
./regression_tests/run_all.sh --list-tests
./regression_tests/run_all.sh --test sod_1d --local --verbose
```

## Documentation

### Getting Started
- [Getting Started](Getting-Started) — Prerequisites, cloning with submodules, toolchain setup, first build and run
- [Build System](Build-System) — `build_rich.sh`, configurations, all flags, VOLT/Kokkos GPU build split, CMake options, and submodules
- [Running Simulations](Running-Simulations) — Serial, MPI, OpenMP/GPU (`VOLT_CONFIG`), SLURM, `rich-runner`, and `rich-submit`
- [GPU and Threading](GPU-and-Threading) — VOLT/Kokkos hybrid execution, `VOLT_CONFIG` feature hierarchy, GPU binding, and job planners

### User Guide
- [Simulation Setup](Simulation-Setup) — `Simulation`, `HDSim3D`, `PhysicsStep` pipeline, and walkthrough of `runs/sedov_3d/main.cpp`
- [Individual Timesteps](Individual-Timesteps) — Power-of-two per-cell timestepping, partial Voronoi builds, adaptive mode, and diffusion coupling
- [Equations of State](Equations-of-State) — `IdealGas`, `IdealGas_SR`, `Tillotson`, `OndrejEOS`, and `MixedEOS`
- [Boundary Conditions](Boundary-Conditions) — `Ghost3D`, `ConditionActionFlux1`, periodic boxes, axisymmetric wedges, and radiation boundaries
- [AMR](AMR) — `AMR3D`, distributed `clipCells` load balancing, individual-mode AMR, and `UpdateBox`
- [Gravity](Gravity) — Barnes-Hut octree, Fast Multipole Method, multipole/analytic models, and `TDEGravity`
- [Radiation Transport](Radiation-Transport) — Grey & multigroup diffusion, MACE/CMMC Compton, STORM IMC/DDMC `WaveTransport`, polarization, and post-processing
- [Output and Visualization](Output-and-Visualization) — `WriteSimulation`/`ReadSimulation`, HDF5 snapshots, VTK `.vtu`/`.pvtu`, and Python/MATLAB scripts

### Architecture
- [Code Architecture](Code-Architecture) — `Simulation`/`PhysicsStep` hierarchy, `HDSim3D` interfaces, VOLT backends, and directory layout
- [Mesh and Tessellation](Mesh-and-Tessellation) — MadVoro `DistributedBuilder`, Delaunay vs. Clipping builders, thread subdomains, wedge plane-mesh, and `MeshDecomposer3D`
- [Hydrodynamics](Hydrodynamics) — ALE finite-volume scheme, `LinearGauss3D`, HLLC, `HydroStep`/`LagrangianHydroStep`, and `Wedge3D`
- [MPI Parallelism](MPI-Parallelism) — Domain decomposition, `mpi_utils`, `ExchangeChain`, EasyRMA, parallel I/O, and hybrid MPI+OpenMP+GPU
- [FMM Gravity](FMM-Gravity) — Serial and MPI-3 adaptive dual-tree Fast Multipole Method, Hilbert redistribution, persistent LET reuse, and patch-forest mode

### Regression Tests
- [Regression Tests Overview](Regression-Tests-Overview) — THUNDER framework architecture, 104 unified + 7 VOLT tests, and `REGRESSION_INFO` schema
- [Running Regression Tests](Running-Regression-Tests) — All 33 THUNDER CLI flags, modes, `--use-threads`, `--rerun-failed`, and unit harnesses
- [Regression Test Catalog](Regression-Test-Catalog) — Complete catalog of all 104 unified tests (68 RICH, 24 STORM, 12 MadVoro), 7 VOLT tests, and standalone harnesses

### Examples
- [3D Sedov Blast Wave](Example-Sedov-Blast-Wave) — Tracked public example (`runs/sedov_3d/main.cpp`)
- [Sod Shock Tube](Example-Sod-Shock-Tube) — 1D serial Riemann benchmark (`sod_1d`)
- [Marshak Wave](Example-Marshak-Wave) — Non-equilibrium radiation diffusion benchmark (`marshak_wave_1_diffusion`..`_4`)
- [Lane–Emden Star](Example-Lane-Emden) — 3D self-gravitating polytrope (`lane_self_gravity` & `lane_self_gravity_fmm`)

### Reference
- [FAQ](FAQ) — Frequently asked questions
- [Troubleshooting](Troubleshooting) — Build, VOLT/GPU, Individual Timesteps, MPI, and regression troubleshooting
- [Contributing](Contributing) — C++17 & VOLT conventions, adding THUNDER tests, and submission workflow

## Publications

- Serial: Yalinewich, Steinberg & Sari (2015), [ApJS 216, 35](http://iopscience.iop.org/0067-0049/216/2/35/)
- Parallel: Steinberg, Yalinewich & Sari (2015), [ApJS 216, 14](http://adsabs.harvard.edu/abs/2015ApJS..216...14S)
