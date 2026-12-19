# Frequently Asked Questions

## General

### What is RICH?

RICH is a 3D compressible hydrodynamic simulation code on a moving Voronoi mesh written in C++17. It supports MPI distributed-memory parallelism, hybrid OpenMP threading and GPU offloading (via VOLT and Kokkos), power-of-two individual timesteps, self-gravity (Barnes-Hut octree and Fast Multipole Method), adaptive mesh refinement, implicit grey and multigroup radiation diffusion, and Monte Carlo radiation transport (IMC/DDMC via STORM).

### What problems can RICH solve?

RICH targets astrophysical and high-energy-density physics applications, including blast waves, radiative shocks, Marshak waves, stellar structure and collapse, tidal disruption events (TDE), multi-material impacts, and synthetic light-curve/polarization post-processing.

### Where can I find the RICH publications?

- Serial moving-mesh method: Yalinewich, Steinberg & Sari (2015), [ApJS 216, 35](http://iopscience.iop.org/0067-0049/216/2/35/)
- Parallel MPI method: Steinberg, Yalinewich & Sari (2015), [ApJS 216, 14](http://adsabs.harvard.edu/abs/2015ApJS..216...14S)

## Building

### Which compiler should I use?

Both GNU (`gcc`/`g++`/`gfortran`) and Intel oneAPI (`icx`/`icpx`/`ifx`) toolchains are supported. GNU Debug (`gnuDebug`) is convenient for development; for production MPI runs, benchmark `gnuReleaseMPI` and `intelReleaseMPI` on your target problem. On non-x86_64 architectures, `config/compiler_flags.cmake` automatically adapts GNU Fortran flags and `RICH_INTEL_ARCH_FLAG`.

### What is the difference between Release, Debug, and Mixed builds?

| Feature | Release | Debug | Mixed |
|---------|---------|-------|-------|
| Optimization | `-O2` (or `-O3` via `RICH_CXX_OPTIMIZATION`) | `-O0` | `-O2` globally, `-O0` on `--debug_files` |
| Assertions | Disabled unless `--assert` (`FORCE_ASSERT=1`) | Enabled (`_GLIBCXX_ASSERTIONS`, `DEBUG`) | Per-file |
| Debug symbols | `-g3` | `-g3 -gdwarf-3` | `-g3` |
| Speed | Fast (production) | 5--50x slower | Near-Release |

### How do I enable GPU offloading or OpenMP threading?

OpenMP threading through VOLT (`VOLT_WITH_OPENMP=ON`) is built in by default. For GPU offloading (CUDA or HIP via Kokkos), set `Kokkos_ROOT` and pass `--with-gpu` to `build_rich.sh`. Select `serial`, `openmp`, or `gpu` per feature at runtime using `VOLT_CONFIG`. See [GPU and Threading](GPU-and-Threading).

### Why does `build_rich.sh` re-run CMake?

`build_rich.sh` automatically re-runs CMake whenever `.cpp`/`.c`/`.cxx`/`.f90` files are added or removed, when any `CMakeLists.txt` or `*.cmake` file changes, when `PATH` or `LD_LIBRARY_PATH` changes, or when build-affecting flags change (ignoring `--build-subdir` and `--jobs`).

## Running

### Do I need MPI or GPUs to run RICH?

No. Non-MPI configurations (`gnuRelease`, `gnuDebug`) run directly on a single machine without MPI or SLURM, and OpenMP/serial VOLT builds require neither Kokkos nor GPUs.

### How do I plan SLURM jobs with OpenMP threads and GPUs?

Use `runner/rich-runner` or `submit/rich-submit` (both provide a web UI and CLI). They inspect your cluster's SLURM partitions, check NUMA/socket thread placement and Lmod modules, and generate validated `sbatch` scripts, `VOLT_CONFIG`, `OMP_NUM_THREADS`, and GPU binding (`bind_gpus.sh`). See [Running Simulations](Running-Simulations) and [GPU and Threading](GPU-and-Threading).

### How do I restart a simulation?

Write full `Simulation` HDF5 checkpoints with `WriteSimulation(simulation, "restart.h5")` and reload with `ReadSimulation("restart.h5", simulation)` (for simpler hydro-only snapshots without physics-step or scheduler metadata, use `WriteSnapshot3D` / `ReadSnapshot3D`). When [Individual Timesteps](Individual-Timesteps) are enabled, use `WriteSimulation` / `ReadSimulation` only between completed `Simulation::step()` calls so the `/individual_time_steps` group is saved and restored cleanly. For Monte Carlo post-processing runs, pass `--restart.from <file> --transport.generations <N>` (see [Radiation Transport](Radiation-Transport)).

## Physics

### What equations of state are available?

`IdealGas`, `IdealGas_SR`, `Tillotson`, `TillotsonOrg`, `OndrejEOS` (tabular Tomida et al. 2013), and `MixedEOS`. See [Equations of State](Equations-of-State).

### What gravity solvers are available?

Barnes-Hut octree with optional quadrupoles (`GravityAcceleration3D`), adaptive dual-tree Fast Multipole Method (`FastMultipoleAcceleration3D`, serial & MPI), `MonopoleSelfGravity3D`, `QuadrupoleGravity3D`, `MovingProfileGravity3D`, `ConstantAcceleration3D`, and `TDEGravity`. See [Gravity](Gravity) and [FMM Gravity](FMM-Gravity).

### What radiation methods are available?

- Grey (`Diffusion`) and multigroup (`MultigroupDiffusion`) implicit flux-limited diffusion with MACE/CMMC Compton scattering, Doppler terms, cell-block Jacobi preconditioning, and individual-timestep support
- STORM Implicit Monte Carlo (IMC) and Discrete Diffusion Monte Carlo (DDMC) with `WaveTransport` GPU/OpenMP offload, shipped master HDF5 MACE Compton table collapse (`STORM_COMPTON_TABLE_MODE`, `STORM_COMPTON_MASTER_TABLE`, `STORM_COMPTON_TABLE_DIR`), linear polarization (`--montecarlo-polarization`), and an adaptive post-processing suite

See [Radiation Transport](Radiation-Transport).

### Can I use Individual Timesteps with Monte Carlo radiation?

No. `RadiationMCStep` (IMC and DDMC) requires global timesteps and throws `std::invalid_argument` if combined with `EnableIndividualTimeSteps()`. Grey and multigroup diffusion (`Diffusion`, `MultigroupDiffusion` including Compton/Doppler) are fully supported. See [Individual Timesteps](Individual-Timesteps).

## Regression Tests

### How do I run the regression suite?

```bash
./regression_tests/run_all.sh --list-tests       # list all 108 unified tests
./regression_tests/run_all.sh                    # serial tests (default)
./regression_tests/run_all.sh --with-mpi         # all 108 serial + MPI tests
./regression_tests/run_all.sh --test sod_1d --local --verbose
```

See [Running Regression Tests](Running-Regression-Tests) for `--compiler`, `--build-type`, `--category`, `--use-threads`, `--rerun-failed`, and VOLT's standalone 7-test suite.

### How do I debug a failed regression test?

Inspect the logs inside `regression_results/<timestamp>/<test_id>/` (`build.stderr.log`, `run.stdout.log`, `run.stderr.log`, check logs), rerun with `--verbose` or `--recheck`, or resume failed tests with `--rerun-failed`.

## Output and Visualization

### What output formats does RICH write?

HDF5 (`.h5`) for snapshots, restarts, and MC post-processing; VTK (`.vtu`/`.pvtu`) for ParaView/VisIt; and ASCII text profiles for lightweight analysis and regression validation. See [Output and Visualization](Output-and-Visualization).
