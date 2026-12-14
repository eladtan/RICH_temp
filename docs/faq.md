# Frequently Asked Questions

## General

### What is RICH?

RICH is a C++17 compressible hydrodynamic simulation code that solves the Euler equations on a 3D moving Voronoi (or static Cartesian) mesh. It supports serial execution, OpenMP CPU threading, GPU offload (CUDA/HIP through VOLT and Kokkos), MPI parallelism, power-of-two individual timesteps, radiation transport (diffusion and Monte Carlo), self-gravity (Barnes-Hut and FMM), and adaptive mesh refinement.

### What problems can RICH solve?

RICH is designed for astrophysical and high-energy-density physics problems, including:

- Blast waves and shock propagation (e.g., Sedov-Taylor, Sod shock tube)
- Tidal disruption events (TDE)
- Stellar structure, hydrostatic equilibrium, and gravitational collapse
- Radiative shocks, Marshak waves, hohlraums, and Compton equilibration
- Multi-material flows with different equations of state

### Where can I find the publications about RICH?

- Serial version: Yalinewich, Steinberg & Sari (2015), [ApJS 216, 35](https://doi.org/10.1088/0067-0049/216/2/35)
- Parallel version: Steinberg, Yalinewich & Sari (2015), [ApJS 216, 14](https://ui.adsabs.harvard.edu/abs/2015ApJS..216...14S/abstract)

## Building

### Which compiler should I use?

Both GNU (`gcc`/`g++`/`gfortran`) and Intel OneAPI (`icx`/`icpx`/`ifx`) toolchains are supported. Intel compilers often perform well on x86-64 numerical workloads (defaulting to `-march=core-avx2` in Release via `RICH_INTEL_ARCH_FLAG`), while GNU is widely portable across x86-64 and aarch64 and pairs directly with CUDA/HIP Kokkos builds. Benchmark both `gnuReleaseMPI` and `intelReleaseMPI` on your target workload.

### What is the difference between Release and Debug configurations?

| Feature | Release | Debug |
|---------|---------|-------|
| Optimization | `-O2` (or `-O3` via `RICH_CXX_OPTIMIZATION`; fast-math rejected) | `-O0` |
| Assertions | Disabled (`-DNDEBUG`, unless `--assert` is passed) | Enabled (`-D_GLIBCXX_ASSERTIONS`, `-DDEBUG`) |
| Debug symbols | `-g3` (retained for stack traces/profiling) | `-g3 -gdwarf-3` |
| Speed | Fast | Slow (5–50× slower) |

Use `Debug` (optionally with `--with_asan`) or `Mixed` (`--debug_files=<path>`) for development and debugging; use `Release` for production runs.

### Does RICH support CPU multithreading and GPUs?

Yes. Through the [VOLT](../source/utils/VOLT/README.md) submodule (`source/utils/VOLT`), OpenMP CPU threading is always built in for RICH hydrodynamics/gravity, MadVoro, and STORM. To enable GPU offload (CUDA or HIP), build with `--with-gpu` (`-DVOLT_WITH_KOKKOS=ON`) and point `Kokkos_ROOT` at a CUDA or HIP Kokkos installation. At run time, choose `serial`, `openmp`, or `gpu` per feature via `VOLT_CONFIG`.

### How do I add a new dependency?

Required and optional dependencies are discovered via environment variables (`BOOST_DIR`/`BOOST_ROOT`, `Kokkos_ROOT`, `HDF5_DIRECTORY`, `VTK_DIRECTORY`, `LD_LIBRARY_PATH`, `PATH`, etc.) as documented in [Build System](build-system.md#dependency-discovery). Load the appropriate module or export the directory variable before running `build_rich.sh`.

### Why does CMake re-run when I build?

`build_rich.sh` automatically re-runs CMake when:
- Source files (`.cpp`, `.c`, `.cxx`, `.f90`) are added or removed
- `CMakeLists.txt` or `*.cmake` files under `source/` or `config/` change
- `PATH` or `LD_LIBRARY_PATH` changes
- Build-affecting arguments change (note `--build-subdir` and `--jobs` do **not** trigger a rebuild)

This guarantees build consistency across module reloads and source edits.

## Running

### Do I need MPI for every simulation?

No. You can build and run in serial mode (with optional OpenMP threading or GPU offload via VOLT) using any non-MPI configuration such as `gnuRelease`. MPI is needed for multi-rank or multi-node runs.

### How do I configure SLURM jobs, OpenMP threads, and GPUs without writing scripts by hand?

Use [`runner/rich-runner`](../runner/README.md) (scans VOLT features from source and validates SLURM partitions, QOS, Lmod collections, MPI, NUMA socket placement, and GPUs) or [`submit/rich-submit`](../submit/README.md) (manifest-driven feature selector with `submit/bind_gpus.sh`). Both provide a web GUI, CLI, and Python API.

### Why must I use SLURM for MPI jobs?

On shared HPC clusters, `mpirun` should not be called directly on the login node. SLURM allocates compute nodes and ensures exclusive access without competing with other users.

### How do I choose the number of MPI ranks and threads?

A common rule of thumb is 10,000–100,000 cells per MPI rank for efficiency. When using hybrid MPI + OpenMP via VOLT, keep each rank's threads within a single NUMA socket (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) so memory traffic stays local.

### How do I restart a simulation?

RICH provides full checkpoint I/O (`WriteSimulation` / `ReadSimulation`, including individual-timestep state) as well as snapshot I/O (`WriteSnapshot3D` / `ReadSnapshot3D`). See [Output and Visualization](user-guide/output-and-visualization.md) and [Simulation Setup](user-guide/simulation-setup.md).

## Physics

### What equations of state are available?

`IdealGas`, `Tillotson`, `OndrejEOS` (tabular), and `MixedEOS` (composite). See [Equations of State](user-guide/equations-of-state.md).

### How does the moving mesh work?

RICH constructs a 3D Voronoi tessellation with MadVoro (supporting Delaunay and Clipping local builders, thread subdomains, periodic boxes, and axisymmetric wedges) or a static 3D Cartesian mesh with MadCart. Mesh-generating points can move with the fluid (Lagrangian), stay fixed (Eulerian), or use hybrid regularization (`RoundCells3D`). See [Mesh and Tessellation](architecture/mesh-and-tessellation.md).

### Does RICH support individual timesteps?

Yes. Power-of-two per-cell individual timesteps (with partial Voronoi builds, local AMR, synchronized box growth, and adaptive global/individual switching) are supported for 3D Newtonian Cartesian hydrodynamics with gravity and grey or multigroup diffusion, serially and under MPI. Monte Carlo radiation transport (`RadiationMCStep`) requires global timesteps. See [Individual Timesteps](user-guide/individual-timesteps.md).

### What radiation methods are available?

- Grey (single-group) flux-limited diffusion
- Multigroup diffusion (`N` energy groups, with CMMC/MACE Compton scattering and Doppler coupling)
- STORM Monte Carlo radiation transport: unified CPU/GPU `WaveTransport`, Implicit Monte Carlo (IMC), Discrete Diffusion Monte Carlo (DDMC), MACE Compton tables (`STORM_COMPTON_TABLE_DIR`), linear polarization (`--montecarlo-polarization`), spherical observers, and IMC post-processing (restart, band weight windows, cooling limit, generation batches, sharded learned scores)

See [Radiation Transport](user-guide/radiation.md).

### How do I add a custom physics module?

Implement `PhysicsStep` (to plug a new operator into `Simulation`) or the appropriate component interface (`SourceTerm3D`, `Acceleration3D`, `PointMotion3D`, `CellUpdater3D`, `EquationOfState`, `RadiationDriver`). See [Code Overview](architecture/overview.md) and [Contributing](contributing.md).

## Regression Tests

### How do I run the regression tests?

```bash
# List all 104 unified tests (RICH, STORM, MadVoro)
./regression_tests/run_all.sh --list-tests

# Run serial tests (default mode)
./regression_tests/run_all.sh

# Run a single test locally
./regression_tests/run_all.sh --test sod_1d --local --verbose
```

See [Running Tests](regression-tests/running-tests.md) for all options (`--mode`, `--category`, `--compiler`, `--build-type`, `--use-threads`, `--rerun-failed`, etc.).

### A regression test failed. How do I debug it?

1. Check the build log: `regression_results/<timestamp>/<test_id>/build.stderr.log`
2. Check the run log: `regression_results/<timestamp>/<test_id>/run.stderr.log`
3. Check the checker log: `regression_results/<timestamp>/<test_id>/check.stderr.log`
4. Re-run with `--verbose` (or `--test <id> --verbose`) to see real-time output
5. Use `--recheck` to re-run checkers on existing artifacts, or `--rerun-failed` to retry only failing tests from a campaign (THUNDER always retains artifacts under `regression_results/`).

### Can I add my own regression test?

Yes. Drop a `REGRESSION_INFO` metadata file beside your test source under `regression_tests/cases/<name>/` and add a checker function in `regression_tests/lib/regression_checks.sh`. See [Regression Tests Overview](regression-tests/overview.md).

## Output and Visualization

### What format are the output files?

HDF5 (`.h5`) for full simulation checkpoints and snapshots, VTK XML (`.vtu` / `.pvtu`) for 3D visualization, and plain text (`.txt`) for 1D/radial profiles (such as `sedov_profile.txt` from `runs/sedov_3d`).

### How do I visualize 3D results?

1. Write VTU/PVTU output and open in ParaView or VisIt
2. Read HDF5 snapshots in Python with `h5py` and plot with `matplotlib` (see also `visualisation/plot_band_polarization.py`)
3. Use the MATLAB readers under `visualisation/three_dimensional/matlab/`

See [Output and Visualization](user-guide/output-and-visualization.md).
