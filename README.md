# RICH — Compressible Hydrodynamics on a Moving Mesh

RICH is a C++17 astrophysical simulation code for compressible hydrodynamics on
moving 3D Voronoi (and static Cartesian) meshes. It supports serial execution,
OpenMP CPU threading, GPU offload (CUDA/HIP through VOLT and Kokkos), MPI
distributed-memory parallelism, power-of-two individual timesteps, adaptive mesh
refinement, self-gravity, radiation transport, and multiple equations of state.

## Capabilities

- **Moving-mesh finite-volume hydrodynamics** in 1D, 2D, and 3D (Godunov/HLLC
  ALE scheme, `HydroStep` selectable time advance, and `LagrangianHydroStep`).
- **Runtime-selectable CPU threading and GPU offload via VOLT**
  (`source/utils/VOLT`): run individual features serially, on OpenMP host
  threads, or on CUDA/HIP GPUs (via Kokkos with `--with-gpu`) from one source,
  configured per feature at run time with `VOLT_CONFIG`.
- **Voronoi tessellation (MadVoro) and Cartesian meshes (MadCart):**
  distributed Voronoi builder with selectable Delaunay and Clipping local
  builders, thread-subdomain parallel builds, axisymmetric wedge plane-mesh /
  plane-faces, zero-copy `Backend::Serial` fast paths, MPI domain decomposition,
  load balancing, and distributed adaptive mesh refinement (AMR).
- **Power-of-two individual timesteps** with partial Voronoi construction,
  adaptive global/individual mode switching, local AMR, synchronized box growth,
  and grey/multigroup diffusion coupling.
- **Equations of state:** ideal gas (`IdealGas`), `Tillotson`, tabulated
  (`OndrejEOS`), and composite (`MixedEOS`).
- **Self-gravity:** Barnes-Hut tree (monopole and quadrupole) and Fast Multipole
  Method (serial and distributed MPI FMM patch forest), with VOLT-threaded
  gravity loops.
- **Radiation diffusion:** grey and multigroup flux-limited diffusion with
  CMMC/MACE Compton scattering and Doppler coupling.
- **Monte Carlo radiation transport (STORM):** unified CPU/GPU `WaveTransport`,
  Implicit Monte Carlo (IMC), Discrete Diffusion Monte Carlo (DDMC), shipped
  master HDF5 MACE Compton table collapse (`STORM_COMPTON_TABLE_MODE`,
  `STORM_COMPTON_MASTER_TABLE`, `STORM_COMPTON_TABLE_DIR`), linear polarization
  (`--montecarlo-polarization`), moving-interface transport, spherical
  observers, and IMC post-processing (restart continuation, per-group band
  weight windows, cooling limit, per-rank generation batches, and sharded
  learned scores).
- **Operations, I/O, and verification:** HDF5 checkpoints/snapshots, VTK
  (`.vtu`/`.pvtu`) output, Python/MATLAB analysis tools, interactive/CLI SLURM
  job planners ([`runner/rich-runner`](runner/README.md) and
  [`submit/rich-submit`](submit/README.md)), and a metadata-driven THUNDER
  regression suite (108 unified tests across RICH, STORM, and MadVoro, plus 7
  standalone VOLT tests).

## Documentation

Start with the [documentation index](docs/README.md). The most useful guides are:

| Topic | Guide |
|---|---|
| Installation and first build | [Getting started](docs/getting-started.md) |
| Build configurations, flags, and GPU/CMake internals | [Build system](docs/build-system.md) |
| Serial, OpenMP, GPU, MPI, and SLURM execution | [Running simulations](docs/running-simulations.md) |
| Job configuration & SLURM submission | [rich-runner](runner/README.md) and [rich-submit](submit/README.md) |
| VOLT CPU/GPU execution layer | [VOLT README](source/utils/VOLT/README.md) |
| Creating a problem setup | [Simulation setup](docs/user-guide/simulation-setup.md) |
| Individual timesteps | [Individual timesteps](docs/user-guide/individual-timesteps.md) |
| Radiation and Monte Carlo transport | [Radiation transport](docs/user-guide/radiation.md) |
| Gravity and FMM | [Gravity](docs/user-guide/gravity.md), [Serial FMM](docs/architecture/fmm-gravity.md), and [MPI FMM](docs/architecture/mpi-fmm-gravity.md) |
| Mesh and tessellation | [Mesh and tessellation](docs/architecture/mesh-and-tessellation.md) |
| AMR | [Adaptive mesh refinement](docs/user-guide/amr.md) |
| Regression framework | [Running tests](docs/regression-tests/running-tests.md) and [test catalog](docs/regression-tests/test-catalog.md) |
| Output and post-processing | [Output and visualization](docs/user-guide/output-and-visualization.md) |
| Common failures | [Troubleshooting](docs/troubleshooting.md) |

The repository also contains wiki pages under [`wiki/`](wiki/).

## Requirements

### Required

| Dependency | Requirement |
|---|---|
| C++ and Fortran compilers | C++17 (`gcc`/`g++`/`gfortran` or Intel `icx`/`icpx`/`ifx`) |
| CMake | 3.20.2 or newer |
| Boost | 1.74.0 or newer |
| HDF5 | Recent release with C, HL, and C++ libraries (parallel build recommended for MPI) |
| VTK | 9.x recommended (with `IOParallelXML` and `ParallelMPI` for MPI builds) |
| OpenMP | Required for CPU threading (VOLT and STORM MACE Compton tables) |
| ZLIB | Required by CMake (`find_package(ZLIB)`) |
| Make | Any recent release |

### Recommended or optional

- **MPI** (OpenMPI, Intel MPI, or MPICH) for distributed-memory parallel runs.
- **Kokkos** (built with CUDA or HIP, located via `Kokkos_ROOT`) for `--with-gpu`
  GPU offload through VOLT.
- **Python 3** with NumPy, SciPy, Matplotlib, and `h5py` for checks and analysis
  (Python 3.8+ standard library for `runner/rich-runner`; Python 3.7+ for
  `submit/rich-submit`).
- **UCX/UCC**, **libfabric (OFI)**, or **libibverbs** for high-performance MPI
  and STORM native RDMA transport.
- **ParMETIS** (with METIS and GKlib) as an optional CMake dependency
  (`WITH_PARMETIS`; note `ParMETISLoadBalancer.hpp` is currently an
  unimplemented stub and active MPI runs use `MeshDecomposer3D`'s Hilbert or 1D
  balancers).
- **jsoncpp**, **pybind11**, **Intel VTune**, **ROCTx** (for HIP profiling), and
  `pdflatex` (for generated regression reports).

Site-specific module examples and dependency-discovery variables are documented
in [Getting started](docs/getting-started.md) and the
[Build system guide](docs/build-system.md).

## Clone and initialize

```bash
git clone --recursive https://gitlab.com/eladtan/RICH.git
cd RICH
git submodule status
```

For an existing clone or an incomplete checkout:

```bash
git submodule update --init --recursive
```

All submodules use SSH GitHub URLs. Configure GitHub SSH access before
initializing them.

## Build

Each simulation is selected by the directory containing its `main.cpp` or
`test.cpp`. The top-level helper wraps CMake and keeps separate build trees for
each configuration.

```text
./build_rich.sh <config> --test_name=<path> [options]
```

### Build configurations

| Configuration | Compiler | Build type | MPI |
|---|---|---|---|
| `gnuRelease` | GNU | Release | No |
| `gnuDebug` | GNU | Debug | No |
| `gnuMixed` | GNU | Release with selected debug files | No |
| `gnuReleaseMPI` | GNU | Release | Yes |
| `gnuDebugMPI` | GNU | Debug | Yes |
| `gnuMixedMPI` | GNU | Release with selected debug files | Yes |
| `intelRelease` | Intel | Release | No |
| `intelDebug` | Intel | Debug | No |
| `intelMixed` | Intel | Release with selected debug files | No |
| `intelReleaseMPI` | Intel | Release | Yes |
| `intelDebugMPI` | Intel | Debug | Yes |
| `intelMixedMPI` | Intel | Release with selected debug files | Yes |

The CMake parser derives compiler family (`gnu`/`intel`), build type
(`Release`/`Debug`/`Mixed`), and MPI support (`MPI`) from the configuration
name; CMake rejects unknown compiler or build-type components.

### Complete build option reference

| Argument | Value/default | Effect |
|---|---|---|
| `<config>` | Required positional value | Selects GNU or Intel, Release/Debug/Mixed, and MPI as shown above. |
| `--test_name=<path>` | Required | Selects the run or test directory (checks `runs/<path>`, then repo-relative `<path>`); passed to CMake as `TEST_DIR`. |
| `--with_asan` | Off | Sets `ASAN=1` for AddressSanitizer + UBSan + bounds instrumentation. |
| `--energy_groups_num=<N>` | `1` | Sets `ENERGY_GROUPS_NUM=N` for multigroup radiation. |
| `--debug_files=<file>` | None | Resolves a source-list file and sets `DEBUG_FILES`; required for `Mixed` builds. |
| `--mc_debug` | Off | Sets `MC_DEBUG=1` (defines `STORM_DEBUG`). |
| `--mc_trace_debug=<N>` | Off | Sets `MC_TRACE_DEBUG=N` (defines `STORM_WITH_TRACING_HISTORY=N`). |
| `--shared` | Off | Sets `DYNAMIC_LIBS=1` to link shared HDF5/jsoncpp/ParMETIS/GKlib libraries instead of static archives. |
| `--high-res` | Off | Sets `HIGH_RES=1` (defines `HIGH_RES`). |
| `--memory_debug` | Off | Sets `MEMORY_DEBUG=1` (defines `MEMORY_DEBUG`). |
| `--memory_profile` | Off | Sets `MEMORY_PROFILE=1` (defines `MEMORY_PROFILE`). |
| `--assert` | Off | Sets `FORCE_ASSERT=1` (omits `-DNDEBUG` in Release builds). |
| `--timing` | Off | Sets `TIMING=1` (defines `TIMING`). |
| `--montecarlo-polarization` | Off | Sets `RICH_MONTECARLO_POLARIZATION=ON` (defines `MONTECARLO_POLARIZATION`). |
| `--with-gpu` | Off | Sets `VOLT_WITH_KOKKOS=ON` to enable VOLT's Kokkos GPU backend (requires Kokkos via `Kokkos_ROOT`; `VOLT_CONFIG` chooses per-feature execution at run time). |
| `--build-subdir=<name>` | None | Uses `build/<config>/<name>/` so multiple executables can coexist. Does not invalidate an existing build or get wiped when the parent `build/<config>/` rebuilds. |
| `--jobs=<N>` | `$(nproc)` | Sets parallel `make` jobs. Does not invalidate an existing build. |
| `--completions` | Special first argument | Defines Bash completion when sourced: `source ./build_rich.sh --completions`. |

Set `VERBOSE=1` in the environment to stream raw `make VERBOSE=1` compile
commands. The script has no separate `--help` mode: missing required arguments
print the usage line, and unknown options fail immediately. Additional CMake
variables such as `RICH_CXX_OPTIMIZATION` (`-O2` default or `-O3`),
`RICH_INTEL_ARCH_FLAG` (defaults to `-march=core-avx2` on x86-64, empty
elsewhere), `RICH_MPI_WRAPPER_DIR`, and `RICH_MPI_IMPLEMENTATION` are documented
in [Build system](docs/build-system.md).

### Examples

```bash
# Serial GNU release build of the public 3D Sedov example
./build_rich.sh gnuRelease --test_name=sedov_3d

# MPI GNU release build
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d

# MPI GPU-capable build (requires Kokkos_ROOT) in a separate subdirectory
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=sedov-gpu

# Debug build of a regression case with AddressSanitizer
./build_rich.sh gnuDebug --test_name=regression_tests/cases/sod_1d --with_asan
```

The default executable and build logs are written under `build/<config>/`:

```text
build/<config>/rich_<config>
build/<config>/rich
build/<config>/<config>_cmake.out
build/<config>/<config>_cmake.err
build/<config>/<config>_build.out
build/<config>/<config>_build.err
```

`build_rich.sh` also symlinks `build/<config>/compile_commands.json` to the
repository root for `clangd`/IDE tooling. See [Build system](docs/build-system.md)
for all configurations, flags, VOLT/Kokkos details, and dependency lookup rules.

## Run

Run from the selected problem directory so output files stay with that run.

```bash
# Serial example (writes sedov_profile.txt)
cd runs/sedov_3d
../../build/gnuRelease/rich
```

For MPI, build with an MPI configuration and launch through your site's
scheduler or MPI runtime. A typical SLURM launch is:

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=4 \
  --wrap "mpirun -np 4 ../../build/gnuReleaseMPI/rich"
```

### CPU threading, GPU offload, and job planners

VOLT selects how each code feature runs at run time via a `VOLT_CONFIG` file
(one line per feature: `feature backend threads gpus`, where `backend` is
`serial`, `openmp`, or `gpu`; unspecified features inherit from their nearest
dot-separated parent or `default`):

```text
# feature          backend  threads  gpus
default            openmp   4        0
rich.hydro         openmp   4        0
madvoro.geometry   gpu      0        1
storm.transport    gpu      0        1
```

Without `VOLT_CONFIG`, VOLT defaults to OpenMP with `OMP_NUM_THREADS` threads
(1 thread if unset). Set `VOLT_TRACE=1` to log host/device transfers. By
default, MACE Compton tables collapse in milliseconds from the shipped master
HDF5 table (`data/compton/mace_compton_master_128g_64T_12a.h5`); use
`STORM_COMPTON_TABLE_MODE=auto|collapse|build`, `STORM_COMPTON_MASTER_TABLE`,
and `STORM_COMPTON_TABLE_DIR` to select a custom master table or build/cache
fresh MACE `.tbl` files.

For checked SLURM job generation, NUMA/socket layout verification, VOLT feature
configuration, and per-rank GPU binding, use either of the included tools:

- [`runner/rich-runner`](runner/README.md) — web GUI, CLI, and Python API that
  scans VOLT features directly from source and validates SLURM partitions, QOS,
  modules, MPI, and core/GPU layout.
- [`submit/rich-submit`](submit/README.md) — manifest-driven web GUI, CLI, and
  Python API (`submit/features/*.json`) with `submit/bind_gpus.sh`.

Follow [Running simulations](docs/running-simulations.md) for full runtime
environment variables, MPI tuning, and output handling.

## Individual timesteps

RICH can advance each cell on its own power-of-two timestep bin instead of the
global minimum step. This works for Newtonian, Cartesian, three-dimensional
hydrodynamics with supported gravity sources and with grey or multigroup
radiation diffusion, serially and under MPI, with local AMR, synchronized box
growth, and HDF5 restarts. Monte Carlo transport (IMC, DDMC) is not supported
and is rejected at setup.

### Enabling it in a problem

Register the physics steps, set the initial global timestep, then enable the
scheduler; `HydroStep::TIMEADVANCE_2` is required:

```cpp
simulation.addPhysics(std::make_shared<HydroStep>(hydro, HydroStep::TIMEADVANCE_2));
simulation.addPhysics(radiation_step);           // optional: grey or multigroup diffusion
simulation.SetTimeStep(initial_dt);

IndividualTimeStepOptions options;
options.initial_bin = 30;                        // bin of the initial timestep
options.maximum_bin = 40;
options.maximum_neighbor_bin_difference = 1;
options.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
options.bin_anchor_margin = 0.8;                 // anchor bin relative to global CFL/source suggestion
options.radiation_anchor_band = 0.5;             // subcycle grey radiation within [band, 1) x anchor
options.radiation_retry_limits_bins = true;      // set false to absorb retries by subcycling
options.adaptive_stay_individual = false;        // set true to stop probing global once adopted
simulation.EnableIndividualTimeSteps(options);

while(simulation.GetTime() < final_time)
    simulation.step();
```

Production drivers can instead call
`simulation.SetAdaptiveIntegrationMode(true, options)` (or override it at run
time with `RICH_INDIVIDUAL_ADAPTIVE_MODE=1`) so the controller switches between
global and individual stepping automatically at synchronized states.

### Runtime environment controls

Environment variables that affect collective state are agreed across all MPI
ranks at first use (mismatches throw):

- `RICH_INDIVIDUAL_ADAPTIVE_MODE=0|1` — overrides
  `SetAdaptiveIntegrationMode`.
- `RICH_INDIVIDUAL_MAX_BIN_SPREAD=<K>` (default `2`, `-1` disables) — caps any
  cell bin at `initial_bin + K`.
- `RICH_RADIATION_MOMENTUM_POSITIVITY=0|1` (default `1`) — enables
  positivity-preserving, energy-conserving grey radiation velocity coupling
  (set `0` to disable).
- `RICH_MG_INDIVIDUAL_PASSIVE_POLICY=dirichlet|legacy|shadow` (default
  `dirichlet`) — selects the individual-step active/passive diffusion boundary
  policy.
- Guard fractions: `RICH_INDIVIDUAL_MASS_LOSS_FRACTION` (default `0.25`),
  `RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION` (default `0.5`),
  `RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION` (default `0.25`),
  `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION` (default `0.25`; `0` disables).
- Diagnostics (all default off): `RICH_VERIFY_PARTIAL_BUILD=1`,
  `RICH_INDIVIDUAL_STATE_HASH=1`, `RICH_INDIVIDUAL_PERF_TRACE=1`,
  `RICH_RUNTIME_LOG=detailed` (with `RICH_RUNTIME_COLOR=auto|always|never`).

The [Individual timesteps guide](docs/user-guide/individual-timesteps.md)
documents every `IndividualTimeStepOptions` field, the scheduler, partial
meshes, radiation coupling, box growth, restarts, MPI behaviour, and regression
coverage.

## Regression tests

RICH uses the embedded [THUNDER](regression_tests/THUNDER) framework. Test
metadata (`REGRESSION_INFO`) lives beside each case, and artifacts are retained
under `regression_results/`.

The unified RICH, STORM, and MadVoro inventory contains **108 registered tests**
split into **59 `physics`** tests and **49 `code_correctness`** tests (every
discovered case declares exactly one category):

| Subproject | Root | Physics | Code correctness | Total |
|---|---|---:|---:|---:|
| RICH | `regression_tests/cases/` | 37 | 35 | 72 |
| Embedded STORM | `source/monte/examples/` | 22 | 2 | 24 |
| Embedded MadVoro | `source/3D/tessellation/voronoi/regression_tests/cases/` | 0 | 12 | 12 |
| **Unified total** | **`./regression_tests/run_all.sh`** | **59** | **49** | **108** |

Across mode tags, 52 tests are `serial`-tagged, 72 are `mpi`-tagged, and 16 are
dual-tagged `serial mpi` (8 RICH + 8 MadVoro, giving 124 executions in
multi-phase runs). In addition, **7 standalone VOLT** `code_correctness` tests
live under `source/utils/VOLT/regression_tests/` (run via
`./regression_tests/THUNDER/run_all.sh --thunder-config source/utils/VOLT/regression_tests/config.json`),
and additional standalone harnesses/unit tests live in `regression_tests/cases/`
(without `REGRESSION_INFO`, such as `linear_gauss_golden` and `gravity_threads`)
and `tests/` (note that `tests/newtonian/three_dimensional/individual_time_steps/`
is registered in THUNDER as `individual_time_steps_unit`).

The root wrapper clears `CPATH`, then invokes THUNDER with
`regression_tests/config.json`:

```text
./regression_tests/run_all.sh [options]
```

With no arguments it runs `serial` mode using GNU Release builds. The legacy
`--config` and `--mpi-np` options have been removed.

```bash
# List all 108 tests discovered from current metadata
./regression_tests/run_all.sh --list-tests

# List only physics tests
./regression_tests/run_all.sh --list-tests --category physics

# Resolve builds and launches without executing them
./regression_tests/run_all.sh --dry-run --verbose

# Run serial tests
./regression_tests/run_all.sh --mode serial

# Run MPI tests through the configured scheduler
./regression_tests/run_all.sh --mode mpi

# Run code-correctness tests through serial and MPI phases
./regression_tests/run_all.sh --category code_correctness --mode serial_then_mpi

# Run MPI tests directly on the local host
./regression_tests/run_all.sh --mode mpi --local

# Run one test (infers --mode all if --mode is omitted)
./regression_tests/run_all.sh --test sod_1d --compiler gnu --build-type Release

# Re-run only failed tests from the latest campaign
./regression_tests/run_all.sh --rerun-failed
```

### Complete regression-runner option reference

| Option | Value/default | Effect |
|---|---|---|
| `-h`, `--help` | — | Prints the generated THUNDER help and exits. |
| `--thunder-config <path>` | Wrapper supplies `regression_tests/config.json` | Selects another THUNDER project configuration; normally internal to the wrapper. |
| `--list-tests` | Off | Lists all discovered tests and exits. |
| `--test <id>` | None; repeatable | Runs only the named test IDs (infers `--mode all` when `--mode` is omitted). Repeat to select multiple tests. |
| `--mode <mode>` | `serial` | Filters by tags: `serial`, `mpi`, `all`, `serial_then_mpi`, `mpi_then_serial`. Ordered modes perform separate serial and MPI passes. |
| `--category <category>` | All | Filters to `physics` or `code_correctness`. |
| `--compiler <family>` | `gnu` | Selects `gnu` or `intel`. |
| `--build-type <type>` | `Release` | Selects `Release`, `Debug`, or `Mixed`. |
| `--with-mpi` | Off | Promotes default mode to `all` and passes `STORM_WITH_MPI=ON` / `MADVORO_WITH_MPI=ON` to subprojects. |
| `--no-ibv` | Off | Passes `STORM_NO_IBV=ON` to disable legacy explicit IBV in STORM. |
| `--nproc <N>` | Host CPU count | Sets local build parallelism. |
| `--compile-jobs <N>` | `8` | Sets CPUs for SLURM build jobs. |
| `--deps-dir <path>` | Submodule `source/utils` | Overrides dependency root forwarded to STORM/MadVoro subprojects. |
| `--madvoro-dir <path>` | Submodule `voronoi` | Overrides MadVoro directory forwarded to STORM. |
| `--madcart-dir <path>` | Submodule `cartesian` | Overrides MadCart directory forwarded to STORM. |
| `--mesh-decomposer-dir <path>` | Submodule `MeshDecomposer3D` | Overrides MeshDecomposer3D directory forwarded to STORM/MadVoro. |
| `--local` | Off | Runs SLURM-tagged tests directly on the host; rank counts are not reduced. |
| `--partition <name>` | Metadata/default | Overrides the SLURM partition. |
| `--exclude <nodes>` | None | Excludes comma-separated SLURM nodes or ranges. |
| `--use-threads` | Off | Gives each rank of a `SLURM_MEM_PER_CPU`-sized test idle node cores via `--cpus-per-task`, `OMP_NUM_THREADS`, and MPI binding. |
| `--project <account>` | None | Sets the SLURM project/account. |
| `--sequential`, `--no-concurrent` | Off | Runs tests sequentially. |
| `--concurrent <N>` | `0` | Caps concurrent tests; `0` means unlimited. |
| `--nohup` | Off | Leaves submitted SLURM jobs running if a non-interactive runner is interrupted. |
| `--dry-run` | Off | Resolves and prints work without building or running. |
| `--recheck` | Off | Re-runs checks against the latest artifacts. |
| `--rerun-failed [CAMPAIGN]` | None | Re-runs only failed tests from the latest or named campaign. |
| `--artifact-dir <path>` | `regression_results/` | Overrides the artifact directory. |
| `--keep-artifacts` | Off | Compatibility no-op; THUNDER always retains artifacts and metadata. |
| `--clean-results` | Off | Deletes the configured regression artifact directory. |
| `--verbose` | Off | Prints commands and subprocess output. |

`--category` intersects with `--mode` and `--test`; dependency expansion may
include a prerequisite from the other category. `--mode mpi` and `--mode all`
include large cases such as 128-rank `lane_self_gravity*` / `sedov_3d_mpi` /
`rayleigh_taylor_mpi` and 512-rank STORM `crooked_pipe` / `hohlraum_parallel`.
Inspect `--list-tests` or select explicit tests before submitting on a shared
cluster.

### Complete regression-test catalog

Modes, rank counts, build arguments, checks, and thresholds come from the live
`REGRESSION_INFO` metadata and checker libraries. Unless stated otherwise,
checks reject fatal markers and missing or stale artifacts. Full threshold
details are in [Test catalog](docs/regression-tests/test-catalog.md).

#### RICH physics tests (37)

| Test ID | Mode / resources | Coverage |
|---|---|---|
| `compton_marshak_wave` | MPI 16; 32 groups | Multigroup IMC Compton Marshak wave |
| `compton_marshak_wave_diffusion` | MPI 16; 32 groups | Multigroup diffusion Compton Marshak wave |
| `compton_marshak_wave_diffusion_no_compton` | MPI 16; 32 groups | Multigroup diffusion Marshak wave without Compton |
| `eulerian_diffusion_freefree_1d` | MPI 16 | 512-cell grey 1D Eulerian free-free diffusion |
| `eulerian_diffusion_freefree_1d_32` | MPI 4 | 32-cell grey 1D Eulerian free-free diffusion |
| `eulerian_diffusion_freefree_1d_32_limited` | MPI 4 | 32-cell flux-limited grey free-free diffusion |
| `eulerian_diffusion_freefree_1d_512_limited` | MPI 16 | 512-cell flux-limited grey free-free diffusion |
| `eulerian_diffusion_freefree_suite` | MPI 1 (`SKIP_BUILD=YES`) | Aggregates the 4 grey free-free cases into comparison plots |
| `eulerian_diffusion_freefree_multigroup_1d` | MPI 8; 32 groups | 512-cell 32-group 1D Eulerian free-free diffusion |
| `eulerian_diffusion_freefree_multigroup_1d_32` | MPI 4; 32 groups | 32-cell 32-group 1D Eulerian free-free diffusion |
| `eulerian_diffusion_freefree_multigroup_1d_32_limited` | MPI 4; 32 groups | 32-cell flux-limited 32-group free-free diffusion |
| `eulerian_diffusion_freefree_multigroup_1d_512_limited` | MPI 8; 32 groups | 512-cell flux-limited 32-group free-free diffusion |
| `eulerian_diffusion_freefree_multigroup_suite` | MPI 1 (`SKIP_BUILD=YES`) | Aggregates the 4 multigroup free-free cases into comparison plots |
| `gresho_euler` | Serial | 2D Eulerian (fixed-mesh) Gresho vortex |
| `gresho_lagrangian` | MPI 8 | 2D Lagrangian (moving-mesh) Gresho vortex |
| `imc_postprocess_cooling_limit` | Serial; 4g + polarization | IMC post-process volume-emission cooling limit |
| `imc_postprocess_moving_frame` | Serial; 4g + polarization | IMC post-process moving-gas Doppler and energy accounting |
| `imc_postprocess_weight_split` | Serial; 4g + polarization | IMC post-process weight-window splitting (`transport.split-observer-fraction`) |
| `imc_postprocess_weight_split_mpi` | MPI 4; 4g + polarization | MPI counterpart of post-process weight-window splitting |
| `individual_hydro_multiscale` | Serial & MPI 64 | Multi-scale 3D moving-mesh Sedov blast under AutoPartial ITS (Active-Hilbert rebalance, auto-sync snapshot, restart, Global parity) |
| `individual_radhydro_multigroup` | Serial & MPI 32; 16 groups | Grey FLD + directed `DiffusionForce` and 16-group MG FLD + MACE Compton + Superbee Doppler + AMR + Dirichlet ledger + restart under ITS |
| `individual_self_gravity_fmm_amr` | Serial & MPI 64 | Lane-Emden $n=3/2$ self-gravitating polytrope under adaptive 1-line ITS + incremental FMM micro-LET + permanent/one-shot AMR + gravity box growth |
| `lane_self_gravity` | MPI 128 | Lane-Emden $n=3/2$ hydrostatic star (Barnes-Hut quadrupole tree) |
| `lane_self_gravity_fmm` | MPI 128 (manual benchmark) | Lane-Emden $n=3/2$ star with distributed FMM ($P=3$, $\theta=0.9$) |
| `mach2_diffusion` | MPI 8 | Grey Mach-2 radiative shock diffusion |
| `mach2_multigroup` | MPI 8; 32 groups | 32-group Mach-2 radiative shock diffusion |
| `marshak_wave_1_diffusion` | Serial | 1D non-equilibrium Marshak wave (diffusion Problem 1) |
| `marshak_wave_2_diffusion` | Serial | 1D equilibrium Marshak wave (diffusion Problem 2) |
| `marshak_wave_3_diffusion` | Serial | 1D non-uniform Marshak wave (diffusion Problem 3) |
| `marshak_wave_4_diffusion` | Serial | 1D divergent Marshak wave (diffusion Problem 4) |
| `rayleigh_taylor_mpi` | MPI 128 | 3D Rayleigh-Taylor instability growth rate |
| `sedov_3d_mpi` | MPI 128 | 3D Sedov-Taylor blast wave vs exact ODE |
| `sod_1d` | Serial | 1D Sod shock tube vs exact Riemann solution |
| `spherical_collapse` | MPI 64 | 3D spherical gravitational collapse symmetry |
| `till_compton` | Serial; 32 groups | 32-group Compton equilibration (Till Case 3) |
| `yee_vortex_64` | MPI 8 | 2D isentropic Yee vortex ($64^2$ resolution) |
| `yee_vortex_128` | MPI 16 | 2D isentropic Yee vortex ($128^2$ resolution) |

#### RICH code-correctness tests (35)

| Test ID | Mode / resources | Coverage |
|---|---|---|
| `amr_distributed_clip` | MPI 64 | Imbalanced distributed `clipCells` AMR conservation |
| `amr_neighbor_remove_high_coordinate` | MPI 4 | AMR neighbor removal at high absolute coordinates |
| `amr_random` | Serial & MPI 64 | Random refine/remove AMR conservation |
| `amr_random_individual` | Serial & MPI 64 | Individual-AMR mode (`AMR3D::ApplyIndividual`) on partial mesh |
| `cartesian_gauss_linear` | Serial | Cartesian `LinearGauss3D` exact linear reconstruction |
| `ddmc_mpi_zero_cell` | MPI 8 | Cross-rank DDMC with zero-cell ranks and reciprocity |
| `fmm_gravity_serial` | Serial | Serial FMM analytic, convergence, and direct-sum error |
| `fmm_gravity_mpi` | MPI 7 | Distributed FMM accuracy, empty rank, topology reuse/rebuild |
| `fmm_gravity_mpi_guard` | MPI 4 | `FastMultipoleAcceleration3D` collective construction & potential guard |
| `fmm_gravity_mpi_redistribute` | MPI 7 | Hilbert gravity-owner redistribution splitter lifecycle |
| `fmm_let_staleness` | MPI 2 | `letStalenessDiagnostics` counters on retained LET plan |
| `fmm_operator_cache` | Serial | FMM M2L operator cache bounds, hits, and bypass |
| `fmm_peer_exchange_rebuild` | MPI 7 | `FmmPeerExchange` multi-round rebuild |
| `fmm_process_pair_coverage` | MPI 7 | Ordered active-rank pair classification coverage |
| `fmm_quadrupole_benchmark` | Serial (benchmark) | Serial FMM vs quadrupole `GravityTree` accuracy/runtime sweep |
| `fmm_trace_smoke` | MPI 8 | FMM trace smoke test inside `HDSim3D` |
| `imc_ddmc_review_fixes` | Serial; 4 groups | Path-length estimator and IMC-DDMC transport invariants |
| `imc_postprocess_band_window_unit` | Serial; 4g + polarization | Per-group weight window and packet provenance unit check |
| `imc_postprocess_group_adaptation` | Serial; 4g + polarization | Post-process group adaptation scoring and overflow |
| `imc_postprocess_group_adaptation_mpi` | MPI 4; 4g + polarization | MPI counterpart of post-process group adaptation |
| `imc_postprocess_nearest_cell_mpi` | MPI 4 | `NearestLocalCells` cross-rank owner lookup |
| `imc_postprocess_restart` | Serial; 4g + polarization | Post-process restart continuation (`restart.from`) |
| `imc_postprocess_restart_mpi` | MPI 4; 4g + polarization | MPI counterpart of post-process restart continuation |
| `individual_box_growth` | Serial & MPI 16 | Synchronized box growth under power-of-two individual timesteps |
| `individual_time_steps_unit` | Serial & MPI 4; 4 groups | Comprehensive ITS unit/contract suite (scheduler, closure, drop-in API, snapshot sync, restart, 4 auto-tuners, 2-ply wake conservation, struct/FPE) |
| `linear_gauss_periodic_mpi` | MPI 4 | Periodic `LinearGauss3D` MPI reconstruction |
| `multigroup_thermal_sampling` | Serial; 4 groups | `RICHRadiationOpacityAdapter` thermal frequency sampling |
| `opacity_temperature` | Serial | Opacity table loader/interpolator log-linear checks |
| `radiation_direction_sampling` | Serial | Isotropic direction moments and observer Voronoi-area closure |
| `radiation_pressure_gradient_3d` | Serial | 3D radiation pressure gradient momentum impulse (IMC, MMC, DDMC) |
| `segmented_hilbert_ownership` | MPI 64 | Segmented Hilbert ownership (multiple ranges per rank) |
| `spherical_gauss_linear` | Serial | `SphericalLinearGauss3D` radial/scalar linear reconstruction |
| `spherical_gauss_tangential` | Serial | `SphericalLinearGauss3D` tangential face basis reconstruction |
| `suppressed_exchange_ghosts` | MPI 64 | Distributed Voronoi ghost build with point exchange suppressed |
| `root/voronoi_volume` | Serial & MPI 64 | Voronoi cell volume sum vs exact box volume |

#### Embedded STORM tests (24: 22 physics, 2 code correctness)

Discovered from `source/monte/examples/` via `source/monte/regression_tests/config.json`:

| Test ID | Category; mode / resources | Coverage |
|---|---|---|
| `crooked_pipe` | Physics; MPI 512 | Crooked-pipe IMC/DDMC transport benchmark |
| `ddmc_advection_interface` | Physics; serial | DDMC advection across an IMC-DDMC interface |
| `ddmc_advection_pulse` | Physics; serial | DDMC advection of a moving radiation pulse |
| `densmore2012` | Physics; MPI 4 | Densmore (2012) step-opacity IMC benchmark |
| `densmore2012_serial` | Physics; serial | Serial Densmore (2012) IMC benchmark |
| `densmore2012_ddmc` | Physics; MPI 4 | Densmore (2012) DDMC variant |
| `hillier_polarization` | Physics; MPI 16 | Hillier (1994) prolate envelope polarized scattering |
| `hohlraum_p2p` | Physics; MPI 4 | Branson 3D hohlraum two-sided P2P benchmark (`DUAL_MODE=1`) |
| `hohlraum_p2p_serial` | Physics; serial | Serial Branson 3D hohlraum benchmark |
| `hohlraum_parallel` | Physics; MPI 512 | Large parallel 3D hohlraum benchmark |
| `marshak_wave_1` | Physics; serial | STORM IMC Marshak wave problem 1 |
| `marshak_wave_2` | Physics; serial | STORM IMC Marshak wave problem 2 |
| `marshak_wave_3` | Physics; serial | STORM IMC Marshak wave problem 3 |
| `marshak_wave_4` | Physics; MPI 16 | STORM IMC Marshak wave problem 4 |
| `moving_slab` | Physics; MPI 48 (20G/cpu) | McClarren & Gentile (2021) 124-group moving slab |
| `moving_slab_mc_32` | Physics; MPI 32 (10G/cpu) | McClarren & Gentile (2021) 32-group moving slab |
| `olson_2d_2020` | Physics; MPI 4 | Olson (2020) 2D transport benchmark (`DUAL_MODE=1`) |
| `olson_2d_2020_serial` | Physics; serial | Serial Olson (2020) 2D transport benchmark |
| `shapiro_sutherland_polarization` | Physics; MPI 16 | Shapiro & Sutherland (1982) plane-parallel polarized atmosphere |
| `su_olson` | Physics; MPI 4 | Su & Olson (1996) grey IMC vs diffusion (`DUAL_MODE=1`) |
| `su_olson_serial` | Physics; serial | Serial Su & Olson (1996) grey IMC benchmark |
| `till_compton_mc` | Physics; serial | STORM IMC Compton equilibration (Till Case 3) |
| `cartesian_parallel_check` | Correctness; MPI | Parallel STORM Cartesian mesh transport self-check |
| `serial_cartesian` | Correctness; serial | Serial STORM Cartesian mesh transport smoke check |

#### Embedded MadVoro tests (12, all code correctness)

Discovered from `source/3D/tessellation/voronoi/regression_tests/cases/`:

| Test ID | Mode / resources | Coverage |
|---|---|---|
| `voronoi_clipping_builder` | Serial & MPI 8 | Clipping cell builder parity with Delaunay builder |
| `voronoi_clipping_cartesian` | Serial & MPI 8 | Clipping cell builder exact cube geometry on Cartesian grid |
| `voronoi_face_cleanup` | Serial | Collinear-vertex face cleanup preserves >=3 vertices |
| `voronoi_flat_layout` | Serial & MPI 16 | `FlatMesh`/`FlatVoronoi` parity with `Delaunay3D`/`Voronoi3D` |
| `voronoi_geometry_backends` | Serial & MPI 16 | VOLT `madvoro.geometry` host vs device backend parity |
| `voronoi_mock_mesh_periodic` | MPI 4 | Periodic mock-mesh Voronoi check |
| `voronoi_parallel_check` | MPI 16 | Parallel MPI Voronoi consistency check |
| `voronoi_partial_build` | Serial & MPI 16 | Partial Voronoi build parity with full build |
| `voronoi_thread_subdomains` | Serial & MPI (1 rank × 8 threads) | Single-rank thread-subdomain Voronoi build parity |
| `voronoi_thread_subdomains_mpi` | MPI (8 ranks × 7 threads) | Multi-rank thread-subdomain Voronoi build parity |
| `madvoro/voronoi_volume` | Serial & MPI 64 | Box Voronoi volume conservation |
| `voronoi_volume_periodic` | Serial & MPI 64 | Periodic Voronoi volume conservation |

#### Standalone VOLT tests (7, code correctness)

Run separately with THUNDER (`--with-kokkos --kokkos-root <path>` optional):

```bash
./regression_tests/THUNDER/run_all.sh \
  --thunder-config source/utils/VOLT/regression_tests/config.json
```

Tests: `volt_async`, `volt_backends`, `volt_coherence`, `volt_config`,
`volt_failures`, `volt_split`, and `volt_vector`.

The live `REGRESSION_INFO` metadata under
[`regression_tests/cases/`](regression_tests/cases/),
[`source/monte/examples/`](source/monte/examples/),
[`source/3D/tessellation/voronoi/regression_tests/cases/`](source/3D/tessellation/voronoi/regression_tests/cases/),
and [`source/utils/VOLT/regression_tests/`](source/utils/VOLT/regression_tests/)
is authoritative if a test changes. See
[Running tests](docs/regression-tests/running-tests.md) and
[Test catalog](docs/regression-tests/test-catalog.md) for full details.

## Repository layout

```text
source/                    RICH C++17 source and embedded submodules
config/                    CMake toolchain, flags, MPI, and dependency modules
runs/                      Public 3D Sedov example (runs/sedov_3d) and ignored local runs
regression_tests/          THUNDER config, wrapper, RICH cases, and check libraries
tests/                     Additional unit and component tests (including individual timesteps)
runner/                    rich-runner GUI/CLI SLURM job planner (source-scanned VOLT features)
submit/                    rich-submit GUI/CLI SLURM submitter (manifest-driven features)
docs/                      User, architecture, radiation, and regression documentation
wiki/                      Wiki mirror pages
examples/                  Additional example drivers
analytic/                  Analytical reference solutions (Python)
data/                      Reference tables (EOS, STA, Lane-Emden)
analysis_files/            Diagnostic and trace analysis scripts
visualisation/             Python and MATLAB visualization helpers
scripts/                   Development and operational helpers
```

Embedded submodules (12 total in [`.gitmodules`](.gitmodules)):

- **VOLT** (`source/utils/VOLT`) — portable Serial/OpenMP/Kokkos-GPU loop & vector layer
- **STORM** (`source/monte`) — Monte Carlo radiation transport (IMC, DDMC, WaveTransport, MACE Compton, polarization)
- **THUNDER** (`regression_tests/THUNDER`) — unified regression test runner
- **MadVoro** (`source/3D/tessellation/voronoi`) — 3D distributed Voronoi tessellation
- **MadCart** (`source/3D/tessellation/cartesian`) — 3D Cartesian tessellation
- **MeshDecomposer3D** (`source/3D/tessellation/MeshDecomposer3D`) — domain decomposition and load balancing
- **EasyHDF5** (`source/utils/hdf5`) — HDF5 I/O helpers
- **EasyRMA** (`source/utils/rma`) — MPI RMA utilities
- **mpi_utils** (`source/utils/mpi_utils`) — MPI serialization, exchanges, and collectives
- **spatial_ds** (`source/utils/spatial_ds`) — OctTree, KDTree, and RangeTree spatial structures
- **VCL** (`source/opt/vcl`) — x86 SIMD Vector Class Library
- **planck_integral** (`source/Radiation/planck_integral`) — Planck integral routines

Always initialize submodules recursively and keep their recorded commits
synchronized with the superproject.

## Publications

- Serial RICH: Yalinewich, Steinberg & Sari (2015),
  [ApJS 216, 35](https://doi.org/10.1088/0067-0049/216/2/35).
- Parallel RICH: Steinberg, Yalinewich & Sari (2015),
  [ApJS 216, 14](https://ui.adsabs.harvard.edu/abs/2015ApJS..216...14S/abstract).
