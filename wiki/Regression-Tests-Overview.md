# Regression Tests: Framework Overview

RICH includes a unified regression testing framework driven by the embedded **THUNDER** submodule (`regression_tests/THUNDER/`). The main entry point is `regression_tests/run_all.sh`, which clears any ambient `CPATH` (matching `build_rich.sh` for reproducible include ordering) and forwards all arguments to THUNDER with `regression_tests/config.json`.

## Test Suite Inventory

The unified THUNDER runner (`./regression_tests/run_all.sh --list-tests`) discovers **108 tests** across RICH and two embedded subprojects:

| Provider | Test Root | `physics` | `code_correctness` | Total |
|----------|-----------|----------:|-------------------:|------:|
| **RICH** | `regression_tests/cases/` | 37 | 35 | **72** |
| **Embedded STORM** | `source/monte/examples/` | 22 | 2 | **24** |
| **Embedded MadVoro** | `source/3D/tessellation/voronoi/regression_tests/cases/` | 0 | 12 | **12** |
| **Unified Total** | — | **59** | **49** | **108** |

- **Categories:** `regression_tests/config.json` enforces `test_categories: ["physics", "code_correctness"]`. Every discovered `REGRESSION_INFO` file must declare exactly one category. `physics` covers physical benchmarks and validation scenarios; `code_correctness` covers algorithm, mesh, geometry, MPI, sampling, cache, guard, and invariant checks.
- **Execution tags:** Among the 108 unified tests, **52** carry the `serial` tag (32 RICH, 11 STORM, 9 MadVoro) and **72** carry the `mpi` tag (48 RICH, 13 STORM, 11 MadVoro), with **16** dual-tagged `serial mpi` tests (8 RICH + 8 MadVoro) that can run in either mode. Four STORM example directories declare `DUAL_MODE=1`, expanding into distinct `<id>` (MPI) and `<id>_serial` (serial) entries.
- **Namespace disambiguation:** When two providers expose the same local test ID, THUNDER prefixes each with its context name (for example, `root/voronoi_volume` from RICH and `madvoro/voronoi_volume` from MadVoro).

### Additional Test Suites Outside the Unified Runner

In addition to the 108 tests discovered by `./regression_tests/run_all.sh`, the repository includes:

- **Standalone VOLT regression suite (`source/utils/VOLT/regression_tests/`):** **7** `code_correctness` serial tests (`volt_async`, `volt_backends`, `volt_coherence`, `volt_config`, `volt_failures`, `volt_split`, `volt_vector`) validating VOLT host/device backends, coherence, async range copies, configuration, and failure propagation. Run via `./regression_tests/THUNDER/run_all.sh --thunder-config source/utils/VOLT/regression_tests/config.json`.
- **CTest & standalone CMake communication tests:**
  - `regression_tests/mpi_particle_dtype/` — two 2-rank CTest MPI targets (`rich_particle_mpi_dtype_test` and `rich_particle_mpi_dtype_extended_test`) built inside a configured MPI RICH build to test `MPI_has_complex_dtype<Particle3D>` and STORM P2P wire serialization.
  - `regression_tests/mpi_rma/` — standalone CMake project testing EasyRMA (`mpi_rma_agent`), STORM destructor cleanup (`reallocation_cleanup`), and Crooked Pipe MPI-3 RMA parity (`crooked_pipe_mpi_rma`).
- **Standalone manual, golden, and scaling harnesses (`regression_tests/cases/`):** Directories without a `REGRESSION_INFO` file — including `linear_gauss_golden`, `gravity_threads`, `lane_radiation_shock_individual`, `mg_cell_block_preconditioner`, `spherical_collapse_perturbed`, and specialized diagnostic cases — built directly with `./build_rich.sh <config> --test_name=regression_tests/cases/<name>`.
- **Unit and legacy test tree (`tests/`):** Includes the 4-rank `tests/newtonian/three_dimensional/distributed_gravity_streaming/` test and historical 1D/2D/3D/tessellation tests under `tests/newtonian/` and `tests/tessellation/`. (The serial and MPI individual-timestep unit test suite in `tests/newtonian/three_dimensional/individual_time_steps/` is also registered directly in THUNDER as `individual_time_steps_unit`.)

## Architecture

THUNDER executes a regression campaign in three stages:

```text
Stage 1: DISCOVER & PLAN         Stage 2: BUILD & RUN              Stage 3: CHECK & REPORT
┌──────────────────────────┐     ┌───────────────────────────┐     ┌───────────────────────────┐
│ Read config.json &       │     │ Default: SLURM-first      │     │ Collect new/modified      │
│   subprojects (STORM,    │     │   sbatch build (-j N)     │     │   outputs into artifact   │
│   MadVoro)               │────>│   -> sbatch run (dep)     │────>│ Invoke CHECK_FUNCTION     │
│ Parse REGRESSION_INFO    │     │   Live concurrent board   │     │ Record run_info.txt       │
│ Validate categories,     │     │ Or --local: direct        │     │ Print summary table       │
│   filters, DEPENDS_ON    │     │   cmake/build/run on host │     │ Exit 0, 1, or 2           │
│ Write campaign_plan.json │     └───────────────────────────┘     └───────────────────────────┘
└──────────────────────────┘
```

### Stage 1: Discovery and Planning

1. THUNDER loads `regression_tests/config.json` and recursively loads subproject configurations (`source/monte/regression_tests/config.json` for STORM and `source/3D/tessellation/voronoi/regression_tests/config.json` for MadVoro), applying RICH's `option_overrides` so subprojects build against RICH's bundled `source/utils`, `MadVoro`, `MadCart`, and `MeshDecomposer3D` trees.
2. Every directory under a configured test root containing a `REGRESSION_INFO` file is discovered automatically. `REGRESSION_INFO` is parsed safely as `KEY=value` metadata — THUNDER never sources it as shell code.
3. THUNDER validates every test's `CATEGORY`, expands `DUAL_MODE=1` benchmarks, filters by `--mode`, `--category`, `--test`, and optional `--rerun-failed`, expands transitive `DEPENDS_ON` prerequisites, and writes `campaign_plan.json` so interrupted runs remain resumable.

### Stage 2: Build and Run

- **SLURM-first execution (default):** Compilation and simulation stay off login nodes. For each test, THUNDER submits a SLURM build job (`--compile-jobs`, default 8 CPUs, 20-minute build limit) configuring an isolated build directory (`build/thunder_jobs/<profile>/<test_id>/` for RICH, `build/storm_regression/thunder_jobs/<profile>/<test_id>/` for STORM, and `source/3D/tessellation/voronoi/build/regression/thunder_jobs/<profile>/<test_id>/` for MadVoro), followed by a dependent SLURM run job. Progress is shown on a live concurrent dashboard (unbounded by default, capped with `--concurrent N`, or serialized with `--sequential`/`--no-concurrent`).
- **Local override (`--local`):** Configures, builds with `--nproc`, and runs tests directly on the current machine (intended for development workstations or interactive compute allocations).
- **Zero-submission inspection:** `--list-tests` and `--dry-run` never submit SLURM jobs or modify build trees.

### Stage 3: Output Collection, Validation, and Summary

Tests execute from their case directory so relative inputs and reference tables resolve cleanly. After a run finishes, THUNDER collects newly created or modified files into `regression_results/<timestamp>/<test_id>/`, runs the test's `CHECK_FUNCTION` against that artifact directory, records the outcome in `run_info.txt`, and prints the final summary banner. Exit codes are `0` (all passed), `1` (one or more failed), or `2` (invalid arguments or THUNDER configuration error).

## Directory Structure

```text
regression_tests/
├── run_all.sh                                   # Project wrapper (clears CPATH, calls THUNDER)
├── config.json                                  # RICH THUNDER config + STORM/MadVoro subprojects
├── THUNDER/                                     # THUNDER runner submodule (thunder.py, run_all.sh)
├── lib/
│   ├── regression_checks.sh                     # RICH bash check library and helpers
│   ├── check_compton_marshak_wave.py            # Compton Marshak invariant validator
│   ├── check_densmore2012_mc.py                 # Densmore 2012 helper validator
│   ├── check_eulerian_diffusion_freefree_1d.py  # 1D free-free diffusion validator & plotter
│   ├── check_gresho_profile.py                  # Gresho vortex vs azimuthal velocity IC
│   ├── check_mach2_profile.py                   # Mach 2 shock vs NLTE analytical solution
│   ├── check_marshak_wave.py                    # Marshak wave vs self-similar / fitted solutions
│   ├── check_rayleigh_taylor.py                 # Rayleigh-Taylor linear growth-rate validator
│   ├── check_sedov_exact.py                     # Sedov vs Sedov-Taylor ODE solution
│   ├── check_sod_profile.py                     # Sod vs exact Riemann solver
│   ├── check_yee_vortex.py                      # Yee vortex density L1 validator
│   ├── plot_eulerian_diffusion_freefree_compare.py
│   ├── plot_eulerian_diffusion_freefree_multigroup_compare.py
│   └── voronoi_subdomains.hpp
├── cases/                                       # RICH case directories (72 registered + standalone harnesses)
│   ├── sod_1d/
│   │   ├── REGRESSION_INFO
│   │   └── test.cpp
│   ├── sedov_3d_mpi/
│   │   ├── REGRESSION_INFO
│   │   └── test.cpp
│   └── ...
├── mpi_particle_dtype/                          # CTest MPI Particle3D datatype & wire checks
├── mpi_rma/                                     # Standalone EasyRMA / STORM MPI-3 RMA tests
├── plot_results.py                              # Plot selected physics benchmarks vs analytics
├── generate_test_report.py                      # Generate LaTeX/PDF regression report
└── generate_vv_report.py                        # Generate LaTeX/PDF V&V report

Submodule & unit test trees:
├── source/monte/regression_tests/               # Embedded STORM THUNDER config & checks (24 tests in examples/)
├── source/3D/tessellation/voronoi/regression_tests/  # Embedded MadVoro THUNDER config & checks (12 tests)
├── source/utils/VOLT/regression_tests/          # Standalone VOLT THUNDER config & checks (7 tests)
└── tests/                                       # C++ unit & legacy tests (incl. individual_time_steps/)
```

## Test Definitions (`REGRESSION_INFO`)

Each registered test directory contains a `REGRESSION_INFO` file with `KEY=value` metadata parsed by THUNDER. Any key may also carry a `_SERIAL` or `_MPI` suffix (e.g., `RUN_COMMAND_MPI`, `RUN_MODE_SERIAL`, `SLURM_NTASKS_MPI`) to specialize serial vs. MPI runs in a single directory.

| Variable | Required | Description |
|----------|----------|-------------|
| `TEST_ID` | No | Explicit unique test ID (defaults to directory path relative to test root) |
| `TAGS` | No | Space-separated execution tags: `serial`, `mpi`, `manual`, `benchmark`, etc. |
| `DUAL_MODE` | No | Set to `1` to discover both `<id>` (MPI) and `<id>_serial` (serial) from one directory |
| `CATEGORY` | Yes | Exactly one of `physics` or `code_correctness` |
| `BUILD_TEST_NAME` | RICH | Relative path to test source directory (passed as `-DTEST_DIR=...`) |
| `BUILD_TARGET` | Subprojects | CMake target name for grouped builds (defaults to directory name) |
| `BINARY` | No | Explicit executable path when built by a shared target |
| `BUILD_ARGS` | No | Extra build flags mapped by `config.json` (see below) |
| `SKIP_BUILD` | No | Set to `YES` for aggregate/check-only tests that reuse dependency outputs |
| `DEPENDS_ON` | No | Space-separated prerequisite test IDs expanded automatically |
| `RUN_DIR_REL` | No | Project-relative working directory during execution |
| `RUN_COMMAND` | No | Command executed from the run directory (`${RICH_BIN}`, `${STORM_BIN}`, `${MADVORO_BIN}`, `${VOLT_BIN}`) |
| `RUN_ARGS` | No | Arguments appended to the default command (supports JSON arrays) |
| `RUN_MODE` | No | `slurm` or `direct` (project default is `slurm` with `force_slurm: true`) |
| `TIMEOUT` / `SLURM_TIME_LIMIT` | No | Wall-clock time limit (seconds for `TIMEOUT`, `HH:MM:SS` for `SLURM_TIME_LIMIT`; RICH default 7200 s) |
| `SLURM_NTASKS` / `MPI_NP` | No | Number of MPI ranks (default `1`) |
| `SLURM_NODES` | No | Explicit SLURM node count |
| `SLURM_PARTITION` | No | Optional SLURM partition override (otherwise uses cluster default or `--partition`) |
| `SLURM_EXCLUSIVE` | No | Request `--exclusive` node allocation (`1` / `YES`) |
| `SLURM_MEM_PER_CPU` | No | Memory per CPU (e.g., `20G`); triggers node-packing math and enables `--use-threads` |
| `THREADS_PER_RANK` | No | Explicit OpenMP threads per rank (`--cpus-per-task`, `OMP_NUM_THREADS`, MPI binding; overrides `--use-threads`) |
| `SBATCH_ARGS` | No | Additional `sbatch` options (e.g., `--distribution=cyclic` or `--cpus-per-task=8`) |
| `CHECK_FUNCTION` | No | Bash check function name; if omitted, exit code 0 passes with `"no check configured"` |
| `CHECK_LIBRARY` | No | Optional per-test override for the check script path |

### Mapped `BUILD_ARGS` in `regression_tests/config.json`

RICH's `config.json` translates these `BUILD_ARGS` tokens into CMake `-D` cache definitions:

| `BUILD_ARGS` Token | CMake Variable |
|--------------------|----------------|
| `--with_asan` | `ASAN=1` |
| `--energy_groups_num=<N>` | `ENERGY_GROUPS_NUM=<N>` |
| `--debug_files=<V>` | `DEBUG_FILES=<V>` |
| `--mc_debug` | `MC_DEBUG=1` |
| `--mc_trace_debug=<N>` | `MC_TRACE_DEBUG=<N>` |
| `--shared` | `DYNAMIC_LIBS=1` |
| `--high-res` | `HIGH_RES=1` |
| `--memory_debug` | `MEMORY_DEBUG=1` |
| `--memory_profile` | `MEMORY_PROFILE=1` |
| `--assert` | `FORCE_ASSERT=1` |
| `--timing` | `TIMING=1` |
| `--montecarlo-polarization` | `RICH_MONTECARLO_POLARIZATION=ON` |

### Example: Serial test (`sod_1d`)

```bash
TEST_ID="sod_1d"
TAGS="serial"
CATEGORY="physics"
BUILD_TEST_NAME="regression_tests/cases/sod_1d"
RUN_DIR_REL="regression_tests/cases/sod_1d"
RUN_COMMAND="\"${RICH_BIN}\""
CHECK_FUNCTION="check_sod_case"
SLURM_TIME_LIMIT="02:00:00"
```

### Example: MPI test (`sedov_3d_mpi`)

```bash
TEST_ID="sedov_3d_mpi"
TAGS="mpi"
CATEGORY="physics"
BUILD_TEST_NAME="regression_tests/cases/sedov_3d_mpi"
RUN_DIR_REL="regression_tests/cases/sedov_3d_mpi"
RUN_COMMAND="mpirun -np ${SLURM_NTASKS} \"${RICH_BIN}\""
CHECK_FUNCTION="check_sedov_case"
RUN_MODE="slurm"
SLURM_NTASKS="128"
SLURM_EXCLUSIVE="1"
SLURM_TIME_LIMIT="02:00:00"
```

### Example: Dual-tagged test (`individual_box_growth`)

```bash
TEST_ID="individual_box_growth"
TAGS="serial mpi"
CATEGORY="code_correctness"
BUILD_TEST_NAME="regression_tests/cases/individual_box_growth"
RUN_DIR_REL="regression_tests/cases/individual_box_growth"
CHECK_FUNCTION="check_individual_box_growth_case"
RUN_COMMAND_SERIAL="\"${RICH_BIN}\""
RUN_MODE_SERIAL="direct"
RUN_COMMAND_MPI="mpirun -np ${SLURM_NTASKS} \"${RICH_BIN}\""
RUN_MODE_MPI="slurm"
SLURM_NTASKS_MPI="16"
SLURM_EXCLUSIVE_MPI="1"
SLURM_TIME_LIMIT="01:00:00"
```

## Check Libraries (`regression_checks.sh`)

Each provider owns its validation library (`regression_tests/lib/regression_checks.sh` for RICH, `source/monte/regression_tests/lib/regression_checks.sh` for STORM, `source/3D/tessellation/voronoi/regression_tests/lib/regression_checks.sh` for MadVoro, and `source/utils/VOLT/regression_tests/lib/regression_checks.sh` for VOLT). Individual tests may also specify a custom `CHECK_LIBRARY` (for example, STORM's `ddmc_advection_*` tests).

Every check function receives four positional arguments:

```text
check_function <artifact_dir> <run_start_epoch> <stdout_log> <stderr_log>
```

It sets `REGRESSION_CHECK_MSG` (via `set_check_msg` in RICH) and returns `0` on pass or non-zero on failure. Common RICH helpers in `regression_tests/lib/regression_checks.sh`:

| Function | Purpose |
|----------|---------|
| `set_check_msg` | Sets `REGRESSION_CHECK_MSG` for the summary and `run_info.txt` |
| `has_fatal_markers` | Scans a log for crash indicators (segfault, `SIGSEGV`, `UniversalError`, `MPI_ABORT`, `std::bad_alloc`, etc.) |
| `check_no_fatal_markers` | Ensures neither stdout nor stderr contains fatal markers |
| `is_nonempty_and_newer` | Verifies an output file exists, is non-empty, and has mtime at or after run start (with NFS retry logic) |
| `last_numeric_token` | Extracts the last numeric value from a text file |
| `is_finite_number` | Checks that a value is finite (not NaN/Inf) |

## Artifact Layout

THUNDER retains test artifacts and metadata under `regression_results/<timestamp>/` (override root with `--artifact-dir`, remove with `--clean-results`):

```text
regression_results/20260915_143000/
├── campaign_plan.json          # Full intended test/mode list for --rerun-failed
└── sod_1d/                     # (or mpi/<id>/ and serial/<id>/ in sequential multi-phase mode)
    ├── run_info.txt            # Status, SLURM job IDs, modules, timings, exit code, check result
    ├── build.stdout.log        # CMake configure + build stdout
    ├── build.stderr.log        # CMake configure + build stderr
    ├── run.stdout.log          # Simulation stdout
    ├── run.stderr.log          # Simulation stderr
    ├── check.stdout.log        # Validation checker stdout
    ├── check.stderr.log        # Validation checker stderr
    └── sod_profile.txt         # Collected outputs created/modified during the run
```

## Adding a New Regression Test

1. **Create a case directory** under `regression_tests/cases/<your_test>/` containing `test.cpp` (write lightweight text metrics or profiles; avoid large HDF5 dumps for speed).
2. **Add `REGRESSION_INFO`** inside `regression_tests/cases/<your_test>/`:
   ```bash
   TEST_ID="your_test"
   TAGS="serial"                  # or "mpi" or "serial mpi"
   CATEGORY="code_correctness"    # or "physics"
   BUILD_TEST_NAME="regression_tests/cases/your_test"
   RUN_DIR_REL="regression_tests/cases/your_test"
   RUN_COMMAND="\"${RICH_BIN}\""
   CHECK_FUNCTION="check_your_test_case"
   ```
3. **Add a check function** in `regression_tests/lib/regression_checks.sh`:
   ```bash
   check_your_test_case() {
       local run_dir="$1"
       local run_start_epoch="$2"
       local stdout_log="$3"
       local stderr_log="$4"

       if ! check_no_fatal_markers "$stdout_log" "$stderr_log"; then
           return 1
       fi

       if ! is_nonempty_and_newer "${run_dir}/your_output.txt" "$run_start_epoch"; then
           set_check_msg "missing or stale your_output.txt"
           return 1
       fi

       set_check_msg "your_test passed"
       return 0
   }
   ```
4. **Inspect and run the test:**
   ```bash
   # Preview resolved CMake, build, and SLURM commands without submitting
   ./regression_tests/run_all.sh --test your_test --dry-run

   # Run the test (submits via SLURM; add --local to run on the current host)
   ./regression_tests/run_all.sh --test your_test --compiler gnu --build-type Release --verbose
   ```

## Plotting and Reporting

After running physics benchmarks, you can generate analytical comparison plots and LaTeX/PDF reports:

```bash
# Plot supported physics benchmarks vs. analytical solutions
python3 regression_tests/plot_results.py

# Generate the regression LaTeX/PDF test report
python3 regression_tests/generate_test_report.py

# Generate the V&V LaTeX/PDF report
python3 regression_tests/generate_vv_report.py
```

See [Running Regression Tests](Running-Regression-Tests) for the complete CLI reference and [Regression Test Catalog](Regression-Test-Catalog) for every test's configuration, validation, and pass criteria.
