# Running Regression Tests

RICH runs its unified regression suite through the THUNDER harness via `regression_tests/run_all.sh`. Normal execution submits compilation and test execution as SLURM jobs (keeping login nodes clean); pass `--local` only on a workstation or inside an interactive compute allocation.

## Quick Start

```bash
# List all 108 discovered tests (59 physics, 49 code_correctness) without submitting jobs
./regression_tests/run_all.sh --list-tests

# Preview exact CMake, build, and SLURM commands without executing
./regression_tests/run_all.sh --mode all --dry-run

# Run the default serial suite (52 serial-tagged tests)
./regression_tests/run_all.sh

# Run all 108 unified tests (both MPI and serial phases)
./regression_tests/run_all.sh --mode all

# Equivalent shorthand that also enables MPI in STORM and MadVoro subprojects
./regression_tests/run_all.sh --with-mpi
```

## Command Reference

All flags accepted by `./regression_tests/run_all.sh` come from THUNDER plus the merged project options declared in `regression_tests/config.json` and the STORM/MadVoro subproject configs. Run `./regression_tests/run_all.sh --help` for the live listing.

### Discovery and Selection

| Option | Default | Description |
|--------|---------|-------------|
| `-h`, `--help` | — | Show help message and exit |
| `--thunder-config PATH` | `regression_tests/config.json` | Override the THUNDER project `config.json` path |
| `--list-tests` | Off | Print discovered tests (`id`, `tags`, `case_dir`, `metadata_path`, `category`) and exit. Respects `--category` |
| `--test TEST` | — | Run only this test ID (repeatable; also accepts `LEGACY_TEST_ID` aliases and `DUAL_MODE` family IDs). When `--mode` is omitted, automatically switches mode to `all` so either serial or MPI tests match |
| `--mode MODE` | `serial` | Filter/order tests by `TAGS`: `serial`, `mpi`, `all`, `serial_then_mpi`, or `mpi_then_serial` |
| `--category CAT` | All | Filter tests by `CATEGORY`: `physics` or `code_correctness` (intersects with `--mode` and `--test`; required `DEPENDS_ON` prerequisites are still included) |

### Build and Toolchain Options

| Option | Default | Description |
|--------|---------|-------------|
| `--compiler {gnu,intel}` | `gnu` | Compiler family for RICH build profile `{compiler}{build_type}[MPI]` |
| `--build-type {Release,Debug,Mixed}` | `Release` | Build type for RICH (`Release`, `Debug`, `Mixed`) and CMake `CMAKE_BUILD_TYPE` for subprojects |
| `--with-mpi` | Off | Build and include MPI tests. Promotes default `serial` mode to `all` and passes `STORM_WITH_MPI=ON` / `MADVORO_WITH_MPI=ON` |
| `--no-ibv` | Off | Disable InfiniBand Verbs auto-detection in STORM (`STORM_NO_IBV=ON`) |
| `--compile-jobs N` | `8` | Number of CPUs requested for SLURM build jobs (`-j N`) |
| `--nproc N` | `os.cpu_count()` | Parallel build jobs in `--local` mode |
| `--deps-dir PATH` | `<repo>/source/utils` | External dependencies path (`STORM_DEPS_DIR`, `MADVORO_DEPS_DIR`; auto-overridden by root `config.json`) |
| `--madvoro-dir PATH` | `<repo>/source/3D/tessellation/voronoi` | MadVoro path for STORM (`STORM_MADVORO_DIR`; auto-overridden by root `config.json`) |
| `--madcart-dir PATH` | `<repo>/source/3D/tessellation/cartesian` | MadCart path for STORM (`STORM_MADCART_DIR`; auto-overridden by root `config.json`) |
| `--mesh-decomposer-dir PATH` | `<repo>/source/3D/tessellation/MeshDecomposer3D` | MeshDecomposer3D path (`STORM_MESH_DECOMPOSER_DIR`, `MADVORO_MESH_DECOMPOSER_DIR`; auto-overridden by root `config.json`) |

### SLURM and Concurrency Options

| Option | Default | Description |
|--------|---------|-------------|
| `--local` | Off | Run SLURM-configured builds and tests directly on the local host (sequentially) |
| `--partition PARTITION` | Cluster default | Override the SLURM partition for submitted jobs |
| `--exclude EXCLUDE` | — | Exclude SLURM nodes (comma-separated node names or ranges) |
| `--use-threads` | Off | For tests sized by `SLURM_MEM_PER_CPU`, assign each rank the idle cores left by node memory (`cores_per_node / ranks_per_node`, capped at a socket's share when ranks share sockets): sets `--cpus-per-task`, divides `--mem-per-cpu` across threads, exports `OMP_NUM_THREADS`, and sets MPI thread binding (detected from `mpirun --version` for Open MPI 4/5, Intel MPI, and MPICH). An explicit `THREADS_PER_RANK` in `REGRESSION_INFO` takes precedence |
| `--project PROJECT` | — | SLURM account / project for submitted jobs |
| `--sequential` | Off | Run tests sequentially (alias for `--no-concurrent`) |
| `--no-concurrent` | Off | Disable concurrent submission and run tests one at a time |
| `--concurrent N` | `0` (unlimited) | Maximum number of concurrent tests (`0` submits all ready jobs without a cap) |
| `--nohup` | Off | Non-interactive mode: do not cancel submitted SLURM jobs on `SIGINT`/`SIGTERM` |

### Campaign Workflow and Artifacts

| Option | Default | Description |
|--------|---------|-------------|
| `--dry-run` | Off | Print resolved configure, build, and run commands without executing or submitting jobs |
| `--recheck` | Off | Re-run validation checks against the latest saved artifact for each selected test (cannot be combined with `serial_then_mpi`, `mpi_then_serial`, or `--rerun-failed`) |
| `--rerun-failed [CAMPAIGN]` | — | Rerun non-passing or incomplete tests from the latest campaign (or an explicit campaign timestamp/path). Skips tests with `Check result: PASS`, re-includes required `DEPENDS_ON` prerequisites, and intersects with current `--mode`, `--category`, and `--test` filters |
| `--artifact-dir PATH` | `regression_results` | Override the regression artifact root directory |
| `--keep-artifacts` | Compatibility no-op | Accepted for backwards compatibility; THUNDER always retains artifacts and metadata |
| `--clean-results` | Off | Delete the configured `regression_results` directory and exit |
| `--verbose` | Off | Print full commands and subprocess output |

## Run Modes and Build Profiles

THUNDER derives the RICH build profile automatically from `--compiler`, `--build-type`, and the active phase:

- **Serial phase:** `{compiler}{build_type}` (e.g., `gnuRelease`, `intelDebug`, `gnuMixed`)
- **MPI phase:** `{compiler}{build_type}MPI` (e.g., `gnuReleaseMPI`, `intelReleaseMPI`)

| Mode | Selected Tests | Phase Order | Notes |
|------|----------------|-------------|-------|
| `serial` *(default)* | 52 serial-tagged tests | `serial` | 32 RICH, 11 STORM, 9 MadVoro |
| `mpi` | 72 MPI-tagged tests | `mpi` | 48 RICH, 13 STORM, 11 MadVoro; enables `STORM_WITH_MPI=ON` and `MADVORO_WITH_MPI=ON` |
| `all` | 108 unique tests (concurrent) / 124 runs (sequential) | `mpi`, `serial` | Concurrent mode runs all 108 unique IDs in one dashboard (dual-tagged tests run in the first phase); `--sequential`, `--local`, and `--dry-run` run each phase separately (`72 + 52 = 124`) |
| `serial_then_mpi` | 108 unique tests (concurrent) / 124 runs (sequential) | `serial`, `mpi` | Runs serial phase first, then MPI phase |
| `mpi_then_serial` | 108 unique tests (concurrent) / 124 runs (sequential) | `mpi`, `serial` | Runs MPI phase first, then serial phase |

Passing `--with-mpi` when `--mode` is left at its default (`serial`) automatically promotes `--mode` to `all`.

### Common Usage Examples

```bash
# Run all serial tests with GNU Release (default)
./regression_tests/run_all.sh --mode serial

# Run all MPI tests with Intel Release on a specific SLURM partition
./regression_tests/run_all.sh --mode mpi --compiler intel --build-type Release --partition compute

# Run all physics benchmarks (serial + MPI), excluding faulty nodes
./regression_tests/run_all.sh --mode all --category physics --exclude node01,node[05-06]

# Run MPI code-correctness tests with at most 8 concurrent jobs
./regression_tests/run_all.sh --mode mpi --category code_correctness --concurrent 8

# Run the four dual-mode individual-timestep (ITS) regression tests in MPI
./regression_tests/run_all.sh --mode mpi --compiler intel \
  --test individual_time_steps_unit \
  --test individual_hydro_multiscale \
  --test individual_self_gravity_fmm_amr \
  --test individual_radhydro_multigroup

# Run memory-bound MPI benchmarks using idle cores as OpenMP threads
./regression_tests/run_all.sh --test moving_slab --test moving_slab_mc_32 --use-threads

# Launch a long campaign detached from terminal signals
./regression_tests/run_all.sh --mode all --nohup

# Rerun only tests that failed or did not finish in the latest campaign
./regression_tests/run_all.sh --mode all --rerun-failed

# Rerun failed tests from a specific campaign timestamp
./regression_tests/run_all.sh --mode mpi --rerun-failed 20260915_143000

# Re-evaluate check functions after editing a validator script
./regression_tests/run_all.sh --test sedov_3d_mpi --recheck

# List only physics tests
./regression_tests/run_all.sh --list-tests --category physics
```

## Running Single or Selected Tests

Use `--test <id>` (repeatable) to run specific benchmarks. If you omit `--mode`, THUNDER infers `--mode all` so both serial and MPI test IDs work without extra flags:

```bash
# Serial RICH benchmark
./regression_tests/run_all.sh --test sod_1d

# MPI RICH benchmark (128 tasks) with verbose output
./regression_tests/run_all.sh --test sedov_3d_mpi --verbose

# Multiple tests in one invocation
./regression_tests/run_all.sh --test till_compton --test compton_marshak_wave

# Disambiguated namespaced IDs (RICH vs. MadVoro voronoi_volume)
./regression_tests/run_all.sh --test root/voronoi_volume --test madvoro/voronoi_volume

# DUAL_MODE STORM benchmark: run both MPI and serial variants
./regression_tests/run_all.sh --test densmore2012 --mode all

# Run a single test locally in Debug mode (e.g., on an interactive compute node)
./regression_tests/run_all.sh --test fmm_gravity_serial --build-type Debug --local --nproc 8
```

Use `./regression_tests/run_all.sh --list-tests` for the authoritative inventory; every test's details are documented in the [Test Catalog](test-catalog.md).

## Running Additional Test Suites

### Standalone VOLT Regression Suite (7 tests)

VOLT (`source/utils/VOLT/regression_tests/`) has its own THUNDER `config.json` with 7 `code_correctness` serial tests. Invoke it through the root THUNDER submodule:

```bash
# List VOLT's 7 tests
./regression_tests/THUNDER/run_all.sh \
  --thunder-config source/utils/VOLT/regression_tests/config.json --list-tests

# Run VOLT tests on host backends
./regression_tests/THUNDER/run_all.sh \
  --thunder-config source/utils/VOLT/regression_tests/config.json --mode serial

# Run VOLT tests with Kokkos device backend enabled
./regression_tests/THUNDER/run_all.sh \
  --thunder-config source/utils/VOLT/regression_tests/config.json \
  --with-kokkos --kokkos-root /path/to/kokkos --build-type Release
```

### Unit Tests under `tests/`

Build and run C++ unit tests such as the comprehensive individual-timestep suite (`tests/newtonian/three_dimensional/individual_time_steps/`) or distributed gravity streaming (`tests/newtonian/three_dimensional/distributed_gravity_streaming/`) with `build_rich.sh`:

```bash
# Serial individual-timestep unit test suite
./build_rich.sh gnuRelease --test_name=tests/newtonian/three_dimensional/individual_time_steps
./build/gnuRelease/rich_gnuRelease

# MPI individual-timestep unit test suite (requires >= 2 ranks)
./build_rich.sh gnuReleaseMPI --test_name=tests/newtonian/three_dimensional/individual_time_steps
mpirun -np 4 ./build/gnuReleaseMPI/rich_gnuReleaseMPI

# Distributed gravity streaming unit test (requires exactly 4 ranks)
./build_rich.sh gnuReleaseMPI --test_name=tests/newtonian/three_dimensional/distributed_gravity_streaming
mpirun -np 4 ./build/gnuReleaseMPI/rich_gnuReleaseMPI
```

### Standalone Harnesses under `regression_tests/cases/`

Unregistered verification and benchmark harnesses (cases without `REGRESSION_INFO`) are built directly with `build_rich.sh`:

```bash
# Bit-for-bit hydro / LinearGauss3D golden harness (record then check)
./build_rich.sh gnuReleaseMPI --test_name=regression_tests/cases/linear_gauss_golden
mpirun -np 4 ./build/gnuReleaseMPI/rich_gnuReleaseMPI write /tmp/lg_golden 1000
mpirun -np 4 ./build/gnuReleaseMPI/rich_gnuReleaseMPI check /tmp/lg_golden 1000

# Gravity FMM / quadrupole threaded benchmark & cross-rank parity harness
./build_rich.sh gnuReleaseMPI --test_name=regression_tests/cases/gravity_threads
RICH_OUTPUT_DIR=/tmp/grav_out GRAVITY_SOLVER=fmm GRAVITY_POINTS=200000 \
  mpirun -np 4 ./build/gnuReleaseMPI/rich_gnuReleaseMPI
```

### CTest and MPI RMA Communication Regressions

- **Particle MPI datatype (`regression_tests/mpi_particle_dtype/`):** In a configured MPI RICH build directory, build `rich_particle_mpi_dtype_test` and `rich_particle_mpi_dtype_extended_test` and run `ctest -R '^rich_particle_mpi_dtype' --output-on-failure`.
- **EasyRMA / STORM MPI-3 RMA (`regression_tests/mpi_rma/`):** Configure and build `regression_tests/mpi_rma` as a standalone CMake project (passing `mpicxx`/`mpicc`), then run `mpiexec -n 2 <build>/mpi_rma_agent`, `mpiexec -n 2 <build>/reallocation_cleanup`, and `python3 regression_tests/mpi_rma/run_benchmark.py`. See `regression_tests/mpi_rma/README.md` for full options.

## Interpreting Output and Exit Codes

During concurrent SLURM runs, THUNDER renders a live status dashboard showing each test's state (`WAIT_BUILD`, `BUILDING`, `WAIT_RUN`, `RUNNING`, `PASS`, `FAIL`, `BUILD_ERR`, `RUN_ERR`, `SUBMIT_ERR`, etc.). At completion, THUNDER prints a summary banner listing the total passed/failed counts and every failing test ID:

```text
════════════════════════════════════════
  All 108 tests passed.
════════════════════════════════════════
```

### Exit Codes

| Code | Meaning |
|------|---------|
| `0` | All selected tests passed (or `--list-tests` / `--clean-results` succeeded) |
| `1` | One or more selected tests failed build, execution, or validation |
| `2` | Invalid arguments, unknown test ID, missing prerequisites, or THUNDER configuration error |

## Artifact Management

Every campaign writes to `regression_results/<timestamp>/` (or the directory passed to `--artifact-dir`):

| File | Content |
|------|---------|
| `campaign_plan.json` | Schema v1 manifest of all `(mode, id)` pairs planned for the campaign (used by `--rerun-failed`) |
| `<test_id>/run_info.txt` | Metadata, requested cores/nodes/memory/partition, loaded modules (`ml`), SLURM job IDs, timestamps, exit code, and `Check result` |
| `<test_id>/build.stdout.log` | CMake configure and build stdout |
| `<test_id>/build.stderr.log` | CMake configure and build stderr |
| `<test_id>/run.stdout.log` | Simulation stdout |
| `<test_id>/run.stderr.log` | Simulation stderr |
| `<test_id>/check.stdout.log` | THUNDER check-function stdout |
| `<test_id>/check.stderr.log` | THUNDER check-function stderr |
| `<test_id>/<outputs>` | Files created or modified in the run directory during execution |

In sequential multi-phase runs (`--sequential` or `--local` with `all`, `serial_then_mpi`, or `mpi_then_serial`), per-test directories are grouped under `mpi/<test_id>/` and `serial/<test_id>/`.

Artifacts are always retained across runs. Delete all saved results with:

```bash
./regression_tests/run_all.sh --clean-results
```

## Environment Variable Overrides

Check functions in `regression_tests/lib/regression_checks.sh`, STORM, and MadVoro allow tuning pass/fail thresholds via environment variables:

| Variable | Default | Test(s) |
|----------|---------|---------|
| `SOD_MAX_DENSITY_GOF` | `2e-2` | `sod_1d` |
| `SOD_MAX_PRESSURE_GOF` | `2e-2` | `sod_1d` |
| `SEDOV_MAX_DENSITY_REL_L1` | `0.50` | `sedov_3d_mpi` |
| `SEDOV_MAX_PRESSURE_REL_L1` | `0.30` | `sedov_3d_mpi` |
| `SEDOV_MAX_VELOCITY_REL_L1` | `0.60` | `sedov_3d_mpi` |
| `TILL_MAX_TEMP_REL_DIFF` | `1e-2` | `till_compton` |
| `TILL_MAX_ENERGY_REL_ERR` | `1e-8` | `till_compton` |
| `AMR_RANDOM_MAX_DRIFT_SERIAL` | `1e-8` | `amr_random` (serial) |
| `AMR_RANDOM_MAX_DRIFT_MPI` | `1e-6` | `amr_random` (MPI) |
| `AMR_DISTRIBUTED_CLIP_THRESHOLD` | `1e-6` | `amr_distributed_clip` |
| `VORONOI_VOLUME_MAX_REL_ERROR` | `1e-10` | `root/voronoi_volume`, `madvoro/voronoi_volume`, `voronoi_volume_periodic`, `voronoi_mock_mesh_periodic` |
| `SUPPRESSED_EXCHANGE_MAX_VOLUME_REL_ERROR` | `1e-8` | `suppressed_exchange_ghosts` |
| `LANE_GRAVITY_MAX_METRIC` | `4e-2` | `lane_self_gravity` (also fallback for `lane_self_gravity_fmm`) |
| `LANE_GRAVITY_FMM_MAX_METRIC` | `${LANE_GRAVITY_MAX_METRIC:-4e-2}` | `lane_self_gravity_fmm` |
| `MACH2_MAX_DENSITY_REL_L1` | `0.025` | `mach2_diffusion`, `mach2_multigroup` |
| `MACH2_MAX_TEMPERATURE_REL_L1` | `0.025` | `mach2_diffusion`, `mach2_multigroup` |
| `MARSHAK_MAX_TGAS_REL_L1` | `1e-2` | `marshak_wave_1_diffusion` .. `marshak_wave_4_diffusion` |
| `MARSHAK_MAX_TRAD_REL_L1` | `1e-2` | `marshak_wave_1_diffusion` .. `marshak_wave_4_diffusion` |
| `GRESHO_EULER_MAX_L1` | `0.1` | `gresho_euler` |
| `GRESHO_LAGRANGIAN_MAX_L1` | `0.05` | `gresho_lagrangian` |
| `YEE_VORTEX_MAX_DENSITY_L1` | `0.05` | `yee_vortex_64`, `yee_vortex_128` |
| `RT_MAX_GROWTH_RATE_REL_ERROR` | `0.25` | `rayleigh_taylor_mpi` |
| `COLLAPSE_MAX_DENSITY_SCATTER` | `1e-4` | `spherical_collapse` |
| `COLLAPSE_MAX_VELOCITY_SCATTER` | `1e-4` | `spherical_collapse` |
| `COLLAPSE_MAX_TANGENTIAL_VELOCITY_RMS` | `1e-4` | `spherical_collapse` |
| `CART_GAUSS_LINEAR_MAX_SCALAR_REL` | `1e-6` | `cartesian_gauss_linear` |
| `CART_GAUSS_LINEAR_MAX_VEL_REL` | `0.1` | `cartesian_gauss_linear` |
| `CART_GAUSS_LINEAR_MAX_SPH_VEL_REL` | `0.5` | `cartesian_gauss_linear` |
| `GAUSS_LINEAR_MAX_SCALAR_REL` | `1e-8` | `spherical_gauss_linear` |
| `GAUSS_LINEAR_MAX_VEL_REL` | `0.1` | `spherical_gauss_linear` |
| `SPH_TANGENTIAL_MAX_ABS` | `1e-8` | `spherical_gauss_tangential` |
| `RADIATION_PRESSURE_GRADIENT_3D_MAX_ABS` | `1e-10` | `radiation_pressure_gradient_3d` |
| `DDMC_MPI_MAX_WEIGHT_REL_ERROR` | `1e-10` | `ddmc_mpi_zero_cell` |
| `DDMC_MPI_MAX_RECIPROCITY_ERROR` | `1e-10` | `ddmc_mpi_zero_cell` |
| `DDMC_MPI_MAX_CROSS_RANK_RECIPROCITY_ERROR` | `1e-12` | `ddmc_mpi_zero_cell` |
| `DDMC_MPI_MAX_RATE_CONDUCTANCE_ERROR` | `1e-12` | `ddmc_mpi_zero_cell` |
| `MOVING_SLAB_MC_32_MAX_FERROR` | `0.30` | `moving_slab_mc_32` (STORM) |
| `CROOKED_PIPE_MAX_RMSE_KEV` | `0.05` | `crooked_pipe` (STORM) |
| `CROOKED_PIPE_MAX_ERROR_KEV` | `0.10` | `crooked_pipe` (STORM) |
| `CROOKED_PIPE_MAX_ARRIVAL_LOG10_ERROR` | `0.30` | `crooked_pipe` (STORM) |

Example:

```bash
SEDOV_MAX_DENSITY_REL_L1=0.25 ./regression_tests/run_all.sh --test sedov_3d_mpi --recheck
```

## Plotting Results and Generating Reports

After running physics tests, generate comparison figures and PDF reports (requires `numpy`, `matplotlib`, and `scipy` for plots, plus `pdflatex` for PDF compilation):

```bash
# Plot supported physics benchmarks from the latest campaign
python3 regression_tests/plot_results.py

# Plot all supported benchmarks (21 curated physics cases) into a custom directory
python3 regression_tests/plot_results.py --all --output-dir regression_tests/plots

# Plot specific tests from a chosen results directory
python3 regression_tests/plot_results.py \
  --results-dir regression_results/20260915_143000 \
  --test sod_1d --test sedov_3d_mpi

# Generate the full LaTeX/PDF regression report (add --no-plots or --no-compile as needed)
python3 regression_tests/generate_test_report.py

# Generate the V&V LaTeX/PDF report
python3 regression_tests/generate_vv_report.py
```

## Troubleshooting

### Build Failures

Check `build.stderr.log` and `run_info.txt` inside the test's artifact directory:

```bash
cat regression_results/<timestamp>/<test_id>/build.stderr.log
cat regression_results/<timestamp>/<test_id>/run_info.txt
```

Verify that the compiler, MPI, Boost, HDF5, and VTK modules loaded in your environment match `--compiler` (`gnu` or `intel`), and check `--dry-run` to inspect the exact CMake invocation.

### Run Failures

Inspect simulation logs and recorded exit code:

```bash
cat regression_results/<timestamp>/<test_id>/run.stderr.log
cat regression_results/<timestamp>/<test_id>/run.stdout.log
```

### Check Failures

THUNDER records check output in `check.stdout.log` and `check.stderr.log` inside the test's artifact directory, and Python validators also write `<name>_check.stdout.log` / `<name>_check.stderr.log` there. Once fixed, use `--recheck` to validate without rebuilding or re-running the simulation:

```bash
./regression_tests/run_all.sh --test <test_id> --recheck
```

### SLURM Scheduling Issues

- Check available partitions and node limits on your cluster with `sinfo`, then pass `--partition <name>`, `--project <account>`, and/or `--exclude <nodes>` as needed.
- For memory-heavy tests sized via `SLURM_MEM_PER_CPU` (such as `moving_slab` and `moving_slab_mc_32`), THUNDER verifies that node memory in the selected partition fits the requested memory per task; pass `--partition <high_mem_partition>` if the default partition has smaller nodes, and optionally `--use-threads` to put the remaining cores on each node to work as OpenMP threads.
- If running interactively on a workstation or inside an existing allocation (`salloc` / `srun`), pass `--local --nproc <N>`.
- Ensure your MPI implementation (`mpirun` / `mpicxx`) is loaded and matches `--compiler` before launching `run_all.sh`.
