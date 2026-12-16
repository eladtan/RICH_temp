# Running Simulations

This guide covers how to run RICH simulations in serial, OpenMP CPU-threaded, GPU-offloaded, and MPI/SLURM modes, along with the runtime environment variables and job-planning tools.

## Overview

Each RICH simulation is defined by a `main.cpp` (or `test.cpp`) file in a run directory (under `runs/` or a repo-relative path). `build_rich.sh` compiles it together with the RICH core and submodules into a single executable.

## Serial Execution

### Build

```bash
./build_rich.sh gnuRelease --test_name=sedov_3d
```

### Run

Navigate to the run directory and execute the binary:

```bash
cd runs/sedov_3d
../../build/gnuRelease/rich
```

Output files (e.g., `sedov_profile.txt` for `runs/sedov_3d`, or HDF5 snapshots/checkpoints for custom drivers) are written to the current working directory.

### With Debug Configuration

```bash
./build_rich.sh gnuDebug --test_name=sedov_3d
cd runs/sedov_3d
../../build/gnuDebug/rich
```

## CPU Threading and GPU Offload (VOLT)

RICH uses [VOLT](../source/utils/VOLT/README.md) (`source/utils/VOLT`) to dispatch loops serially, across OpenMP host threads, or onto a GPU (CUDA or HIP through Kokkos when built with `--with-gpu`).

### Configuring Features with `VOLT_CONFIG`

Point `VOLT_CONFIG` at a plain-text file with one line per feature (`feature backend threads gpus`):

```text
# feature                    backend  threads  gpus
default                      openmp   8        0
rich.hydro                   openmp   8        0
rich.gravity                 openmp   8        0
madvoro.build                openmp   8        0
# Subdomains build geometry serially on host threads; keep subdomains serial
# when offloading madvoro.geometry to the GPU (or set subdomains openmp and
# omit GPU geometry).
madvoro.build.subdomains     serial   1        0
madvoro.geometry             gpu      0        1
storm.transport              gpu      0        1
```

Key rules:
- `backend` is `serial`, `openmp`, or `gpu` (`device` is accepted as an alias for `gpu`).
- Feature names form a dot-separated hierarchy: any feature omitted from the file inherits from its nearest configured parent (`rich.hydro.fluxes` → `rich.hydro` → `rich` → `default`).
- Main feature trees in RICH:
  - `rich.hydro` (`.motion`, `.timestep`, `.slopes`, `.fluxes`, `.update`, `.sources`, `.exchange`)
  - `rich.gravity` (`.tree`, `.walk`, `.fmm`)
  - `madvoro.build` (`.points`, `.ghosts`, `.subdomains`, `.cells`, `.clipping`)
  - `madvoro.geometry` (`.circumcenters`, `.faces`, `.moments`)
  - `storm.transport` (`.remap`, `.sources`, `.comb`, `.staging`)
- Without `VOLT_CONFIG`, VOLT defaults to OpenMP with `OMP_NUM_THREADS` threads (1 thread when `OMP_NUM_THREADS` is unset, avoiding oversubscription under MPI).
- If a feature is configured for `gpu` in a CPU-only build (compiled without `--with-gpu`), VOLT falls back to host OpenMP threads.
- Set `VOLT_TRACE=1` to print every host↔device transfer on stderr.
- On multi-GPU nodes, bind each MPI rank to its assigned GPU(s) via `CUDA_VISIBLE_DEVICES` (NVIDIA) or `ROCR_VISIBLE_DEVICES` (AMD) — see `submit/bind_gpus.sh` or the job planners below.

## MPI Execution

### Prerequisites

Load an MPI module matching the compiler family you used to build RICH (GNU or Intel):

```bash
# Example (adapt module name to your site)
ml openmpi/4.1.6/gcc/12.3.0
```

### Build

Use an MPI-enabled configuration (any config name containing `MPI`):

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

Add `--with-gpu` (with `Kokkos_ROOT` exported) when targeting GPU offload.

### Run via SLURM

On HPC clusters, submit MPI jobs through SLURM rather than running `mpirun` on a login node:

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=4 \
  --wrap "mpirun -np 4 ../../build/gnuReleaseMPI/rich"
```

Key SLURM flags:

| Flag | Purpose |
|------|---------|
| `--partition=<partition>` | Target SLURM partition (site-specific) |
| `--exclusive` | Dedicate whole nodes to avoid interference from other jobs |
| `--ntasks=<N>` | Number of MPI ranks (match `-np` if using `mpirun`) |
| `--cpus-per-task=<C>` | Cores per MPI rank (for OpenMP threading / VOLT host pools) |
| `--wait` | Block until the job finishes |
| `--output=<file>` | Redirect stdout to file |
| `--error=<file>` | Redirect stderr to file |

### Example SLURM Submission Script

```bash
#!/bin/bash
#SBATCH --job-name=sedov3d
#SBATCH --partition=<partition>
#SBATCH --exclusive
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=4
#SBATCH --output=output_%j
#SBATCH --error=error_%j

# Load required modules (site-specific)
ml restore rich

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export VOLT_CONFIG=/path/to/volt.conf

mpirun -np "${SLURM_NTASKS}" /path/to/RICH/build/gnuReleaseMPI/rich
```

Submit with:

```bash
sbatch submit.sh
```

### Interactive & CLI SLURM Job Planners (`rich-runner` and `rich-submit`)

RICH ships two Python standard-library tools that generate checked SLURM scripts, `VOLT_CONFIG` files, and per-rank GPU binding wrappers:

- **[`runner/rich-runner`](../runner/README.md)** (Python 3.8+): Scans VOLT features directly from `source/` and `runs/`, validates partitions, accounts/QOS limits, Lmod module collections, MPI compatibility, NUMA/socket core placement, and GPU layouts. Supports both a web GUI (`runner/rich-runner gui`) and a scriptable CLI (`tests`, `features`, `partitions`, `modules`, `check`, `submit`, `jobs`, `output`, `cancel`).
- **[`submit/rich-submit`](../submit/README.md)** (Python 3.7+): Manifest-driven web GUI, CLI, and Python API (`submit/features/*.json`) with `submit/bind_gpus.sh` for locality-aware per-rank GPU assignment.

### MPI Transport Tuning

On InfiniBand clusters using OpenMPI + UCX, transport hints can improve performance:

```bash
export UCX_TLS=ib
export UCX_IB_REG_METHODS=rcache
export UCX_IB_RCACHE_MAX_REGIONS=1000
mpirun -x UCX_TLS=ib -mca btl ^openib -np 128 ./rich
```

## Run Directory Structure

The public repository tracks only `runs/sedov_3d/main.cpp`; other directories under `runs/` are local and ignored by Git.

A typical run directory contains:

```text
runs/my_simulation/
├── main.cpp          # Simulation entry point (or test.cpp)
├── submit.sh         # Optional SLURM submission script
└── (output files generated at runtime)
```

Depending on the driver, runtime outputs include text profiles (e.g., `sedov_profile.txt`), HDF5 snapshots/checkpoints (`WriteSnapshot3D` / `WriteSimulation`), and VTK `.vtu`/`.pvtu` files. See [Output and Visualization](user-guide/output-and-visualization.md).

## Runtime Environment Variables

### Execution, Threading, and GPU

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `VOLT_CONFIG` | Path (unset) | VOLT feature execution file (`feature backend threads gpus`) |
| `VOLT_TRACE` | `1` (off) | Print every VOLT host↔device copy to stderr |
| `OMP_NUM_THREADS` | Integer (`1` in VOLT if unset) | Default OpenMP thread count when not overridden per feature |
| `OMP_PROC_BIND` / `OMP_PLACES` | e.g. `close` / `cores` | Pin OpenMP threads to cores for NUMA locality |

### Radiation and Compton Scattering

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `STORM_COMPTON_TABLE_MODE` | `auto` (default) \| `collapse` \| `build` | Select whether MACE Compton tables collapse from the master HDF5 table (`auto` falls back to building if incompatible; `collapse` requires HDF5 collapse; `build` forces fresh/cached `.tbl` build) |
| `STORM_COMPTON_MASTER_TABLE` | HDF5 file path | Override path to the master Compton HDF5 table (defaults to shipped `data/compton/mace_compton_master_128g_64T_12a.h5`) |
| `STORM_COMPTON_TABLE_DIR` | Directory path (unset) | Cache/lookup directory for freshly built MACE `.tbl` Compton tables (used in `build` mode or `auto` fallback; defaults to working directory) |
| `RICH_RADIATION_MOMENTUM_POSITIVITY` | `0` or `1` (default `0`) | Positivity-preserving, energy-conserving grey diffusion velocity coupling (collective across MPI ranks) |
| `RICH_MG_INDIVIDUAL_PASSIVE_POLICY` | `dirichlet` \| `legacy` \| `shadow` (default `dirichlet`) | Active/passive diffusion boundary policy in individual-timestep mode (collective) |
| `RICH_QUIET` | Set (unset) | Suppresses rank-0 CMMC initialization/progress messages |

### Individual Timesteps and Adaptive Mode

Variables below are agreed collectively across MPI ranks at first use (mismatches throw):

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `RICH_INDIVIDUAL_ADAPTIVE_MODE` | `0` \| `1` (unset) | Overrides `Simulation::SetAdaptiveIntegrationMode` |
| `RICH_INDIVIDUAL_MAX_BIN_SPREAD` | Integer in `[-1, 64]` (default `2`) | Caps any cell bin at `initial_bin + K` (`-1` disables cap) |
| `RICH_INDIVIDUAL_MASS_LOSS_FRACTION` | Fraction in `(0, 1]` (default `0.25`) | Mass-loss timestep guard fraction |
| `RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION` | Fraction in `(0, 1]` (default `0.5`) | Thermal-loss timestep guard fraction |
| `RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION` | Fraction in `(0, 1]` (default `0.25`) | Conserved-change passive wake threshold |
| `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION` | Fraction in `[0, 1]` (default `0.25`) | Neighboring-generator closing-drift limit (`0` disables) |
| `RICH_VERIFY_PARTIAL_BUILD` | Boolean (off) | Parity-check partial Voronoi meshes against full builds |
| `RICH_INDIVIDUAL_STATE_HASH` | Boolean (off) | Print conserved totals and active-ID hash after each event |
| `RICH_INDIVIDUAL_PERF_TRACE` | Boolean (off) | Print phase timings for hydro, gravity, and radiation |

### Gravity / FMM

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `RICH_FMM_TRACE` | `0` \| `1` (off) | Enable per-solve serial/MPI FMM trace logging |
| `RICH_FMM_GRAVITY_RESPLIT` | `0` \| `1` (option default) | Override MPI FMM gravity-owner redistribution |
| `RICH_FMM_STRUCTURAL_INTERVAL` | Unsigned int (option default) | Override MPI FMM structural rebuild window |
| `RICH_FMM_DIRECT_ERROR_SAMPLES` | Unsigned int (`0`) | Direct-sum accuracy sample count in MPI FMM |
| `RICH_FMM_DIRECT_ERROR_EVERY` | Unsigned int (`0`) | Solve cadence for MPI FMM direct-sum checks |
| `RICH_GRAVITY_STREAM_REMOTE_PAYLOAD` | Boolean (off) | Stream remote payloads in `DistributedGravityCalculator` |

### Logging and Diagnostics

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `RICH_RUNTIME_LOG` | `summary` \| `detailed` (default `summary`) | Runtime logging verbosity (detailed also enables perf traces) |
| `RICH_RUNTIME_COLOR` | `auto` \| `always` \| `never` (default `auto`) | Control ANSI color in runtime logs (also respects `NO_COLOR`) |
| `RICH_SYMBOLIZE_STACK` | `0` to disable (default on) | Disable `addr2line` stack symbolization in `UniversalError` reports |
| `MADVORO_LB_TIMING` / `MADVORO_GHOST_TIMING` / `MADVORO_CLIP_TIMING` | Set (unset) | Print MadVoro load-balance, ghost-exchange, or clipping-builder timings (`MADVORO_CLIP_TIMING=2` prints every update) |

*(Note: `RICH_MPI` is a compile-time preprocessor macro defined by CMake for MPI configurations, not a runtime environment variable.)*

## Restart Capability

RICH supports restarting simulations from HDF5 checkpoints (`WriteSimulation` / `ReadSimulation`, including individual-timestep scheduler state) or snapshots (`WriteSnapshot3D` / `ReadSnapshot3D`). See [Output and Visualization](user-guide/output-and-visualization.md) and [Simulation Setup](user-guide/simulation-setup.md) for the APIs.

## Monitoring a Running Simulation

```bash
# Check SLURM job status
squeue -u "$USER"

# Watch output in real time
tail -f output_<job_id>

# Cancel a job
scancel <job_id>
```

## Isolated Build Directories

Use `--build-subdir` to keep multiple configurations or executables side by side without invalidating each other:

```bash
./build_rich.sh gnuRelease --test_name=sedov_3d --build-subdir=sedov-serial
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --build-subdir=sedov-mpi
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=sedov-gpu
```

## Performance Tips

1. **Use Release configs** for production runs (`gnuReleaseMPI`, `intelReleaseMPI`) and compare GNU vs Intel on your target hardware.
2. **Match OpenMP threads to NUMA sockets:** keep each MPI rank's threads within a single socket (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) and validate placement with `runner/rich-runner check`.
3. **Use VOLT selectively:** offload heavy per-cell/per-face stages (`rich.hydro.*`, `madvoro.geometry`, `storm.transport`) to OpenMP or GPU while keeping small or irregular phases on the backend that benchmarks fastest. Note that when `madvoro.build.subdomains` runs on OpenMP threads, each subdomain builds its geometry serially on its thread.
4. **Consider individual timesteps** for multi-scale 3D hydro + gravity + diffusion problems with wide dynamic range in cell timesteps ([Individual Timesteps](user-guide/individual-timesteps.md)).
5. **Use node-exclusive SLURM jobs** (`--exclusive`) to avoid cross-job interference on shared nodes.
6. **Balance mesh regularization:** `RoundCells3D` improves Voronoi cell quality and reduces extreme timesteps, at modest extra cost per step.
