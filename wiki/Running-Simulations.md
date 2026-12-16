# Running Simulations

This guide covers running RICH simulations in serial, MPI, multi-threaded OpenMP, and GPU-offloaded modes, both directly and through SLURM or RICH's job-submission tools.

## Overview

Each RICH simulation is defined by a `main.cpp` (or `test.cpp`) file under `runs/<name>/` (or any repo-relative directory passed to `--test_name`). The public repository tracks `runs/sedov_3d/main.cpp`; local run directories under `runs/` are ignored by Git.

## Serial Execution

```bash
# Build
./build_rich.sh gnuRelease --test_name=sedov_3d

# Run from the run directory
cd runs/sedov_3d
../../build/gnuRelease/rich
```

Output files (e.g., `sedov_profile.txt`, HDF5 snapshots, or restart files depending on the driver) are written to the current working directory.

For debugging, build with `gnuDebug` (and optionally `--with_asan`):

```bash
./build_rich.sh gnuDebug --test_name=sedov_3d --build-subdir=sedov-debug
cd runs/sedov_3d
../../build/gnuDebug/sedov-debug/rich
```

## MPI Execution

Build with any configuration containing `MPI` (`gnuReleaseMPI`, `intelReleaseMPI`, `gnuDebugMPI`, etc.):

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

### Launching via SLURM

On HPC clusters, submit MPI jobs through SLURM rather than running `mpirun` on a login node:

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=128 \
  --wrap "mpirun -np 128 ../../build/gnuReleaseMPI/rich"
```

Example batch script (`submit.sh`):

```bash
#!/bin/bash
#SBATCH --job-name=sedov3d
#SBATCH --partition=<partition>
#SBATCH --exclusive
#SBATCH --ntasks=128
#SBATCH --output=output_%j
#SBATCH --error=error_%j

ml restore rich   # load your site's compiler/MPI/HDF5/VTK modules

mpirun -np 128 /path/to/RICH/build/gnuReleaseMPI/rich
```

Submit and monitor with:

```bash
sbatch submit.sh
squeue -u "$USER"
tail -f output_<job_id>
scancel <job_id>
```

### MPI Transport Tuning

On InfiniBand / UCX clusters, explicit UCX settings can improve communication stability and performance:

```bash
export UCX_TLS=ib
export UCX_IB_REG_METHODS=rcache
export UCX_IB_RCACHE_MAX_REGIONS=1000
mpirun -x UCX_TLS=ib -mca btl ^openib -np 128 ./rich
```

## Hybrid OpenMP Threading and GPU Offloading (VOLT)

RICH uses **VOLT** (`source/utils/VOLT`) to run loops serially, on OpenMP host threads, or on GPUs (via Kokkos when built with `--with-gpu`) with per-feature runtime control:

1. **Set `OMP_NUM_THREADS`** to the maximum OpenMP threads per MPI rank (and match `--cpus-per-task` in SLURM so ranks do not oversubscribe cores or straddle NUMA sockets).
2. **Export `VOLT_CONFIG=/path/to/volt.conf`** to assign each feature (`rich.hydro`, `rich.gravity`, `madvoro.build`, `madvoro.geometry`, `storm.transport`, etc.) to `serial`, `openmp`, or `gpu` (`device` is an alias for `gpu`):

```text
# feature                 backend  threads  gpus
default                   openmp   8        0
rich.hydro                openmp   8        0
rich.gravity              openmp   8        0
madvoro.build.subdomains  openmp   8        0
storm.transport           gpu      0        1
```

3. **Bind GPUs per rank** in multi-rank GPU jobs using `submit/bind_gpus.sh` (or via `rich-runner` / `rich-submit`).

See [GPU and Threading](GPU-and-Threading) for the full feature hierarchy, build details, and GPU fallback rules.

## Automated Job Planning and Submission

Instead of hand-writing SLURM scripts, `VOLT_CONFIG` files, and GPU bindings, RICH provides two Python standard-library tools:

### `runner/rich-runner`

Scans the source tree for VOLT features and `ArgumentParser`/`EnvironmentParser` options, checks SLURM node topology (sockets, NUMA, memory, QOS, Lmod modules, MPI launcher matching), and generates `run.sbatch`, `build.sbatch`, `volt.conf`, and `bind_gpus.sh`:

```bash
# Web GUI (forwards over SSH tunnel on loopback with a random token)
runner/rich-runner gui

# CLI workflow
runner/rich-runner tests
runner/rich-runner partitions
runner/rich-runner check --test sedov_3d --nodes 1 --cpus-per-task 8 \
    --feature default=openmp:8
runner/rich-runner submit job.json --dry-run
```

See `runner/README.md` for all CLI subcommands and JSON spec fields.

### `submit/rich-submit`

Manifest-based planner (`submit/features/*.json`) with web UI, CLI, and Python API (`richsubmit`) for configuring partitions, tasks, GPUs, and per-feature VOLT backends:

```bash
# Web UI
submit/rich-submit

# CLI workflow
submit/rich-submit partitions
submit/rich-submit benchmarks
submit/rich-submit features --check
submit/rich-submit submit --dry-run spec.json
```

See `submit/README.md` for full CLI and Python API documentation.

## Runtime Environment Variables

Key runtime environment variables recognized by RICH and its submodules:

| Variable | Values / Default | Purpose |
|----------|------------------|---------|
| `VOLT_CONFIG` | Path to config file | Per-feature execution backend (`serial`, `openmp`, `gpu`), threads, and GPUs |
| `OMP_NUM_THREADS` | Integer (default `1` if unset) | Host OpenMP thread pool size per rank |
| `VOLT_TRACE` | `1` | Print every host/GPU memory transfer in VOLT |
| `RICH_RUNTIME_LOG` | `summary` (default) \| `detailed` | Structured `RICH_STEP`/`RICH_RETRY`/`RICH_AMR` stdout verbosity |
| `RICH_RUNTIME_COLOR` | `auto` (default) \| `always` \| `never` | Terminal coloring for runtime logs (respects `NO_COLOR`) |
| `RICH_SYMBOLIZE_STACK` | `0` to disable (default on) | Disable `addr2line` stack symbolization in `UniversalError` reports |
| `MADVORO_LB_TIMING` / `MADVORO_GHOST_TIMING` / `MADVORO_CLIP_TIMING` | Set (unset) | Print MadVoro load-balance, ghost-exchange, or clipping-builder timings (`=2` for every clip update) |
| `STORM_COMPTON_TABLE_MODE` | `auto` (default) \| `collapse` \| `build` | MACE Compton table strategy (`auto` collapses from shipped master HDF5 and falls back to build; `collapse` requires HDF5; `build` forces fresh/cached `.tbl`) |
| `STORM_COMPTON_MASTER_TABLE` | HDF5 file path | Override path to master Compton HDF5 table (default: `data/compton/mace_compton_master_128g_64T_12a.h5`) |
| `STORM_COMPTON_TABLE_DIR` | Directory path | Cache directory for freshly built MACE `.tbl` Compton tables (defaults to working directory) |
| `RICH_INDIVIDUAL_*` | See [Individual Timesteps](Individual-Timesteps) | Adaptive mode, max bin spread, conserved/drift guards, partial-build verification, perf tracing |
| `RICH_FMM_*` | See [FMM Gravity](FMM-Gravity) | FMM tracing, gravity resplit, structural rebuild interval, direct-error sampling |
| `RICH_GRAVITY_STREAM_REMOTE_PAYLOAD` | Boolean | Stream remote payload in `DistributedGravityCalculator` |

## Run Directory Structure and Isolated Builds

A typical local run directory under `runs/<my_simulation>/` contains:

```text
runs/<my_simulation>/
├── main.cpp          # Simulation driver (or test.cpp)
├── submit.sh         # Optional SLURM submission script
└── (runtime outputs: snapshots, profiles, restart files)
```

Use `--build-subdir` when maintaining multiple builds (e.g., serial, MPI, GPU, or different `--energy_groups_num`) side by side:

```bash
./build_rich.sh gnuRelease --test_name=sedov_3d --build-subdir=sedov-serial
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --build-subdir=sedov-mpi
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=sedov-gpu
```

## Restart Capability

Simulations that checkpoint periodically write HDF5 checkpoints (`WriteSimulation` / `ReadSimulation`, including `/individual_time_steps` scheduler state) or snapshots (`WriteSnapshot3D` / `ReadSnapshot3D`). See [Simulation Setup](Simulation-Setup), [Output and Visualization](Output-and-Visualization), and [Individual Timesteps](Individual-Timesteps).

## Performance Tips

1. **Use Release configs** (`gnuReleaseMPI`, `intelReleaseMPI`) for production runs; benchmark GNU vs. Intel on your target workload.
2. **Match MPI ranks and OpenMP threads to sockets:** Keep each rank's threads within a single NUMA socket (`runner/rich-runner check` warns if threads span sockets).
3. **Use `--exclusive`** on SLURM allocations to avoid node contention and jitter.
4. **Enable individual timesteps** (or `SetAdaptiveIntegrationMode`) for multi-scale hydro/gravity/diffusion runs with wide CFL spreads.
5. **Tune `RoundCells3D`** and load-balancing intervals (`PresetLoadBalance`, `setForceRebalanceSteps`) to balance mesh quality against rebuild cost.

## See Also

- [Build System](Build-System) -- Build configurations and flags
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos execution details
- [Individual Timesteps](Individual-Timesteps) -- Individual-timestep runtime controls
- [Troubleshooting](Troubleshooting) -- Diagnosing runtime and MPI issues
