# runner: configure, check and submit RICH runs

`runner/rich-runner` turns "which run, how to build it, how many nodes and ranks, which MPI, and where each VOLT
feature runs" into checked SLURM jobs. It provides a web GUI, a command line, and a Python API over the same library
(Python 3.8+, standard library only), and reuses THUNDER's SLURM helpers (`regression_tests/THUNDER/thunder.py`).

*(See also [`submit/rich-submit`](../submit/README.md) for the manifest-driven feature submitter, and
[`source/utils/VOLT/README.md`](../source/utils/VOLT/README.md) for VOLT execution semantics.)*

## GUI

```bash
runner/rich-runner gui
```

It prints a link with a random token and listens on the login node's loopback (`127.0.0.1:8766` by default; customize
with `--port`, `--host`, or `--no-token`). From your local machine:

```bash
ssh -N -L 8766:127.0.0.1:8766 <user>@<login-node>
```

then open the printed link. VS Code remote sessions forward the port automatically.

The page has five sections and a live check panel:

1. **Test and build**: a runnable directory under `runs/` (public `master` tracks `runs/sedov_3d`; any local run
   directories you place under `runs/` are also discovered); compile it with `build_rich.sh` (in a separate build job
   that the run waits for, or inside the run job), or run an existing executable. Every argument the test declares with
   `ArgumentParser` (`addOption`, `addFlag`, `addPositional`) gets a field with its type, help, choices, and default
   (parsed from source, including struct-member defaults such as `struct Options { int n = 32; }`); values are checked
   against the type and choices. Additional arguments go in "More arguments". The build job's time limit defaults to
   10 minutes. **Mail**: whether, to what address (suggested: git `user.email`), and when (`BEGIN`, `END`, `FAIL`,
   `TIME_LIMIT_80`, etc.); `FAIL` also mails when the build job fails.
2. **Resources**: the partition (nodes, cores, sockets, memory, and GPUs per node, queried from SLURM), nodes, ranks,
   ranks per node (auto: node cores divided by cores per rank), cores per rank (default 1), GPUs per rank, memory per
   rank (GB or MB), and the time limit (none by default: the partition's limit). Account and QOS are queried via
   `sacctmgr` together with QOS limits; exceeding them is flagged as an error. "Only nodes with the feature" lists
   distinguishing SLURM node features (`--constraint`); **Choose…** opens a node picker grouped by feature and colored
   by state for `--nodelist` and `--exclude`. A diagram shows each node's core (and GPU) assignment per rank, flagging
   ranks whose threads span NUMA sockets. In heterogeneous partitions, the job is planned for the smallest node type it
   fits (preferring one without GPU sharing when available). Ranks may share GPUs (`ranks * gpus_per_rank` above a
   node's GPUs): that emits a warning and the generated `bind_gpus.sh` distributes allocated GPUs round-robin.
3. **Modules and MPI**: one of your saved Lmod collections (`module savelist`), plus extra modules to load after it
   (searched from `module avail`; a module of the same family replaces the collection's version). Saved collections are
   read from `~/.lmod.d/<name>` to resolve the exact versions `module restore` loads; missing modules are flagged as an
   error. The active MPI is the last MPI module loaded; a launcher (`mpirun`, `srun`, or a path) is required only for
   MPI builds (serial configs such as `gnuRelease` or binaries without `libmpi` run directly on one rank).
4. **VOLT features**: the feature hierarchy scanned live from the repository sources (see below). Each row can be set
   to `⬑` (inherit), `serial`, `openmp` (with thread count), or `gpu` (with GPUs per rank); the Effective column shows
   the resolved backend and where it was inherited from. On GPU-less partitions, GPU controls are hidden unless a loaded
   setup already requests GPUs (so the error can be fixed).
5. **Environment**: variables declared by the run with `EnvironmentParser` (`source/utils/arguments/EnvironmentParser.hpp`)
   appear automatically.

The right column shows errors (blocking submission), warnings (suboptimal choices requiring confirmation), notes, and
the generated `run.sbatch`, `build.sbatch`, `volt.conf`, and `bind_gpus.sh`. **Check with SLURM** runs
`sbatch --test-only`. **My jobs** lists submitted jobs, their SLURM state, and outputs. **Save setup** stores setups in
`runner/specs/`; `?spec=<name>` in the URL opens a saved setup.

**Restart** reloads the runner process with its current code on the same port and token while preserving page state.
(Browser reload alone suffices for `gui/index.html` edits; VOLT features and run arguments are re-scanned from source
on every check.)

## Command line (and automation)

Global options: `--site <name>` (override site preset) and `--jobs-dir <dir>` (default `runner/jobs`). Every query and
check/submit command accepts `--json`.

```bash
runner/rich-runner tests                               # runnable directories under runs/ (includes sedov_3d)
runner/rich-runner test sedov_3d                       # run arguments and required environment variables
runner/rich-runner features --test sedov_3d --locations
runner/rich-runner build-flags                         # flags supported by build_rich.sh
runner/rich-runner partitions                          # SLURM partitions, node types, features, accounts, QOS
runner/rich-runner modules --search openmpi            # Lmod collections and matching modules
runner/rich-runner modules --collection rich           # modules restored by a saved collection
runner/rich-runner check --test sedov_3d --nodes 2 --cpus-per-task 8 \
    --feature default=openmp:8 --feature rich.hydro=serial --feature storm=gpu
runner/rich-runner check --test my_run --arg n=48 --arg octant=true \
    --env RICH_OUTPUT_DIR='{job_dir}/output' --constraint <feature> --exclude '<nodes>' --time 12:00:00 --mail
runner/rich-runner check job.json --set slurm.time=04:00:00 --script run   # run | build | volt | all
runner/rich-runner submit job.json --dry-run           # sbatch --test-only
runner/rich-runner submit job.json --yes               # --yes accepts warnings
runner/rich-runner init --test sedov_3d > job.json     # starter spec to edit
runner/rich-runner jobs ; runner/rich-runner output <job> ; runner/rich-runner cancel <job>
```

*(Note: Public `master` tracks only `runs/sedov_3d/main.cpp`. The `--arg` / `--env` example with `my_run` illustrates
options for local runs that use `ArgumentParser` and `EnvironmentParser`.)*

Exit codes: `0` ok, `1` errors (or failed submission), `3` warnings not accepted (add `--yes`). `--set KEY=VALUE` sets
any spec field (`slurm.nodes=2`, `build.mode=executable`, `env.X=1`, `modules+=hdf5`, `feature.rich=threads:4`).

`RICH_RUNNER_PYTHON` selects a Python 3.8+ interpreter explicitly; otherwise `runner/rich-runner` checks `PATH` and
falls back to loading Lmod modules from `RICH_RUNNER_PYTHON_MODULES`.

A job spec is plain JSON (`runner/rich-runner init`); every field has a default:

```json
{
  "test": "sedov_3d", "arguments": {}, "args": "",
  "build": {"mode": "compile", "config": "gnuReleaseMPI", "flags": ["--timing"], "where": "separate"},
  "slurm": {"partition": "<partition>", "nodes": 2, "ntasks_per_node": 2, "cpus_per_task": 8, "time": "12:00:00"},
  "module_collection": "default", "modules": ["<mpi-module>"],
  "mpi": {"launcher": "mpirun"},
  "mail": {"enabled": true, "user": "me@example.org", "types": ["END", "FAIL"]},
  "env": {"RICH_OUTPUT_DIR": "{job_dir}/output"},
  "features": {"default": {"backend": "openmp", "threads": 8}, "rich.hydro": "serial", "storm": "gpu"}
}
```

From Python (with `runner/` on `sys.path`):

```python
from richrunner import Context, JobSpec, make_plan, submit
```

## VOLT features and inheritance

A feature exists wherever a VOLT loop names it — no separate manifest is required. `rich-runner` scans `source/`
(excluding submodule `examples/`, `tests/`, `regression_tests/`, and build directories), the selected run's directory,
and any headers directly under `runs/` for:

```cpp
VOLT::Stage stage("rich.hydro");
VOLT::HostParallelFor("madvoro.build", n, ...);
arrays.feature = "rich.hydro";               // any name containing "feature" assigned a literal
constexpr const char *kFeature = "storm.x";  // a variable passed to Stage/HostParallelFor in the same file
```

Names split at `.` or `/` form a tree under `default` (for example, `rich.hydro` is a child of group `rich`). A node
may set any subset of backend, threads, and GPUs; unset fields inherit from its parent, and at the top level threads
default to all of a rank's cores. Although VOLT itself resolves dot-separated hierarchies at run time, `rich-runner`
writes an explicit resolved line in `volt.conf` for every feature discovered in the code (supporting both `.` and `/`
grouping and making the effective configuration self-documenting). The generated job exports `VOLT_CONFIG` and
`OMP_NUM_THREADS` (set to the largest OpenMP thread count across features).

## Checks and warnings

Implemented in `richrunner/plan.py`: threads spanning two NUMA sockets, threads per rank exceeding a socket's cores,
idle cores or GPUs, features requesting more threads than a rank's cores, node-type mismatches in heterogeneous
partitions, uneven ranks per node, memory/time/node/account/QOS limits, constraints matching no node, stale Lmod
collections, >1 rank on a serial build, GPU features without GPUs or without a Kokkos (`--with-gpu`) build, binary/MPI
or launcher/MPI mismatches, unbound Open MPI 5 ranks, and missing required `EnvironmentParser` variables.

## Jobs

A submission writes `runner/jobs/<time>-<name>/` (`spec.json`, `plan.json`, `volt.conf`, `run.sbatch`, and optionally
`build.sbatch` and `bind_gpus.sh`) and submits from the runner process: the build job first, then the run job with
`--dependency=afterok`. Builds compile incrementally into `build/<config>/runner-<test>[-gpu][-<flags>]` under `flock`,
and the run executes `<job_dir>/rich` (a hard link to the built binary) so subsequent builds cannot overwrite a running
executable.

## Sites

`runner/config.json` stores per-cluster presets matched by SLURM's `ClusterName` (with `generic` as fallback): Lmod
init script, default module collection, launcher, partition, job setup lines, GPU setup lines (compiler, CUDA/ROCm,
`Kokkos_ROOT`), GPU launcher arguments, and GPU visibility variable (`CUDA_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`).

## Tests

```bash
python3 -m unittest discover -s runner/tests
```

*(Note: A subset of planning tests in `runner/tests/test_runner.py` reference an optional local `runs/RMTV` checkout and
will report missing-test failures on a fresh public `master` clone that contains only `runs/sedov_3d`.)*
