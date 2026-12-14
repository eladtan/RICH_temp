# runner: configure, check and submit RICH runs

`runner/rich-runner` turns "which test, how to build it, how many nodes and ranks, which MPI, and where each VOLT
feature runs" into checked SLURM jobs. It has a web GUI and a command line over the same library (Python 3.8+,
standard library only), and it reuses THUNDER's SLURM helpers (`regression_tests/THUNDER/thunder.py`).

## GUI

```bash
runner/rich-runner gui
```

It prints a link with a random token, and listens on the login node's loopback only. From your computer:

```bash
ssh -N -L 8766:127.0.0.1:8766 <login node it printed>
```

then open the link. VS Code and Claude Code remote sessions forward the port by themselves.

The page has five sections and a live check panel:

1. **Test and build**: a directory under `runs/`; compile it with `build_rich.sh` (in a separate build job the
   run waits for, or inside the run job), or run an existing executable. Every argument the test declares with
   ArgumentParser (`addOption`, `addFlag`, `addPositional`) gets a field, with its type, help, choices and
   default (read from the source, also when it is a member like `o.n` of `struct Options { int n = 32; }`);
   values are checked against the type and the choices. Anything else goes in "More arguments". The build job's
   time limit defaults to 10 minutes. **Mail**: whether, to what address (suggested: your git `user.email`) and
   when (begin, end, fail, 80% of the time limit...); "fail" also mails when the build job fails.
2. **Resources**: the partition (nodes, cores, sockets, memory and GPUs per node, read from SLURM), nodes, ranks,
   ranks per node (auto: the node's cores over the cores per rank), cores per rank (default 1), GPUs per rank,
   memory per rank (GB or MB), and the time limit (none by default: the partition's). Account and QOS are the
   ones `sacctmgr` lets you use on the partition, with the QOS limits; a job above them is an error (it would
   never start). "Only nodes with the feature" lists the node features that tell the partition's nodes apart
   (e.g. `d26g` = only the d26g* nodes) and writes `--constraint`; **Choose…** opens a picker of the
   partition's nodes, grouped by feature and colored by state, for the nodes the job must have (`--nodelist`)
   or must not have (`--exclude`). A picture shows every node with
   the cores (and GPUs) each rank gets, with a red ring on ranks whose threads span sockets. In a partition with
   several kinds of nodes the job is planned on the smallest kind it fits (one where ranks need not share GPUs,
   when there is one), since SLURM places it only on such nodes. Ranks may share GPUs (ranks x GPUs per rank
   above a node's GPUs): that is a warning, and `bind_gpus.sh` hands the allocated GPUs out round-robin.
3. **Modules and MPI**: one of your saved Lmod collections (`module savelist`; what it loads is listed), then
   modules to load after it, found by searching everything `module avail` has (a module of the same name
   replaces the collection's, e.g. another MPI or compiler). A collection's modules are read from its saved file
   (`~/.lmod.d/<name>`) with the versions `module restore` loads (`module describe` shows only what was typed, and
   for older collections not all of it); a collection whose modules Lmod no longer has is an error. The MPI is the
   last MPI module among them; the launcher (`mpirun`, `srun` or a path) is asked only for MPI builds: a serial
   configuration (`gnuRelease`, an executable without libmpi) runs the program directly, on one rank.
4. **VOLT features**: the feature hierarchy, read from the code every time (see below). Each row can be
   `⬑` (inherit), `serial`, `openmp` (with threads) or `gpu` (with GPUs per rank); the Effective column shows the
   result and where it was inherited from. On a partition without GPUs, GPUs per rank (section 2), the `gpu`
   choice and the GPUs column are hidden, unless a loaded setup already uses them (so its error can be fixed).
5. **Environment**: variables the test requires (`EnvironmentParser`) appear by themselves.

The right column shows errors (they block submission), warnings (suboptimal choices; submitting asks "Are you
sure?") and notes, and the generated `run.sbatch`, `build.sbatch`, `volt.conf` and `bind_gpus.sh`. **Check with
SLURM** runs `sbatch --test-only`. **My jobs** lists submitted jobs, their SLURM state and outputs.
**Save setup** keeps a setup in `runner/specs/`; `?spec=<name>` in the link opens one.

**Restart** reloads the runner with its current code, on the same port and token, and keeps the setup on the
page: use it after pulling or editing `runner/`. (A browser reload is enough for changes to `gui/index.html`;
features and test arguments are read from the sources on every check, so code changes there need neither.) If
the new code does not load, the server keeps running and the page shows the error.

## Command line (and AI agents)

Every command takes `--json`.

```bash
runner/rich-runner tests                       # runnable directories under runs/
runner/rich-runner test RMTV                   # its arguments (types, defaults, choices) and environment
runner/rich-runner features --test RMTV --locations
runner/rich-runner partitions                  # nodes, features (--constraint), your accounts and QOS
runner/rich-runner modules --search openmpi     # your collections, and modules to add
runner/rich-runner modules --collection rich     # what a collection loads
runner/rich-runner check --test RMTV --nodes 2 --cpus-per-task 8 \
    --feature default=openmp:8 --feature rich.hydro=serial --feature storm=gpu \
    --arg n=48 --arg octant=true --env RICH_OUTPUT_DIR='{job_dir}/output'
runner/rich-runner check --test RMTV --constraint d26g --exclude 'd26g[1-4]' --time 12:00:00 --mail
runner/rich-runner check job.json --set slurm.time=04:00:00 --script run   # print a generated file
runner/rich-runner submit job.json --dry-run   # sbatch --test-only
runner/rich-runner submit job.json --yes       # --yes accepts the warnings
runner/rich-runner init --test RMTV > job.json # a spec to edit
runner/rich-runner jobs ; runner/rich-runner output <job> ; runner/rich-runner cancel <job>
```

Exit codes: 0 ok, 1 errors, 3 warnings not accepted. `--set KEY=VALUE` sets any spec field
(`slurm.nodes=2`, `build.mode=executable`, `env.X=1`, `modules+=hdf5`, `feature.rich=threads:4`).

A job spec is plain JSON (`runner/rich-runner init`); every field has a default:

```json
{
  "test": "RMTV", "arguments": {"n": "48", "octant": "true"}, "args": "",
  "build": {"mode": "compile", "config": "gnuReleaseMPI", "flags": ["--timing"], "where": "separate"},
  "slurm": {"partition": "core", "nodes": 2, "ntasks_per_node": 2, "cpus_per_task": 8, "time": "12:00:00"},
  "module_collection": "default", "modules": ["openmpi/5.0.1/gcc/12.2.0"],
  "mpi": {"launcher": "mpirun"},
  "mail": {"enabled": true, "user": "me@example.org", "types": ["END", "FAIL"]},
  "env": {"RICH_OUTPUT_DIR": "{job_dir}/output"},
  "features": {"default": {"backend": "openmp", "threads": 8}, "rich.hydro": "serial", "storm": "gpu"}
}
```

From Python: `from richrunner import Context, JobSpec, make_plan, submit` (with `runner/` on `sys.path`).

## VOLT features and inheritance

A feature exists when a VOLT loop names it; nothing lists them. The runner scans `source/` (without the
submodules' `examples/`, `tests/`, `regression_tests/` and builds), the test's directory and `runs/*.hpp` for:

```cpp
VOLT::Stage stage("rich.hydro");
VOLT::HostParallelFor("madvoro.build", n, ...);
arrays.feature = "rich.hydro";               // any name containing "feature", assigned a literal
constexpr const char *kFeature = "storm.x";  // a variable a Stage/HostParallelFor takes, assigned in the same file
```

Names split at `.` or `/` form a tree under `default`: `rich.hydro` (or `rich/hydro`) is a child of the group
`rich`. A node sets any of backend, threads and GPUs; what it leaves unset comes from its parent, and at the top
threads are all of a rank's cores. VOLT matches names exactly, so `volt.conf` has a resolved line for every
feature in the code; the job exports `VOLT_CONFIG` and `OMP_NUM_THREADS` (the largest thread count).

## Warnings

Among the checks: a rank's threads spanning two sockets (NUMA), threads per rank above a socket's cores, idle
cores or GPUs, features with more threads than the rank's cores, a node type mismatch in heterogeneous partitions,
uneven ranks per node, memory, time and node limits, accounts, QOS and their limits, constraints no node
matches, stale module collections, more than one rank of a serial build, GPU features without GPUs or without a Kokkos executable,
an executable linked to another MPI than the chosen module, a launcher from another MPI, Open MPI 5 leaving ranks
unbound, and required environment variables. They are in `richrunner/plan.py`.

## Jobs

A submission writes `runner/jobs/<time>-<name>/` (spec, plan, `volt.conf`, scripts, outputs) and submits from
the runner process: the build job, then the run with `--dependency=afterok`. The build goes to
`build/<config>/runner-<test>[-gpu][-<flags>]` (incremental per test and flags, under `flock`), and the run
executes `<job dir>/rich`, a hard link of the built binary, so later builds never overwrite a running executable.

## Sites

`config.json` has each cluster's settings, chosen by SLURM's ClusterName: the Lmod init script, the default
module collection, launcher and partition, setup lines for every job and for GPU jobs
(compiler, CUDA, `Kokkos_ROOT`), GPU launcher arguments and the GPU visibility variable.

## Tests

```bash
python3 -m unittest discover -s runner/tests
```
