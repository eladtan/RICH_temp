# submit: configure and submit RICH runs

A manifest-driven tool that turns "which partition, which problem, how many ranks, and how each part of RICH, STORM,
and MadVoro runs (serial, OpenMP threads, or GPUs)" into a checked SLURM job. It provides a web GUI served from a login
node, a command line, and a Python API using only the Python standard library (Python 3.7 or newer).

*(See also [`runner/rich-runner`](../runner/README.md) for a source-scanning planner with Lmod/NUMA/QOS validation, and
[`source/utils/VOLT/README.md`](../source/utils/VOLT/README.md) for VOLT execution semantics.)*

## Start it

```bash
cd /path/to/RICH
submit/rich-submit
```

It listens on port `8765` of the login node (or the next free port) and prints the URL and tunnel instructions. Reach
the GUI from your local machine through an SSH tunnel to the exact login node it printed:

```bash
# on your computer, in a new terminal; leave it open
ssh -N -L 8765:127.0.0.1:8765 <user>@<login-node>
```

Then open the printed `http://127.0.0.1:8765/?token=...` link in your browser.

- **Use the exact login node printed** — round-robin cluster hostnames can land on a different login node.
- **"Address already in use"** means port `8765` is busy locally (often a VS Code port forward or an earlier tunnel).
  Change only the local (first) port number, e.g. `-L 9876:127.0.0.1:8765`, and open
  `http://127.0.0.1:9876/?token=...`.
- **Add to an existing SSH session:** press Enter, type `~C`, then `-L 8765:127.0.0.1:8765` (OpenSSH 9.2+ requires
  `-o EnableEscapeCommandline=yes`).
- **Make it permanent:** add `LocalForward 8765 127.0.0.1:8765` under the login node's `Host` entry in `~/.ssh/config`.
- **In VS Code remote sessions:** Ctrl+clicking the link forwards the port automatically.

Press `Ctrl+C` to stop the server. Pass `--port N` to choose another port, or `--config <path>` to select a custom
configuration file. The server binds loopback only and requires the random token on every request.

## Using the page

The page walks through six steps with a live status indicator per step and a plain-language summary on the right:

1. **Partition & time.** One card per SLURM partition showing node count, cores, memory, GPUs per node, and max time;
   sets required QOS automatically.
2. **Problem.** Pick a run directory under `runs/` (public `master` tracks `runs/sedov_3d`; any local runs placed under
   `runs/` are discovered too), enter program arguments (`ArgumentParser` options are parsed from source), and configure
   **environment variables** (required and optional `EnvironmentParser` variables are detected automatically). Choose
   whether to compile in the job (`in_job`), in a separate prerequisite job (`separate_job`), or run an existing binary
   (`existing`).
3. **Tasks.** Total MPI ranks, cores per rank, optional ranks per node, minimum memory per rank, and (on GPU
   partitions) GPUs per rank and ranks sharing one GPU, with a visual node layout diagram.
4. **Parallel features.** Choose `Serial`, `OpenMP` (with thread count up to cores per rank), `GPU` (on GPU partitions),
   or `Same as parent` (`inherit`) for each feature declared in `submit/features/*.json`. The summary shows what build
   variant the selection requires.
5. **Advanced.** Extra `sbatch` options.
6. **Review & submit.** Full summary, remaining issues, and generated files (`run.sh`, optional `build.sh`, and
   `execution.conf`). **Check with Slurm** runs `sbatch --test-only`; **Submit job** submits after confirmation.

**Save setup** and **Load saved setup** store setups in `submit/specs/`. **My jobs** shows submitted jobs, SLURM state,
and output logs.

A submission writes `submit/jobs/<timestamp>_<benchmark>/` containing `spec.json`, `plan.json`, `run.sh`, optionally
`build.sh`, `execution.conf`, `job_ids`, and SLURM output. The program executes from its `runs/<benchmark>` directory.

## Command line

Every listing, plan, and submit subcommand accepts `--json`.

```bash
submit/rich-submit partitions                  # SLURM partitions: cores, memory, GPUs per node, time limits
submit/rich-submit benchmarks                  # runnable problems under runs/
submit/rich-submit features                    # parallel features from submit/features/*.json
submit/rich-submit features --check            # compare manifests against VOLT calls in source/ and runs/
submit/rich-submit plan submit/examples/rmtv_gpu_subdomains.json
submit/rich-submit submit --dry-run submit/examples/rmtv_gpu_subdomains.json   # sbatch --test-only
submit/rich-submit submit submit/examples/rmtv_gpu_subdomains.json
```

*(Note: `submit/examples/rmtv_gpu_subdomains.json` is an example Frontier spec referencing an optional local `runs/RMTV`
checkout; public `master` tracks only `runs/sedov_3d/main.cpp` under `runs/`. Pass `-` as the spec path to read JSON
from stdin.)*

If the default system `python3` is older than 3.7, `submit/rich-submit` searches `PATH` and then tries modules from
`RICH_SUBMIT_PYTHON_MODULES` (default `python/3.10-miniforge3 miniforge3`). Set `RICH_SUBMIT_PYTHON` to choose an
interpreter explicitly.

## How a feature choice reaches the run

Through [VOLT](../source/utils/VOLT/README.md), **`serial` and `openmp` are chosen purely at run time** without
recompiling. Compiling with **`--with-gpu`** (`VOLT_WITH_KOKKOS=ON`) is needed only when a feature selects the `gpu`
backend (or an OpenMP-Kokkos build variant), where the active Kokkos installation (`Kokkos_ROOT`) determines the Kokkos
execution backend (CUDA, HIP, or OpenMP).

Each backend in a manifest declares the build-variable constraints it supports (`submit/config.json` defines `kokkos`
values `none`, `host`, and `device`). The planner selects the first build satisfying every feature and reports conflicts
if none exists. Each build variant compiles into its own subdirectory, `build/<config>/submit-<benchmark>-<variant>/`.

At run time, feature selections reach RICH in three ways:

- **`OMP_NUM_THREADS`** is set to the largest OpenMP thread count across all features (also sizing Kokkos' host pool in
  a Kokkos build). VOLT's OpenMP backend honors each feature's individual thread count.
- **Program arguments** declared by a backend (such as `--voronoi-subdomains {threads}` for `madvoro.build.subdomains`)
  are appended when the benchmark declares that option; your own `program_args` take precedence.
- **The execution config (`VOLT_CONFIG`).** The job exports `VOLT_CONFIG=<job_dir>/execution.conf`, with one line per
  feature (`feature backend threads gpus`), which VOLT reads at run time. The declared feature manifests cover:
  - `submit/features/rich.json`: `rich.hydro` (`.motion`, `.timestep`, `.slopes`, `.fluxes`, `.update`, `.sources`,
    `.exchange`) and `rich.gravity` (`.tree`, `.walk`, `.fmm`).
  - `submit/features/madvoro.json`: `madvoro.build` (`.points`, `.ghosts`, `.subdomains`, `.cells`) and
    `madvoro.geometry` (`.circumcenters`, `.faces`, `.moments`). *(MadVoro's clipping builder also runs loops under
    `madvoro.build.clipping`, which inherits from `madvoro.build` via VOLT's dot-hierarchy and appears in
    `rich-submit features --check`.)*
  - `submit/features/storm.json`: `storm.transport` and its host loops `.remap`, `.sources`, `.comb`, and `.staging`.

  ```cpp
  VOLT::Stage stage("rich.hydro.fluxes");
  stage.For(faces, kernel);
  VOLT::HostParallelFor("rich.gravity.walk", points, [&](std::size_t i) { ... });
  ```

  Any feature omitted from `VOLT_CONFIG` inherits from its nearest dot-separated parent (`rich.hydro.fluxes` →
  `rich.hydro` → `rich` → `default`); without `VOLT_CONFIG`, VOLT defaults to OpenMP with `OMP_NUM_THREADS` threads (1
  when unset).

GPUs are bound per rank by `submit/bind_gpus.sh`, invoked under `mpirun`/`srun`. It assigns GPUs from the rank's local
rank using the site's `gpu_order` (for example, matching each CCD to its nearest GCD on AMD MI250X nodes) and exports
the site's visibility variable (`CUDA_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`). Set `RICH_REPORT_BINDING=1` to log
each rank's core and GPU binding to stderr.

## Adding or changing a feature

Edit `submit/features/<project>.json`:

```json
{"id": "madvoro.build.subdomains", "title": "Thread subdomains", "default": "serial",
 "backends": {
   "serial": {"threads": "feature", "args": {"voronoi-subdomains": "0"}},
   "openmp": {"threads": "feature", "args": {"voronoi-subdomains": "{threads}"}}}}
```

Supported backend keys:

| Key | Meaning |
| --- | --- |
| `build` | List of alternative build-variable assignments (variables are declared in `submit/config.json`) |
| `threads` | `global` (shared pool) or `feature` (honors its own thread count) |
| `max_gpus` | Maximum GPUs per rank the backend can use (Kokkos: `1`) |
| `args`, `env` | Program options and environment variables, supporting `{threads}` and `{gpus}` templates |
| `requires` | Backends required on other features |
| `available` | Set `false` while unsupported; pair with `note` explaining why |

`subfeatures` nest under a parent feature and may offer `"inherit"`. Top-level `rules` emit warnings (or notes when
`"level": "note"`) for specific feature combinations. When new C++ code introduces a VOLT feature, declare it in its
project manifest (and add `"build": [{"kokkos": "device"}]` if it supports GPU execution).

## Python API

```python
from richsubmit import Context, RunSpec, make_plan, submit

context = Context()                                   # loads submit/config.json
spec = RunSpec.from_dict({
    "partition": "<partition>", "time_limit": "02:00:00", "benchmark": "sedov_3d",
    "program_args": "",
    "environment": {"MY_SETTING": "on"},              # exported in the job; $VARIABLES expand at run time
    "resources": {"ntasks": 16, "cores_per_task": 4, "min_memory_per_rank_mb": 4000},
    "features": {"rich.hydro": {"backend": "openmp", "threads": 4},
                 "madvoro.build.subdomains": {"backend": "openmp", "threads": 4}},
})
plan = make_plan(context, spec)                       # .ok, .errors, .warnings, .layout, .run_script, ...
if plan.ok:
    result = submit(context, spec, dry_run=True)      # .job_ids, .job_dir; dry_run=True runs sbatch --test-only
```

Add `submit/` to `sys.path` or run with `PYTHONPATH=submit`.

## Environment variables a benchmark reads

Run drivers can declare required and optional environment variables with
`source/utils/arguments/EnvironmentParser.hpp`:

```cpp
#include "utils/arguments/EnvironmentParser.hpp"

EnvironmentParser environment("My benchmark");
environment.addRequired<std::string>("RICH_OUTPUT_DIR", "directory the benchmark writes its results to");
environment.addOptional<int>("STORM_SEED", 7, "Monte Carlo seed");
environment.parse();  // throws, listing every missing or malformed variable
const std::string dir = environment.get<std::string>("RICH_OUTPUT_DIR");
```

`rich-submit` scans the selected run's sources (and any local headers directly under `runs/`) without compiling. Keep
variable names and descriptions as string literals so they can be discovered statically. Required variables must be
filled before submission; optional variables are offered with their defaults and descriptions. Site `env_examples` are
shown only as suggestions. Tool-managed variables (`OMP_NUM_THREADS`, `VOLT_CONFIG`, and GPU visibility variables) are
set by the generated script and cannot be overridden manually.

## Sites

`submit/config.json` defines per-cluster presets matched against SLURM's `ClusterName` (falling back to `generic`):

- `env_setup` lines (e.g., sourcing a site environment script for the chosen `kokkos_variant`; note that the `frontier`
  preset's `runs/frontier_env.sh` is a local cluster helper not tracked in public `master`)
- MPI launcher (`mpirun` or `srun`), default account, and extra `sbatch_args`
- `gpu_visible_env`, `gpu_order`, and `request_gpus`
- Build configurations and `kokkos` build-variable flag mappings

## Tests

```bash
python3 -m unittest discover -s submit/tests     # no SLURM needed
```

*(Note: A subset of planning tests in `submit/tests/test_richsubmit.py` reference an optional local `runs/RMTV` checkout
and will report missing-benchmark failures on a fresh public `master` clone that contains only `runs/sedov_3d`.)*
