# GPU Offloading and Threading (VOLT & Kokkos)

RICH supports hybrid execution across **serial CPU**, **multi-threaded CPU (OpenMP)**, and **GPUs (CUDA/HIP via Kokkos)** from a single source tree using the **VOLT** (*Versatile Offloading of Loops and Threads*) submodule (`source/utils/VOLT`). Where each subsystem runs is selected **per feature at run time** via `VOLT_CONFIG` without recompiling between CPU-serial, OpenMP, and GPU schedules.

## Execution Model (VOLT)

VOLT exposes two loop abstractions across RICH, MadVoro, and STORM:

- **`VOLT::Stage stage("feature.name")`**: Runs portable kernels (`stage.For`, reductions `Sum`/`Min`/`Max`/`MinLoc`/`MaxLoc`, `ExclusiveScan`, `Fill`, `ForAsync`) on Serial, OpenMP, or GPU (Kokkos) backends. `VOLT::vector<T>` tracks host/device residency automatically (`stage.Read(v)` / `stage.Write(v)` transfer only when stale), with optional pinned memory (`VOLT::Memory::Pinned`) and async streams.
- **`VOLT::HostParallelFor("feature.name", n, lambda)`**: Runs host-only parallel loops (supporting arbitrary C++, `std::vector`, virtual dispatch, and exceptions) serially or on OpenMP threads.

Kokkos is optional: without `--with-gpu` (`VOLT_WITH_KOKKOS=OFF`), VOLT builds with its Serial and OpenMP backends, and any feature configured as `gpu` falls back to host threads.

## Building for OpenMP and GPU

### CPU (Serial & OpenMP)

Standard RICH builds enable `VOLT_WITH_OPENMP=ON` automatically and link OpenMP:

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

### GPU (Kokkos CUDA / HIP)

Pass `--with-gpu` to `build_rich.sh` (which sets `-DVOLT_WITH_KOKKOS=ON`). Ensure `Kokkos_ROOT` (or `CMAKE_PREFIX_PATH`) points to a Kokkos installation built with CUDA or HIP support:

```bash
export Kokkos_ROOT=/path/to/kokkos
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d --with-gpu --build-subdir=gpu
```

Under the hood, `source/CMakeLists.txt` splits compilation cleanly so host-heavy dependencies (VTK, HDF5, CGAL) never pass through `nvcc_wrapper` or `hipcc`:

- Source files that `#include "VOLT/VOLT.hpp"` (running device-eligible `VOLT::Stage` kernels) are placed in the `rich_stages` object library linked against `VOLT::volt` (compiled with Kokkos' launch compiler).
- All other source files link `VOLT::volt_host` and stay on the plain host C++ compiler, sharing `VOLT::vector` buffers seamlessly with `rich_stages`.
- For HIP builds, CMake automatically aligns `hipcc` with the host GCC installation (`--gcc-install-dir`) and LLVM `libomp.so` runpath, and links `rocprofiler-sdk-roctx` if available.

### VOLT CMake Options and Diagnostics

| Option / Variable | Default | Purpose |
|-------------------|---------|---------|
| `VOLT_WITH_OPENMP` | `ON` | Enable VOLT's host OpenMP backend |
| `VOLT_WITH_KOKKOS` | `OFF` in RICH (`ON` via `--with-gpu`) | Enable Kokkos GPU device backend (`Kokkos_ROOT`) |
| `VOLT_STRICT_FP` | `OFF` | Disable GPU FMA contraction (`--fmad=false`) for closer host/GPU floating-point agreement |
| `VOLT_TRACE` (env) | unset | Set `VOLT_TRACE=1` at runtime to log every host-to-device and device-to-host transfer |

## Runtime Configuration (`VOLT_CONFIG`)

Export `VOLT_CONFIG=/path/to/volt.conf` to choose the backend, thread count, and GPU count for each feature at runtime. Lines have the form `feature backend threads gpus`:

```text
# feature                 backend  threads  gpus
default                   openmp   8        0
rich.hydro                openmp   8        0
rich.gravity              openmp   8        0
madvoro.build.subdomains  openmp   8        0
madvoro.geometry          openmp   8        0
storm.transport           gpu      0        1
```

Feature names form a dot-separated hierarchy: any unconfigured child feature inherits from its nearest configured parent (e.g., `rich.hydro.fluxes` falls back to `rich.hydro`, then `rich`, then `default`). `VOLT_CONFIG` must always be a **file path** (not an inline string). When `VOLT_CONFIG` is unset, VOLT's built-in runtime default is OpenMP with `OMP_NUM_THREADS` threads (`1` if unset); note that `submit/features/*.json` manifests default individual features to `serial` until enabled.

### Feature Hierarchy

Defined across RICH, MadVoro, and STORM (see `submit/features/*.json`):

| Feature ID | Scope | Backends | Notes |
|------------|-------|----------|-------|
| `rich.hydro` | Hydrodynamics step (parent) | `serial`, `openmp`, `gpu` | Parent for all `.hydro.*` phases |
| `rich.hydro.motion` | Mesh motion (`Lagrangian3D`, `RoundCells3D`) | `serial`, `openmp` | Host loops |
| `rich.hydro.timestep` | CFL timestep (`CourantFriedrichsLewy`) | `serial`, `openmp` | Host loop |
| `rich.hydro.slopes` | Ghost cells & `LinearGauss3D` gradients/face values | `serial`, `openmp`, `gpu` | GPU-capable stages |
| `rich.hydro.fluxes` | `ConditionActionFlux1` & HLLC Riemann fluxes | `serial`, `openmp`, `gpu` | GPU-capable stages |
| `rich.hydro.update` | Extensive & cell updates, averages | `serial`, `openmp`, `gpu` | GPU-capable stages |
| `rich.hydro.sources` | Source terms (`ConservativeForce3D`, etc.) | `serial`, `openmp` | Host loops |
| `rich.hydro.exchange` | MPI neighbor packing/unpacking | `serial`, `openmp` | Host loops |
| `rich.gravity` | Self-gravity (parent) | `serial`, `openmp` | Host only |
| `rich.gravity.tree` | Tree build, clear, mass summation | `serial`, `openmp` | Host loops |
| `rich.gravity.walk` | Barnes-Hut local/remote walks | `serial`, `openmp` | Host loops |
| `rich.gravity.fmm` | Fast Multipole Method passes & interactions | `serial`, `openmp` | Host loops |
| `madvoro.build` | Voronoi build (parent) | `serial`, `openmp` | Host build loops (`.clipping` child also supports `gpu`) |
| `madvoro.build.points` | Point distribution, Hilbert order, search trees | `serial`, `openmp` | Host loops |
| `madvoro.build.ghosts` | Ghost search tree insertion & answers | `serial`, `openmp` | Requires `MPI_THREAD_FUNNELED`+ |
| `madvoro.build.subdomains` | Per-rank thread-subdomain partitioning & merge | `serial`, `openmp` | Subdomains build geometry serially per thread |
| `madvoro.build.cells` | Voronoi cell/face extraction from Delaunay | `serial`, `openmp` | Host loops |
| `madvoro.build.clipping` | Per-cell half-space clipping (`ClippingLocalBuilder` / `ClipExecutor`) | `serial`, `openmp`, `gpu` | GPU-capable cell construction without Delaunay |
| `madvoro.geometry` | Geometry stages (`.circumcenters`, `.faces`, `.moments`) | `serial`, `openmp`, `gpu` | GPU runs only when `madvoro.build.subdomains` is off |
| `storm.transport` | STORM IMC/DDMC `WaveTransport` stages | `serial`, `openmp`, `gpu` | Falls back to host for Compton, polarization, observers, post-processing, and tracing |
| `storm.transport.remap` | Census cell remapping after mesh motion | `serial`, `openmp` | Host loops |
| `storm.transport.sources` | Boundary particle initialization | `serial`, `openmp` | Host loop |
| `storm.transport.comb` | Per-cell comb shuffle | `serial`, `openmp` | Host loop |
| `storm.transport.staging` | Packing host particles into wave pool | `serial`, `openmp` | Host loop |

**Important notes:**
- **MadVoro subdomains vs. GPU geometry:** When `madvoro.build.subdomains` runs on OpenMP threads, each thread builds its own subdomain geometry serially; `madvoro.geometry` runs on GPU only when thread subdomains are disabled.
- **STORM GPU fallback:** GPU-resident `WaveTransport` (`IMCWaveTransport`, `ddmcWaveEnable = true`) accelerates grey/multigroup IMC, Random Walk (PGRW), and DDMC (staging MPI rank hops through pinned host memory, so GPU-aware MPI is not required). Runs using Compton scattering, polarization, `STORM_DEBUG`, or tracing fall back to host transport; post-process runs with observers/external sources can still run DDMC resident events in the wave kernel (`WaveDDMCEventEligible`) while returning IMC and overweight split candidates to the host.
- **GPU binding:** In multi-rank GPU jobs, `submit/bind_gpus.sh` (or the equivalent helper generated by `runner/rich-runner`) binds each MPI rank to its local GPU(s) under `mpirun`/`srun`.

## Job Configuration and Submission Tools

RICH ships two Python standard-library tools that generate validated SLURM job scripts, `VOLT_CONFIG` files, `OMP_NUM_THREADS`, and GPU bindings:

### `runner/rich-runner`

Discovers VOLT features dynamically from the source tree, validates node/socket/NUMA layout, Lmod module collections, MPI launcher matching, and benchmark `ArgumentParser`/`EnvironmentParser` declarations:

```bash
# Launch web GUI (loopback + random token; tunnel via SSH)
runner/rich-runner gui

# CLI inspection and dry-run check
runner/rich-runner tests
runner/rich-runner partitions
runner/rich-runner features --test sedov_3d --locations
runner/rich-runner check --test sedov_3d --nodes 1 --cpus-per-task 8 \
    --feature default=openmp:8 --feature rich.hydro=openmp:8
runner/rich-runner submit job.json --dry-run
```

Full documentation: `runner/README.md`.

### `submit/rich-submit`

Manifest-driven (`submit/features/*.json` + `submit/config.json`) web UI, CLI, and Python API (`richsubmit`) for planning builds, checking SLURM constraints (`sbatch --test-only`), and submitting hybrid CPU/GPU jobs:

```bash
# Launch web UI
submit/rich-submit

# CLI inspection and submission
submit/rich-submit partitions
submit/rich-submit benchmarks
submit/rich-submit features --check
submit/rich-submit submit --dry-run spec.json
```

Full documentation: `submit/README.md`.

## See Also

- [Build System](Build-System) -- `--with-gpu` and all `build_rich.sh` / CMake options
- [Running Simulations](Running-Simulations) -- Serial, MPI, OpenMP, GPU, and SLURM workflows
- [Mesh and Tessellation](Mesh-and-Tessellation) -- MadVoro thread subdomains and geometry stages
- [Radiation Transport](Radiation-Transport) -- STORM `WaveTransport` and GPU IMC/DDMC details
- [Gravity](Gravity) -- Threaded Barnes-Hut and FMM gravity
