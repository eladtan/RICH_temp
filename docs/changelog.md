# Changelog

All notable changes to RICH are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **VOLT execution layer & Kokkos GPU offload (`source/utils/VOLT`):**
  - Integrated the VOLT submodule for runtime-selectable `Serial`, `OpenMP` (CPU threads), and `Device` (CUDA/HIP GPU via Kokkos) loop execution configured per feature with `VOLT_CONFIG` (dot-hierarchy fallback and `VOLT_TRACE=1` copy tracing).
  - Added `--with-gpu` (`-DVOLT_WITH_KOKKOS=ON`) to `build_rich.sh`, compiling only files that directly include `VOLT/VOLT.hpp` into the `rich_stages` object library (`VOLT::volt` / Kokkos `launch_compiler`) while host-only files link `VOLT::volt_host`.
  - Added HIP/ROCm support (`--gcc-install-dir` forwarding, `libomp.so` rpath, optional `ROCTx` profiling) and aarch64 portability (`-ffp-contract=off` on GNU, x86-64-guarded `-mcmodel=medium` and VCL).
  - Added portable `RICH_INTEL_ARCH_FLAG` CMake cache variable (defaults to `-march=core-avx2` on x86-64/AMD64, empty elsewhere).
- **Hydrodynamics, gravity, and tessellation VOLT ports & features:**
  - Ported per-cell and per-face hydro loops (`rich.hydro.*`), array EOS forms, unified `LinearGauss3D` and HLLC kernels, Jacobi `RoundCells3D`, individual-timestep loops, and self-gravity loops (`rich.gravity.*`) to VOLT.
  - Added selectable `timeAdvance` modes on `HydroStep` and a dedicated `LagrangianHydroStep` for 1D Lagrangian stepping.
  - Updated MadVoro with unified `DistributedBuilder` supporting selectable `DelaunayLocalBuilder` and `ClippingLocalBuilder`, parallel thread-subdomain Voronoi construction (`madvoro.build.subdomains`, including periodic and partial builds), axisymmetric wedge plane-mesh / plane-faces (`BuildPlaneFaces`), `FlatMesh`/`FlatVoronoi` layout, and zero-copy `Backend::Serial` fast paths.
- **STORM Monte Carlo radiation & post-processing:**
  - Unified CPU/GPU `WaveTransport` on VOLT with full IMC, DDMC (including moving-interface advection and cooling limits), and post-processing support.
  - Added MACE Compton scattering tables (`STORM_COMPTON_TABLE_DIR`), one-pass polarized Thomson scattering, and `--montecarlo-polarization` (`RICH_MONTECARLO_POLARIZATION=ON`).
  - Added IMC post-processing capabilities: restart continuation, per-group band weight windows and packet provenance, volume-emission cooling limits, per-rank generation batching, and owner-rank sharded learned-cell score maps.
  - Added `EnvironmentParser` (`source/utils/arguments/EnvironmentParser.hpp`) for declarative benchmark environment variables.
- **SLURM job configuration and submission tools:**
  - Added [`runner/rich-runner`](../runner/README.md) (web GUI, CLI, Python API): scans VOLT features directly from source and checks SLURM partitions, QOS/accounts, Lmod collections, MPI toolchains, NUMA socket placement, and GPU layouts.
  - Added [`submit/rich-submit`](../submit/README.md) (web GUI, CLI, Python API) with per-project feature manifests (`submit/features/*.json`) and locality-aware GPU binding (`submit/bind_gpus.sh`).
- **Individual timesteps (power-of-two per-cell time stepping):**
  - Added `IndividualTimeStepOptions`, `Simulation::EnableIndividualTimeSteps`, partial Voronoi construction (`AutoPartial`), event-local AMR (`SetIndividualAMR`), adaptive global/individual switching (`SetAdaptiveIntegrationMode` / `RICH_INDIVIDUAL_ADAPTIVE_MODE`), synchronized box growth (`UpdateBoxSynchronized`, `BoxGrowthDue`, `Simulation::GrowDomainAtSynchronizedIndividualState`, `NotifyDomainChanged`), and grey/multigroup diffusion coupling.
  - Added grey diffusion momentum positivity (`RICH_RADIATION_MOMENTUM_POSITIVITY=0|1`, default on): per-column lumping of positive velocity-coupling excess, collective pre-preconditioner rejection, energy-conserving kinetic/thermal caps, and rank-0 closure ledgers.
  - Added conserved-state and mesh-deformation guards (`RICH_INDIVIDUAL_MASS_LOSS_FRACTION`, `RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION`, `RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION`, `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION`) with cached global-step floor, plus event-mesh build and phase timing traces (`RICH_INDIVIDUAL_PERF_TRACE`, `RICH_INDIVIDUAL_STATE_HASH`).
- **Unified THUNDER regression framework (`regression_tests/run_all.sh`):**
  - Expanded the regression suite from the original 14 tests to **108 unified tests** (59 `physics`, 49 `code_correctness`) across RICH (72), embedded STORM (24), and embedded MadVoro (12), plus **7 standalone VOLT** tests, with `--category`, `--use-threads`, `--rerun-failed`, dual-mode support, and isolated build/run artifacts.
  - Added four comprehensive dual-mode (`serial mpi`) individual-timestep (ITS) regression tests: `individual_time_steps_unit` (legacy unit contracts + drop-in API + auto-sync snapshots + mid-ITS restart + all 4 online auto-tuners + 2-ply wake conservation + struct/FPE hygiene), `individual_hydro_multiscale` (multi-scale 3D Sedov blast with shear/tracer, AutoPartial Voronoi, Active-Hilbert rebalance, 0-active MPI ranks, and Global parity), `individual_self_gravity_fmm_amr` (Lane–Emden $n=3/2$ polytrope with 1-line adaptive Global→ITS entry, incremental FMM micro-LET target pruning, permanent/one-shot AMR, and gravity box growth), and `individual_radhydro_multigroup` (Stage A Grey FLD + directed `DiffusionForce` and Stage B 16-group MG FLD + MACE Compton + Superbee Doppler + AMR + Dirichlet active–passive defect ledger + mid-run restart).
- **Documentation & build tooling:**
  - Added comprehensive documentation under `docs/` and synchronized wiki pages under `wiki/`.
  - Added `build_rich.sh` with automatic source/CMake/environment change detection, `--build-subdir`, `--jobs`, `--with-gpu`, `--montecarlo-polarization`, `compile_commands.json` symlinking, and Bash tab-completion (`--completions`).

### Changed
- **Individual-timestep switch cleanup (`9757f40ce`):** Consolidated 187 runtime environment switches down to ~20 in `source/`: baked all verified algorithmic fast paths unconditionally across RICH, FMM, Radiation, MadVoro, MeshDecomposer3D, `spatial_ds`, and `mpi_utils`; promoted active scheduler, radiation, load-balance, and adaptive tuning controls (such as `bin_anchor_margin`, `radiation_anchor_band`, `radiation_entry_probe`, `radiation_retry_limits_bins`, and `adaptive_stay_individual`) onto typed `IndividualTimeStepOptions` fields.
- **CPU-serial performance & memory recovery (`1f0c1c7a0`):** Eliminated CPU-serial individual-timestep throughput and RSS regressions introduced by VOLT staging buffers (including MadVoro zero-copy `Backend::Serial` fast paths and STORM P2P memory cleanup).
- **Individual-timestep algorithm refinements:**
  - Interval-start mesh builds are skipped when every rank's source term can apply its first half kick from cached per-cell accelerations.
  - Partial Voronoi targets are seeded with the two-cell reconstruction shell from a per-cell adjacency cache instead of an unbounded previous-target warm start.
  - Mesh-deformation drift guard uses the closing speed of neighboring generators, `-(w_i - w_j) · (x_i - x_j) / d` (default fraction `0.25`), and conserved/drift guards are floored at the smallest cached global hydro CFL/source limit.
  - Adaptive integration probes wait until their measured window covers the coarsest occupied bin interval, evaluate per-cell grey radiation limits in the potential-gain bound, and expire pre-domain-change baselines via `NotifyDomainChanged`.
  - `RICH_VERIFY_PARTIAL_BUILD=1` is honored at every partial build even when restarting from a checkpoint with `verify_partial_build = false`.
- **Build & test infrastructure:** Migrated from Make to CMake (`build_rich.sh` + `source/CMakeLists.txt` + `config/*.cmake`) and unified MPI regression execution under THUNDER/SLURM.

### Fixed
- **Floating-point exceptions at startup (`49b8392f6`):** Clear pending FP exception flags before `feenableexcept` and at startup.
- **Portability & linking (`d5057422f`):** Fixed regression portability across architectures/clusters, `mpi_rma` geometry linking, and submodule isolation.
- **Adaptive gain-bound staleness:** Tagged retained hydro face velocities with their tessellation build generation so post-AMR evaluations skip cleanly as stale instead of indexing old face velocities.
- **Individual AMR & rebalance collectives:** Agreed `identity_mesh` full-rebuild skip decisions and `RICH_INDIVIDUAL_PERF_TRACE` settings collectively across MPI ranks to prevent rank divergence hangs.
- **High-coordinate polyhedron clipping (`PolyClip.cpp`):** Replaced relative edge tolerances with plane-offset (`n·v - n·p`) rounding bands and strict sign-change cuts, fixing AMR removal remap volume loss far from the origin.
- **AMR wall-mirror pairing (`AMR3D.cpp`):** Explicitly zeroed anchor flags on rigid-wall mirror points so neighbor removal never pairs with a mirror outside the box.
- **Individual-timestep bin overruns:** Bounded shortened cell intervals by their new bin's allowance rather than only the next aligned tick.
- **Suppressed-exchange Voronoi ghost search:** Routed sphere–rank queries in `HilbertPointsManager` through a distributed octree of actual point positions whenever point exchange is suppressed (`suppressed_exchange_ghosts`).
- **MPI FMM domain growth:** Verified retained local FMM roots lie on the current domain's lattice before reuse (`fmm_gravity_mpi` `domain_growth` scenario).

---

## Version History

### Original Publications

- **Serial RICH:** Yalinewich, Steinberg & Sari (2015), [ApJS 216, 35](https://doi.org/10.1088/0067-0049/216/2/35)
- **Parallel RICH:** Steinberg, Yalinewich & Sari (2015), [ApJS 216, 14](https://ui.adsabs.harvard.edu/abs/2015ApJS..216...14S/abstract)

---

*To add entries: describe the change under the appropriate section (`Added`, `Changed`, `Fixed`, `Removed`) in `[Unreleased]`. When a version is released, rename `[Unreleased]` to the version number with the date.*
