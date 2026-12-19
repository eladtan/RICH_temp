# Individual Timesteps

RICH supports power-of-two individual timesteps for 3D Newtonian Cartesian hydrodynamics (`HydroStep::TIMEADVANCE_2`), supported conservative gravity sources, grey radiation diffusion, and multigroup radiation diffusion (including Compton and Doppler terms). Individual mode works in both serial and MPI builds, supports local AMR and synchronized domain-box growth, and checkpoints scheduler state in HDF5 restarts.

Packet-based Monte Carlo radiation transport (`RadiationMCStep`, including IMC and DDMC) is deliberately excluded from individual timesteps and throws `std::invalid_argument` during setup if combined with `EnableIndividualTimeSteps()`.

## Quick Start

Register all physics steps on `Simulation`, set the initial global timestep, and enable individual timesteps:

```cpp
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"

auto hydro_step = std::make_shared<HydroStep>(hydro, HydroStep::TIMEADVANCE_2);
auto radiation_step = std::make_shared<RadiationStep>(
    tess, simulation.getCells(), simulation.getExtensives(),
    simulation.getTracker(),
#ifdef RICH_MPI
    nullptr,
#endif
    diffusion, true);

simulation.addPhysics(hydro_step);
simulation.addPhysics(radiation_step);

simulation.SetTimeStep(initial_dt);

IndividualTimeStepOptions options;
options.initial_bin = 30;
options.maximum_bin = 40;
options.maximum_neighbor_bin_difference = 1;
options.full_source_sweep_interval_minimum_steps = 128;
options.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
simulation.EnableIndividualTimeSteps(options);

while (simulation.GetTime() < final_time)
    simulation.step();
```

`HydroStep::TIMEADVANCE_2` is required. The first call to `simulation.step()` initializes the scheduler from the owned cells and the timestep set via `SetTimeStep()`. Register physics steps before calling `EnableIndividualTimeSteps()` so unsupported steps fail immediately during setup (RICH also validates steps added afterward).

## Options and Integer Timeline

For quantum $q$ and bin $b \in [0, 62]$, the represented timestep is:

```text
dt(b) = q * 2^b
```

Cell times are stored as exact 64-bit integer ticks in `CellTimeState` (stable cell ID, begin/end ticks, last primitive-state tick, time bin, pending neighbor-induced bin reduction, predicted generator velocity, cached gravitational acceleration, pending half-kick flag, change-wake state, and grey radiation accuracy limit). Floating-point time is reconstructed only at the physics interface.

If a hydro, gravity, or radiation timestep limit falls below one quantum, RICH throws instead of taking an unsafe step. Reduce `time_quantum` or increase `initial_bin` (keeping the initial timestep unchanged) if that occurs.

### `IndividualTimeStepOptions`

Defined in `source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp`:

| Option | Default | Meaning |
|--------|---------|---------|
| `time_quantum` | `0` | Exact timeline quantum; non-positive derives `initial_dt / 2^initial_bin` |
| `initial_bin` | `30` | Initial bin assigned to every cell |
| `maximum_bin` | `40` | Largest permitted bin (must not exceed `62`) |
| `maximum_neighbor_bin_difference` | `1` | Maximum allowed bin difference across a Voronoi face |
| `full_source_sweep_interval_minimum_steps` | `128` | Period (in widths of the smallest occupied bin) between all-source hydrodynamic wake sweeps |
| `mesh_build_policy` | `AutoPartial` | `AutoPartial` (partial Voronoi when closure is small) or `FullReference` |
| `partial_build_fraction` | `0.5` | Fall back collectively to a full build when any rank's partial closure exceeds this fraction of owned cells |
| `verify_partial_build` | `false` | Build a full reference mesh and verify active geometry/stencil parity (for testing and debugging) |
| `force_synchronized` | `false` | Keep all owned cells on a single adaptively selected bin (synchronized oracle mode) |
| `bin_anchor_margin` | `0.8` | Fraction in `[0, 1]` of the last global uncapped CFL/source limit used to anchor `initial_bin` when entering individual mode (`0` anchors at the global step itself) |
| `radiation_anchor_band` | `0.5` | Lower edge of the subcycling band relative to the anchor interval for grey radiation |
| `radiation_entry_probe` | `false` | Allow an earned recovery probe to be an event's first radiation candidate |
| `radiation_retry_limits_bins` | `true` | Whether a rejected radiation candidate lowers the next hydro bin (set `false` to absorb retries via subcycling) |
| `auto_rebalance` | `false` | Enable automatic individual-mode load rebalancing (tuned by `rebalance_*` fields) |
| `active_hilbert_cache` | `true` | Enable active-Hilbert segmented ownership caching in MPI (`active_hilbert_threshold = 1.25`, `active_hilbert_max_owned_skew = 2.0`, `active_hilbert_segments_per_rank = 4`) |
| `adaptive_*` | see header | Tuning parameters for `SetAdaptiveIntegrationMode()` (`adaptive_dwell_min_steps = 64`, `adaptive_minimum_samples = 6`, `adaptive_ramp_individual_events = 12`, `adaptive_ramp_global_steps = 2`, `adaptive_gate_interval_steps = 16`, `adaptive_dwell_backoff_cap = 16`, `adaptive_probe_fraction = 0.1`, `adaptive_margin = 1.15`, `adaptive_gain_minimum = 1.5`, `adaptive_dwell_wall_max_seconds = 1800.0`, `adaptive_stay_individual = false`, `adaptive_stale_recheck = true`) |

## Event Scheduler

Each call to `Simulation::step()` advances one synchronization event:

1. **Select next event tick:** Find the global minimum cell end tick (`MPI_Allreduce` in MPI, so ranks with zero locally active cells still participate in every collective).
2. **Build `IndividualStepContext`:** Mark cells ending at the event tick as active and populate exact ticks, per-cell intervals, primitive timestamps, predictors, and the active mask.
3. **Run physics steps:** Execute each registered `PhysicsStep::stepIndividual()`. Conserved updates may be deposited into passive cells, while passive primitives remain at their last activation time.
4. **Optional post-physics & AMR callbacks:** Evaluate `SetIndividualPostPhysics` and `SetIndividualAMR` callbacks; remap scheduler state by stable cell IDs.
5. **Collect limits and wake deadlines:** Gather per-active-cell timestep limits and passive wake deadlines from every physics step and commit the event.
6. **Apply wakes and neighbor-bin closure:** Apply wake deadlines and propagate physical bin reductions across one Voronoi-face layer (including MPI neighbors).
7. **Advance simulation clock** to the event time.

Key scheduling rules:

- **Bin changes:** Decreases take effect immediately. Increases are capped at one bin level per activation and occur only when the event tick is aligned with the coarser power-of-two interval.
- **Neighbor smoothing:** With `maximum_neighbor_bin_difference = 1`, a neighbor more than one bin coarser than a source bin `b` drops to `b + 1` and wakes at its earliest aligned tick. Sources are snapshotted per event so reductions do not cascade through multiple face layers in one event; pending propagation triggers once the reduced cell completes its physical bin.
- **Interrupted cells:** A woken cell keeps its retained physical bin, integrates its catch-up interval, and realigns on its next activation without shrinking its retained bin solely due to the short catch-up interval.
- **Synchronized events:** Call `simulation.RequestSynchronizedIndividualEvent()` when an all-active synchronized state is required (e.g., before domain-box growth or exact checkpoint boundaries). Query `simulation.IndividualStateSynchronized()` or `simulation.StateSynchronized()`.

## Partial Voronoi Construction

With `IndividualMeshBuildPolicy::AutoPartial` (the default), the hydro step avoids rebuilding the full tessellation when only a fraction of cells is active:

1. Predicts all mesh-generating points to the event time without altering passive primitives.
2. Seeds the target cell set with active cells and their two-cell reconstruction shell from a per-cell face-adjacency cache (keyed by stable ID and owning rank).
3. Calls `BuildPartially` (serial) or `BuildPartiallyParallel` (MPI), keeping all predicted generators eligible as geometric neighbors.
4. Maps between mesh-local and canonical owned indices via `ActiveMeshView`.
5. Expands the target to reconstruction depth two (exchanging remote canonical requests in MPI to a fixed point) until active faces, cell geometry, and reconstruction stencils are closed.
6. Falls back collectively to a full build if any rank's closure exceeds `partial_build_fraction` (default `0.5`) or on geometry/mapping fallback.

Set `options.verify_partial_build = true` (or export `RICH_VERIFY_PARTIAL_BUILD=1`) during development to verify active geometry and stencils against a full reference build.

## Hydrodynamics and Gravity

- **Second-order moving-mesh hydro:** Faces adjacent to at least one active cell are integrated once over the face interval `min(dt_left, dt_right)`, depositing equal-and-opposite conserved fluxes to both endpoints (across MPI ranks by stable cell ID with deterministic face ownership). Primitive recovery runs only for active cells.
- **Donor-based radiation advection positivity:** Outgoing hydro-advected radiation group fluxes are bounded per cell by pre-event conserved group energy, applying exact opposite corrections across faces.
- **Conserved-state and mesh-drift guards:** Complementary limits protect long passive/active intervals:
  - Mass-loss limit (`RICH_INDIVIDUAL_MASS_LOSS_FRACTION`, default `0.25`)
  - Thermal-loss limit (`RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION`, default `0.5`)
  - Passive conserved-change wake (`RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION`, default `0.25`)
  - Approaching-pair mesh-drift limit (`RICH_INDIVIDUAL_MESH_DRIFT_FRACTION`, default `0.25`, `0` disables), floored at 1/16 of the cell's own CFL limit
- **Conservative gravity:** Uses active-target acceleration evaluation and kick-drift-kick integration with per-cell cached accelerations and pending half-kick flags. When every active cell carries a pending half-kick, the first-half source phase applies directly from cache without building an interval-start mesh. Passive centroids drift via the generator velocity predictor until activation, while canonical owned masses are rebuilt before the second gravity kick.

## Grey and Multigroup Radiation Diffusion

Radiation diffusion in individual mode solves an active-only implicit system (`N_active` rows for grey diffusion; `N_active * N_groups` rows for multigroup):

- Active--active faces couple unknown rows; active--passive faces place passive primitive state on the right-hand side; passive--passive faces are skipped.
- **Passive boundary policy (`RICH_MG_INDIVIDUAL_PASSIVE_POLICY`):**
  - `dirichlet` (default): freezes passive radiation state in the active-row RHS and tracks the omitted interface transfer in a rollback-safe defect ledger (`IndividualRadiationDefectAccounting`), requesting passive wakes when local/event synchronization targets are crossed.
  - `legacy`: applies immediate equal-and-opposite passive conserved commits and wakes modified passive recipients.
  - `shadow`: experimental owner-held shadow reservoirs.
- **Transactional fractional retry:** A failed positivity, Fleck-factor, diagonal, or solver check rolls back active/passive/accounting state, halves the candidate fraction, and sets a safe ceiling with an eight-acceptance recovery cooldown. Attributed cell-local rejections limit only the failing stable cell IDs rather than the entire active set. Multigroup Compton failures attempt a split absorption-only + local Compton retry before halving.
- **Cell-block Jacobi preconditioner:** Multigroup diffusion extracts and LU-factors the same-cell `N_groups x N_groups` block (with scalar Jacobi fallback for singular/unsafe blocks and zero extra MPI communication), solving for corrections `x = x0 + delta`.
- **All-active fast path:** When every globally owned cell is active with matching intervals and canonical mapping, grey and multigroup diffusion collectively delegate to the global matrix path.
- **Grey momentum positivity (`RICH_RADIATION_MOMENTUM_POSITIVITY=1`, default on):** Lumps positive velocity-term excess onto the diagonal and applies energy-conserving kinetic and thermal caps to prevent negative radiation energy solutions in stiff velocity-coupled regimes (set `0` to disable; failing cells print `RICH_RADIATION_MOMENTUM_FAILURE` when `RICH_RUNTIME_LOG=detailed`). Note also that `Diffusion::implicit_enthalpy_advection_` is a global-step opt-in only and throws if enabled under individual timesteps.

### Monte Carlo Exclusion

`RadiationMCStep` sets `supportsIndividualTimeSteps() == false`. Calling `EnableIndividualTimeSteps()` together with `RadiationMCStep` (in either order) throws `std::invalid_argument`:

```text
Physics step 'radiation-mc' does not support individual timesteps:
Monte Carlo radiation transport, including IMC and DDMC, requires global timesteps
```

Keep the global integrator (do not call `EnableIndividualTimeSteps()`) for IMC or DDMC simulations. Multigroup diffusion with Compton coupling (`MultigroupDiffusion`) remains supported.

## Local AMR and Synchronized Box Growth

- **Event-local AMR:** Register a callback with `simulation.SetIndividualAMR(callback)` receiving `IndividualStepContext const&` and returning an `IndividualAMRChangeSet` keyed by stable cell IDs. Refinement and derefinement conservatively remap mass, momentum, energy, radiation energy, and scheduler/predictor/acceleration state, followed by neighbor-bin closure.
- **Domain-box growth:** Use `BoxGrowthDue(sim, min_velocity)` to detect when expansion is needed, call `simulation.RequestSynchronizedIndividualEvent()`, and on the synchronized boundary call `UpdateBoxSynchronized(...)` (which delegates to `Simulation::GrowDomainAtSynchronizedIndividualState(...)` and notifies the adaptive controller via `NotifyDomainChanged()`). See [AMR](AMR) for global `UpdateBox` usage.

## Adaptive Integration Mode

`Simulation::SetAdaptiveIntegrationMode(true, options)` (or `RICH_INDIVIDUAL_ADAPTIVE_MODE=1`) lets RICH switch dynamically between global stepping (`timeAdvance2` with point exchange and load balancing) and individual events at synchronized boundaries:

- **Potential-gain gate:** Periodically evaluates per-cell hydro/source/grey-radiation limits on global steps to compute the ideal speedup bound `N / sum_i 2^(-bin_i)`. If below `adaptive_gain_minimum` (default `1.5`), probing is skipped.
- **Realized throughput probes:** Compares simulated time per wall second across dwell and bounded probe windows, adopting the faster mode when it beats the current mode by `adaptive_margin` (default `1.15`).
- **Driver hooks:** `Simulation::AdaptiveIntegrationModeWillEnable(requested)`, `SetGlobalPostStep(callback)`, `SetAdaptiveDecisionsDeferred(bool)`, and `StateSynchronized()`.

## Restarts and MPI Behavior

- **HDF5 checkpoints:** Write full simulation checkpoints (`WriteSimulation` / `ReadSimulation`, not `WriteSnapshot3D` / `ReadSnapshot3D`) only between completed `Simulation::step()` calls. Individual checkpoints store canonical conserved extents alongside a versioned `/individual_time_steps` group (time origin, quantum, current tick, options, per-cell ticks/bins/pending sources, point velocities, cached accelerations, gravity half-kick flags, radiation repair/defect ledgers, and last partial-mesh target IDs).
- **MPI collective rules:** Ranks with zero active or zero owned cells still enter all mesh, physics, retry, and acceptance collectives. Because partial builds suppress point migration, MadVoro routes ghost range queries via a distributed octree of actual point positions. Explicit rebalancing (and the active-Hilbert cache) migrates primitives, extensives, scheduler state, and registered radiation/gravity buffers by stable cell ID.

## Structured Runtime Logging

Every accepted global step or individual event writes a rank-0 six-line summary block (`RICH_STEP`), rejected candidates write a three-line block (`RICH_RETRY`), and topology-changing AMR writes a single `RICH_AMR` line:

```text
RICH_STEP mode=individual cycle=42
  time   | t_start=1 | t_end=1.1 | event_dt=0.1 | applied_dt_min=0.1 | applied_dt_max=0.1 | next_event_dt=0.2
  work   | active_cells=160 | total_cells=1000 | active_bins=[bin=0,count=128,dt=0.1; bin=1,count=32,dt=0.2]
  phases | step_s=2.100000 | hydro_s=1.000000 | gravity_s=0.000000 | radiation_s=0.900000 | amr_s=0.200000
  mesh   | mesh_s=0.300000 | mesh_builds=2
  source | source_s=0.400000 | source_pct=19.047619 | source_calls=2
```

Control verbosity and terminal coloring with `RICH_RUNTIME_LOG` (`summary` default | `detailed`) and `RICH_RUNTIME_COLOR` (`auto` default | `always` | `never`; respects `NO_COLOR`).

## Runtime Environment Variables

All runtime toggles are validated collectively across MPI ranks (mismatches throw):

| Variable | Default | Effect |
|----------|---------|--------|
| `RICH_RUNTIME_LOG` | `summary` | `summary` (structured blocks only) or `detailed` (adds source halves, per-rank stats, routine diagnostics) |
| `RICH_RUNTIME_COLOR` | `auto` | `auto` (TTY unless `NO_COLOR` set), `always`, or `never` |
| `RICH_INDIVIDUAL_ADAPTIVE_MODE` | unset | Boolean override for `SetAdaptiveIntegrationMode()` |
| `RICH_INDIVIDUAL_MAX_BIN_SPREAD` | `2` | Integer in `[-1, 64]`; caps bins at `initial_bin + K` (`-1` disables cap) |
| `RICH_VERIFY_PARTIAL_BUILD` | `0` | Strict boolean forcing full-vs-partial geometry parity check at every partial build |
| `RICH_INDIVIDUAL_MASS_LOSS_FRACTION` | `0.25` | Number in `(0, 1]`; maximum mass fraction removable in one step |
| `RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION` | `0.5` | Number in `(0, 1]`; maximum thermal-energy fraction removable in one step |
| `RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION` | `0.25` | Number in `(0, 1]`; passive conserved-change wake threshold |
| `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION` | `0.25` | Number in `[0, 1]`; approaching-pair generator closure limit (`0` disables) |
| `RICH_MG_INDIVIDUAL_PASSIVE_POLICY` | `dirichlet` | `dirichlet`, `legacy`, or `shadow` passive boundary treatment for diffusion |
| `RICH_RADIATION_MOMENTUM_POSITIVITY` | `1` | `1` (default) enables positivity-preserving velocity-term lumping and energy-conserving caps in grey diffusion (`0` disables) |
| `RICH_INDIVIDUAL_PERF_TRACE` | `0` | Strict boolean enabling detailed per-phase individual performance trace records |
| `RICH_INDIVIDUAL_STATE_HASH` | `0` | Boolean enabling deterministic state hash diagnostics |

## Unit and Regression Tests

Build and run the dedicated individual-timestep unit test:

```bash
./build_rich.sh gnuDebug \
  --test_name=tests/newtonian/three_dimensional/individual_time_steps \
  --build-subdir=individual_time_steps --jobs=8

cd tests/newtonian/three_dimensional/individual_time_steps
../../../../build/gnuDebug/individual_time_steps/rich
test -f test_passed.res
```

Registered dual-mode (`serial mpi`) individual-timestep regression tests include:

- `individual_time_steps_unit` (1 / 4 ranks, `--energy_groups_num=4`) -- wraps `tests/newtonian/three_dimensional/individual_time_steps/` (~40 legacy scheduler/closure/sparse-solver contracts + drop-in adaptive API + auto-sync snapshots + mid-ITS restart + all 4 online auto-tuners + 2-ply wake conservation + struct/FPE hygiene).
- `individual_hydro_multiscale` (1 / 64 ranks) -- multi-scale 3D moving-mesh Sedov blast with shear + passive tracer, `AutoPartial` Voronoi (0 hard fallbacks), Active-Hilbert `auto_rebalance`, 0-active MPI ranks, auto-sync snapshot + restart, exact conservation, and Global parity.
- `individual_self_gravity_fmm_amr` (1 / 64 ranks) -- Lane–Emden $n=3/2$ polytrope with 1-line `SetAdaptiveIntegrationMode(true)` Global→ITS switch, incremental FMM (`P=4, \theta=0.5`) target pruning with 0 warm LET rebuilds, permanent + one-shot AMR, gravity box growth, and direct-sum gravity spot-checks.
- `individual_radhydro_multigroup` (1 / 32 ranks, `--energy_groups_num=16`) -- Stage A Grey FLD + directed `DiffusionForce` + grey Compton and Stage B 16-group MG FLD + MACE Compton + Superbee Doppler + AMR + post-AMR all-active fast path + Dirichlet defect ledger + mid-run restart, both vs. Global references.

Additional registered individual-timestep infrastructure tests (`amr_random_individual`, `individual_box_growth`, `segmented_hilbert_ownership`, and `suppressed_exchange_ghosts`) can also be listed with `./regression_tests/run_all.sh --list-tests`. The standalone radiation-shock individual harness `regression_tests/cases/lane_radiation_shock_individual` is built directly via `build_rich.sh` (not registered in `run_all.sh`). See [Running Regression Tests](Running-Regression-Tests) and [Regression Test Catalog](Regression-Test-Catalog).

## See Also

- [Simulation Setup](Simulation-Setup) -- `Simulation`, `HydroStep`, and physics-step orchestration
- [Radiation Transport](Radiation-Transport) -- Grey/multigroup diffusion and Monte Carlo transport
- [Gravity](Gravity) -- Barnes-Hut and FMM self-gravity
- [AMR](AMR) -- Adaptive mesh refinement and `UpdateBox`
- [Output and Visualization](Output-and-Visualization) -- HDF5 snapshots and restarts
