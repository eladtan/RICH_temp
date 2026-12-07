# Handoff: RICH individual time steps on the 256-rank grey TDE

Written 2026-12-06 for an agent picking up the individual-time-step (ITS) work in RICH. It covers how the mode works
(with every physics component), what went wrong and how it was fixed, every benchmark and how it was run, the current
bottleneck, how performance is tested, and how each conclusion was reached. It is long on purpose. Parts A-C were
compiled from the sources named in each part; every number carries a source so it can be re-checked.

How to read it:

- Section 1 is the one-page state of play. Read it first.
- Part A explains the mode itself (architecture and physics).
- Part B is the history from August to the 2026-10-01 pause: defects, fixes, benchmarks, design decisions.
- Part C is the November performance campaign: methodology, every run, the bottleneck analysis.
- Part D is the synthesis: the current bottleneck (D1), the radiation stopping-rule study (D2), an operations
  cookbook (D3), standing rules (D4), open decisions (D5), suggested skills (D6) and an artifact index (D7).

Abbreviations used throughout: DIR = `docs/fixes/individual-timesteps-phase0-2026-11-18` (repo-relative), RUN =
`runs/M05R05MBH1e4MGComptonIndividual`, repo = `/home/elads/RICH-ablation-integration` (a git worktree, branch
`auto/20260929-2340-RICH-ablation-integr-0daf`). "LATE" = live or frozen window snapshot 75 (t = 48.836) to t = 49.2;
"MIDF" = frozen window snapshot 70 (t = 41.856) to t = 42.2; "whole run" = snapshot 70 to t = 50.

---

## 1. State of play (as of 2026-11-20, unchanged through 2026-12-06)

**Problem.** Grey (despite "MG" in directory names) Compton TDE M05R05MBH1e4 on 256 ranks (16 nodes x 16 cores),
driver `runs/BaseTDEComptonIndividual/test.cpp`, run directory RUN. The production comparison is the late TDE from
snapshot 70 (t = 41.86) to t = 50: about 4,700 events, 11-12.8 M cells.

**Where performance stands.**

| Milestone | Whole run snap70 -> 50, total step seconds | Source |
|---|---:|---|
| G50, global time steps (September reference, d25g, `rich_s20`, positivity off) | 29,173 s | Part B §3.9 |
| TDE_P1, first ITS run meeting the goals (2026-10-01, d25g, `rich_s39`) | 16,531 s (1.765x faster than G50) | Part B §3.9 |
| J1 (M18G), global time steps, November (`rich_s41`, positivity on, socket d26g) | 35,360 s (wall 10:01) | Part C §3a |
| J2 (M18R), ITS with P1's settings, November (`rich_s41`, core d26g) | 18,919 s | Part C §3a |
| F44, s44 speed-up campaign baseline (2026-11-18) | 17,593.5 s | DIR/campaign_log.md |
| F47, partial-mesh fixes F1-F3 on (2026-11-19) | 16,220.6 s (wall 4:42:05) | DIR/campaign_log.md |
| **F51, bottleneck-plan bundle (2026-11-20)** | **14,037.4 s (wall 4:05:32), -13.5% vs F47** | DIR/campaign_log.md |

TDE_P1 and the November runs used different binaries and settings, so compare within each era. F51 against F47 and
F44 is a same-node comparison (d26g[121,123-137]): -20.2% against F44. Against the November global run J1 (different
d26g nodes) F51 is 2.52x faster in step time and 2.45x in wall time.

**Code and publication.**

- All ITS source work is committed and pushed (2026-11-20): RICH `origin/codex/individual-timesteps` at `4f239cada`
  (commits `8f53ce7f1`, 41 code files, and `4f239cada`, gitlinks), MadVoro `75a0f33`
  (`codex/individual-timesteps`), mpi_utils `6d49ebb` (`codex/baseline-individual-timesteps-20260825`), spatial_ds
  `5988a13` (`codex/individual-timesteps`). The committed source equals the s53 build (`DIR/s53.patch`).
- Not committed by design: docs (`docs/user-guide/individual-timesteps.md`, two fix notes), `RUN/submit.sh`, all of
  DIR, binaries, generated outputs, `.codex/` directories.
- Known gap: the RICH tree records `source/utils/hdf5` at `f3c26ed`, which is not on the EasyHDF5 remote (since
  2026-08-25). The user has not yet decided whether to push it (proposed: a new branch
  `codex/baseline-individual-timesteps-20260825`).
- Every new switch defaults to the old code path. The adopted bundle exists as **environment settings**, not code
  defaults: `DIR/f51_long_env.txt` (35 assignments, listed in D3). Making them defaults is a pending user decision.
- The production symlink `RUN/rich -> rich_fmm_throttle_20260920` and the production data directories
  (`/data/users/elads/TDE_individual_dt`, `TDE_global_dt`) are off limits to agents.

**Binaries** (all in RUN, each with `<name>.provenance.txt` and a patch in DIR):

| Binary | sha256 prefix | Content |
|---|---|---|
| `rich_s44_20261118` | 4ef8c339 | s41 + November speed-up campaign (merged plan 2026-11-18) |
| `rich_s46_20261119` | 108e6355 | + partial-mesh F1, F2 (off) |
| `rich_s47_20261119` | 7a4c9c39 | + F3 (off) |
| `rich_s48_20261119` | fd7ab0d1 | + forced radiation rejection test seam |
| `rich_s49_20261119` | 7122f8b1 | + bottleneck wave 1: D2 timers, shadows, capture, bitwise fixes |
| `rich_s50_20261119` | df3e6add | + wave 2: closure fast, AMR removal fast, radiation partial setup fast, hydro target passes, all-active identity, segment-work auto |
| `rich_s51_20261120` | b28f973a | + PostCG FE_INVALID trap fix (**F51 ran on this**) |
| `rich_s52_20261120` | 23dfc1e1 | + wave 3 hydro (flux passes, ghost slope request, sparse cell update) |
| `rich_s53_20261120` | 658d55c1 | + target-weighted ownership plan (**= committed source**) |
| `rich_s54_20261120` | e21e7cb0 | + `RICH_MG_DISTRIBUTED_STEP_LIMIT` (rejected; switch removed from source; binary kept as a record) |

**Decisions taken by the user in November:** adopt the s49/s50 bitwise fixes plus ownership weight beta = 1 as
settings (F51); reject the looser radiation stopping rule and remove its switch; keep wave 3 (s52) and the
target-weighted plan (s53) off (neither met its gate).

**Open decisions** (details in D5): make the F51 settings code defaults; AMR cadence; whether to accept the rise in
radiation rejections (F51 72 vs 51-66); whether to audit branch-guarded floating-point operations; whether to push
the EasyHDF5 commit; what to attack next (the recommendation is a finer phase profile of partial events).

**The one-line bottleneck summary.** After the November fixes, partial events cost about 1.8 s each and still make up
55% of step time (7,659 of 14,037 s in F51); the busiest rank's work is about twice the mean rank's, yet balancing
active targets better (s53) no longer shortens them, so what bounds a partial event now needs a finer phase-level
profile. All-active events (5,371 s) are balanced but spend about a third of their time in MPI, and their dense
radiation solves need about 3x the iterations of a global solve. Details in D1.

---

# Part A: How individual time stepping works (architecture and physics)

_Original title: Individual (per-cell, power-of-two binned) time stepping in RICH: how it works_

These notes describe the worktree at `/home/elads/RICH-ablation-integration` as it is on disk (2026-12-06). Unless a line says otherwise, every path is relative to that root, and a line number points at the start of the relevant function or block. Claims marked **[inferred]** come from reading the control flow, not from a comment or a doc that states them. I read `docs/user-guide/individual-timesteps.md` (1456 lines) in full. Where it disagrees with the code, that is noted inline and collected in section 12.

---

## 0. Event loop at a glance (the actual code order)

`Simulation::step()` sends individual mode to `stepIndividual()` and then calls `adaptiveAfterStep(Individual)` (`source/newtonian/three_dimensional/simulation/Simulation.cpp:5112-5122`). One call advances one **synchronization event**. The order in `Simulation::stepIndividual` (`Simulation.cpp:7423-8847`) is:

1. **First call only: scheduler initialization.**
   - The anchor grid, the first interval, the entry point velocities and a full neighbour-bin closure are set up (`7433-7508`).
   - A pre-first-event rebalance can run here. It is off by default (`7549`, `6023-6060`).
2. **Pick the event tick.** One `MPI_MIN` over the ranks' next end ticks, packed together with consistency checks on the force-all-active latch, the current tick and any requested synchronized event (`7561-7594`).
3. **Build the event context.** `prepareEvent(cells, event_tick)` marks as active every cell whose `end_tick == event_tick` (`IndividualTimeStep.cpp:661-733`).
4. **Optional all-active overlay.** This happens when an all-active event was requested (`RequestSynchronizedIndividualEvent`) or when the force-all-active threshold or latch fires. The context is prepared again with `force_all_active=true` (`Simulation.cpp:7611-7742`).
5. **Active-Hilbert / segmented load balance.** This runs before physics and can migrate cells and re-prepare the context (`7743-7745`, `6326-~7420`).
6. **Physics.** Each `PhysicsStep::stepIndividual(context)` runs in registration order. For the TDE that is hydro (which also carries gravity as a source term) and then radiation (`7844-7885`).
7. **Post-physics callback.** For the TDE this is the centre sink (`7895-7903`; `runs/BaseTDEComptonIndividual/test.cpp:2173-2177`).
8. **Limits and wakes from each step.**
   - `suggestIndividualTimeSteps` gives per-active-cell limits.
   - `suggestIndividualWakeDeadlines` gives passive wake deadlines (radiation).
   - `suggestIndividualChangeWakes` gives passive conserved-change wakes (hydro).
   - Source: `Simulation.cpp:7929-7951`.
9. **Hydrodynamic signal-wake tree.** It also runs the periodic full-source sweep (`limitIndividualTreeWakeTimeSteps`, `7953-7961`; implementation from `991`).
10. **Scheduler commit.** `commitEvent(context, tess, cells, limits, signal wakes, change-wake ratios)` chooses the new bins, applies passive lowering and wakes, propagates neighbour bins and applies the bin-spread cap (`8047-8052`; `IndividualTimeStep.cpp:746-1005`).
11. **Full-source-sweep bookkeeping and clock.** The sweep record is written, then the clock advances: `tracker.time = event_time` (`Simulation.cpp:8200-8241`).
12. **Individual AMR callback.**
    - If any rank changed the mesh: `applyAMRChangeSet`, then `refreshCurrentAccelerationCaches` (one full gravity solve), then `afterIndividualAMR` hooks.
    - Otherwise: a full neighbour-bin closure only.
    - Source: `8250-8373`.
13. **Automatic owned-cell rebalance.** Only when active-Hilbert balancing is off and `RICH_INDIVIDUAL_AUTO_REBALANCE=1` (`8375-8489`).
14. **Conserved-change wakes.** `finalizeChangeWakes`: each woken cell joins the next already-scheduled event (`8490-8520`).
15. **Next event.** The next tick (`MPI_MIN`) sets `tsc->SetTimeStep(next_dt)`. Then come the step report, the optional `INDIVIDUAL_STATE_HASH`, and `tracker.updateCycle()` (`8521-8846`).

There is **no event-level rollback**: `stepIndividual` contains no try/catch **[inferred from reading 7423-8847]**. Only radiation candidates are transactional (section 4.5). Any hydro invalid state throws and ends the run (section 7.4).

---

## 1. Time bins, ticks, anchor, scheduler

### 1.1 Data model

**Options** (`IndividualTimeStep.hpp:42-57`):

| Option | Default | Notes |
|---|---|---|
| `time_quantum` | 0 | Non-positive means derive it |
| `initial_bin` | 30 | Also called the anchor bin |
| `maximum_bin` | 40 | Must be ≤ 62 |
| `maximum_neighbor_bin_difference` | 1 | |
| `full_source_sweep_interval_minimum_steps` | 128 | |
| `mesh_build_policy` | `AutoPartial` | |
| `partial_build_fraction` | 0.5 | |
| `verify_partial_build` | false | |
| `force_synchronized` | false | |

The TDE driver sets 30, 40, 1 and `AutoPartial` (`test.cpp:2180-2184`). `RICH_TDE_INDIVIDUAL_SCHEME=full-variable|full` switches to `FullReference` and, for `full`, to `force_synchronized` (`2185-2212`).

**`CellTimeState`** (`IndividualTimeStep.hpp:59-90`) holds:
- stable `cell_id`;
- `begin_tick`, `end_tick` and `last_primitive_tick` (all 64-bit integers);
- `time_bin`;
- `pending_neighbor_bin`;
- `point_velocity` (the generator velocity committed for the current interval);
- `cached_acceleration` and `gravity_half_kick_pending`;
- `change_wake_pending` / `change_wake_ratio` (live only within an event);
- `radiation_accuracy_limit` (for anchor subcycling).

**Bin arithmetic:**
- A bin lasts `ticksForBin(b) = 2^b` ticks (`IndividualTimeStep.cpp:2194-2199`), so `dt(b) = q * 2^b`.
- Floating-point time exists only at the physics interface: `event_time = time_origin + q*tick` (`prepareEvent`, `680-685`).
- `context.anchor_time_step = q * 2^initial_bin` (`685`).

### 1.2 Quantum, anchor and anchor margin

`initialize(cells, t, initial_dt, anchor_dt)` (`IndividualTimeStep.cpp:573-640`):
- `q = anchor / 2^initial_bin`, where `anchor = anchor_dt > 0 ? anchor_dt : initial_dt`.
- On an anchor grid, every cell's first bin is the coarsest bin not longer than `initial_dt` (`quantizeTimeStep`). It is also capped at `initial_bin + K` when the bin-spread cap is on (`605-615`).
- An explicit `time_quantum` conflicts with an anchor and throws (`584-585`).

The caller is `Simulation.cpp:7456-7493`:
- `anchor_margin m = IndividualBinAnchorMargin()`. It is read from `RICH_INDIVIDUAL_BIN_ANCHOR_MARGIN`, defaults to **0.8**, must lie in [0,1] and is agreed across ranks (`Simulation.cpp:51-74`).
- `anchor_dt = m * individualAnchorReference()`.
- The reference is `min(last global step's uncapped CFL/source suggestion, entry CFL reference)` (`4982-4989`).
  - The global suggestion is stored after every global step, before the post-step AMR (`5358-5368`).
  - The entry reference is the tightest CFL limit on the switch state, computed with the entry generator velocities (`hdsim_3d.cpp:3332-3383`).
- `m = 0` reproduces the pre-2026-09-27 behaviour: the anchor is the (possibly ramped) global step.
- The first interval is `min(global dt, entry_bound)`. `entry_bound` is the minimum over steps of `individualEntryIntervalBound()`, i.e. the synchronized wave-speed, source and drift limits with the entry velocities (`Simulation.cpp:7470-7481`; `hdsim_3d.cpp:3387-3419`).
- Rank 0 prints `RICH_INDIVIDUAL_BIN_ANCHOR ... anchor_dt=... first_interval=...` (`7494-7502`).
- `RICH_INDIVIDUAL_REANCHOR=2` is a shadow only. It reports when a re-anchor would trigger and acts on nothing; value 1 is reserved (`Simulation.cpp:3521-3599`).

### 1.3 Bin-spread cap

`RICH_INDIVIDUAL_MAX_BIN_SPREAD = K` (default **2**, −1 off, range [−1,64], agreed across ranks; `IndividualTimeStep.cpp:62-85`).
- No cell may sit above `min(maximum_bin, initial_bin + K)`, so no interval exceeds 2^K anchor intervals.
- `applyBinSpreadCap` runs last in every commit and after a restore (`1007-1059`, `1323`).
- A capped cell's end is `binnedEndTick(...)` (section 1.5).
- A common ceiling cannot widen any neighbour difference, so no closure follows (comment at `1011-1019`).
- History: the cap was originally finest-bin + K. That let one pinned bin-26 cell hold 8.9 M cells at bin 28 (job 10222326), so it was rebased on the anchor.

### 1.4 Choosing a cell's bin

**Quantization.** `quantizeTimeStep(limit)` returns the largest b with `2^b ≤ floor(limit/q)`, saturating at `maximum_bin` (`2231-2273`). A limit below one quantum throws `"Individual timestep limit ... is below the configured time quantum"`.

**Commit rule for an active cell** (`chooseNextBin`, `2275-2290`):
- A decrease to the desired bin takes effect immediately.
- An increase is at most one level, and only when `event_tick % 2^(bin+1) == 0` (the interval is aligned).
- The new `end_tick = nextAlignedTick(event_tick, bin)` (`2201-2208`), so cells return to the shared power-of-two phase.
- If the cell's completed interval was shorter than its bin (wake, catch-up, terminal clamp, forced overlay), the bin is preserved: the interruption is not treated as a timestep estimate (`880-886`).

**Where the per-cell limit comes from.** It is the minimum over all steps, applied to active cells. The cadence-trace categories enumerate the sources (`Simulation.cpp:8055-8058`):

| Limit | Definition | Source |
|---|---|---|
| Hydro CFL | `cfl * min(width, V/max_face_area) / max_f(c_s + abs(n·(v − w_f)))`, with face velocities from the newly installed point velocities (TDE cfl = 0.4) | `CourantFriedrichsLewy.cpp:339-388`; `test.cpp:2142` |
| Source (gravity) | `sourcecfl * sqrt(width/abs(a))`, sourcecfl = 1 | `ConservativeForce3D.cpp:228-237, 326-341` |
| Mesh drift, mass loss, thermal loss | see section 7 | `hdsim_3d.cpp:6243-6482` |
| Radiation (grey) | `min(applied_dt*0.15/diff, 2*nominal_dt)`; diff is the relative radiation-energy change with a 0.05 equilibrium factor when abs(T_gas − T_rad) < 2% and a ×0.2 factor when Fleck < 0.4 | `Diffusion.cpp:555-593` |
| Radiation, optional | relative-increment limit (section 4.6) | |
| Radiation, retry | retry-fraction limiter when `RETRY_LIMITS_BINS=1` (section 4.5) | |
| Scheduler | neighbour closure, wakes, synchronization, one-bin growth cap | |

**Hydro reason codes.** `HDSim3D::individual_limit_reason_` records 1 hydro, 2 drift, 3 mass, 4 thermal (`hdsim_3d.cpp:6151-6155, 6301, 6438, 6458`). `RICH_INDIVIDUAL_CADENCE_TRACE=1` prints which step set each limit and why the finest bin was assigned (`Simulation.cpp:7905-8199`).

### 1.5 Lowering a bin mid-interval: `binnedEndTick`

`binnedEndTick(begin, event, bin)` (`IndividualTimeStep.cpp:2210-2229`):
- If the new bin's allowance `begin + 2^bin` is still ahead: `end = min(nextAligned(event, bin), begin + 2^bin)`. This fixes the old relabel bug, where a cell carried bin 36 but ran a bin-37 interval.
- If the cell is already past the allowance ("overdue"): it is sent to the next tick of the finest occupied bin (`minimum_occupied_bin_`, refreshed collectively with `MPI_MIN` at every commit, `1497-1529`). Such ticks already carry events, so the cell joins one instead of creating a new one.
- `INDIVIDUAL_BIN_OVERRUN` reports cells that still complete more than their allowance (`commitEvent 845-867, 968`).
- `RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL` (default **on**): an overdue cell that completes at least its bin length counts as a nominal completion, so it becomes a wake/propagation source. EQENV sets it to 0 (`IndividualTimeStep.hpp:22-28`, `.cpp:735-744, 868-872`).

### 1.6 Events, partial versus all-active, synchronized events

- **The event tick** is the global minimum `end_tick`. Ranks with no active cells still enter every collective (`Simulation.cpp:7561-7594`).
- **A partial event** has active ⊂ owned. **An all-active event** has every owned cell active, either naturally or because of the overlay.
- **The overlay:** forced cells advance from their own `begin_tick` to the event tick (`prepareEvent 707-721`).
  - `RICH_INDIVIDUAL_FORCE_ALL_ACTIVE_MIN_BIN` / `_LATCH` (default off) promote a partial event when the largest active interval ≥ 2^minbin ticks. The latch is monotonic and checkpointed (`Simulation.cpp:2241-2286, 7611-7742`).
- **Synchronized state:** every cell has `begin_tick == last_primitive_tick == current_tick` (`IndividualStateSynchronized`, `3439-3467`).
  - Drivers obtain one with `RequestSynchronizedIndividualEvent()` (`3425-3437`), which creates a one-shot all-active overlay.
  - The TDE uses it for snapshots (`test.cpp:2675-2700`), box growth (`2856-2875`) and adaptive switches to global (section 9).

### 1.7 Wakes and re-binning

**(a) Hydrodynamic signal wakes** (tree; `Simulation.cpp:991-1806`).
- Pair signal time = `max(min_wake, d / (c_s,target + c_s,source + max(0, closing speed)))`, i.e. the AREPO signal speed, with no light-speed cap (`570-614`).
- Distances are centroid-to-centroid. Active centroids come from the event mesh; passive centroids are predicted.
- Only cells that completed their retained physical bin seed new wake solves. The result is a separate `signalWakeDeadlines` vector that shortens `end_tick` but never changes `time_bin` (`IndividualTimeStep.cpp:937-966`).
- `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE`:
  - 0 (default): rebuild the distributed routing tree on every call.
  - 1: reuse the tree under an escape bound.
  - 2: adaptive, choosing by measured seconds.
  - Source: `Simulation.cpp:1466-1503, 1592`.

**(b) Full-source sweep.** Every `full_source_sweep_interval_minimum_steps` (default 128) widths of the finest occupied bin, all owned cells are treated as sources against all passive targets.
- Override: `RICH_INDIVIDUAL_FULL_SOURCE_SWEEP_INTERVAL`.
- Log record: `RICH_FULL_SOURCE_SWEEP` (`Simulation.cpp:2043-2087, 8200-8239`).

**(c) Radiation passive wakes** (section 4.4).

**(d) Conserved-change wakes** (section 7.2).
- They are applied after AMR and load balance.
- They join the next already-scheduled event and never create one, under the default `RICH_INDIVIDUAL_CHANGE_WAKE_RULE=next_event`. `spacing_ticks` is the reference rule (`IndividualTimeStep.cpp:1333-1495`).
- `stepIndividual` throws if the wakes changed the next event (`Simulation.cpp:8528-8529`).

**(e) Neighbour-bin propagation.** In each commit:
- Every cell whose bin decreased, and every nominally completing cell with a pending request, is a source.
- One face layer is processed: a neighbour above `source + 1` drops to `source + 1` via `binnedEndTick`.
- Sources are snapshotted and remote requests are exchanged by stable ID before anything is applied, so there is no same-event cascade.
- A reduced target records `pending_neighbor_bin` and becomes a source only after it completes its nominal interval (`IndividualTimeStep.cpp:982-992, 2328-2742`; requests applied at `2559-2620`).
- A **full fixed-point closure** runs after initialization, restart and AMR, and at every event that ends in `enforceNeighborBinClosure` (`1870-1936`).
- Speed and verification switches: `RICH_INDIVIDUAL_CLOSURE_FAST` (0 reference, 1 fast, 2 both compared), `RICH_INDIVIDUAL_CLOSURE_SCAN` (0/1 skip when clean/2 shadow), `RICH_INDIVIDUAL_SCHEDULER_COUNTS` (0/1/2 tracked occupancy counts) (`87-146`).

**(f) Lowering a passive cell at commit.** If a step supplied a finite limit for a passive cell (cause 0), the cell is lowered with `binnedEndTick` (`908-935`).

**(g) Terminal clamp.** `clampToTerminalTick` makes an exact output time an event (`1061-1086`; TDE `test.cpp:2648-2672`).

Lowering statistics are collected per cause (0 passive, 1 closure, 2 AMR merge, 3 spread cap) in `ChangeWakeFinalization` and printed as `INDIVIDUAL_EVENT_DEADLINE` under the cadence trace (`Simulation.cpp:8499-8519`).

---

## 2. The partial mesh

All of this is in `HDSim3D::timeAdvanceIndividual` (`source/newtonian/three_dimensional/hdsim_3d.cpp:3562-~5900`), inside `build_event_mesh_impl` (`4103-~5060`).

### 2.1 When partial meshes are used

`partial_requested = AutoPartial && source supports partial meshes && no spherical projector && !globally_all_active` (`3697-3700`).

A full build happens when (`full_build` at `4108-4131`; threshold at `4173-4208` and `~4981-4988`):
- the event is all-active;
- the policy or source term requires full geometry;
- a full mesh was requested after a migration (`RICH_INDIVIDUAL_FULL_MESH_AFTER_MIGRATION`, default 0);
- the partial build throws, the mapping invariant fails, a remote request is invalid, or the parity check fails;
- the **closure threshold** is exceeded. It is checked on the seeded target and again after closure additions ("expanded closure threshold"):
  - per rank (default): `any_rank(target > fraction * owned)`;
  - `fraction = partial_build_fraction` (0.5), or `RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION`;
  - or a measured cost model with `RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE=1`;
  - `RICH_INDIVIDUAL_PARTIAL_THRESHOLD_GLOBAL=1` judges on global sums instead (measured worse; kept for comparison).

Both builds use `BuildParallel/BuildPartiallyParallel(points, …, true, true)`, i.e. **no rebalance and no point exchange** on the individual path (`4120, 4235`). Ownership changes only through explicit migrations (section 8). MadVoro therefore routes ghost queries by actual point positions; see the guide's "MPI behavior" section.

### 2.2 Targets, seeding and ghosts

The target for an event (`3797-4074`, `4140-4171`) is built as follows:

1. **Depth 0:** the active cells.
2. **Previous halo:** every endpoint of a face that touched an active cell on the previous event mesh, using the previous activity mask synchronized across ranks.
3. **Adjacency-cache shells** (`RICH_INDIVIDUAL_ADJACENCY_SEED`, default on).
   - The cache records each cell's face neighbours (stable ID + owner rank) from the last event mesh that contained it (`5388-5448`).
   - Depth-1 cells are the cached neighbours of active cells; depth-2 cells are the neighbours of the depth-1 cells. Remote neighbours are requested from their owners with one `MPI_Exchange_all_to_all` per shell.
   - `RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS` = `auto` (default), 2 or 3. **Auto means 3 shells under segmented (non-positional) Hilbert ownership and 2 otherwise** (`4026-4064`).
   - With the seed on, the old warm start from the previous accepted target is not used. It grew without bound (`3803-3826`).
4. **Batch supports** (`RICH_INDIVIDUAL_CLOSURE_BATCH_SUPPORTS`, default on): a cell the closure adds at depth 1 brings its cached local neighbours in as depth-2 supports in the same batch (`3778-3786, 4325-4362`).

After AMR or a migration, the cache is replaced by captured adjacency when one of these is set:
- `RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE=1` (F2; `AMR3D.cpp:30-40`; installed at `Simulation.cpp:8354-8357`);
- `RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=1` (F3; `Simulation.cpp:5428-5470, 5655-5746`).

Otherwise `afterIndividualAMR`/`afterLB` drop it (`HydroStep.cpp:86-90, 133-137`).

### 2.3 The closure loop

Each attempt runs `BuildPartiallyParallel(points, target)`; all predicted generators stay eligible as geometric neighbours. An `ActiveMeshView` maps mesh-local indices to canonical owned indices (`4219-4318`). Then:
- Depth < 2 cells are expanded on this mesh.
- A new neighbour, local or remote, is an **addition**. Remote ghosts are requested from their owner by canonical index plus requested depth, so a newly appearing cross-rank face makes its endpoint a target on its owner (`4421-4566`).
- A **depth decrease** on an already-built cell is a **promotion**.
- `RICH_INDIVIDUAL_CLOSURE_REEXPAND` (default off; production 1): when no rank added a cell but some rank has remote promotions, the expansion repeats **on the same mesh** until no depth changes. The mesh is rebuilt only if some rank added a target (`4428-4594`).
- Closedness check: every active cell is in the view, every face neighbour of an active cell is either a target or a properly owned ghost, and the result is agreed with `all_ranks` (`4725-4775`).
- If additions exist, they are appended and the threshold is re-checked. The loop then rebuilds (`~4981-4995`).
- Parity verification: `options.verify_partial_build` or `RICH_VERIFY_PARTIAL_BUILD=1` compares the partial mesh against a full reference build (`4215-4218`, parity block `~4840-4960`).
- `RICH_INDIVIDUAL_REEXPAND_VERIFY` checks re-expansion against a rebuild (`80-100, 4790-4835`).

**Restart restore.** The target of the last partial mesh is checkpointed (by stable ID) and rebuilt before the first resumed event; if that fails, a full build is used (`3701-3769`).

**Diagnostics.**
- `RICH_INDIVIDUAL_PERF_TRACE=1` prints one `INDIVIDUAL_MESH_BUILD` per build.
- `RICH_INDIVIDUAL_MESH_TRACE=1|2` (requires `PERF_TRACE`) adds per-attempt MadVoro traces, causes and **ghost-set digests**: `INDIVIDUAL_MESH_GHOST_ROUNDS` and `INDIVIDUAL_MESH_CAUSES`, with digests XOR-combined over ranks (`hdsim_3d.cpp:3577-3597, 1655-1900`).
- `MADVORO_CLOSEST_RANKS_RESTRICTED` (0 dense / 1 restricted / 2 both, compared; F1; `703-737`) changes only the cost of the ghost round-2 lookup.

---

## 3. Hydrodynamics in individual mode

Sequence inside `timeAdvanceIndividual` (phase numbers refer to `finish_phase`):

**3.1 First-half source.**
- The interval-start mesh exists only for the first-half source phase. When every rank's source can apply its first half from cache, no mesh is built and the kick is applied on the canonical arrays (`hdsim_3d.cpp:5159-5192`; `ConservativeForce3D.cpp:289-324`).
- "From cache" requires a conservative force without a mass-flux energy term and every active cell with a pending half kick (`ConservativeForce3D.cpp:272-287`). Switch: `RICH_INDIVIDUAL_FIRST_HALF_FROM_CACHE`, default on.
- Otherwise the first-half mesh is built at interval-start generator positions and `ApplyIndividual(FirstHalf)` runs on it (`5193-5355`).

**3.2 Generator prediction.** For **all** canonical cells, `all_points += w_i * event_dt` and `centroid += w_i * event_dt`, where `event_dt` is the event gap (`5357-5368`). Passive generators therefore move continuously with their committed velocity.

**3.3 Event mesh.** The event mesh is built (partial or full) at predicted positions. Active centroids are replaced by exact ones; passive centroids stay predicted. The gravity source points are these centroids (`5370-5387`).

**3.4 Fluxes** (`5455-5471`; `ConditionActionFlux1.cpp:458-527`).
- A face is processed if **either** endpoint is active.
- `face_dt = hydroFaceTimeStep = q*(T − max(k_left, k_right))`, where k is each endpoint's last activation tick. The flux therefore starts where the face's previous flux ended, so wakes do not double count (`IndividualTimeStep.cpp:517-534`).
- Reconstructed states are predicted to the face midpoint time `T − face_dt/2`. They use slopes, the moving face frame and each endpoint's **cached gravitational acceleration**, over the offset from that endpoint's primitive timestamp (`ConditionActionFlux1.cpp:474-509`).
- The flux uses the interval-start primitives and **the generator velocities that moved the mesh during the interval** (`point_vel` is gathered from `context.point_velocities` before they are replaced; comment at `hdsim_3d.cpp:5323-5333`).
- This fixes the 2026-09 defect in which coarse cells used freshly kicked velocities.

**3.5 Extensive update** (`DefaultExtensiveUpdater::UpdateIndividual`, `source/newtonian/three_dimensional/default_extensive_updater.cpp:538+`).
- Each face is evaluated once; equal and opposite conserved deltas go to both cells, including passive recipients.
- An inter-rank face has one deterministic owner, and a lone active endpoint owns its face (`788-794`). Deltas travel to remote ranks by stable ID.
- **Energy split:** a delta's thermal part is `ΔE − v·Δp + ½v²Δm`, using the velocity of the primitive the flux was reconstructed from (`744-757`). The running momentum was tried on 2026-09-18 and multiplied radiation negative-energy retries eightfold.
- Advected radiation uses a donor positivity limiter: outgoing transport is bounded by the energy present before the event (guide §Hydrodynamics).
- Invalid mass throws `INDIVIDUAL_HYDRO_INVALID_MASS*` (`ConditionExtensiveUpdater3D.cpp:69-173, 367`).

**3.6 Conserved-change accounting** (`hdsim_3d.cpp:5472-5630`). The pre- and post-flux mass, energy and thermal energy of every touched cell accumulate `mass_loss`, `thermal_loss` and absolute changes. These feed the guards in section 7.

**3.7 Primitive recovery** for active cells only, after all incoming deltas (`cu_.UpdateIndividual`, `5643`).

**3.8 New point velocities** (`5646-5727`).
- `pm_` (TDE: `RoundCells3D(Lagrangian, eos, chi=1.75, eta=0.005, cold=false, min_dw=1.25, dt_speed=0.01, max_v=150)`, `test.cpp:2085`) is evaluated from the recovered primitives on the event mesh.
- `ApplyFixIndividual` is used on partial meshes, `ApplyFix` on full ones. Both receive `event_dt` (`5685-5694`).
- **Only active cells replace their cached velocity.** That velocity moves the generator through the whole next interval and closes that interval's fluxes.
- **[inferred]** The roundness kick is therefore computed with the event gap but held for the cell's own (possibly much longer) interval. This is why the mesh-drift guard exists (comment at `5948-5959`).
- `RICH_INDIVIDUAL_HYDRO_TARGET_PASSES=1` (B10) restricts the RoundCells passes to active targets.

**3.9 Second-half source** on the event mesh (`5825-5839`), then the final recovery and scatter to the canonical arrays (`5845-5850`).

**3.10 Gravity masses.** After the flux deltas, `gravity_source_masses` is rebuilt from every canonical mass (`5631-5635`).

---

## 4. Radiation in individual events (grey `Diffusion` for the TDE)

### 4.1 Driver and solver choice

`RadiationStep::stepIndividual` (`simulation/steps/RadiationStep.cpp:961-1694`) wraps candidate retries around `RadiationDriver::stepIndividual` (`source/Radiation/RadiationDriver.cpp:6770-~10970`). The driver picks one of three solver paths:

| Path | When | What runs |
|---|---|---|
| Global fast path | Every owned cell active, all cell intervals equal and equal to the event interval (16 rejection bits OR-reduced, `6800-6965`) | The established global solver `step(...)` with `candidate_dt = fraction * dt`; logs `MG_INDIVIDUAL_ALL_ACTIVE_FAST_PATH` (`7004-7135`) |
| Distributed-active, **dense** | All targets active but unequal intervals (a forced overlay with catch-up intervals) | `solveDistributedActiveBiCGSTAB` on distributed active-row maps; only required remote active values are exchanged |
| Distributed-active, **sparse** | Partial events | Same solver as dense |

- The dense/sparse label is set at `8322-8323`; the solve is at `8361-8377`.
- `RICH_INDIVIDUAL_MAPPED_ALL_ACTIVE` (default on) allows a permuted owned mapping on the fast path (`5842-5850`).
- `RICH_MG_DISTRIBUTED_ACTIVE_TWO_STAGE=1` enables two-stage Krylov reductions.
- `RICH_MG_CAPTURE_SYSTEMS` / `_DIR` dump systems for offline replay (`2048-2096`).

### 4.2 Active-row system

- One row per active cell (grey).
- Active–active faces couple two rows.
- Active–passive faces put the passive radiation state on the right-hand side.
- Passive–passive faces are skipped.
- Face diffusion uses `fraction * min(cell dt)` (`RadiationDriver.cpp:11009-11023`). This is not the hydro face interval.
- Material, absorption, emission and force terms use `fraction * cell dt` (`10991-11007`).
- The solver works on a correction about the event-start state.
- Solver tolerance is `1e-11` (`RadiationStep.cpp:1094`).

### 4.3 Passive boundary policy

`RICH_MG_INDIVIDUAL_PASSIVE_POLICY` = `dirichlet` (**default**, `RadiationDriver.cpp:1767-1769`) | `legacy` | `shadow`; `RICH_MG_INDIVIDUAL_SHADOW_RESERVOIRS` is a deprecated alias (`1824-1894`).
- Dirichlet freezes the passive radiation and omits the passive-side transfer.
- The omitted transfer is measured into a checkpointed defect ledger (`IndividualRadiationDefectAccounting`, `IndividualTimeStep.hpp:178-206`; limits 1e-2 local, 1e-9 absolute, 1e-6 per event).
- Crossing a target **does not reject**. It requests wakes of the passive endpoints after the shortest contributing face interval (guide §Grey and multigroup).
- `RICH_INDIVIDUAL_RADIATION_REMOTE_ACTIVE_SCATTER` (default on; EQENV 0) scatters solved remote active neighbour values into PostCG (`6723-6751`).

### 4.4 Passive wakes from radiation

- A passive cell whose radiation changed, or which has accepted-face transfer metadata, gets a wake deadline from the shortest accepted active–passive face timestep. Without metadata it gets one quantum (`RadiationStep.cpp:1601-1644`).
- The deadlines feed `signalWakeDeadlines` (`1713-1726`).
- Radiation does not enter the hydro tree's signal speed.

### 4.5 Candidate control, retries and rejection

The loop is `while completed_fraction < 1` (`RadiationStep.cpp:1225-1410`).

**Each candidate:**
- covers `fraction × each active cell's interval`;
- is transactional: the driver keeps `saved_cells/extensives` and restores them on rejection (`RadiationDriver.cpp:7160-7161`).

**Rejection triggers:**
- solver non-convergence or breakdown;
- negative radiation energy;
- Fleck, diagonal or matrix certification failure;
- a positivity or spectral-repair failure;
- a PostCG exception;
- with momentum positivity on, an uncertified matrix row (section 4.7).

Examples: `Diffusion.cpp:741-835`. The F51 rejections were all `momentum_positivity` row-sum rejections (`docs/fixes/individual-timesteps-phase0-2026-11-18/campaign_log.md:1052`).

**On rejection** (`1339-1409`):
- the fraction halves;
- an event-local ceiling drops to the halved fraction;
- a `RICH_RETRY` block is printed;
- cell-attributed failures go into `cell_retry_fractions`; unattributed or collective failures set `retry_limiter_requires_all_active`.
- The loop throws only when floating-point resolution can no longer advance the fraction.

**On acceptance** (`1276-1337`):
- the ghosts are refreshed;
- the next fraction is `min(2×last, ceiling, remainder, accuracy_ceiling)`;
- the ceiling may double after 8 consecutive acceptances (`RetryProbeBackoff`).
- The ceiling and backoff persist across events in the defect accounting (`1677-1689`). That accounting is checkpointed.

**Retry limits on the next hydro bin** (`1455-1471`):
- `RICH_INDIVIDUAL_RADIATION_RETRY_LIMITS_BINS` default **on**: the accepted retry fraction also caps the next hydro limit of the failed cells, or of all active cells for a collective failure. Neighbour closure then cascades the lower bin.
- Production **0**: the rejection is absorbed by subcycling, and only the physical limiter shapes the bin.

**Entry probe** (`RICH_INDIVIDUAL_RADIATION_ENTRY_PROBE`, default off, production 1; `390-426, 1158-1209`):
- The persisted controller state is reduced to one common triple across ranks: smallest ceiling, fewest successes, longest cooldown.
- An earned recovery probe (2× ceiling) may then be the event's **first** candidate.
- The ceiling is promoted only when the probe is accepted. This escapes the trap where a persisted ceiling of ½ never gets probed again.

### 4.6 Anchor subcycling and the increment limit

`RICH_INDIVIDUAL_RADIATION_ANCHOR_SUBCYCLE` (default on) and `_ANCHOR_BAND` (default 0.5, production 0.125) (`342-388`).
- After the event, a grey limit L with `band*anchor ≤ L < anchor` is raised to the anchor, so the cell is not moved to a finer bin. L is stored in the cell's `radiation_accuracy_limit` (`1430-1449`).
- At the cell's next activation, the radiation candidate fraction is capped by `accuracy_ceiling = min over active cells of L/interval`. **This minimum is collective (`MPI_MIN`) over the whole event** (`1116-1140`), so one cell's pending limit subcycles every active cell's radiation in that event.
- Subcycling is disabled when the increment limiter is on, or for non-grey drivers (`1433-1437`).

`RICH_INDIVIDUAL_RADIATION_INCREMENT_LIMIT` (default 0 = off; 0.15 = decision D5):
- `limit = applied_dt * f / max(abs(Δe_int)/e_int0, abs(ΔE_r)/E_r0)` (`Diffusion.cpp:404-426, 594-623`).
- Log record: `INDIVIDUAL_RADIATION_INCREMENT_LIMITED`.

### 4.7 Momentum positivity

`RICH_RADIATION_MOMENTUM_POSITIVITY=1` (default 0, agreed across ranks; `Diffusion.cpp:841-857`).
- The positive excess of the velocity/pressure-work coupling `½(1−α)k_ij` is lumped onto the diagonal (a minimal upwind shift).
- Rows are certified before preconditioning. A row is rejected for an unexplained positive coupling, a positive diffusion coupling, a non-positive diagonal or row sum, or a negative right-hand side. A rejection fails the candidate, which then halves (`741-744`).
- PostCG uses the same lumped faces.
- Kinetic and thermal caps use `RICH_RADIATION_MOMENTUM_KINETIC_LOSS_FRACTION` (default 0.5, in (0,1), agreed; `428-471`).
- Both caps conserve total energy; the kinetic cap withholds momentum only.
- Records: `RICH_RADIATION_MOMENTUM_POSITIVITY stage=matrix|exchange` (`1534, 2170`).
- `RICH_INDIVIDUAL_D5_TRACE` prints `RICH_RADIATION_MOMENTUM_FAILURE` for the failing cell. The guide's description (lines 91-133) matches the code.

---

## 5. Gravity (FMM) in individual mode

**Setup.** TDE gravity = `TDEGravity(Mbh, …, FastMultipoleAcceleration3D(order 2, theta 1.0, leaf 64))` inside `ConservativeForce3D(acc, mass_flux=false)`, installed as the hydro source term (`test.cpp:2111-2120`). Its wall time is part of `hydro_s` and `source_s`; there is no separate gravity step (guide §Runtime stdout).

**Kick-drift-kick per cell** (`ConservativeForce3D.cpp:121-270`):
- **First half** (at the start of the cell's interval) uses the cached acceleration, either from cache without a mesh or with the first-half mesh (section 3.1). It then clears `gravity_half_kick_pending`.
- **Second half** on the event mesh: `EvaluateIndividualTargets` evaluates accelerations at the active cells' centroids, from **all** canonical sources (centroids and masses).
  - This is a full collective FMM solve, but with a target mask (`FastMultipoleAcceleration3D.cpp:963-1078`).
  - With `RICH_FMM_TARGET_PRUNE` (default 1), interactions and leaves whose subtree holds no target are skipped.
  - `RICH_FMM_TARGET_OWNED=1` solves on the caller's ownership instead of the gravity redistribution (`DistributedFmmGravityCalculator.cpp:2218-2235`).
  - The result is cached (half kick pending again) and the source limit `sqrt(width/abs(a))` is set.
- The energy update is the kinetic change (`263-268`).

**When gravity is recomputed:**
1. once per event, at the second half, for the active targets;
2. at the first half only if some active cell lacks a pending kick (first event, cleared cache);
3. after an applied AMR change: `refreshCurrentAccelerationCaches`, one full solve with all owned cells as targets, refreshing the cells whose interval opens now (children, recipients and active cells) (`Simulation.cpp:3631-3682, 8326-8349`);
4. at a synchronized box growth (`SynchronizedIndividualLimits`, `ConservativeForce3D.cpp:379-398`).

The **centre sink** keeps the caches; a cell moved below the gravity mask gets a zero cache (`test.cpp:448-532`, user decision 2026-09-24). The comment there notes that flushing every cache forced a full first-half solve in 119 of 126 events. Older notes saying the sink forces two FMM solves per event describe the pre-2026-09-24 behaviour.

**FMM ownership and splitters.**
- The FMM redistributes particles by its own Hilbert splitters, independent of the hydro ownership.
- Splitters are re-sampled when the domain changes or when accumulated straggler time has paid for a rebuild (wall-time based).
- `RICH_FMM_GRAVITY_RESPLIT` (default from `resampleGravitySplitters = true`; EQENV 0) disables both triggers (`DistributedFmmGravityCalculator.cpp:1766-1814`; `FmmDistributedOptions.hpp:174`).
- `RICH_FMM_FORWARD_DEDUP` (0/1/2) is a speed switch with a verify mode. `RICH_FMM_TRACE` prints solve stats (`1188-1303`).

---

## 6. AMR and box growth in individual mode

### 6.1 Callback and pass

The callback is `Simulation::SetIndividualAMR`. It runs **after the commit** (`Simulation.cpp:8250-8324`). TDE callback (`test.cpp:2371-2462`):
- No AMR before full gravity.
- A **full pass** runs at the first all-active event once `RICH_TDE_FULL_AMR_INTERVAL_BINS` (default 10; 0 = off) finest-bin intervals have elapsed since the last full pass in either mode.
- The old gate (every 10th cycle, active cells only) remains as a fallback when no full pass has run for 2× that interval.
- Global steps run AMR every 10 cycles in `SetGlobalPostStep` (`2463-2480`).
- Record: `RICH_TDE_FULL_AMR`.

The pass is `AMR3D::ApplyIndividual` → `Apply(sim, &active_indices, generators)` (`source/newtonian/three_dimensional/AMR3D.cpp:3767-3820, 3822+`):
- Generators are the **committed** generator positions. The context carries them, or with `RICH_INDIVIDUAL_LAZY_GENERATORS=1` they are built lazily. They are never the centroids: that bug was a flux-free Lloyd step (`3771-3808`).
- If the mesh is not an identity mesh, i.e. after a partial event, a full canonical mesh is rebuilt from those generators and the ghosts are fully exchanged (`3854-3912`).
- Removal and refinement candidates are filtered to **active** cells (`3920-3941`, refine equivalent `~3991`).
- The removal selection is MPI-consistent with a two-hop volume limiter `V_new ≤ 3 V_old` (`3949-3984`). `RICH_AMR_REMOVE_SELECT_FAST` is the fast variant with a verify mode.

### 6.2 Remap and aftermath

- `applyAMRChangeSet` (`IndividualTimeStep.cpp:1658-1868`):
  - children inherit the parent state;
  - merge recipients take the minimum of their own and the removed cell's bin and pending bin (remote recipients by stable ID);
  - a full closure follows;
  - an AMR merge counts as lowering cause 2.
- "AMR happened" is agreed collectively. When nothing changed anywhere, only the closure runs (`Simulation.cpp:8284-8307`).
- Then: the acceleration cache refresh, `afterIndividualAMR` (drops partial-mesh state and adjacency), and optionally the AMR adjacency install (`8326-8373`).

### 6.3 Box growth (`UpdateBox` in individual mode)

**Trigger.** The driver calls `BoxGrowthDue(sim, 0.5)` after every event on the committed state. When it holds, the driver calls `RequestSynchronizedIndividualEvent()` (`test.cpp:2856-2875`).

**Growth.** At the next synchronized state, `UpdateBoxSynchronized(tess, sim, 0.5, 1e-5, reference_cell, &report)` calls `Simulation::GrowDomainAtSynchronizedIndividualState` (`Simulation.cpp:3684-3987`), which:
1. refuses registered migration buffers;
2. calls `beforeIndividualRebalance` / `beforeLB`;
3. appends the new cells with `synchronizedCellState(id, finest occupied bin)`;
4. calls `SetBox` and does a **full `BuildParallel` with rebalance and exchange**;
5. exchanges extensives, cells and states together;
6. recomputes every extensive from its primitive (legacy semantics, user choice 2026-09-24);
7. evaluates `synchronizedCellTimeStepLimits` on the rebuilt mesh with the committed point velocities (wave speed, source, drift);
8. caps each cell with `limitSynchronizedBins`, with new or volume-changed cells also ≤ the finest bin;
9. refreshes the acceleration cache with one full solve;
10. runs a full closure;
11. starts a new ownership epoch and resets the segmented ledger and active-Hilbert cache, returning to positional ownership;
12. calls `afterIndividualAMR`;
13. calls `NotifyDomainChanged()` (`3601-3629`), which restarts the adaptive window and marks old baselines as stale.

**In global mode** the driver checks growth every 7 cycles (`test.cpp:2877-2879`). Mode A/B comparisons therefore see different domain histories (guide §Box growth). Records: `RICH_UPDATE_BOX_REQUEST`, `RICH_UPDATE_BOX ... mode=individual ...` (`2869-2937`).

---

## 7. Guards, wakes and failure handling

All in `HDSim3D::suggestIndividualTimeSteps` (`hdsim_3d.cpp:6133-6507`); defaults at `5894-5965`.

| Guard | Variable (default) | Rule |
|---|---|---|
| Mesh drift | `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION` (0.25, 0 = off) | For approaching neighbour pairs only, closing speed `−(w_i−w_j)·(x_i−x_j)/d`: limit `f·d/closing`. Floored at `hydro_limit/16`. Count `mesh_drift_limited` (`6243-6313`) |
| Mass loss | `RICH_INDIVIDUAL_MASS_LOSS_FRACTION` (0.25) | `f·m·interval/mass_lost_over_closed_interval` (`6430-6447`) |
| Thermal loss | `RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION` (0.5) | Same rule on internal energy (`6448-6467`) |
| Conserved-change wake | `RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION` (0.25) | A passive cell whose accumulated abs(Δm) or abs(ΔE) ratio exceeds f ends at the next scheduled event (`6673-6709`; scheduler side in section 1.7d) |
| Guard floor | `RICH_INDIVIDUAL_GUARD_FLOOR` (apply \| report \| off; default apply) | Drift, mass and thermal limits cannot go below the smallest cached hydro/source limit over owned cells (≈ the hydro part of a global step) (`6022-6050, 6157-6226`) |

**7.1 Step audit and reports.**
- `step_overruns` counts intervals longer than the limit in force when they opened (`6314-6345`).
- Rank 0 prints the effective guard values once as `INDIVIDUAL_GUARDS`, and per-event counts as `INDIVIDUAL_CONSERVED_GUARD`. The tightest cell is added at `RICH_RUNTIME_LOG=detailed` (`5967-5987`).
- Unlike most switches, the four guard fractions are parsed per rank **without** an MPI agreement check (`5894-5965`).

**7.2 Wake accuracy.** `INDIVIDUAL_CHANGE_WAKE_ACTIVATION` reports the ratio a woken cell had accumulated when it activated, against 2× the fraction (`5989-6020`).

**7.3 Rejected radiation steps.** These roll back transactionally and are subcycled (section 4.5). They never roll back hydro.

**7.4 Hydro failures.** There is no hydro retry in individual mode: `HydroStep::stepIndividual` calls `timeAdvanceIndividual` directly (`HydroStep.cpp:32-37`). These all throw and stop the run:
- invalid face states (`"Bad input to individual flux calculator"`, `ConditionActionFlux1.cpp:512-524`);
- invalid masses (`INDIVIDUAL_HYDRO_INVALID_MASS*`);
- quantum underflow;
- mapping inconsistencies.

Robustness relies on the limits above, not on rollback. The guards were introduced after the negative-mass crashes (mesh drift, cell 50107) and the thermal-guard collapse at the sink edge (guard floor).

---

## 8. Load balance: segmented interleaved Hilbert ownership and its ledger

### 8.1 Selection and options

- `RICH_INDIVIDUAL_ACTIVE_HILBERT_CACHE`: unset means auto-on when the run uses MPI, has a Hilbert load balancer and has a rebalance-capable step (hydro); 0 turns it off; 1 requires it (`Simulation.cpp:5990-6021`).
- When active, it runs at **every event before physics**, and the old automatic owned-cell rebalance is disabled (`8428-8433`).

Options (`1987-2032, 2154-2239`):

| Option | Default |
|---|---|
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_THRESHOLD` | 1.25 |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_MAX_OWNED_SKEW` | 2.0 |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENTS` (S) | **4** |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_BINS` | off |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK` (β) | 0 (production 1) |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_REVERT` | on |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_REFERENCE_AGE` | 64 events |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_BOUND_CHECK` | off |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK_AUTO` | 0 |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN` | 0 |

The ledger cooldown is `RICH_INDIVIDUAL_REBALANCE_COOLDOWN` (default 8 events) and the amortization factor is `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION` (default 2) (`2090-2152`).

### 8.2 S = 1 path (legacy)

Active-only single-range cuts, with cut coordinates cached per active-bin mask, re-measured, and accepted if active max/mean ≤ threshold and owned skew ≤ cap (`6427-6434`, rebuild/cache branch `~7100-7190`).

### 8.3 S > 1 path (default): segmented ownership with a measured ledger (`6480-6935`)

**Plan.** `rebalanceInterleaved(points, weights, S)` cuts the curve into S×ranks equal-weight pieces and deals them out round-robin, so every region is spread over S ranks.
- Weights are `1 + β·scale·2^(coarsest − bin)` (AREPO-style update frequency normalized to 1 per cell; `6813-6844`).
- `SEGMENT_BINS=1` builds bin-balanced pieces instead (`buildIndividualBinBalancedSegments`).

**Event classes.** Events are classed by active fraction: <0.1%, <1%, <10%, <50%, ≥50% (`2563-2571`). The ledger sample is the previous event's wall time (rank max) minus AMR and balancing time (`8566-8573`).

**Adoption (probe).** From positional ownership, a plan is built when:
- the cooldown has elapsed;
- at least `cooldown` positional samples exist;
- every dominant class (≥ ¼ of positional seconds) has a positional reference of ≥ 2 samples;
- and the current partition's **bin skew** > threshold (`6555-6595`).

**Judging.** Each probe event of a class is credited against that class's positional mean (`6596-6650`). It reverts:
- after two consecutive losing windows, or after 3×cooldown events with negative net benefit, given representative evidence (`6656-6731`);
- for measurement (`revert-measure`, without backoff) when a dominant class has no reference and the plan shows aging debt (`6700-6740`).

The revert cooldown doubles per revert (`3*cooldown << reverts`).

**Aging and repair.**
- **Aging:** same-class excess over the first four post-migration events accumulates as `age_debt`. When it exceeds `amortization × last migration seconds`, a fresh plan is built from current positions (`6630-6649, 6759-6772`).
- **Safety repair:** when owned skew > cap or some rank is empty, the plan is rebuilt with a forced migration (`6741-6749`). A failed repair returns to positional ownership (`revert-segmented-unsafe`, `6923-6931`).

**Candidate rejection.** A plan is rejected for an empty rank, owned skew > cap, or (bin mode) bad bin skew (`6882-6897`).

**Migration.** Primitives, extensives, scheduler states and registered buffers migrate by stable ID, and the context is rebuilt. `afterAppliedIndividualMigration` then captures adjacency (F3) or requests a full event mesh (`5655-5746`).

**Records.** `INDIVIDUAL_ACTIVE_HILBERT_DECISION` lines with an `action=` field (keep-segmented, segmented, revert-*, reject-*, …), printed under `RICH_INDIVIDUAL_PERF_TRACE`.

**Automatic work weight.** `SEGMENT_WORK_AUTO` chooses β from {0, 1, configured} by measured cost, frozen when reverts are off (`2575-2680, 6784-6806`).

**On switching to global** the segmented map collapses back to positional (`RICH_SEGMENT_COLLAPSE`, `4301-4349`).

---

## 9. Adaptive controller (global ↔ individual) and restarts

### 9.1 Configuration

`SetAdaptiveIntegrationMode(enabled, options)`; the environment `RICH_INDIVIDUAL_ADAPTIVE_MODE` overrides the call when set (`Simulation.cpp:4147-4187`). Options are agreed across ranks (`4008-4139`):

| Option | Default |
|---|---|
| dwell_min_steps | 64 |
| min_samples | 6 |
| ramp_events (individual) | 12 |
| ramp_steps (global) | 2 |
| gate_interval | 16 |
| dwell_backoff_cap | 16 |
| probe_fraction | 0.1 |
| margin | 1.15 |
| gain_min | 1.5 |
| dwell_wall_max | 1800 s |

Plus `RICH_ADAPTIVE_STAY_INDIVIDUAL` (default off) and `RICH_ADAPTIVE_STALE_RECHECK` (default **on**) (`4024-4059`).

### 9.2 Gain bound (global mode)

`adaptiveGainBound` (`4436-4700`) runs every `gate_interval` steps (and at step 1 / on retry).
- Per-cell limits come from hydro (CFL + source) and from grey radiation's cached `dt·0.15/diff`.
- They are quantized onto the grid an individual phase would use (the anchor grid under a margin), bins are capped by the bin-spread cap, and `bound = N / Σ 2^-bin` (normalized to the global step).
- It is skipped when hydro face velocities are stale after a rebuild: `RICH_MODE_GAIN_SKIPPED reason=stale_cell_limits` (`4453-4478`).
- If `gain_bound < gain_min` at the end of a dwell: `stay_global_little_to_gain`, and the dwell doubles (`4949-4957`).

### 9.3 Dwell and probe (`adaptiveAfterStep`, `4702-4964`)

- Throughput τ = simulated time / wall time after the ramp. A dwell ends after `ramp + dwell_min × multiplier` steps, or after `dwell_wall_max` seconds.
- The other mode is then probed with a budget of `probe_fraction ×` the dwell's wall time.
- An **individual probe** decides only once its measured simulated time covers the interval of the coarsest occupied bin, waiting up to 4× the budget (`4804-4847`).
- The probed mode is adopted if `τ_probe ≥ margin × τ_other`. Otherwise the run reverts and the dwell doubles (`4906-4925`).
- A baseline from an older domain epoch triggers `revert_to_*_stale_baseline`. With `STALE_RECHECK`, the post-change individual probe is saved and global is re-measured in two short blocks (`4857-4905, 4723-4776`).
- `STAY_INDIVIDUAL=1`: once individual is adopted, completed individual dwells never probe global (`4939-4948`).

### 9.4 Switching

**Individual → global** (`4219-4234, 4274-4382`):
1. `switchToGlobalRequested` plus a synchronized event; after it, `adaptiveEnterGlobal` runs.
2. The segmented map collapses.
3. The scheduler is destroyed and ghosts are re-exchanged.
4. First global dt = max(next event dt, finest-bin dt).

**Global → individual** (`4384-4434`):
1. `prepareIndividualEntry` computes entry point velocities on the global state.
2. Topology caches are dropped and arrays become owned-only.
3. A fresh scheduler is created from the stored options (`time_quantum` forced to 0, so it is derived).
4. The first `stepIndividual` call initializes it with the anchor rules of section 1.2.

**Hooks and records.**
- `SetGlobalPostStep` runs inside the timed global step before the controller (`5369-5375`).
- `SetAdaptiveDecisionsDeferred` postpones global-step decisions while a driver target is pending (`4786-4789`).
- Records: `RICH_MODE_CONTROLLER`, `RICH_MODE_GAIN`, `RICH_MODE_DECISION`, `RICH_MODE_SWITCH`, `RICH_MODE_SWITCH_STATE` (before/after conserved sums), `RICH_MODE_PROBE_EXTENDED`, `RICH_MODE_STALE_PROBE`/`_RECHECK`, `RICH_MODE_DOMAIN_CHANGE`.

### 9.5 Restarts

- The checkpoint (`/individual_time_steps`, **version 10**, `source/3D/output/sim/write_simulation.cpp:~94`) stores:
  - the time origin, quantum, tick, options and last sweep tick;
  - per cell: ID, ticks, bin, pending bin, point velocity, acceleration, half-kick phase and radiation accuracy limit (not the change-wake fields: `262-286`);
  - the repair and defect accounting, including the retry ceiling and cooldown;
  - the latch.
- `restore()` re-applies the bin-spread cap and requires a full closure (`IndividualTimeStep.cpp:1174-1326`).
- The **adaptive controller state is never checkpointed**: after any restart it measures both modes afresh (guide §Adaptive).
- **TDE production** sets `RICH_TDE_RESTART_FROM_SNAPSHOT=1`. The restart reads only `snap_<n>` and **steps globally from `init_dt = 1e-4`** under the controller; the scheduler checkpoint is ignored (`test.cpp:2227-2276`).
- Without it, a checkpoint written in global mode resumes globally and an individual checkpoint resumes individual (`2277-2292`).
- A fresh run starts global when the controller is on, unless `RICH_TDE_START_MODE=individual` (`2213-2302`).
- **[inferred]** So after a production restart the run spends at least ramp + 64 global steps (or 1800 s) before the first individual probe, and individual mode is entered only if the gain bound ≥ 1.5.
- The TDE frame change (at full gravity) rebuilds the scheduler with `initial_bin` reset to the current step (`test.cpp:955-1020`).

---

## 10. Determinism and replay tooling

**`RICH_INDIVIDUAL_STATE_HASH=1`** (agreed across ranks; `Simulation.cpp:1825-1913, 8788-8843`). After every event, rank 0 prints `INDIVIDUAL_STATE_HASH` with:
- `active_hash`: order-independent splitmix sum over active IDs;
- `state_hash`: every owned cell's primitive, extensive and scheduler fields and its committed generator, bitwise;
- `ownership_hash`: (ID, rank) pairs;
- the MPI-summed totals: mass, momentum, energy, internal energy, Erad and the groups.

Two runs from the same seed are compared hash by hash.

**Ghost-set digests.** `RICH_INDIVIDUAL_MESH_TRACE ≥ 1` adds MadVoro per-attempt digests (XOR over ranks) to `INDIVIDUAL_MESH_GHOST_ROUNDS` (`hdsim_3d.cpp:1655-1900`). The ghost order differs between repeat runs with identical state (`campaign_log.md:165`), so digests flag order changes rather than prove equality.

**Frozen-decision environment (EQENV)** (`docs/fixes/individual-timesteps-phase0-2026-11-18/eq_env.txt` + `eq_env_s42_extra.txt` + `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE=1 RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL=0`; defined in `docs/fixes/individual-timesteps-partial-mesh-plan-final-2026-11-19.md:18`). Every decision that reads wall time is pinned:

| Setting | What it freezes |
|---|---|
| `RICH_ADAPTIVE_DWELL_WALL_MAX=0` | Dwell ends by step count only (guide line 836-840) |
| `RICH_ADAPTIVE_PROBE_FRACTION=1000` + `STAY_INDIVIDUAL=1` | **[inferred]** A probe's wall budget is never reached, so once individual the run stays there |
| `RICH_ADAPTIVE_STALE_RECHECK=0` | No stale-baseline recheck |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_REVERT=0` | No ledger reverts; work choice frozen (`2020-2025`) |
| `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION=1e9` | **[inferred]** Disables the wall-time-based aging re-plans and measure-reverts (`6700-6704, 6759-6772`) |
| `RICH_INDIVIDUAL_AUTO_REBALANCE=0` | No automatic owned-cell rebalance |
| `RICH_FMM_GRAVITY_RESPLIT=0` | No FMM splitter re-sampling |
| `RICH_INDIVIDUAL_RADIATION_REMOTE_ACTIVE_SCATTER=0`, `RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL=0`, `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE=1` | Match the older reference behaviour |

The production counterpart is PRODENV = `p1_env.txt` + `RICH_ADAPTIVE_STALE_RECHECK=0`.

**Verify and shadow modes.** Value 2 means "run both and abort or count on a difference" unless noted.
- Scheduler and event: `RICH_INDIVIDUAL_SCHEDULER_COUNTS`, `RICH_INDIVIDUAL_CLOSURE_FAST`, `RICH_INDIVIDUAL_CLOSURE_SCAN` (2 = shadow), `RICH_INDIVIDUAL_LAZY_GENERATORS`, `RICH_STEP_REPORT_FUSED`, `RICH_INDIVIDUAL_WAKE_SUMMARY_VECTOR`.
- Hydro: `RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD`, `RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY`, `RICH_INDIVIDUAL_HYDRO_TARGET_PASSES`, `RICH_INDIVIDUAL_FLUX_PASSES`, `RICH_INDIVIDUAL_GHOST_SLOPE_REQUEST`, `RICH_ROUNDCELLS_SKIP_EMPTY_STICKERS`.
- Radiation: `RICH_RADIATION_ALL_ACTIVE_SKIP_PASSIVE`, `RICH_RADIATION_REMAP_MINIMAL`, `RICH_RADIATION_PARTIAL_SETUP_FAST`, `RICH_MG_DISTRIBUTED_ACTIVE_TWO_STAGE` (2 = shadow), `RICH_INDIVIDUAL_RADIATION_SPARSE_CHECK`.
- AMR, gravity, mesh library: `RICH_AMR_REMOVE_SELECT_FAST`, `RICH_TDE_AMR_SHARED_VOLUMES`, `RICH_FMM_FORWARD_DEDUP`, `MADVORO_CLOSEST_RANKS_RESTRICTED`, `RICH_OCTTREE_HEIGHT_EARLY_EXIT` (2 = abort on difference).
- Mesh checks: `RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=3` (verify against a full rebuild), `RICH_VERIFY_PARTIAL_BUILD=1`, `RICH_INDIVIDUAL_REEXPAND_VERIFY=1`.
- Balancing: `RICH_INDIVIDUAL_ACTIVE_HILBERT_BOUND_CHECK=1`.

**Test seam.** `RICH_TEST_FORCED_RADIATION_REJECTION=1`: every radiation candidate is rejected once by a rotating rank and then replayed. With correct rollback, the hash stream equals the run with the switch off (`RadiationStep.cpp:467-490, 1248-1266`).

---

## 11. Environment switch table

Defaults are from the code. "P1" = `p1_env.txt` (production, 2026-10-01 validation). "F51" = `f51_long_env.txt` (latest whole-run production bundle, binary `rich_s51_20261120`, −13.5% versus F47; `campaign_log.md:1036-1060`). Per that log, the s49–s51 bundle was adopted **as switch settings; the code defaults stay off**.

### 11a. Production physics and scheduling

| Variable | Default | P1 / F51 | Meaning | Code |
|---|---|---|---|---|
| `RICH_INDIVIDUAL_MAX_BIN_SPREAD` | 2 | 4 | Bin ≤ initial_bin + K | `IndividualTimeStep.cpp:62` |
| `RICH_INDIVIDUAL_BIN_ANCHOR_MARGIN` | 0.8 | 0.95 | Anchor = m × global CFL/source suggestion | `Simulation.cpp:51` |
| `RICH_ADAPTIVE_STAY_INDIVIDUAL` | off | 1 | No global probes after individual is adopted | `Simulation.cpp:4024` |
| `RICH_INDIVIDUAL_RADIATION_ANCHOR_SUBCYCLE` | on | 1 | Subcycle radiation instead of a finer bin | `RadiationStep.cpp:342` |
| `RICH_INDIVIDUAL_RADIATION_ANCHOR_BAND` | 0.5 | 0.125 | Lower edge of the subcycle band | `:365` |
| `RICH_INDIVIDUAL_RADIATION_RETRY_LIMITS_BINS` | on | 0 | Retry fraction caps the next hydro bin | `:428` |
| `RICH_INDIVIDUAL_RADIATION_ENTRY_PROBE` | off | 1 | Earned recovery probe at event entry | `:407` |
| `RICH_INDIVIDUAL_CLOSURE_REEXPAND` | off | 1 | Re-expand on the same mesh for depth-only changes | `hdsim_3d.cpp:649` |
| `RICH_RADIATION_MOMENTUM_POSITIVITY` | 0 | 1 | Positivity-preserving grey velocity term | `Diffusion.cpp:841` |
| `RICH_RADIATION_MOMENTUM_KINETIC_LOSS_FRACTION` | 0.5 | (0.5) | Momentum-positivity caps | `Diffusion.cpp:434` |
| `RICH_TDE_RESTART_FROM_SNAPSHOT` | 0 | 1 | Restart from the snapshot, globally | `test.cpp:2234` |
| `RICH_TDE_UPDATE_BOX` | 0 | (set in the run's submit, not checked) | Box growth | `test.cpp:2238` |
| `RICH_TDE_FULL_AMR_INTERVAL_BINS` | 10 | — | Full-AMR cadence | `test.cpp:2380` |
| `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION` / `_MASS_LOSS_` / `_THERMAL_LOSS_` / `_WAKE_CHANGE_` | 0.25 / 0.25 / 0.5 / 0.25 | — | Guards | `hdsim_3d.cpp:5908-5965` |
| `RICH_INDIVIDUAL_GUARD_FLOOR` | apply | — | Guard floor | `hdsim_3d.cpp:638` |
| `RICH_INDIVIDUAL_FIRST_HALF_FROM_CACHE` | on | — | Skip the first-half mesh | `hdsim_3d.cpp:5167` |
| `RICH_INDIVIDUAL_ADJACENCY_SEED` / `_SEED_SHELLS` / `_CLOSURE_BATCH_SUPPORTS` | on / auto / on | — | Partial-target seeding | `hdsim_3d.cpp:3773-4064` |
| `RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION` | (option 0.5) | — | Closure threshold | `hdsim_3d.cpp:628` |
| `RICH_INDIVIDUAL_FULL_SOURCE_SWEEP_INTERVAL` | 128 | — | All-source wake sweep | `Simulation.cpp:2043` |
| `RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL` | on | — (EQENV 0) | Overdue completion counts as nominal | `IndividualTimeStep.cpp:735` |
| `RICH_INDIVIDUAL_CHANGE_WAKE_RULE` | next_event | — | Change-wake deadline rule | `:1333` |
| `RICH_MG_INDIVIDUAL_PASSIVE_POLICY` | dirichlet | — | Passive radiation boundary | `RadiationDriver.cpp:1767` |
| `RICH_INDIVIDUAL_RADIATION_REMOTE_ACTIVE_SCATTER` | on | — (EQENV 0) | PostCG remote active values | `:6726` |
| `RICH_INDIVIDUAL_RADIATION_INCREMENT_LIMIT` | 0 | — | D5 increment limiter | `Diffusion.cpp:411` |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_CACHE` | auto | — | Active and segmented balancing | `Simulation.cpp:2161` |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENTS` | 4 | — | S pieces per rank | `:2178` |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK` | 0 | F51: 1 | β work weight | `:2188` |
| `RICH_INDIVIDUAL_ACTIVE_HILBERT_THRESHOLD` / `_MAX_OWNED_SKEW` / `_REFERENCE_AGE` / `_SEGMENT_REVERT` / `_SEGMENT_BINS` | 1.25 / 2.0 / 64 / on / off | — | Ledger | `:2172-2193` |
| `RICH_INDIVIDUAL_REBALANCE_COOLDOWN` / `_AMORTIZATION` / `_THRESHOLD` / `_AMR_THRESHOLD` / `_BEFORE_FIRST_EVENT` / `RICH_INDIVIDUAL_AUTO_REBALANCE` | 8 / 2 / 1.25 / 1.5 / off / off | — | Ledger cooldown and amortization; legacy auto-rebalance | `:2090-2152` |
| `RICH_INDIVIDUAL_ADAPTIVE_MODE`, `RICH_ADAPTIVE_*` | see 9.1 | — | Controller | `Simulation.cpp:4061-4139` |
| `RICH_FMM_TARGET_PRUNE` / `_TARGET_OWNED` / `_GRAVITY_RESPLIT` | 1 / 0 / on | — | Individual FMM behaviour | `DistributedFmmGravityCalculator.cpp:1188-1303` |
| `RICH_INDIVIDUAL_FORCE_ALL_ACTIVE_MIN_BIN` / `_LATCH` | off / 0 | — | Forced all-active overlay | `Simulation.cpp:2241` |
| `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE` | 0 | — (EQENV 1) | Wake-tree routing reuse | `Simulation.cpp:1481` |

### 11b. F51 speed bundle (bitwise or target-changing optimizations; code default 0)

Values in F51: `MADVORO_CLOSEST_RANKS_RESTRICTED=1`, `RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE=1`, `RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=1`, `RICH_INDIVIDUAL_LAZY_GENERATORS=1`, `RICH_INDIVIDUAL_SKIP_UNREAD_REDUCTIONS=1`, `RICH_STEP_REPORT_FUSED=1`, `RICH_INDIVIDUAL_WAKE_SUMMARY_VECTOR=1`, `RICH_INDIVIDUAL_SCHEDULER_COUNTS=1`, `RICH_INDIVIDUAL_CLOSURE_FAST=1`, `RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD=1`, `RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY=1`, `RICH_INDIVIDUAL_HYDRO_TARGET_PASSES=1`, `RICH_ROUNDCELLS_SKIP_EMPTY_STICKERS=1`, `RICH_MG_DISTRIBUTED_ACTIVE_TWO_STAGE=1`, `RICH_RADIATION_ALL_ACTIVE_SKIP_PASSIVE=1`, `RICH_RADIATION_REMAP_MINIMAL=1`, `RICH_RADIATION_PARTIAL_SETUP_FAST=1`, `RICH_AMR_REMOVE_SELECT_FAST=1`, `RICH_TDE_AMR_SHARED_VOLUMES=1`, `RICH_OCTTREE_HEIGHT_EARLY_EXIT=1`, `RICH_FMM_FORWARD_DEDUP=1`.

Per the docs, F2/F3 and the segment work weight change targets or decomposition; the rest are bitwise (`partial-mesh-plan-final-2026-11-19.md:74-82`; `campaign_log.md`).

### 11c. Diagnostics only

| Variable | Output |
|---|---|
| `RICH_INDIVIDUAL_STATE_HASH` | `INDIVIDUAL_STATE_HASH`; set in P1/F51 |
| `RICH_INDIVIDUAL_CADENCE_TRACE` | Cadence attribution; F51 |
| `RICH_INDIVIDUAL_PERF_TRACE` | Phase timings, mesh-build and active-Hilbert records |
| `RICH_INDIVIDUAL_MESH_TRACE` | Requires PERF_TRACE |
| `RICH_D2_TIMERS` | `RICH_D2_*` timer lines in scheduler, hydro, radiation and AMR |
| `RICH_INDIVIDUAL_TRACE_CELL_IDS` | Cell traces; set in the shell, not via `sbatch --export` |
| `RICH_CFL_DECISION_TRACE`, `RICH_TDE_CFL_DEBUG` | CFL decisions |
| `RICH_INDIVIDUAL_D5_TRACE` | Momentum-positivity failure lines |
| `RICH_INDIVIDUAL_DUAL_ENERGY_TRACE` | Dual-energy trace |
| `RICH_INDIVIDUAL_REANCHOR=2` | Re-anchor shadow |
| `RICH_MG_DISTRIBUTED_ACTIVE_PROFILE` | Distributed solver profile |
| `RICH_MG_CAPTURE_SYSTEMS` / `_DIR` | System capture |
| `RICH_FMM_TRACE` | FMM solve stats |
| `RICH_RUNTIME_LOG=detailed`, `RICH_RUNTIME_COLOR` | Detailed logging, colours |
| `RICH_INDIVIDUAL_PARTIAL_THRESHOLD_GLOBAL`, `_PARTIAL_THRESHOLD_ADAPTIVE`, `_REUSE_EVENT_MESH*`, `_FULL_MESH_AFTER_MIGRATION`, `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN`, `_SEGMENT_WORK_AUTO` | Experiments |

Plus all verify modes and test seams in section 10, and the regression selectors listed in the guide (lines 1051-1086).

---

## 12. Where the user guide disagrees with the code

1. **Event order** (guide §Event scheduler, steps 4-6, lines 187-192). The guide runs AMR before the limits and the commit. The code commits first (limits, wakes, propagation, spread cap), then runs AMR and the remap or closure, then load balance, then change wakes (`Simulation.cpp:8047` versus `8250+`). The guide also omits the pre-physics active-Hilbert balance and the post-physics callback.
2. **Load balancing** (guide lines 1064-1066, 1097-1112). The guide describes active-only single-range cuts cached per active-bin mask. In the code that is only the S=1 path. The default is S=4 segmented interleaved ownership with a measured ledger (`Simulation.cpp:2000-2006, 6480+`). None of `_SEGMENTS`, `_SEGMENT_*`, `_REFERENCE_AGE`, `_TARGET_PLAN` or the ledger is documented.
3. **Entry into individual mode** (guide lines 793-797: "cells start at initial_bin with the global step"). With the default anchor margin 0.8, the grid is `m × min(last global CFL suggestion, entry CFL reference)`. The first interval is the coarsest bin ≤ `min(global dt, entry bound)`, capped at `initial_bin + K` (`Simulation.cpp:7456-7493`; `IndividualTimeStep.cpp:605-615`).
4. **Gain bound** (guide lines 744-752, "quantized to power-of-two bins above the smallest of them"). The code quantizes onto the anchor grid when a margin is set and applies the bin-spread cap (`Simulation.cpp` comments at about `4592-4640`).
5. **`RICH_INDIVIDUAL_CLOSURE_REEXPAND`** (guide line 75, "repeats ... until no rank adds cells"). It re-expands on the same mesh only when no rank added a cell but depth promotions arrived, and repeats until no depth changes; additions still trigger a rebuild (`hdsim_3d.cpp:4434-4594`).
6. **Partial seed** (guide line 237, "two-cell reconstruction shell"). With `RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS=auto` (undocumented), the code seeds 3 shells under segmented ownership (`hdsim_3d.cpp:4038-4049`).
7. **Adaptive controller** (guide lines 828-834). The environment list omits `RICH_ADAPTIVE_STALE_RECHECK` (default on) and the defaults for min_samples (6), gate_interval (16) and backoff cap (16). It also does not describe the individual-probe extension until the coarsest-bin interval is covered (up to 4× the budget) (`Simulation.cpp:4804-4847`).
8. **Transactions** (guide line 459+). Only radiation is transactional. Hydro has no retry or rollback; invalid states throw. The guide does not say so explicitly.
9. **Anchor subcycling** (guide line 71). The ceiling is a collective minimum over all active cells, so one cell subcycles the whole event's radiation (`RadiationStep.cpp:1121-1139`). The subcycle is also disabled when `RICH_INDIVIDUAL_RADIATION_INCREMENT_LIMIT > 0` (`1433-1437`). Neither point is documented.
10. **Code comment versus behaviour** (`IndividualTimeStep.hpp:80-83`). The comment says the radiation accuracy limit is one the interval exceeds "by less than 2x". With band 0.125 it can be up to 8× (`RadiationStep.cpp:1443`).
11. **MPI agreement.** The guard fractions (`MESH_DRIFT`, `MASS_LOSS`, `THERMAL_LOSS`, `WAKE_CHANGE`) and `RICH_INDIVIDUAL_RADIATION_INCREMENT_LIMIT` are parsed per rank without an MPI agreement check (`hdsim_3d.cpp:5894-5965`; `Diffusion.cpp:411-426`). Mismatches would not be caught. The guide's "every variable is agreed" (line 63) refers only to its own table, which is accurate.
12. **Undocumented switches.** The guide does not mention `RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL`, `RICH_INDIVIDUAL_CHANGE_WAKE_RULE`, `RICH_INDIVIDUAL_CADENCE_TRACE`, `RICH_INDIVIDUAL_STATE_HASH`, `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE`, the `RICH_D2_*`/s49–s53 switch families, the F1–F3 switches, or `RICH_TEST_FORCED_RADIATION_REJECTION`.
13. **Restart path** (guide §Restarts). It describes checkpoint resumption. TDE production uses `RICH_TDE_RESTART_FROM_SNAPSHOT=1`, which bypasses the scheduler checkpoint and always restarts globally under the controller (`test.cpp:2268-2276`).

---

# Part B: History, challenges and benchmarks, August 2026 to the 2026-10-01 pause

_Original title: RICH individual time stepping on the 256-rank grey TDE: research notes, August 2026 to the 2026-10-01 pause_

These notes come from a read-only pass. Nothing was edited, built, run or submitted.

## Source key (cited inline)

- **DIG**: `docs/fixes/individual-timesteps-memory-digest-2026-11-18.md`. Verbatim copies of the memory notes as of 2026-11-18. Memory notes are cited as `mem:<name>` and live in `/home/elads/.claude/projects/-home-elads-RICH/memory/`. I checked the live files against DIG. Only three differ:
  - `rich-individual-vs-global-tde-cost` and `rich-tde-global-baseline` add the 2026-11-19 note that d25g and d26g are identical hardware.
  - `rich-individual-goals-k4-2026-09-29` adds that `RICH_INDIVIDUAL_RADIATION_CANDIDATE_ACCURACY` was removed in `rich_s41_20261001`.
- **DEC**: `docs/fixes/individual-timesteps-decision-2026-09-22.md`, plus its `.codex-review.md`.
- **R2P**: `docs/fixes/individual-timesteps-convergence-speed-plan-2026-09-22-r2.md`, plus its `.codex-review.md`.
- **CR**: `docs/fixes/individual-timesteps-crash-50107-2026-09-23.md`, plus its `.codex-review.md`.
- **ST**: `docs/fixes/individual-timesteps-tde-status-2026-09-25.md`.
- **BGP**: `docs/fixes/individual-timesteps-balance-gravity-plan-2026-09-26.md`.
- **ON**: `docs/fixes/individual-timesteps-overnight-2026-09-27.md`.
- **CP**: `docs/fixes/individual-timesteps-cadence-plan-2026-09-27.md`.
- **CRS**: `docs/fixes/individual-timesteps-cadence-results-2026-09-27.md`.
- **PEP**: `docs/fixes/individual-timesteps-partial-event-plan-2026-09-28.md`.
- **GOALS**: `docs/fixes/individual-timesteps-partial-event-plan-2026-09-29-goals.md`.
- **PAUSE**: `docs/fixes/individual-timesteps-pause-2026-10-01.md`.
- Extra sources, not on the assigned list, used only for context:
  - **HO906**: `HANDOFF_TDE_INDIVIDUAL_2026-09-06.md` (repo root).
  - **MPD**: `docs/fixes/radiation-momentum-positivity-design-2026-09-30.md`.

## Setup facts used throughout

- **Problem.** A gray-Compton TDE, M05R05MBH1e4, 256 ranks (16 nodes x 16).
  - Run directory: `runs/M05R05MBH1e4MGComptonIndividual`.
  - Driver: `runs/BaseTDEComptonIndividual/test.cpp`.
  - Global baseline fork: `runs/BaseTDEComptonGlobal`, created 2026-09-19, which differs only in time advance (mem:rich-tde-global-baseline).
- **Naming trap.** Despite "MG" in the directory names, both drivers are grey (`Diffusion`, `ENERGY_GROUPS_NUM=1`). The `Einit`/`Efinal` print exists only in `MultigroupDiffusion.cpp`, so it must never be used as a gate (mem:rich-tde-global-baseline; R2P header).
  - CP §0 still calls the radiation "multigroup Compton". This repeats the trap; the code is grey.
- **Time grid.** Ticks follow `t = -1.51893201538 + 0.0064 x tick / 2^36`, so bin 36 is 0.0064 (CR §0). Bins are powers of two anchored at the global dt at the moment of the switch (ST §4).
- **Code state.** Branch `codex/individual-timesteps`, HEAD `e8c6ad9ec`. The baseline was committed 2026-08-25 (mem:rich-individual-amr-centroid-rebuild).
  - All work stayed uncommitted until after the pause. It was then committed as `29fc3896b` + `c42b5d30f`, with `rich_s41_20261001` as the reference binary (PAUSE header, 2026-11-18 update).
- **Production symlink.** `rich -> rich_fmm_throttle_20260920`. Agents never moved it; that is the user's call (ST §0, §6.2).
- **Reviewer.** Codex `gpt-6-astra`, at effort high, xhigh or high+fast.
  - The first plan of 2026-09-22 was approved by `gpt-5.6-luna` at medium (mem:rich-individual-agreed-plan-2026-09-22).
  - Converge loops used Claude Fable 5.1 as author for DEC and CR, and Claude (Opus) for most others. PEP was a joint Opus and astra plan.
- **User design rules**, all from ST §0:
  - no hard-coded regime rules: decisions must be runtime criteria that switch both ways;
  - never cap the RoundCells correction velocity (user ruling of 2026-09-18);
  - rank-0 aggregate logging plus one example;
  - astra review with a `VERDICT:` line for every change;
  - prescan nodes before every submission.

---

## 1. Chronological timeline

### Phase 0: before 2026-09-17 (unit tests, first TDE failures)

- **By 2026-09-06.** The original task was TDE negative-mass failures (HO906 "Objective").
  - The 2026-09-03 binary failed the MPI material test with `invalid state ... cell ID 915004 component mask 16`.
  - Diagnosed as a contradictory test expectation: the updater limits radiation only and rejects invalid mass, while the test expected clipping. The test was rewritten (`testHydroMaterialUpdateMPI`) with an independent reviewer's APPROVE (HO906 "Last verified run", "Latest reviewed changes").
  - Earlier fixes from that period, all in HO906:
    - a null environment agent in `BuffersManagerQueryAgent::sendQuery` under MPI_COMM_SELF caused SIGSEGVs;
    - an ownership-preflight order bug for outside-box points;
    - wrong ghost counts in the load-balance weights.
- **2026-09-11.** Job 10175305 died with a byte-identical diagnostic record from the same restart that job 10185979 later used, so the failure was deterministic (mem:rich-individual-partial-mesh-ghost-inconsistency).

### Phase 1: 2026-09-17 to 09-21 (first diagnoses and the cost verdict)

- **09-17.** Partial-mesh ghost inconsistency diagnosed from the cores of job 10185979 (§2.1).
- **09-18.** Fresh TDE starts on 256 ranks:
  - job 10193677: flux used the new point velocity (§2.2);
  - jobs 10193690/10193691: velocity reordering tried and rejected;
  - job 10193692: the consistent explicit step;
  - job 10193693: the energy split change, reverted (§2.3);
  - job 10196266: mesh drift crash, cell 715888 (§2.4).
  - The user ruled that RoundCells keeps its velocities.
- **09-19.**
  - Bin relabel defect fixed with `binnedEndTick` (§2.5).
  - Global fork created.
  - First individual-vs-global cost comparison: individual 4.23x slower pre-pericentre (§3.1). Binary `rich_bin_enforce_late_20260919` ran the fold-on job 10199059 (CR §1 H1b).
- **09-20.** `rich_fmm_throttle_20260920` becomes the production binary (ST §0).
- **09-21.** Per-event fixed-cost analysis of job 10199059, which ran 11319 events (§3.2).
  - The S1 speed items landed: first-half mesh from cache and the adjacency seed, binary `rich_mesh_seed_20260921`.
  - Warm-target A/B.

### Phase 2: 2026-09-22 to 09-23 (agreed plan, step-1 run, crash 50107, drift limit, controller)

- **09-22, morning.**
  - Global post-pericentre continuation (job 10199442): global is 23.4x faster than individual after pericentre.
  - Arm D (job 10199568, `RICH_INDIVIDUAL_RADIATION_RETRY_LIMITS_BINS=0`) confirmed the cadence lever (§3.3).
- **09-22, plan.**
  - The first plan was approved by `gpt-5.6-luna`/medium and then superseded.
  - The r2 plan came from codex-converge run `20260922-133407-2608805` (astra high, 4 rounds, ended at the round cap), a post-loop reconciliation, and a direct astra `VERDICT: APPROVE` at about 15:10.
  - Contents: convergence causes 1A/1B/1C, remedies R1-R3, and speed items S1-S7 with gates (R2P; mem:rich-individual-agreed-plan-2026-09-22).
  - Binary `rich_adaptive_20260922` was the first to contain the adaptive controller (R2P §0).
- **09-22, evening.** The decision document, written by Fable 5.1 in loop `20260922-204442-3616455` and given a final astra APPROVE, set five decisions (DEC):
  - D1: an `afternotok` continuation;
  - D2: S5 instrumentation first;
  - D3: S6s rank-local wake radius;
  - D4: the R2 gate;
  - D5: the R1/R1' design rule.
- **09-22, night.** The step-1 run (job 10200287, R2 off, drift 0, binary `rich_step1_20260922`) and its continuation (job 10200535) both aborted at t=0.17707, cell 50107 (§2.7).
  - Two instrumentation probes ran 11x and 57x slower. The cause was orphan processes on the nodes (§2.8).
- **09-23.**
  - The crash plan came from Fable as loop author plus three direct astra xhigh reviews; final APPROVE at review 3 (CR; CR .codex-review).
  - Binary `rich_trace_20260923` added a cell trace and the S5 wake profile.
  - Arms E0/E1/E2 ran; G1 passed; G2 (`rich_f1_20260923`, drift 0.2 by default) passed the R2 gate, so the R2 default flip was allowed (CR §Results).
  - S7 controller run (job 10204483); S-B discriminator (job 10204569); P1 production-safe global start (`rich_p1_20260923`, astra APPROVE); P2 paired timing; P3 wake fraction (CR §Results).
- **09-23, other.** Same-hardware cost comparison: 9.1x pre-pericentre, 7.4x for the whole run (§3.4).

### Phase 3: 2026-09-24 to 09-25 (full-gravity era: box, FMM, sink, guards)

- **09-24.**
  - The fixed ±5 box with corner slivers forced box growth in global mode from snap_24 (§2.11). Binaries: `rich_global_ub_20260924`, `rich_ub2_20260924`, later `rich_ub10`.
  - The first-ever frame change at t=13.8658 exposed the PolyClip bug and two frame-change bugs (§2.12).
  - FMM imbalance after box growth was fixed with splitter resampling (`rich_boxgrow4`, then fix4) (§2.13).
  - Individual-mode synchronized box growth was built (§2.14).
  - Per-cell radiation limits went into the gain bound (`rich_gain_20260924`) (§2.10).
  - Sink cache fix (`rich_sinkfmm`) (§2.15).
  - Individual-scheme screen (`rich_scheme_20260924`) and VTU output pilot (`rich_vtu_20260924`).
  - Production candidate `rich_final1_20260924` = box growth + RoundCells fixes + FMM fix4 + sink fix. The sources do not describe the RoundCells fixes (mem:rich-individual-box-growth).
- **09-25**, session 8b3f6501 absorbing dbacb723 (ST):
  - mesh trace and threshold sweep (`rich_meshtrace_20260925`);
  - collective deadlock fixes (`rich_amrfix_20260925`, `rich_amrfix2_20260925`) (§2.16);
  - AMR centroid rebuild fix (§2.17);
  - guard floor (`rich_guardfloor2_20260925`, then default `apply` in `rich_floordefault_20260925`) (§2.18);
  - rate-based sink (`rich_ratesink2_20260925`) (§2.19);
  - probe window (`rich_probewindow_20260925`);
  - active-Hilbert rebuild skip (`rich_combined_20260925`);
  - busy-time profiler (`rich_busytime2_20260925`, the new production candidate);
  - long ADAPT vs GLOBAL validation of `rich_final1` (jobs 10208399/10208400);
  - the status and handoff document ST.

### Phase 4: 2026-09-26 to 09-27 (balance/gravity, cadence)

- **09-26.**
  - AREPO source read as the design reference (mem:arepo-individual-timestep-balance-and-gravity).
  - Staged balance/gravity plan BGP, astra-approved per ON header.
- **09-26/27, overnight** (ON):
  - FMM target pruning (`rich_prune1_20260926`);
  - segmented Hilbert ownership (`rich_seg1` to `rich_seg24_20260927`);
  - wake routing reuse;
  - controller first-step fix;
  - window time 183.9 s to 127.4 s.
  - The cadence cascade was found (wrongly attributed at first).
- **09-27, cadence plan.** Two codex-converge runs, `20260927-082820-3496099` and `20260927-094506-3904357`, 4 rounds each, both at the round cap; the final revision was unreviewed and three MAJORs remained open in Stage 4 and Stage 0 (CP header).
  - The cascade was rediagnosed as a float-rounding ratchet in the change-wake spacing (§2.21).
- **09-27, results** (CRS):
  - Stages 1+2 in `rich_wake3`/`rich_wake4_20260927`;
  - Stage 3 re-expand A/B (astra KEEP_OFF);
  - overrun fork A/B;
  - anchor margin (`rich_anc2`/`anc3`/`anc5`);
  - bin-spread cap (`rich_cap2`);
  - new defaults in `rich_def2_20260927`.
- **09-27, separate session (2c3c37fd).** Stale face velocities in the gain bound fixed (`gainfix_20260927` vs `rich_gainbase_20260927`) (§2.23).
- **09-27, night.** t=50 continuation (TDE_L50_GLOBAL job 10222325; TDE_L50_ADAPT job 10222326, cancelled at t=30.53) (§2.24).

### Phase 5: 2026-09-28 (late-phase fixes, partial-event plan)

- Fixed bin-spread ceiling and controller dwell fixes (`rich_fx2_20260928`).
- AMR Fix A (`rich_amrA_20260928`).
- Adjacency realignment and partial-AMR gate (`rich_ag2_20260928`).
- Production TDE_P50_ADAPT (job 10225877) fell to 0.91x by t=39 and was cancelled by the user (mem:rich-individual-cadence-plan-2026-09-27).
- Joint Opus+astra partial-event plan PEP (4 rounds, APPROVED); binaries `rich_s1`, `rich_s2`.
- Scheduling constraint: only one 16-node job at a time, because the user's 45 c1s jobs held 720 of the 1024-core association limit (mem:rich-individual-cadence-plan-2026-09-27).

### Phase 6: 2026-09-29 (replay, FMM drift, aging, user goals)

- PEP step 0, B1 (FAIL), A1, A2 (rejected), A3 (approved), A4a part 1 (approved), determinism and replay (`rich_s4`, `rich_s5`, `rich_s6`).
- FMM resplit drift fix (`rich_s7`); production TDE_P50S7 (job 10232900).
- Segmented-ownership aging and ledger fix (`rich_s10`); production TDE_P50S10 (job 10232907) (PEP results log).
- User goals set (GOALS):
  - K=4;
  - minimum dt not more than 30% below global;
  - at least 1.5x faster than global.
- Fixes `rich_s11` to `rich_s20`; N9 gave 1.62x.
- `rich_s22`/`s23`/`s24`; V23A/B/C runs against TDE_G50 (job 10233031).
- d25g73 (opensm) slowed job 10233165 (§2.8).

### Phase 7: 2026-09-30 to 10-01 (radiation positivity, goals met, pause)

- F2 (`rich_s27`) finished at 1.282x; D1 (`rich_s30`) ruled out persisted controller state.
- The radiation positivity cascade was diagnosed as the non-M-matrix velocity term. Design with astra in MPD; reviews `astra_s34` to `astra_s39`.
- **TDE_P1** (job 10234880, `rich_s39_20261001`): all goals met, 1.765x (GOALS 2026-10-01).
- Cleanup of about 1.4 TB in total.
- `rich_s40` (dead code removed) was built and astra-approved; its equivalence check was pending at the pause (PAUSE). Per the 2026-11-18 update it was completed on 10-01, with s41 hash-equivalent.

---

## 2. Challenges, crashes and defects

For each: symptom, then cause, evidence, and fix.

### 2.1 Partial-mesh ghost inconsistency (09-17)
mem:rich-individual-partial-mesh-ghost-inconsistency

- **Symptom.** `INDIVIDUAL_HYDRO_INVALID_MASS` in job 10185979 (AutoPartial). Cell 184585 (rank 27, density 6.4e-8, mass 1.0e-13) went negative after four deltas from rank 26 removed 1.15e-13.
- **Cause.** On rank 26 the ghost copy of 184585 had four large phantom faces (total area 7.3e-4). The owner had one tiny face (6.9e-6). Rank 26 was missing 11 of the cell's 14 rank-27 neighbours.
  - MadVoro routes ghost queries through `HilbertTreeEnvironmentAgent`, i.e. by nominal Hilbert ranges.
  - The individual path never exchanges points: every build passes `suppressRebalancing=true, suppressExchange=true`.
  - The mesh drifted 0.05-0.07 (4-6 cell widths). About 18% of ranks 26/27's points sat outside their nominal leaves (8.5% at restart).
  - `DistributedOctEnvironmentAgent` exists but is selected only with a custom indexing kernel.
- **Evidence.** Walking the cores of both ranks; the logged record only says `received_packet_does_not_retain_sender_flux`.
- **Fix direction.** Face-owner verification against the cell owner, or rejecting deltas for faces absent on the owner.
  - Later docs refer to the suppressed-exchange path routing via the oct-tree (R2P S4 mentions "the oct-tree routing refresh that the suppressed-exchange path installs").
  - The exact fix commit is not described in the sources read.

### 2.2 Fluxes evaluated with the new point velocity (09-18)
mem:rich-individual-flux-uses-new-point-velocity

- **Symptom.** Job 10193677: cell 46723 at t=+0.094. All 17 deltas were local; the neighbourhood sat in bins 36/37.
- **Cause.** In `HDSim3D::timeAdvanceIndividual` the new point velocities were stored before `CalcFaceVelocities`, so the whole elapsed interval (face_dt 0.0128) was fluxed with the NEW mesh velocity although the mesh moved 7/8 of the interval with the OLD one.
  - |w_old-v| = 0.3-1.3 against |w_new-v| = 1.6-7.1.
  - The applied mass loss equalled rho x (w_new-v)·n A dt to 0.2%, or 110% of the cell mass.
  - Amplifier: RoundCells with chi=1.75 and a speed scale that includes the neighbours' bulk |v| (5.7 in the BH frame, sound speed 0.15).
- **Rejected fix.** Jobs 10193690/91 used the interval-start velocity; near-vacuum cells died within 45 cycles (v 0.2 -> 3.4 for cell 14600). The end-of-interval choice pairs with the state used in the flux; keep it.
- **Lever left.** Bounding the RoundCells kick, which the user's ruling excludes.
- **2026-09-24 evidence** (job 10204662). Variable-bin evolution perturbs the exterior near-vacuum shell (0.22-0.38 vs 0.03-0.06 after a global start). The adaptive default now starts global (CR §Results "Individual-scheme screen").

### 2.3 Energy split and radiation retries (09-18)
mem:rich-individual-energy-split-and-retries

- Original ordering (job 10193677) died at t=+0.094.
- The consistent explicit step (job 10193692) ran to t=-0.77 without a crash but had 2x the retries between t=-1.45 and -1.15 (169 vs 89).
- Splitting thermal energy with the running momentum (job 10193693) gave 8x more invalid-energy retries and was reverted. The split must use the velocity of the primitive the flux was reconstructed from.
- **Finding.** Each retry halves the event step for every cell and costs 2-3 all-active events plus a tail (down to 6e-6). Retries, not the per-event cost, were the slowdown.
- Wake signals use only sound speed and relative velocity: a near-vacuum cell's velocity grew 0.2 -> 3.4 inside one 0.0016 interval without a wake.

### 2.4 Mesh drift crash, cell 715888 (09-18)
mem:rich-individual-mesh-drift-crash

- **Symptom.** Job 10196266, t=+0.0806, cell 715888 on rank 104.
- **Cause.** The generator moved at 1.22 (about 7 sound speeds) relative to its gas and 2.13 relative to the neighbour. That is 0.026 of travel, about 1.75 cell radii, in one 0.0124 interval. One face removed 80% of the mass on geometry the CFL never saw.
- **Ruled out.** AMR (cell count constant), gravity (a ~ 0.02), and reactive limits.
- **Rule.** Treat "flux too big" as a mesh-motion question first.

### 2.5 Bin relabel defect (fixed 09-19)
mem:rich-individual-bin-relabel-defect

- **Symptom.** Cell 715888 (job 10196266) died carrying bin 36 (allowance 0.0064) while running 0.0124.
- **Cause.** Every bin-lowering path (neighbour closure local and MPI, a passive cell's own limit, the AMR merge recipient) clipped `end_tick` only to `nextAlignedTick(event_tick, new_bin)`, which can equal the old end.
- **Fix.** `binnedEndTick` also bounds the end by `begin_tick + ticksForBin(bin)`. An overdue cell goes to the next tick of the finest bin in use.
  - Overrunning cell-activations fell from ~3800 per event to ~36. `INDIVIDUAL_BIN_OVERRUN` reports the rest.
- **Rule.** Compare `cell_dt` with `ticksForBin(cell_bin)` first.

### 2.6 Convergence causes 1A/1B/1C: radiation limiter in vacuum, retry fold (09-21/22)
R2P §1, §2; mem:rich-individual-vs-global-tde-cost; mem:rich-individual-per-event-fixed-cost

- **1A** (proven). `Diffusion::calculateIndividualTimeSteps` divides the Er change by a floor of `0.02*max_Er`, so near-vacuum cells saturate at `nominal_dt*2` and climb to bins 36-39.
  - They then fail `historical_positive_floor_single_cell_limit`: the extent comparison against the peak cell at 1e-7 means a cell 55x larger fails at a 2.3e-9 density undershoot.
  - Post-pericentre, 7184 of 7206 retries were of this kind. 48% would still fail a density metric at 1e-7.
  - Left as a policy call for the user; unchanged.
- **1B** (proven). With `RICH_INDIVIDUAL_RADIATION_RETRY_LIMITS_BINS` on (the default), a rejected radiation candidate lowers hydro bins, and neighbour closure cascades it. Global sub-steps radiation instead. This decided the 23.4x post-pericentre loss.
- **1C.** Pre-pericentre invalid-energy retries (214 vs 33). DEC D5 measured 176 of 184 diagnostic retries as invalid-energy, in radiation-dominated near-vacuum cells (density 5e-15..2e-6, Erad/(rho e) ~1e15).
- **Remedies.**
  - **R2:** flip the fold default to off. The gate was open on 09-22 (matched-window global 1913 vs arm D 2108 retries/unit t) and PASSED with G2 on 09-23 (CR §Results), so "R2 default flip allowed".
    - Whether the default was then flipped is not stated in the sources. Inferred that it was not: the 09-28 TDE_LTR arm still set `=0` explicitly (CRS 2026-09-28).
  - **R1:** a volume-aware growth cap, `RICH_INDIVIDUAL_RADIATION_DT_VOLUME_CAP`.
  - **R1':** `RICH_INDIVIDUAL_RADIATION_INCREMENT_LIMIT`, written default-off with D5's f=0.15 (CR §4). Its runtime fate is not recorded in the sources read.

### 2.7 Legal-interval mesh-drift crash, cell 50107 (09-22/23)
CR; mem:rich-individual-legal-interval-mesh-drift-crash

- **Symptom.** Jobs 10200287 (fresh) and 10200535 (restart from snap_19, t=0.14116) both died at tick 18210661335040 (t=0.17707), cell 50107 on rank 7, mask 16.
- **Proven.**
  - cell_dt 0.0064 = ticksForBin(36), so there was no overrun.
  - 1,290,771 of 1,750,000 cells were active, which forced a full build, so the partial-ghost mechanism is excluded.
  - All 15 deltas were local.
  - Face 11 (to 717470, rank 104) removed 75.2% of pre_mass; the applied mass sum was -117.5%.
  - The two generators moved at 5.491 relative to each other (kicks 2.96/2.72, cosine -0.84), giving 0.0351 relative displacement over the interval.
  - `RICH_INDIVIDUAL_MESH_DRIFT_FRACTION=0` was hard-set in `submit_step1.sh:35` and production `submit.sh:53`.
  - RoundCells kick = chi·c·d/R with c = bulk speed; measured/model median 1.032 over 1,726,401 cells.
- **Experiments** (CR §Results):

| Arm | Job | Result |
|---|---|---|
| E0, control | 10200855 | Reproduced byte-identically: 88 events, 31m42s |
| E1, drift 0.2 | 10200856 | Passed. Events 52 vs 85 (0.612x), step_s 1575.8 vs 1681.6 (0.937x) |
| E2, fold on | 10200869 | Same abort after 548 events. H1b (R2-off as the cause) contradicted |

- **H3 answered** (E0 trace). At t=0.1579 the pair got bin 37 (0.0128). The held kick overshot the centroid linearly (d/width 0.012 -> 0.308). At t=0.1707 the new kicks were 3.08/2.67 toward each other; abort at the next event.
- **Fix F1.** The existing drift limit at f=0.2: per active cell, `f·min_j|r_i-r_j|/|w_i-w_j|`, floored at 0.0625x the hydro limit.
  - Code default 0 -> 0.2, with an `INDIVIDUAL_GUARDS` startup record.
  - Removing the `export ...=0` in `submit.sh:53` was left as a user decision (CR §6.2).
- **Not adopted.** F2a GCL-rate bound, F2b passive-neighbour deadline, F3 kick cap (contradicts the RoundCells ruling), F4 hydro rejection path.
- **Open.** Why the kicks grew about 7x in about 4.6 intervals.

### 2.8 Orphan processes and sick nodes slowing runs
mem:rich-orphan-processes-slow-nodes; CR §0; GOALS V23A

- **09-22.** Two probes ran 11x and 57x slower, uniformly across phases.
  - Orphans: elads' `rich_intelReleaseMPI` pid 981123 on d25g2 (33 days at 99.8% CPU, no Slurm job) and maorm's two `rich_ddmc_ofi_s` on d25g10 (19 days).
  - The continuation 10200535 landed on d25g2 and ran a median 4.53x slower (3.39-16.3x) over 20 identical events.
- **09-23.** d25g58 failed srun with "Protocol authentication error"; d25g65's ssh host key had changed.
- **09-29.** d25g73 runs `opensm` (the InfiniBand subnet manager). Job 10233165 on d25g[73-88] ran about 60x slower (282 s/step vs 4.9 s). The top-based prescan misses it (~4% CPU).
- **Rules.** Use `--exclude=d25g2,d25g10,d25g58,d25g73`. `sinfo`/`scontrol` CPULoad on idle nodes is stale (showed 11-16 on idle nodes).

### 2.9 Individual-start exterior perturbation (S7 excess) (09-23/24)
CR §Results; mem:rich-adaptive-gain-bound-radiation-cap

- **Symptom.** The S7 adaptive run left individual mode after 77 events but needed 1760 global steps to t=0, against 1310/1318 for global runs. It also had 69 hydro dt cuts vs 20/17, and 7178 radiation solves vs 5891.
- **S-B discriminator** (job 10204569). Starting global reproduced the global driver's 377-step sequence exactly; the S7 configuration reproduced S7's 782 steps. The whole excess came from the 77-event individual start.
- **dt-collapse trace** (job 10204578). Onset at cycle 257 (t=-1.38049, dt 9.1e-4 -> 1.5e-4, then 8.3e-6 at cycle 281 and 5.6e-6 at 282). Raw CFL of near-vacuum shell cells (density ≤1e-14, r 0.52-0.55): face-normal speeds up to 370, one cell at |v|~693 (about c).
- **P3** (job 10204575). Wake fraction 0.25 instead of 1.0 cut the post-start global steps 705 -> 381.
- **Fix P1** (`rich_p1_20260923`, astra APPROVE rounds 1-2):
  - a fresh run with the controller on starts global;
  - decisions are deferred until the early snapshot;
  - sink and AMR run in `SetGlobalPostStep`.
- **Responsible update.** Not identified (CR, "Exterior-cell histories").

### 2.10 Gain bound pinned at 1 by radiation's single global dt (09-23/24)
mem:rich-adaptive-gain-bound-radiation-cap

- **Symptom.** All S7 decisions were `stay_global_little_to_gain` with gain_bound=1.
- **Cause.** `adaptiveGainBound` capped every cell with `Diffusion::calculate_dt` (one MAXLOC dt).
- **Fix** (user "option 2", `rich_gain_20260924`, astra APPROVE after 3 rounds). Radiation supplies per-cell limits (`dt*0.15/diff_i`, cached by cell ID). Rank 0 prints `RICH_MODE_GAIN`.
- **Traps recorded.** The early-output clamp (`RICH_TDE_EARLY_OUTPUT_CLAMP`); start mode. The frame change is not at t=5 (forced at about t~13.85).

### 2.11 Fixed-box corner slivers (09-24)
mem:rich-tde-fixed-box-corner-slivers; CR §5

- **Symptom.** Both drivers kept a rigid ±5 box. Gas above 1e-10 reached the walls between snap_24 (t=0.5242) and snap_25 (t=0.6565). By t~1.9, corner cells of width ~1e-4 pinned dt at about 3e-5 (FG2 jobs 10204588/10204589).
- **Fix.** User chose box growth in global mode from snap_24:
  - `RICH_TDE_UPDATE_BOX=1` (after global steps, every 7 cycles);
  - `RICH_TDE_RESTART_FROM_SNAPSHOT=1`;
  - an FMM fix (a retained root must match the domain lattice id; regression `domain_growth`).
- **Result.** Jobs 10204809 (GLOBAL) and 10204876 (ADAPT) grew identically at cycles 1603/1610: x to [-8.14, 6.5], 1.75M -> 1.78M cells, dt about 2e-3.
- UpdateBox is not conservative: it recomputes extensives from primitives.

### 2.12 PolyClip far from origin, plus two frame-change bugs (09-24)
mem:rich-polyclip-far-from-origin

The first frame change was at t=13.8658.

1. `UpdateReferenceFrame` in the adaptive driver required the individual layout and aborted on the global path. Fixed by the global fork's in-place shift (bitwise-equal restart).
2. "Incomplete MPI neighboring-cell removal remap". `PolyClip.cpp clipFace` used a 1e-12·edge tolerance, below ulp(|x|) at |x|~170. The same plane in two representations clipped to volumes 33% apart.
   - Fixed as clipper v3, representation-independent. astra rounds v1 and v2 CHANGES_REQUIRED, then approved.
3. "overflow (in 3D xyz->d)". `AddNeighborRemovalPartners` ghost-exchanged `anchor_flags` with the default fill (element 0), so wall mirrors became anchors and `GetOwner` was called outside the box. Fixed with an explicit zero default and skipping outside-box neighbours (astra APPROVE).

### 2.13 FMM gravity imbalance after box growth (09-24)
mem:rich-fmm-gravity-imbalance-box-growth

- **Symptom.** At the first growth (cycle 3150) the solve took 3.7 s, then about 1.5 s for good: local traversal max about 40x the mean, `bytes_owned_max` 259-277 MB.
  - The "individual 0.75x" CMP300 A/B (10205129/10205130) was unfair: the IND arm never grew its box. The fair A/B (10205329/10205330) gave 0.40x.
- **Cause** (diagnosed by a subagent, job 10205819). `solveRedistributed` sampled the gravity-owner splitters once. UpdateBox (upper z 105.26 -> 154.67) then put 444.6k of 3.17M particles on one rank (mean 12.4k).
- **Fix.** Resample on a domain change or when straggler debt reaches the last rebuild cost; `RICH_FMM_GRAVITY_RESPLIT=0` restores the old behaviour.
  - A/B 10205830/10205831 (`rich_boxgrow4`): post-growth gravity 3.48 -> 0.54 s/step, step 4.88 -> 1.95 s.
  - astra: CHANGES_REQUIRED (per-process statics, cold baseline, ...), then fix4 xhigh APPROVE.
- **Side effect.** The debt trigger is wall-time based, so runs are not bitwise reproducible unless RESPLIT=0.
- **Pre-existing.** FMM error about 11% RMS at order 2, theta 1.0.

### 2.14 Box growth missing in individual mode (09-24/25)
mem:rich-individual-box-growth

- The user rejected the ad hoc workaround and asked for a production mechanism. Built:
  - `BoxGrowthDue`;
  - `RequestSynchronizedIndividualEvent`;
  - `UpdateBoxSynchronized`;
  - `Simulation::GrowDomainAtSynchronizedIndividualState`, with a rebalancing build, state migration, CFL on the rebuilt mesh, and `NotifyDomainChanged`.
- User conserved-state choice: "legacy in both".
- **Evidence.** Global path unchanged (52 steps, 104 FMM counters identical). Individual growth at cycle 3147: 17734 cells added, inserted mass 2.1e-12.
- **Reviews.** astra xhigh design and code r1-r3 CHANGES_REQUIRED, r4 APPROVE conditional on regression evidence. Regression evidence r1 CHANGES_REQUIRED, r2 APPROVE (`individual_box_growth`, 7 passes plus a negative control).

### 2.15 Sink cache flush forcing two FMM solves per event (09-24)
mem:rich-individual-per-event-fixed-cost

- **Symptom.** 119 of 126 events ran a first-half mesh plus a second full FMM solve (85 s of 307 s).
- **Cause.** `RemoveCenter::Apply(context)` zeroed `cached_accelerations` and `gravity_half_kick_pending` of every cell whenever it changed any active cell's mass.
- **Fix** (astra xhigh APPROVE after 6 rounds). No global flush. Cells below TDEGravity's mask get an exactly-zero cache. After individual AMR, `refreshCurrentAccelerationCaches` does one full solve.
- **Measured** (job 10208288, `rich_sinkfmm`):
  - first-half solves 1 of 121;
  - small event 0.59 s median (was 1.34);
  - gravity 12% of individual wall (was 38%);
  - throughput 0.42x global (0.24x before).
  - The sink changed mass in only 9 events (max 6e-17 of total mass).
- **Also.** A ZeroForce3D O(N_active·N) copy fix (serial regression 164.9 -> 49.1 s; not relevant to the TDE).

### 2.16 Collective identity gates and deadlocks (09-25)
mem:rich-individual-collective-identity-gates; ST §5.1

- **Symptom.** Job 10208404 (`PARTIAL_BUILD_FRACTION=1.0`) hung at cycle 3189. gdb on 32 ranks: 31 in `tess.BuildParallel` -> `MPI_Allreduce(LAND)`, one already in `MPI_Probe`.
- **Cause.** `identity_mesh` was decided per rank. Rank 54's target covered 100% of its cells, so it skipped the collective build.
- **Fix.** Agree it with MPI_LAND, validated by job 10208408. The same pattern in `rebalanceCommittedIndividualState` was fixed with point count plus identity map and MPI_MIN (static validation only).
- Unreachable at the 0.5 default on non-empty ranks.

### 2.17 AMR rebuilt from cell centroids (09-25)
mem:rich-individual-amr-centroid-rebuild; mem:rich-tde-long-validation-2026-09-25

- **Symptom.** The first all-cells AMR pass after an individual stretch added 40-45k cells (global passes add 5-9k). Cell ratio ADAPT/GLOBAL grew 1.0003 -> 1.0108 -> 1.0197, about 1% extra cells per probe.
- **Cause** (astra xhigh DIAGNOSIS: CONFIRMED; present since e8c6ad9ec). `AMR3D::ApplyIndividual` used `context.gravity_source_points`, which holds the cell centroids. That is a flux-free Lloyd step: generators jumped up to 2.1 widths and unblocked the MassRefine roundness guards.
- **Evidence.**
  - Static A/B, generator vs centroid mesh: 2,497 vs 26,978 cells (snap 51) and 6,745 vs 36,013 (snap 52).
  - New regression `amr_random_individual`: old code FAIL (serial moved 30,069; MPI-64 moved 602k), fix PASS (0 moved).
- **Fix.** Explicit `IndividualStepContext::generator_points`. astra r1 CHANGES_REQUIRED, r2 APPROVE. Merged into `rich_floordefault_20260925` (ST §5.5).
- **Residual.** Individual passes refine only active cells.

### 2.18 Thermal-loss guard at the sink edge (09-25)
mem:rich-individual-thermal-guard-sink-cadence; ST §5.2

- **Symptom.** dt collapsed after switching to individual (finest bins 25-35; event interval median 0.06 of the floor).
- **Cause.** Every guard limit below the floor was the thermal-loss guard (A: 1081). The cells were near-vacuum (rho 1e-18..1e-20) at r=5.4-5.7, inside sink radius rsmooth=5.71. Their own CFL is 3-25x the floor, but the guard cut them to 0.02-0.05 of it, and closure spread the fine bin.
- **Fix.** `RICH_INDIVIDUAL_GUARD_FLOOR`: floor at the cached minimum hydro CFL/source limit (the global step's hydro part). Report mode, then default `apply` after the user chose "option 1" (astra xhigh APPROVE).
- **Safety gate.** Crash-50107 restart jobs 10208525/10208526 passed.

### 2.19 Sink drained per event (09-25)
mem:rich-individual-thermal-guard-sink-cadence; ST §5.3

- **Symptom.** Job 10208596 degraded from 3.8e-4 to 5.8e-5 sim/s; finest bin 30 -> 28.
- **Cause.** `RemoveCenter`'s x0.8 factors were applied to every active cell every event, so drain rate tracked activation rate (positive feedback).
- **Fix** (user approved; astra xhigh APPROVE after 4 rounds). Factors raised to interval / `GetIndividualGlobalStepReference()`. Temperature map `max(1e4, min(1e7·0.8^(x-1), T·0.8^x))` composes exactly.
  - Global path byte-identical (jobs 10208625/10208626, 8,195/8,195 datasets).
  - Binary `rich_ratesink2_20260925`; trial job 10208627.

### 2.20 Active-cell concentration and per-event fixed cost (09-25 to 09-27)
ST §2-§4; BGP; ON

- **Concentration.** `current_active_max_mean` 40-130. Busiest-rank target 30-58x the mean (e.g. cycle 5159: rank 223 had 12,630 vs a mean of 413).
- **Consequence.** The per-rank 0.5 closure threshold made 26 of 38 small events full builds (0.62-0.64 s).
- **Active rebalancer.** Rejected (proposed owned skew about 200-214 vs a cap of 2). Session dbacb723 proved a lower bound of 211-214 for contiguous ranges.
- **FMM.** About 0.15 s per solve regardless of the active count (846 active cells cost more than a global step's 3.1M): O(N) source side plus the full cached interaction plan.
- **Fixes.** FMM target pruning and segmented Hilbert ownership (§4.5, §4.6). The source-assembly item turned out to be 6 ms, not 0.15 s: the rest was FMM straggler wait (ON Stage 0).

### 2.21 Cadence cascade (09-26/27)
ON; CP §0.1; CRS

- **Symptom.** Later individual periods ran at 0.65x global. Event tick spacing halved 1024 -> 512 -> ... -> 0 (in units of 2^20 ticks).
- **First attribution** (ON, wrong for the halvings): accuracy guards lowering bins mid-interval, with `binnedEndTick` sending overruns to the finest-bin tick.
- **Correct cause** (two independent replays: Opus `cascade.py` and astra 17-digit arithmetic). The wake interval was `context.event_time - context.previous_event_time` in floating point (hdsim_3d.cpp ~3859), then quantized with a floor (IndividualTimeStep.cpp ~1216-1255). An origin near 20.9 gives ~1 ulp error, so a 2^k spacing drops a bin.
  - Jobs 10213459 + 10213497: 36 predicted short wakes, 36 of 36 halved.
  - Job 10213454: the best anchor candidate explains 239 of 253 change-wake events.
  - The first period is clean because `initial_dt = 0.000931322574615478515625 = 10^6/2^30` is dyadic.
- **Fix** (Stage 1, `rich_wake4`, astra r3 APPROVE). Change wakes end at the next scheduled event (`finalizeChangeWakes` after commit, AMR and balance). The float spacing is gone; the invariant T1 == T0 costs one uint64 Allreduce per event.
- **Stage 2** (r2 APPROVE). Remote neighbour-bin requests go through `binnedEndTick` (minimum of local and remote applied once). `restore()` rebuilds `minimum_occupied_bin_`, which was 0 after a restart.

### 2.22 Controller entering global at the cascade's tiny dt (09-27)
ON "Adaptive controller"

- **Symptom.** 5 wrong returns to individual (job 10213481, 502 s vs 307 s). The first global step was the cascade's 4.6e-5..8.5e-5, so the 8-step probe was all ramp.
- **Fix.** The first global step is at least the finest occupied bin (astra r7). Job 10213497 then took 366 s.

### 2.23 Stale face velocities in the gain bound (09-27)
mem:rich-gain-bound-stale-face-velocities

- **Cause.** `adaptiveGainBound` runs after the globalPostStep callback, which runs AMR every 10 cycles. `CollectCellTimeStepLimits` used the retained `face_vel_scratch_`.
- **Fix.** Build-generation stamp. A stale collection gives a NaN bound (no veto), logs `RICH_MODE_GAIN_SKIPPED`, and retries at the next step. A pre-callback snapshot was rejected by astra.
- **Runtime A/B** (jobs 10222214/15 + repeats 10222223/24). OLD gave gain_bound=1 on every AMR-cycle gate (5110/5140/5170/5200) vs about 7.8 around them; NEW skipped exactly those. Earlier GFLOORB jobs had vetoed probes because of this.

### 2.24 Bin-spread cap as finest+K: late collapse at t~30.2 (09-27/28)
CRS 2026-09-28; mem:rich-individual-cadence-plan-2026-09-27

- **Symptom.** TDE_L50_ADAPT (job 10222326) after t~30.2: events at 6e-5..2.4e-4 vs global dt 1.2e-3, 45% active per event, about 0.33x global. Cancelled at t=30.53.
- **Cause.** The cap was finest+K, so one cell pinned at bin 26 (likely the radiation-retry limiter) dragged 8.9M cells to bin 28. The stale-baseline revert kept dwellMultiplier at 16 (1036-event dwell). The controller's global probe ramped from the finest bin.
- **Fix** (astra APPROVE round 3; `rich_fx2_20260928`):
  - the cap is a fixed ceiling `min(maximum_bin, initial_bin+K)`;
  - the gain model uses the same ceiling;
  - dwellMultiplier resets on domain change and stale-baseline revert;
  - `RICH_ADAPTIVE_DWELL_WALL_MAX=1800`.
  - Unit tests via friend `AdaptiveControllerTestAccess`.

### 2.25 Individual AMR starvation and the adjacency cache (09-28)
CRS "late-phase parity"

- **Fix A.** The every-10th-event AMR gate aliased with all-active events (68 of 68 missed), causing a removal deficit, 8% extra cells and about 290k-cell bursts. The driver now runs a full AMR pass at the first all-active event after `RICH_TDE_FULL_AMR_INTERVAL_BINS=10` finest intervals (`rich_amrA_20260928`, astra APPROVE).
- **Adjacency.** `ResetIndividualMeshState` cleared the adjacency cache after every changing AMR pass (117 of ~740 events), giving about 4900 closure additions per partial event. Now realigned by stable ID; partial AMR gate dropped; empty-remap skip.
  - Partial-event AMR 0.32 -> 0.02 s (`rich_ag2_20260928`).

### 2.26 FMM ownership never re-split in individual mode (09-29)
mem:rich-individual-replay-and-fmm-drift; PEP

- **Symptom** (job 10232755). The individual advantage decayed 1.37x -> 1.26x. Gravity per partial event 0.16 -> 0.32 s; all-active 0.47 -> 1.01 s; gravity owner 36k -> 103k particles.
- **Cause.** Every individual solve passes a target mask; masked solves never set the baseline or add debt. Debt froze at 2.64 s under a 2.67 s threshold.
- **Fix** (`rich_s7`). A mask full on every rank counts as unmasked. Likely the cause of P50's decay to 0.91x.

### 2.27 Segmented-ownership aging (09-29)
PEP results log

- **Symptom.** Production 10232900 ran at 0.85x from t=39.2 to 41.4. Partial events 1.95 -> 5.53 s, full builds 2.1 -> 5.1 s, in the ghost exchange.
- **Cause.** The dominant class (0.1-1% active) had no positional reference, which vetoed every revert (net_benefit -57 s, 8 losing windows).
- **Fix** (`rich_s10`, astra APPROVE). All classes in the ledger, bounded revert-measure / revert-unjudgeable. Then a per-class aging re-plan (`rich_s20`) (GOALS item 4).

### 2.28 Frozen mesh on every switch into individual mode (09-29)
GOALS item 1

- **Cause.** `IndividualTimeStepScheduler::initialize` zeroed point velocities. Traced cell 13873022: density 5.7e-13 -> 2.1e-12 and Tgas 2.5e4 -> 1.2e7 K in one interval. Its radiation limit 3e-4 put the cadence 3 bins down.
- **Fix** (`rich_s14`/`s15`). `PrepareIndividualEntryPointVelocities` + `setInitialPointVelocities`.

### 2.29 Grey radiation units, dyadic anchor loss, radiation dips (09-29)
GOALS

- **Units** (`rich_s11`). The radiation temperature was computed from code-unit energy density. Fixed; no effect on the collapse.
- **Anchor loss** (`rich_s17` -> `s20`). A limit 4% below the anchor cost a whole bin. Fixed by anchor-crossing radiation subcycling (`RICH_INDIVIDUAL_RADIATION_ANCHOR_SUBCYCLE`, default on).
- **Dip in V23A** (job 10233168). Cell 14676195 at t=42.3252 had L = 3.6e-4 = 0.217x the anchor (below band 0.25). Its bin fell to 27; Er dropped 96% and rebounded. Fixed by band 1/8 (V23B).

### 2.30 Dirichlet radiation-coupling collapse (open)
GOALS "N95 collapse"

- At margin 0.95, collapse at t=40.90. A strongly coupled cell (Fleck 0.41, density 1.9e-10) dropped Er by 95% in one 1.48e-3 interval, consistent with solving against frozen passive neighbours.
- Subcycling mitigates it (finest bin 26 on vs 20 off).
- The candidate accuracy check (V22A, job 10233093) rejected 147 candidates down to 8.6e-7 and is unusable; it was removed in s41.
- astra's suggested structural fix: one-ring radiation promotion.

### 2.31 Radiation momentum-positivity cascades (09-30 to 10-01)
GOALS 09-30, 10-01; mem:rich-radiation-momentum-positivity-2026-10-01; MPD

- **Symptom.** F2's late windows fell to 0.70-0.85x. Per-event radiation went 0.91 -> 5.4 s. 3833 s of radiation sat in events with retries, plus 948 s of failed attempts.
- **Cause.** Positive off-diagonals from the central-differenced velocity (pressure-work) term in `Diffusion::BuildMatrix` made the matrix non-M, so dim cells solved negative.
  - α≈0.013 even at f=1 (jobs 10233490/10233500/10233558).
  - Halving never cures it; near-vacuum cells also went negative in internal energy at any dt (a 139-halving cascade in s34/s35).
- **Fix** (`RICH_RADIATION_MOMENTUM_POSITIVITY=1`, default off, grey with hydro on; astra s34-s39, APPROVE at s39):
  - minimal diagonal lumping;
  - energy-consistent PostCG exchange;
  - kinetic cap (user option C, L=0.5 via `RICH_RADIATION_MOMENTUM_KINETIC_LOSS_FRACTION`);
  - thermal cap.
- **Correction of 2026-11-18.** The `attempt` field counts rejections per radiation call, not halving depth.

### 2.32 Nondeterminism from wall-time decisions (09-29)
PEP Determinism; mem:rich-individual-replay-and-fmm-drift

- Two identical controls first differed at event 216, driven by:
  - the segmented-ownership revert;
  - the controller's dwell and probe budget;
  - FMM resplit debt.
- With `ACTIVE_HILBERT_CACHE=0` + `AUTO_REBALANCE=0` the runs were bitwise identical (311 events, 9,322,198 cells), but balancing was off.
- The replay set that keeps balancing on is in §5.

---

## 3. Benchmarks

Ratios greater than 1 mean individual is faster unless stated.

### 3.1 Pre-pericentre, 2026-09-19 (d26g, fresh from t=-1.5189)
mem:rich-individual-vs-global-tde-cost

- **Global.** Reached t=0 in 49:08 wall (2596 s step_s, 1318 cycles).
- **Individual.** Cancelled at t=-0.7055 after 5031 s.
- **Head-to-head over 0.8133 units:** 5031 vs 1188 s = **4.23x slower** (early window 4.64x).
- **Causes.**
  - Per event 1.654 vs 1.523 s; 3.46 builds/event; mesh 2168 vs 188 s.
  - Median event_dt 2.0e-4 vs 1.09e-3; 3041 events vs 780.
  - Guards fired 2142 times (drift 1005, mass 527, change wakes 285, thermal 241).
  - Retries 127 vs 19 (214 vs 33 overall).
  - The "better near pericentre" hypothesis is dead.

### 3.2 Per-event floor, 2026-09-21 (job 10199059)
mem:rich-individual-per-event-fixed-cost

- **Event costs.** Pre-pericentre: <100 active 0.63 s, all-active 1.76 s, vs global 1.42 s. Post-pericentre: <100 active 4.1 s, median 5.4 s, vs global ~2.9 s.
- **Breakdown of the 5.4 s event.** Mesh 2.5, gravity 1.2, radiation 0.7, scheduler 0.39, hydro 0.09.
- **S1 A/B** (10199440 on / 10199441 off, snap_23, 266 identical events):
  - builds per event 4.9 -> 1.3;
  - total 2372 -> 1701 s (-28%);
  - median small event 3.36 -> 1.85 s.
- **Warm target** (10199573). Partial build 0.89 -> 0.54 s.
- **Partial build composition.** 85-90% of a ~0.9 s partial build is fixed MadVoro collective work. A full build (~30 s) is almost all "bringing ghosts".

### 3.3 Post-pericentre, 2026-09-22
mem:rich-individual-vs-global-tde-cost; R2P §0

- **Global continuation 10199442.** 1606 s over 252 steps vs individual 37590 s over 6910 events: **global 23.4x faster**.
- **Window table** (summed step_s per unit t):

| Run | Events/unit t | Retries/unit t | Wall s/unit t |
|---|---|---|---|
| A (fold on) | 9458 | 10451 | 53032 |
| D (fold off) | 1938 | 2108 | 36205 |
| Global | 557 | 2229 | 3538.74 |

- **Arm D.** 1.47x per wall second over arm A; 36 full builds at 26-30 s (37% of wall).
- **Matched-window global rate.** 119 retries in 29 steps = 1913/unit t.

### 3.4 Same hardware and whole run, 2026-09-23 (d25g)
mem:rich-individual-vs-global-tde-cost; CR §Results

- **t -1.519..-0.259.** Global (job 10204361) 1112 s/unit t (1.24 s/step) vs G2 10100 s/unit t (3.36 s/event) = **9.1x slower**; 3.2x without the wake limiter.
- **Whole run to t=0.46.** G2 28,102 s (8h00m) vs global 3,780 s (1h13m) = **7.4x**. S7 4,351 s.
- **Gap composition.** About 6x pre-pericentre, 65% of it wake-tree source routing.
- **E1 S5 profile.** wake_s 891 of 2035 s (44%).
- **F1 cost vs step 1** (pre-pericentre). Events 0.626x, step_s 0.742x.
- **P2** (10204576/10204577). ADAPT/GLOBAL wall 0.992 and 0.990. Identical 1567-step sequence; bitwise fields at snap_0/12/23. Non-step time 605-621 s (13.8-14.1%).
- **VTU pilot** (10204637). 24.3-25.4 s per output vs 11.2-11.3 s without VTU (54.6% saved; about 324 s, 7.4%, to t=0.46).

### 3.5 Full gravity, 2026-09-24/25
mem:rich-individual-per-event-fixed-cost; mem:rich-fmm-gravity-imbalance-box-growth; ST §1

| Comparison | Individual vs global |
|---|---|
| CMP300 (unequal box) | 0.75x |
| Fair, grown box | 0.40x |
| FMM fix, individual (10205832) | 0.24x |
| `rich_sinkfmm` / `rich_final1` | 0.42x |

- **CMP300 detail.** 126 events vs 56 steps, 2.3 s vs 5.3 s per step. The drift-rule change alone took a trial from 0.074x to 0.97x (44 s).
- **Long validation** (10208399/10208400). Probes measured 0.27x and 0.11x and switched back; probing cost about 0.8%; mass equal to 1e-15.
- **Guard floor A/B/G**, 0.0767 sim from snap_full_54:
  - A: 738 events, 871 s, 0.14x of G;
  - B: 83 events, 198 s, 0.62x of G (4.4x A);
  - G: 51 steps, 122 s.
  - Closer to global with the floor: density L1 1.2e-2 (B) vs 2.7e-2 (A); Erad -1e-4 vs +1.6%.
- **Rate sink.** 2.55x the old throughput; about 0.4-0.5x global; 1.72 events per global step.
- **Small event** (`rich_busytime2`). 2.03 s vs global step 2.21 s. Budget: mesh 0.64, gravity 0.30, radiation 0.33, fluxes 0.21, AMR 0.15, sync etc. ~0.3 (ST §1).
- **Busy-time medians** (ST §2.1):

| Event type | Wall | Busy, mean rank | Busy, least busy |
|---|---|---|---|
| <0.1% active | 1.19 s | 0.37 s | n/a |
| 0.1-2% active | 2.03 s | 1.26 s | 1.16 s |
| Global step | 2.21 s | 1.53 s | n/a |

- **Threshold sweep.** ±5% throughput. An event with 0.1-1% active costs 1.44 s.
- **Seed shells 3.** Rebuilds 82 -> 14, but full builds 40 -> 64; wall 171.7 vs 178.7 s.
- **Hilbert skip.** 75 of 83 decisions skipped; decision time 24.2 -> 3.6 s; wall 198.8 -> 178.2 s.

### 3.6 Overnight 83-event window, 2026-09-26/27 (snap_full_54 -> t=20.9015, RESPLIT=0)
ON

- **Pruning A/B** (10213427/10213428). Byte-identical. 183.9 -> 169.8 s. Solve 0.322 -> 0.099 s. LET bytes 248 MB -> 4.4 MB.
- **Segment sweep.**

| S | Wall |
|---|---|
| 1 (positional) | 169.8 / 167.7 s |
| 2 | 147.7 s |
| 3 | 148.5 s |
| 4 | 132.3 / 132.5 s |
| 6 | 134.8 s |
| 8 | 138.9 s |
| 4 + 3 seed shells | **126.8 s** |
| Bin-balanced S=4 / S=8 | 138.1 / 136.0 s |

- **Other arms.** B3 solveOwned 312 s. Ledger fix 125.9 s (job 10213480).
- **Final, defaults only.** 127.4 s (job 10213543) vs global about 124 s: parity.
- **Adaptive to t=21.** Global 307.3 s; seg11 342.0 s; seg14 381.6 s; 502 s with the wrong returns; 366 s after the controller fix.
- **Event cost.** 0.55-0.68 of a global step.
- Gate of ≥1.15x not met.

### 3.7 Cadence work, 2026-09-27
CP §0; CRS

- **Gate.** Window ≤106.578 s (global 122.565 s, job 10208630).
- **Stages 1+2.** Adaptive 343.8 -> 311.1 / 309.1 s vs 307.3 s. Individual covers 80% of sim time. Window unchanged (129.6 vs 129.8 s).
- **Re-expand.** 129.8 -> 121.0 s.
- **Overrun fork** (10222168/69). 56 vs 77 events, 88.8 vs 106.1 s. Worst overrun 5.0 in both.
- **Anchor margin.** Window m=0.8: 98.7 s (1.24x, worst overrun 14.5). Window m=0.9: 105.0 s. Adaptive m=0.8: 280.0 s (1.10x).
- **Cap K** at m=0.8. K=4: 97.8 s, worst 4.0. K=2: 102.8 s, overruns 3,430 / worst 2.0. Adaptive K=2: 280.4 s, density L1 2.12e-2.
- **Defaults in `rich_def2`.** Window **101.2 s (1.21x)**, adaptive **283.5 s (1.08x)**. Crash gate (job 10222322) passed; 7/7 regressions.

### 3.8 Late phase, 2026-09-28/29
CRS; PEP; mem:rich-individual-replay-and-fmm-drift

- **fx2 A/B** from snap_full_61, step_s to t=31.10. Global 5535 s; LTF 4694 s (1.18x); LTR 4644 s (1.19x).
- **Late-phase matched runs** (t=34.16-34.88):

| Binary | Ratio | Partial event |
|---|---|---|
| `rich_bs1` | 1.10x | 2.39 s |
| `rich_bs1` with K=3 | 1.08x | n/a |
| `rich_ag2` | 1.19x | 2.08 s |

  - All-active event 6.9 s vs global step 5.1 s.
- **P50 production.** 0.91x by t=39.
- **Late cost model** (PEP Problem). Partial event 2.73 s. Per unit time 2529-2687 s vs global 2517 s (0.94-1.00x).
- **s4 combined vs global.** 1.37x -> 1.26x (1370 vs 1736 s).
- **s7 vs global** (10232792/93). **1344.5 vs 1769.0 s, 1.32x**, flat across sub-windows.
- **s10 vs s7** (from snap_full_69). 1908 vs 1443 s (1.32x).
- **A1 under replay.** +8% / +11%. Its perturbation is smaller than run-to-run divergence.

### 3.9 Goals runs, 2026-09-29 to 10-01
GOALS

- **Window snap_full_69 -> 41.3** (global control 10232917):

| Run | G2 run min | Events below 0.7 | G3 |
|---|---|---|---|
| SK4 | 0.28 | 40% | 1.26x |
| SK4V | 0.56 | 37% | 1.18x |
| M9 | 1.27 | 1.7% | 1.42x |
| **N9** | 1.27 | 1.7% | **1.62x** |
| N95 | 0.002 | 46% | 0.90x |

- **V23A.** 1.19x overall; adopted-individual windows 1.54-1.87x; G2 run minimum 0.223.
- **V23B.** 1.52x; time-matched minimum 0.727.
- **V23A cost profile.** 922 s vs about 1420 s. 15 all-active events cost 263 s. 179 events with <1% active cost 2.6 s each (partial mesh 1.18 s, about 7 ghost rounds per attempt at ~55 ms).
- **F2** (`rich_s27`, A1 on). G3 1.282x; G2 0.915. The 41.86-47.86 segment was 1.541x; later windows 1.102, 0.846, 0.698, 0.794, 1.001.
- **D1.** 0.811x vs F2's 0.766x.
- **Positivity window** (t=48.84 -> 49.2). 16 vs 24.5 min; 4 vs 87 retries; 1.40x vs G50 (flag off 0.90x).
- **TDE_P1** (job 10234880, snap70 -> t=50.0015):
  - **16531 s vs G50 29173 s = 1.765x**; every 0.5 window ≥1.23x;
  - G2 ratio **0.970** (9.07e-4 vs 9.35e-4);
  - K=4;
  - retries 69 vs 675 (F2) and 701 (G50);
  - closure maxima: reservoir 5.4e-16, coefficient 4.1e-13.

---

## 4. Physics and algorithm design decisions

1. **Keep the end-of-interval velocity pairing.** Never overwrite a passive velocity mid-interval; RoundCells is never capped (mem:rich-individual-flux-uses-new-point-velocity; PEP Principles; ST §0).
2. **Mesh-drift limit (F1, f=0.2).** A per-cell runtime criterion that switches both ways (CR §3). Shown necessary with R2 on or off (E2).
3. **Retry fold off (R2).** Radiation rejections sub-step inside the event instead of lowering hydro bins, matching global's policy (R2P §2; CR §Results G2).
4. **Adaptive controller.**
   - Measures τ = sim/wall per mode; probes with a budget (probe fraction 0.1, margin 1.15, gain minimum 1.5, dwell 64) (R2P S7).
   - Additions from this period:
     - fresh runs start global and decisions wait for the early snapshot (P1);
     - per-cell radiation limits in the gain bound;
     - the probe window covers the coarsest bin, capped at 4x the budget, logged `RICH_MODE_PROBE_EXTENDED`;
     - first global step ≥ finest bin;
     - stale-face-velocity skip;
     - dwell reset and `DWELL_WALL_MAX=1800`;
     - the gain grid uses the current hydro minimum;
     - `RICH_ADAPTIVE_STAY_INDIVIDUAL=1`: no global probe after individual is adopted (GOALS s22/s23).
5. **Guard floor and rate-based sink.** Accuracy guards are floored at the global step's hydro part. The sink acts per unit time, not per activation (ST §5.2-5.3).
6. **Synchronized box growth** in both modes; never compare modes with different box histories (mem:rich-individual-box-growth).
7. **FMM.**
   - Splitter resample on domain change or straggler debt (fix4).
   - Target pruning, `RICH_FMM_TARGET_PRUNE=1`: masks the local plan, LET execution and downward pass. Byte-identical; LET traffic shrinks because owners pack only requested slots (ON).
   - Full-mask solves count for resplit (s7).
   - Rejected or deferred, per ON plan status: B1 source dirty bits, B3 solveOwned, B4 push/pull rewrite (the exchange is 0.016 s per solve), incremental sources, hierarchical gravity (needs a near-sink physics check and a half-kick redesign).
   - AREPO comparison (mem:arepo-...): AREPO decomposes only above an active fraction and builds a full gravity tree each sync. `HIERARCHICAL_GRAVITY`-style direct sums over active particles only are valid only with its bin-cumulative split (BGP §5).
8. **Segmented Hilbert ownership.**
   - `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENTS=4`: interleaved S·P equal-count pieces, piece i to rank i mod P. This replaces the rejected single-range active cut (ON A1).
   - Chosen over the bin-balanced plan (decays in ~10 events) and the work-weighted variant (neutral).
   - It mainly turns full builds into partial ones (26 of 38 small events were full before).
   - Adoption is a measured probe with a whole-event, same-class ledger, reverts after losing windows, and collapse to positional at global entry (`rebalanceToPositionalOwnership`, because PointsManager's 1.15 gate blocks `tess.Rebalance`).
   - Later fixes: ledger coverage and aging re-plan (s10, s20). The GADGET-style multi-constraint packer from the 09-25 converge loop was not approved (ST §2.3); the interleaved scheme superseded it.
9. **Active-Hilbert rebuild skip.** If a passive run's cell count over N/P exceeds the skew limit, the rebuild is provably rejected and is skipped (mem:rich-individual-hilbert-skip-and-busy-time).
10. **Change-wake rule.** A woken passive cell ends at the next scheduled event (T1 == T0). Level-2 deadline valve and adaptive loss budget specified but conditional (CP §1.2, §3).
11. **Anchor margin.** `RICH_INDIVIDUAL_BIN_ANCHOR_MARGIN`: bin 30 at m x the last global step's CFL/source suggestion rather than the ramp-limited dt.
    - m=0.8 in `def2`; m=0.9 under the user goals; entry reference 0.9 x min(global suggestion, entry CFL minimum) in s22/s23.
    - The first interval is bounded by all synchronized entry limits (`ComputeIndividualEntryIntervalBound`).
    - Rationale: the event rate is set by w_min; slack under a ramped anchor had been absorbing float-shortened wakes (CP §2.1; CRS Stage 4).
    - Margin ≤0.9 until the Dirichlet cascade is fixed (mem:rich-individual-goals-k4-2026-09-29).
12. **Bin-spread cap.** `RICH_INDIVIDUAL_MAX_BIN_SPREAD=K`.
    - Introduced to bound closure-driven overruns (astra's recommendation); K=2 default in `def2`.
    - Changed to a fixed ceiling initial_bin+K after the t~30 collapse; K=4 by the user goal of 09-29.
    - K=3 rejected at 09-28 (CRS).
13. **Radiation anchor subcycling and band.**
    - A grey limit in [band, 1) x anchor keeps the hydro interval at the anchor bin and subcycles radiation.
    - The limit lives in `CellTimeState::radiation_accuracy_limit` and migrates, is checkpointed and is inherited.
    - Band default 0.5; production 0.125, because relative-change limits satisfy L ≥ 0.15 x anchor (GOALS).
14. **AMR cadence.** Full pass at the first all-active event after 10 finest intervals; AMR builds from generators, not centroids (CRS 09-28; mem:rich-individual-amr-centroid-rebuild).
15. **Momentum positivity.** Minimal lumping (`a'_ij = a_ij - e_ij`, `A'_ii += Σ e_ij`), assembled face timesteps in PostCG, and kinetic and thermal caps that conserve energy exactly. Global and multigroup paths are unchanged when the flag is off (MPD §1-3).
16. **Kept as policy, not changed.** The positivity floor's extent metric in `conj_grad_solve.hpp` (user decision, R2P §2). Higher `partial_build_fraction` and a whole-mesh threshold were rejected (366 s vs 146 s) (R2P §0). `RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE` stayed off (CHANGES_REQUIRED) (ST §2.4).

---

## 5. Lessons and standing rules

- **Evidence before fixes.** For a negative-mass record, check in order (mem:rich-individual-legal-interval-mesh-drift-crash):
  1. cell_dt against ticksForBin;
  2. full vs partial build (active fraction against 0.5 per rank);
  3. |w_L-w_R| of the dominant face against separation/dt.
  - For received-delta cases, compare face lists on both ranks (mem:...ghost-inconsistency).
- **Report F_event vs F_global first.** No bin distribution wins while the per-event floor exceeds a global step (mem:rich-individual-per-event-fixed-cost).
- **Matched-window rates.** Read-only agents got window-matched rates wrong twice; Claude must compute them with scripts. Count `RICH_STEP mode=... cycle=` headers, not `RICH_STEP_DETAIL` (R2P §0; mem:...agreed-plan).
- **Standing precondition.** Individual-only A/Bs set `RICH_INDIVIDUAL_ADAPTIVE_MODE=0` and check for zero switches (R2P §4).
- **Scan nodes before every submission.** Use the exclude list. A uniform slowdown across all phases means a machine problem (mem:rich-orphan-processes-slow-nodes).
  - Script: `bash .../e01101c6.../scratchpad/prescan_nodes.sh bigrun d25g d25g2,d25g10,d25g58` (ST §8).
- **Bitwise replay set:** `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_REVERT=0`, `RICH_INDIVIDUAL_AUTO_REBALANCE=0`, `RICH_ADAPTIVE_DWELL_WALL_MAX=0`, `RICH_ADAPTIVE_PROBE_FRACTION=1000`, `RICH_FMM_GRAVITY_RESPLIT=0`; plus `RICH_INDIVIDUAL_STATE_HASH=1` (s7+) for per-event hashes (mem:rich-individual-replay-and-fmm-drift).
- **Controls.** Speed-ups need a same-snapshot, same-binary global control, not a historical log. Do not retain a gain below twice the run-to-run noise (PEP Standard test).
- **Collective paths.** Grep for per-rank `GetPointNo()==cells.size()`-style gates before collectives and agree them with MPI_LAND/MIN (mem:...collective-identity-gates).
- **Geometry far from the origin.** Tolerances scaled only by cell size fail at |x|~100-400. `MPI_exchange_data` fills wall mirrors with v[0] unless an example value is given (mem:rich-polyclip-far-from-origin).
- **Snapshots and restarts.**
  - `submit_bgval.sh` and `submit_long.sh` do not seed run directories; check for `restart 1` (mem:rich-tde-long-validation; ST §6.3).
  - Snapshot restarts start global from `init_dt`, so the first anchor is ramped (ST §8).
  - Use `RICH_ADAPTIVE_PROBE_FRACTION=10` for long individual stretches (mem:...cadence-plan).
- **Intel `std::pow(x, 1.0)` is not always x** (~0.6% of doubles). Keep legacy arithmetic verbatim where bitwise parity matters (ST §8).
- **Tooling.** `codex exec` needs `< /dev/null`. The permission classifier blocked `scancel`, so the user cancels. One 16-node job at a time under the association limit (ST §8; mem:...cadence-plan).
- **Continuations.** Use `afternotok`: the driver writes no final checkpoint at tf (DEC D1).
- **Cascades.** A cascade that halving never cures points to a dt-independent term (mem:rich-radiation-momentum-positivity).
- **Process.** A plan item claimed to work needs a run; static review is not runtime proof (R2P S5 gate text; HO906). Both reviews and authors made attribution errors (the ON cascade blame, the luna-approved R2 gate), corrected by measurement.

---

## 6. Open questions at the 2026-10-01 pause

From PAUSE and the GOALS 10-01 open items:

- A global flag-on control for `RICH_RADIATION_MOMENTUM_POSITIVITY`.
- Focused unit tests of the analytic matrix and exchange.
- Separating the about 2% radiation-energy difference at t=49.2 between lumping and the old undo.
- A comment-only fix at the kinetic-cap underflow bound.
- The s39 vs s40 bitwise equivalence (jobs 10235273/10235274). Pending at the pause; done later the same day per the 11-18 update.
- Item 10: removing `RICH_INDIVIDUAL_RADIATION_CANDIDATE_ACCURACY`, which awaited the user. Done in s41 per the 11-18 note.

Carried from earlier documents and never closed in the sources read:

- **A1 re-expansion** (`RICH_INDIVIDUAL_CLOSURE_REEXPAND`). astra KEEP_OFF and "not accepted" (PEP); its verifier review CHANGES_REQUIRED; one outlier at tick 453119049728 (volume ratio 372).
  - **Inconsistency:** F2 ran "A1 on", and TDE_P1 used F2's settings, so A1 was presumably on in the final run (inferred). The sources read do not record the approval that changed this.
- **MadVoro ghost rounds** (about 7 per attempt) as the next mesh lever (mem:...goals-k4).
- **Dirichlet radiation coupling** (margin 0.95 collapse; one-ring promotion proposed).
- **Late single-cell collapse at t>42.55** (bin 26-27, about 0.5x) "under investigation" (PEP aging section). Not revisited explicitly; plausibly overtaken by the band and positivity fixes (inferred).
- **Probe τ_global ramp bias** in the controller (CRS 09-28).
- **Closure-driven overruns.** Bounded by the cap but not removed. **Wake accuracy:** ratios above 1 already at issue (157k of 280k woken cells above 2x the fraction), a guard detection limit (CRS).
- **AMR cadence.** Partly addressed by Fix A. Individual passes refine only active cells; a common physical-time AMR cadence was proposed. The THUNDER harness run and a long run for the AMR fix were not done (mem:...amr-centroid-rebuild).
- **Individual-start exterior perturbation** and why the 50107 pair's kicks grew 7x. Both tied to the RoundCells ruling (CR §6.6).
- **Radiation cost scaling** with active count (concentration vs genuine) unattributed (ST §4; BGP §5).
- **Near-sink gravity** (external potential vs self-gravity) unmeasured; gates hierarchical gravity (BGP §5).
- **FMM.** About 11% RMS error at order 2, theta 1.0. LET handling of empty internal nodes open (mem:rich-fmm-...).
- **No hydro rejection/retry path** (F4) (CR §3).
- **Production questions.**
  - `submit.sh:53` drift hard-set and `submit.sh:45` wake 1.0 left to the user (CR §6).
  - The production symlink was never moved.
  - Commit scope (ST §7). Resolved after the pause per the 11-18 update.
- **Regression NITs.** Unused `CellRecord` fields in `individual_box_growth/test.cpp`. A mixed / all-identity / empty-rank AMR and migration regression case.
- **Root-cause blanks.** The probe burst at t≈21.13 (ST §5.4). The S7 exterior "responsible update" (CR).

### Inconsistencies noted in the sources

- **Overnight binary.** ON's summary names `rich_seg24_20260927` (job 10213543, 127.4 s); its defaults table says `rich_seg23` candidate; mem:...overnight says job 10213514, 127 s.
- **V22A minimum dt.** 8.6e-7 in GOALS vs 9e-7 in mem:...goals-k4.
- **d25g vs d26g.** "d25g runs ~1.5x faster than d26g" (2026-09-23) was later corrected: same hardware (user, 2026-11-19).
- **R2 gate.** The original plan's luna/astra approval claimed R2's gate was met. The r2 plan corrected this to "not met" (1913 vs 2108); G2 later passed it.

---

# Part C: The November 2026 performance campaign (methodology, runs, conclusions)

_Original title: Handoff notes: November 2026 individual-timestep performance campaign (RICH, 256-rank grey TDE)_

Everything below comes from reading files. Nothing was built, run or changed. Numbers are copied exactly from the sources. Anything I worked out myself is marked **[inferred]**.

**Source abbreviations** (paths relative to `/home/elads/RICH-ablation-integration`; `DIR` = `docs/fixes/individual-timesteps-phase0-2026-11-18`):

| Tag | File |
|---|---|
| CL n-m | `DIR/campaign_log.md`, line numbers |
| MP §n | `docs/fixes/individual-timesteps-merged-plan-2026-11-18.md` |
| CD | `docs/fixes/individual-timesteps-plan-carbon-draft-2026-11-18.md` |
| PM0 §n | `docs/fixes/individual-timesteps-partial-mesh-plan-2026-11-18.md` |
| PMF §n | `docs/fixes/individual-timesteps-partial-mesh-plan-final-2026-11-19.md` |
| BP §n | `docs/fixes/individual-timesteps-bottleneck-plan-2026-11-19.md` |
| P0C | `DIR/phase0_checks_results.md` |
| MDR §n | `DIR/mesh_diagnostics_results.md` |
| CMP | `DIR/comparison_partial_mesh.md` |
| EV §n | `DIR/evidence_bottlenecks_2026-11-19.md` |
| OVR | `DIR/overrun_results.md` |
| B3R | `DIR/b3_hot_region_results.md` |
| D1B §n | `DIR/d1_budget_results.md` |
| P1R | `DIR/p1_replay.md` |
| STOP | `DIR/stop_rule_study_2026-11-20.md` |
| TOD | `DIR/target_ownership_design_astra_2026-11-20.md` |
| impl_* | `DIR/impl_<stream>_s4x/s5x.md` |

`RUN` = `runs/M05R05MBH1e4MGComptonIndividual`.

---

## 0. Context in one paragraph

**Reference runs before the campaign.** All three ran on d25g over the common window 41.86 < t_end ≤ 50.001 (MP §1):
- **TDE_P1:** job 10234880, `rich_s39_20261001`, K=4, grey momentum positivity on, snap_full_70 (t=41.856) → t=50.0015. 16,531 step-seconds.
- **G50:** global, `rich_s20`, positivity off, 29,173 s.
- **F2:** `rich_s27`, 22,749 s.

P1 is 1.765x faster than G50, but the two differ in radiation treatment: G50 spent 9,165 s (31%) in radiation with positivity off. Despite the `MGCompton` directory name the run is grey (`ENERGY_GROUPS_NUM=1`).

**The campaign** started 2026-11-18 under a user AFK authorization (CL 1-14): implement the merged plan, then build, run and measure, with second opinions from gpt-6.2-astra at high effort.
- Excluded: the production `rich` symlink, production data dirs (TDE_individual_dt, TDE_global_dt), and other users' jobs.
- It ended 2026-11-20 09:50 with the source committed and pushed (CL 1096-1104).

---

## 1. Performance-testing methodology as practised

### 1.1 Windows

| Window | Definition | Content | Where it runs | Source |
|---|---|---|---|---|
| **LATE** | `snap_full_75` → t = 49.2 (t = 48.84 → 49.20) | P1 seed: 66 global (restart ramp) + 128 individual events (116 partial, 12 all-active). F2 seed: 66 + 124 individual. | seker, up to four sequential arms per 2 h job (DLATE2 ran four in 1:16:54) | CL 186-191; PMF §3; MDR §1 |
| **MIDF** | `snap_full_70` → t = 42.2, under EQENV | 66 global + 135 individual steps, about 1,917 step-seconds (frozen D0); contains the t≈41.99 box growth in *global* mode | bigrun (F1MIDF took 2:08:04). snap70 → 42.7 exceeded seker's 2 h (DMIDA timed out) | PMF §4; CL 129-136, 352-354 |
| **MIDL** | `snap_full_70` → t = 42.6, under PRODENV | The production sequence grows the box at 41.993, reverts near 42.049, re-enters at 42.175 and adopts at 42.220 | core/socket with `--constraint='ib&d26g'`, or bigrun | PMF §4 |
| **Whole run** | snap70 → t = 50 via `RUN/submit_l50t.sh` | about 5 h | core, fixed nodes | EV §1 |

- **Seed detail.** LATE was first seeded from TDE_F2_ADAPT snap_full_75 (cycle 23871). From DLATE2 on, it was seeded from TDE_P1_ADAPT snap_full_75 (cycle 23767, 12,767,128 cells): same window, 194 vs 190 events, 110 vs 107 partial builds. Hash streams are compared only within one seed (CL 145-148).
- **[inferred]** The quoted cycles are the first individual event after the 66-step ramp. B3R gives P1's snap75 at cycle 23701, and 23701 + 66 = 23767; F2's snap75 is cycle 23805, and 23805 + 66 = 23871.
- **Seed md5s.** snap_full_75 is `b71dba20...` and snap_full_70 is `3de0dc37...` (the same file F44 used) (CL 316, 394-395).
- **Adoption metric on LATE: individual-phase step-seconds.** The 538 s global restart ramp is excluded; D1's individual phase was 606 s (PMF §6).

### 1.2 Environments and why decisions are frozen

**EQENV (frozen decisions).** `DIR/eq_env.txt` + `eq_env_s42_extra.txt` + `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE=1 RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL=0` (PMF header table). Full list as used in arm EA (`arms_f3_eq.txt`):
- `RICH_ADAPTIVE_DWELL_WALL_MAX=0`
- `RICH_ADAPTIVE_PROBE_FRACTION=1000`
- `RICH_ADAPTIVE_STAY_INDIVIDUAL=1`
- `RICH_FMM_GRAVITY_RESPLIT=0`
- `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_REVERT=0`
- `RICH_INDIVIDUAL_AUTO_REBALANCE=0`
- `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION=1e9`
- the P1 physics settings: margin 0.95, CLOSURE_REEXPAND=1, MAX_BIN_SPREAD=4, ANCHOR_BAND 0.125, ANCHOR_SUBCYCLE=1, ENTRY_PROBE=1, RETRY_LIMITS_BINS=0, STATE_HASH=1, MOMENTUM_POSITIVITY=1, RESTART_FROM_SNAPSHOT=1
- extras that pin the new s42-s44 behaviour back to s41 so hashes chain to the s41 references: `RICH_INDIVIDUAL_RADIATION_REMOTE_ACTIVE_SCATTER=0`, `RICH_ADAPTIVE_STALE_RECHECK=0`, wake reuse 1, O3 off

EV §1 summarises EQENV as "no segment revert, no auto rebalance, no wall-time dwell/probe, `RICH_FMM_GRAVITY_RESPLIT=0`, bitwise reproducible across nodes". **[inferred]** The per-variable meaning (DWELL_WALL_MAX=0 / PROBE_FRACTION=1000 disable the wall-time dwell/probe) is read off the names plus that summary.

**Why freezing is required.**
- **Wall-time decisions make runs diverge.** Wall-time-dependent decisions are segment revert/re-plan, controller dwell/probe, FMM resplit, and aging re-plans, which read measured mesh seconds (EV §3.5).
- **QW0 example.** QW0 vs Q41 diverged at event 40 because a segmented-aging re-plan fired at cycle 23911 vs 23914. The old frozen env had not frozen aging; `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION=1e9` was added for that reason (CL 45-48).
- **Live repeats diverge too.** Live arms M1P and M1PR left each other at hash line 40 (cycle 23807) through a live wall-time decision (CL 258-259). MIDL live arms already differ at ~1e-10 relative in the global phase before the first switch: switch time 41.9613214388 vs ...387 (CL 371-374).

**PRODENV (live decisions).** `DIR/p1_env.txt` + `RICH_ADAPTIVE_STALE_RECHECK=0`, plus `RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE=0` in PM0. Used for live gains, whole runs and window-cost metrics (PMF header; EV §3.3). In BP-era arms the live LATE env is called `PL` (R's env without mesh trace) (CL 552-553).

**Caveat: EQENV distorts mid-window costs.** With RESPLIT=0, after the mid-window box growth the FMM solve costs 3.18 s/call (MIDF N1: 277 calls, 881 s) against 0.49 s with re-splitting (MIDL L2P). MIDF partial events spend 689 of 1,027 s in `source`. Mid-window cost conclusions must come from live runs (CL 435-438; EV §3.3).

The merged plan had proposed a replay mode (C3: log every wall-time decision and replay it) so tests need not freeze balancing, "which changes the regime under test" (MP §3.1). It was not built; freezing stayed the practice.

### 1.3 Reference logs (bitwise anchors)

- **EA** is arm EA of F3EQ (job 10524103): `rich_s47_20261119`, EQENV + mesh trace 1, F1=1, F2=1, F3=1 (`MADVORO_CLOSEST_RANKS_RESTRICTED=1 RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE=1 RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=1`), LATE.
  - It holds 128 `INDIVIDUAL_STATE_HASH` lines and 117 per-attempt `ghost_set_digest`s.
  - It is the bitwise reference of the F1-F3 stack (BP header; CL 408-427).
  - Later arms that equal it: Z0, Z1, ZT, ZV (s49), X0, X1, XV, XT (s50), Y51, Z52 (Z0/Z1/ZV), Z53 (T0/T1), Y54, FR123 and FR51.
- **M48** is arm M48 of S49M (job 10525034): `rich_s48_20261119`, EQENV, MIDF snap70 → 42.2, bigrun, with trace and F1+F2+F3 on (`arms_s49_m.txt`).
  - It holds 135 hashes and 126 ghost-set digests.
  - Arms that equal it: M49, MF, MV (s50) and MF, MV (s52) (CL 731-732, 790-792, 994-997).
- **Earlier chain.** Q41 (s41, F2 seed, 124 hashes) → Q41A (aging frozen) → Q42S, Q42W, Q44S equal Q41A → S44 = D0 (F2 seed) → D0 on the P1 seed → D1 = D1L2 = D1P = D1F = D0 → M0 = D0 (s46 F1 off) → M1 = M2 = M1R = M0 → C (s46/s47 F3 off) = R-chain → EA. On MIDF, N0 was the s46 F1-off reference (CL 51-53, 80-83, 129-130, 158, 248-253, 363, 419-421).
- **Hashes are hardware-independent.** Q41's first 27 hashes equal the d25g s41 EQ run (CL 43-44).

### 1.4 Identity comparison

- **State hash.** `RICH_INDIVIDUAL_STATE_HASH=1` prints per event `(cycle, event_tick, active count, active_hash, state_hash, ownership_hash)` (PM0 §3).
- **`hash_compare.py REF=LOG LABEL=LOG ...`** reports per arm: hash lines, line-by-line equal count, first differing cycle, endpoint equality, and the order-independent `ghost_set_digest` matches (script docstring).
  - `compare_f1.py` does the same plus per-attempt ghost rounds, round-2 costs and the F1/F2 counters.
- **Ghost-set digest** is order-independent: the sum of hashes of peer and sent ID. It was added in s46 because the older digests vary with timing (PMF §4). It needs the mesh trace (`RICH_INDIVIDUAL_MESH_TRACE=1` with `RICH_INDIVIDUAL_PERF_TRACE=1`).
- **Arrival-order digests are not identity tests.** Peer list/order and ghost id/send/recv differed in 44-52 attempts even between M1 and M1R, which have the same configuration (CL 250-253). In D1 vs D1F, 94 of 155 attempts differ with identical state hashes (MDR §7).
- **Verifier arms are not hash-comparable.** `RICH_VERIFY_PARTIAL_BUILD=1` itself changes round-off: the verifier arms left C's hash stream at the first partial event (CL 276-277). Verifier runs are separate jobs, never mixed with trace or timing arms (PMF §5).
- **Trace cost.** The mesh trace is bitwise-neutral and its cost is below noise: D1 - D0 = -5.3 s step, -1.2 s mesh; the trace's own seconds total 1.4 s (MDR §1).

### 1.5 Verify, shadow and switch rules (value 2)

The s49 common brief (`DIR/s49_common_brief.md`) sets the rules every new switch follows:
- Parsed strictly (any other value aborts), read once, and agreed across ranks with one `MPI_Allreduce` of {v, -v}.
- Default 0 equals the predecessor's code path exactly: no extra collective, no extra owned-size pass, no FP change.
- Timers take 0/1.
- A bitwise fix takes 0 off, 1 new path, 2 verify. Verify runs both paths, uses the old result, compares bit for bit, and aborts on the first mismatch with one example.
- A shadow takes 0 off or 2 (run both, use old, time both).
- A branch that skips a collective must branch on an agreed value; ranks with nothing to send still enter every exchange.

Verify output examples: `RICH_S49_VERIFY switch=... calls=... compared=... mismatches=0` (impl_scha_s49), `RICH_B1_VERIFY`, `RICH_B10_FLUX_VERIFY` (1.27e10 checks on MIDF, CL 994-996), and `RICH_AMR_REMOVE_SELECT_FAST mode=2 ...`.

### 1.6 Live timing pairs: same nodes, alternated, first-arm effect

- **Same nodes.** `DIR/submit_arms.sh` runs arms sequentially on the same 16 exclusive nodes. ARMS_FILE lines are `NAME BINARY TAG COUNTER FINAL_TIME ENV...`. The script unsets all `RICH_*`/`MADVORO_*` variables, applies BASEENV plus the arm env, checks `counter.txt` against the seed, writes `exp_ARM_<name>_<job>.{txt,env}` and the err file, and uses a 1:55 time limit.
- **Why same nodes.** The C1 radiation cost showed +58% across two d26g node sets (QC1ON/QC1OFF, 10522784/5) but +2.7% on one set (10522873). "Lesson: compare timing only on the same nodes" (CL 97-100).
- **Node-set spread.** The same configuration (A95, A95R, O0, B0, B0R) gave 458-521 s individual phase across three node sets (CL 640-642).
- **First-arm effect.** The first arm of each job was the slower of its pair: A95 465.4 vs A95R 458.3; B0 520.7 vs B0R 498.7 (4.4%) (CL 640-642).
  - Practice afterwards was to alternate (e.g. C1 B1 B2 C2 C3 B3, or S1 C1 C2 S2 S3 C3) and put the *candidate first* so the effect works against it (DDO2 "candidate first", CL 646-647).
  - K52's first pair was flagged "K3 first, first-arm penalty" (CL 1006-1009). T53's T2 also ran first (CL 1017).
- **Repeat spreads seen** (individual phase, LATE): EA/EB 0.7 s and EC/EC2 2.1 s frozen (CL 422); L0/L0R 3.6 and L1/L1R 4.8 (CL 733-734); P51 C 8.9 and B 17.3 s (CL 982); S54L 5.0 and 4.4 s (STOP). The whole-window LATE step_s spread is 1.7% (S44 vs D0, 1178.1 vs 1157.9) (CL 129-131).

### 1.7 Gates

| Gate | Rule | Source |
|---|---|---|
| Fix kept in stack | Paired improvement in its own phase metric (partial mesh, incl. capture seconds) **and** in individual-phase step_s by more than **2x the same-node repeat spread**; at least three pairs when that threshold exceeds 0.8 of the projected gain | PMF §6; BP §6 |
| F1 extra | Round-2 big submit falls ≥ 75% | PMF §2 F1 |
| F2/F3 net | Control minus candidate retry wall minus capture seconds, against paired noise | PMF §2 |
| Whole-run adoption | One whole-run pair ≥ **3.5%** step-second gain (≥ twice the 1.7% repeat spread). For J8 also a partial-event mesh reduction ≥ **25%**. Between 0 and 3.5%: three alternating same-node whole-run pairs, saving > 2x their spread | PMF §6; BP §6 |
| dt | Run-minimum applied dt ratio ≥ **0.70** (measured after t = 42.2, since restarts begin at 1e-4) | PMF §6; CL 535-536 |
| Rejections | No rise in radiation rejections per unit simulated time | PMF §6; BP §5 |
| Closures | Reservoir and coefficient closure at 5.4e-16 and 4.1e-13 | PMF §6; MP §5 |
| Rollback | Bitwise rollback after a forced one-rank rejection (`RICH_TEST_FORCED_RADIATION_REJECTION=1`, s48 seam) | CL 472-484 |
| Plan-level stop | Re-rank if the partial-mesh share < 15% (measured 23.9%) | MP §6; D1B §9 |

### 1.8 Whole runs on fixed nodes

- **Script.** `RUN/submit_l50t.sh` is unchanged; overrides go through sbatch: `-p socket|core --constraint='ib&d26g' --exclude=<prescan list>` and `--export=ALL,ARM=ADAPT|GLOBAL,LONG_TAG,LONG_COUNTER=70,LONG_BIN,LONG_FINAL_TIME=50,LONG_ENV="..."` (CL 8-14).
- **What the script does.** It unsets `RICH_*`, sets the production guards and diagnostics (PERF_TRACE, FMM_TRACE, FMM direct-error sampling), checks the seed counter, and prints sha256 of the binary. Its in-job `srun --overlap` top scan exits 5 on any non-root process above 20% CPU (`NODE_BUSY`).
- **Nodes.** F44, F47, F49 and F51 all ran on core `--nodelist=d26g[121,123-137]` (J2's nodes). F47 waited with `--dependency=afterany:10524103` because six of the nodes held F3EQ (CL 389-399, 749-751, 834).
- **Bigrun pair F47B/F47O** ran in parallel on different node sets as a second on/off comparison (CL 402-406).

### 1.9 Node prescans

- **Before every sbatch:** a parallel ssh scan of the idle candidate nodes with instantaneous top CPU. Output files are `DIR/prescan_*.txt`, with lines like `BUSY d26g47: root 1855876 28.7%`, `UNREACHABLE d26g109 (ssh rc 255)`, `SCANNED 87 idle d26g nodes in seker: 84 clean, 3 flagged`, `EXCLUDE=...`.
- **Typical flags:** busy root processes near 28%, kworker 75-80%, node_exporter 12-13%, unreachable nodes (CL 211, 314-315, 350).
- **Standing excludes:** d25g2, d25g5, d25g10, d25g58, d25g73 (d25g73 runs `opensm` at ~4% CPU yet slowed a run 60x) (MP §5; CL 405-406), and d26g13, d26g16 (changed ssh host key, CL 49).
- **Partition pitfall:** seker also holds 67 l20g nodes. Job 10523708 landed on unscanned l20g nodes and was cancelled after 20 s; resubmitted with `--constraint=d26g` (CL 212-214).
- **Bad-node rule:** after the first 20 events, a uniform slowdown above 1.5 across phases means a bad node (MP §5).

### 1.10 Cluster limits

- **QOS `elads`:** cpu=1024 over all partitions, i.e. four 256-rank jobs. Extra jobs pend on QOSGrpCpuLimit (CL 224-225).
- **socket and core:** each allows one 16-node job and both serve d26g. **seker:** d26g, MaxTime 2 h (CL 11, 35).
- **Hardware.** d25g (bigrun) and d26g are the same node type: 2x Xeon Gold 6534, 16 cores, 64 GB, HDR100, governor `performance` (CL 400-401).
  - The early note "d26g ~1.2-1.35x slower" (CL 34-35) was superseded.
  - Node-set noise between 16-node sets is ~3% in the global phase (EV §3.3). The bigrun runs' global steps were 1,101-1,132 s against 1,032-1,037 s on d26g (CL 543-544).

### 1.11 Seeding

`DIR/seed_tag.sh TAG ARM COUNTER [SRC_TAG_ARM]`:
- Creates `/data/users/elads/${TAG}_${ARM}/R0.47M0.5BH10000beta1S50n1.5Compton`.
- Copies `snap_full_${COUNTER}.h5` and `gravity.txt` from SRC (default TDE_P1_ADAPT), writes `counter.txt`, prints md5.
- Refuses an existing dir.

`submit_arms.sh` always uses `${TAG}_ADAPT` and skips an unseeded arm ("ARM X not seeded"); `submit_l50t.sh` exits 6.

### 1.12 Metrics, parsers and profiles

- **`compare_final.py LABEL=LOG ...`** parses each `RICH_STEP` block (`mode=`, `t_end=`, `active_cells=/total_cells=`, `step_s=`) and `failure | reason= retry_s=` lines.
  - Prints: t_end, events, total step_s, count/seconds per mode, `partial_events` (individual with active < total, so threshold full builds count as partial), `all_active_individual`, retries, retry_s, failure reasons, and matched-time step_s up to the smallest final t_end.
  - Used for every whole-run and window comparison.
- **Per-class split:** `breakdown_partial.py` sums RICH_STEP phases, `INDIVIDUAL_HYDRO_PHASE_TIMING` (rank median), `RICH_STEP_DETAIL` (rank median) and partial-attempt wall.
  - **Parser bug, found by astra's loop:** it read the `attempt | active_cells=` row of a following `RICH_RETRY` block. 57 F44 events (120.9 s) were misclassed. Corrected F44 = 4,318 partial (10,931.8 s) / 298 all-active (5,627.1 s), equal to compare_final.py (CL 503-507; BP §1.1).
  - Phases are synchronized wall (median ≈ max): they show where wall goes, not imbalance (CL 431-433).
- **`compare_f3.py`** measures the window of K builds after each `migrated=1` decision: builds, multi-attempt builds, retry wall, full builds, and "window cost" = retry wall + full builds + migration wall.
- **Busy profile.** `RICH_MPI_WAIT_PROFILE=1` prints `INDIVIDUAL_PHASE_BUSY` (wall_max, busy_max, busy_mean, mpi_min/max per phase); polling counts as MPI; ~2% overhead (EV §3.2).
  - `busy_profile.py LOG` sums by class and phase and prints busy_mean/wall (useful fraction) and (busy_max - busy_mean)/wall. The latter is an upper bound on what perfect balance could remove, since maxima may sit on different ranks.
- **D2 timers** (`RICH_D2_TIMERS=1`, s49+): per-event rank-0 lines `RICH_D2_SCH`, `RICH_D2_HYDRO`, `RICH_D2_RAD`, `RICH_D2_AMR` (per pass), `RICH_D2_CLOSURE`, with max/mean/argmax; FMM forward-stage fields (`d2_fwd_*`) through a printer patch. ZT showed they leave results unchanged (CL 698-700).
- **Solver profile.** `RICH_MG_DISTRIBUTED_ACTIVE_PROFILE=1` prints `MG_BICGSTAB_TIMING` (matvec/exchange/reductions/preconditioner per iteration). It gathers memory on rank 0 (~0.1 s per candidate), so it ran only in the frozen BEP arm, never in live timing arms (BP §3.1 D-B).
- **System capture.** `RICH_MG_CAPTURE_SYSTEMS=N` + `RICH_MG_CAPTURE_DIR` writes distributed-active systems: ZT captured 3 dense + 3 sparse, 16 GB (CL 700-701).
- **Mesh trace.** `RICH_INDIVIDUAL_MESH_TRACE` 1/2 prints `INDIVIDUAL_MESH_GHOST_ROUNDS`, `INDIVIDUAL_MESH_CAUSES` and `INDIVIDUAL_MESH_WINDOW`; parser `parse_meshtrace.py` (MDR).

### 1.13 Offline replays and microbenchmarks

- **Log analyses (P1).** `d1_budget.py` (budget), `check1_revert_measure.py` (B1 gate replay over P1's stderr; reproduces all 13 adoptions), `check2_probe_reset.py`, `check3_mass_increase.py`, `overrun_analysis.py`, `b3_hot_region.py` (P0C, D1B, OVR, B3R).
- **`amr_cadence_replay.py LOG k...`** replays the TDE full-AMR gate on a fixed trajectory at k times the interval (no feedback) (CL 577-581).
- **`d1_mpi_latency.cpp`** measures 256-rank MPI latency and bit identity (CL 583-594).
- **`octtree_bench.cpp`** benchmarks the B7 early exit against the full walk (CL 681-684).
- **P1 replay (`p1_replay.cpp`, `run_p1_replay.sh`).** Mirrors production distributed BiCGSTAB: scalar Jacobi, 17 blocking reductions per iteration, same stopping rule, production FP flags (`-fp-model precise -fimf-arch-consistency=true`, FMA contraction matched).
  - Adds rank-local GS/SGS/ILU(0) and dot-order perturbations, because counts move with summation order (P1R §1-3).
  - `--stop-study` mode (`p1_replay_stop2`): solves never accept; per half step it records metrics and the error against a reference converged to max0/max1 < 1e-10, in 9 summation orders (STOP).

### 1.14 Validation classes

| Class | Required evidence | Source |
|---|---|---|
| Bitwise (F1, s49/s50/s52 fixes, B5 after D1) | Identical frozen hash stream and endpoint on LATE (EA) **and** MIDF (M48); identical per-attempt ghost rounds and ghost-set digests for mesh-touching items; verify mode clean; partial-build verifier with zero mismatches | BP §5; PMF §6 |
| Round-off (B5 otherwise, preconditioners) | Within-arm repeatability; first cross-arm difference located and shown to be round-off; positivity; closures; rollback; no rise in rejections; dt ratio ≥ 0.70; for B5, identical accept/reject decisions | BP §5 |
| Decomposition/target-changing (F2, F3, F4, ownership β, target plan, FMM splitters) | As round-off, plus stable-ID comparison, verifier positive parity, transfer/slope parity; direct-force audit for gravity | PMF §6; BP §5 |
| Behaviour-changing (A1, K2, AMR cadence, stopping rule) | Equal to control up to the first logged decision; invariants; equal sink-removed mass per time; matched-time conserved quantities within live-repeat spread; resolution changes need user acceptance | BP §5; MP §5 |

### 1.15 Build and provenance practice

- **Build:** `build_rich.sh intelReleaseMPI --test_name=BaseTDEComptonIndividual`.
- **Binaries** are named `rich_sNN_YYYYMMDD` in RUN, each with a provenance file.
- **Patches:** the complete patch per binary comes from `DIR/make_patch.sh` (worktree diff plus submodule diffs plus untracked submodule sources); `sNN.patch` and `build_sNN.log` sit in DIR.
- **Agents:** coding agents edited disjoint file sets and ran syntax checks only (s49 brief rule 2). THUNDER builds that start after an agent's edit test a mixed source and do not count (CL 856-859).

---

## 2. Chronological account

### 2.1 Phase 0, offline (2026-11-18, CL 16-25)

**D1 budget (D1B §1, §9).**
- P1 window: 16,531.05 s over 4,663 steps.
  - Partial <1%: 3,424 events, 7,787.2 s (mesh 2,826.2).
  - Partial 1-100%: 828 events, 3,462.8 s.
  - All-active: 289 events, 4,462.9 s (radiation 1,539.9, AMR 1,462.3).
  - Global: 122 events, 818.2 s.
- Partial-mesh share = (3,389.4 successful partial builds + 569.1 threshold full builds) / 16,531.05 = **23.9%**, above the 15% re-rank threshold: go.
- Other findings: mapping + closure is 72 s, not ~93; wake routing exact (2,849 reused / 1,286 rebuilt / 407 none); Krylov reductions 17.7% of G50 radiation_s; bin overruns in 3,919 of 4,542 P1 events (max ratio 16) (CL 17-19).

**B1 segment-revert retention (P0C check 1).**
- The replay reproduces all 13 positional adoptions.
- A 64-event retention would save 44-50 s for two long stretches (1.34-1.61 s per saved event), or 50-55 s with the 3-event gain at 19878, i.e. 0.3% of the run.
- "Same epoch" must mean the domain epoch (decision-state lifetime), not `individualOwnershipEpoch`.

**Probe reset (P0C check 2).**
- The box growth at cycle 19751 (t = 41.99317, +13,834 cells) cleared the probe. At cycle 19779 the stale-baseline branch returned to global although the probe measured individual 2.46x faster.
- The second dwell cost 444.9 s of step_s; the detour excess was ~216 s (range 192-264).

**Mass increases (P0C check 3).** 190 increases (189 single-event), max 5.386e-12 at cycle 23146. The five box growths carry 98.7% of the summed increase, each inserting 3.4-5.3e-12. The rest are 1-4 ulp round-off, or up to 3.3e-14 at migrations.

**B3 hot-region stability (B3R).** The gate fails: 53% of hot pieces move snap70 → 75 (36% within the individual phase, snap71 → 75). The central region r < 50 is stable (5-13%); the sparse outer population (~10% of hot cells) is not. **B3 dropped.**

**Overruns (OVR §6).**
- An overrun is a bookkeeping mismatch with the closure rule (99.99% neighbour-bin closure), not a CFL violation. The catch-up already ends overdue cells at the next event.
- Candidates:
  - O3: count overdue activations as nominal for wake sources and pending neighbour-bin propagation.
  - O4: guard-floored cells take the anchor bin when the floor is < ~2% below it (policy).
  - K=3 would cost ≈ +8% wall and K=2 ≈ +32% (estimates).

### 2.2 Merged-plan Phase 1/2: s42-s44 and the F44 whole run (2026-11-18, CL 27-103)

**Binaries.**
- s42 is a behaviour-preserving bundle: F1 hydro bookkeeping (`impl_hyd.md`), F2 radiation copies (`impl_rad.md`), M1 ghost-batch fixed cost (`impl_vor.md`), F4 FMM sparse return (`impl_fmm.md`).
- s43 adds C1 (remote active scatter before PostCG), B1 (`RICH_INDIVIDUAL_ACTIVE_HILBERT_REFERENCE_AGE`, default 64), Q2 stale recheck (`RICH_ADAPTIVE_STALE_RECHECK`), and wake rebuild as default (reuse 0).
- s44 adds O3 (`RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL`, default on) (CL 62-83).
- Naming caution: these early "F1/F2/F4" are merged-plan items, not the later partial-mesh F1-F3.

**Equivalence references.**
- Q41 (10522406): 18.6 min, 66 global + 124 individual events, individual step_s 535.9.
- QW0 (10522413): wake reuse off, 517.1 s; hashes diverged at event 40 through aging (above).
- Q41A/QW0A (10522538/9, aging frozen): hashes identical over 124 events; wake_s 36.2 → 23.2 s with rebuild every call.
- s42's adaptive wake mode (2) did not find the saving (EMA reuse 0.37 vs rebuild 0.35 s), so s43 defaults to rebuild (CL 55-58).

**Gates.**
- Q42S, Q42W (10522643/4): 124/124 hashes equal Q41A. Q44S (10522752): PASS 124/124.
- Unit 10522653/10522756: 4-rank suite PASS; C1 on PASS (max_rel_diff 3.0e-12); C1 off FAIL (0.177: radiation force beside a rank face); O3 on PASS.
- The 1-rank suite fails only in a pre-existing 2+-rank case (test.cpp ~6875 hard-codes rank 1 data) (CL 51-53, 80-83).
- s42 vs s41 (aging frozen): individual 540.0 vs 569.7 s (-5.2%) (CL 57-58).

**W41/W43 timing pair** (10522700/1, snap70 → 43.2, seker; CL 85-95).
- Cumulative wall 3741 vs 3538 s (1.057x), all from Q2's earlier adoption (t = 42.088 vs 42.175).
- Steady t = 42.2-43.19: partial 3.15 → 2.57 s/event (-18%); all-active 19.9 → 24.4 s/event (+22%; radiation 8.6 → 12.3 s); +8% events.
- The anchor is fixed at entry (initial_dt 1.910e-3 vs 1.763e-3), so earlier adoption gave an 8.3% finer cadence.
- Decision: final run with `RICH_ADAPTIVE_STALE_RECHECK=0`.

**C1 cost** (10522873, same nodes, frozen late window to 49.1): all-active radiation on 52.7 vs off 51.3 s (+2.7%); BiCGSTAB iterations 4,082 vs 3,950 over 87 solves (+3%). The earlier +58% was a node-set artifact (CL 97-100).

**Phase 0 flush A/B** (10523298, OFF/ON/OFF2): hashes identical to s41. Individual step_s 543.5/545.4/544.4; ghost stage 112.3/108.4/110.7 s. The flush effect is ≤ ~2-3% of the ghost stage, inside the spread: not adopted (CL 110-114).

**F44 whole run** (10523035, CL 170-184).
- Totals: t_end 50.0015, 5:04:45 wall, step_s 17,595.4 vs J2 (s41, same nodes) 18,919.2: **-7.0% (1.075x)**.
- Partial events -12.2% (-1,520 s); all-active +3.8% (+206 s); wall 18,285 vs 19,606 s (1.072x).
- vs J1 global (different nodes): step_s 2.01x, wall 1.97x.
- Retries 66 vs 63, all `momentum_positivity: non-positive diagonal or row sum`, 0.2% of step time.

### 2.3 Partial-mesh plan and Phase 1 diagnostics (2026-11-18/19)

**Three converge loops** (Fable, astra, Carbon authors, codex-converge 1.6.1, high), compared in CMP.
- All three rank first the "veto" (built remote promotions not drained when any rank adds a target).
- They disagree on the dominant term: hot-rank work, rounds or transport.
- Merged into PM0, which adds hypotheses H1-H7 and a bitwise diagnostics build.

**Diagnostics build** `rich_s45d` (s44 + mesh trace), jobs DLATE 10523309, DMIDA 10523310, DMIDB 10523311 (CL 123-148).
- S44 = D0 on 124/124 hashes; step_s 1178.1 vs 1157.9 (1.7% repeat spread).
- **Every trace-on arm died with SIGFPE** in `ReportIndividualMeshDiagnostics`. The TDE enables FE_DIVBYZERO|FE_INVALID|FE_OVERFLOW (`runs/BaseTDEComptonIndividual/test.cpp:1680`), and icpx evaluated `KindSampled / batches` before its `> 0` guard.
  - s45e (inline `MeshDiagRatio`) still trapped: the compiler dropped the substitute divisor and hoisted the division.
  - **s45f (non-inlined `MeshDiagRatio`, no caller guards)** divides only on the `> 0` branch (CL 131-144).
- DMIDA timed out (snap70 → 42.7 exceeds seker 2 h); the mid arms were dropped.
- Reruns: DLATE2 10523341, DLATE2B 10523342, DLATE3 10523345 (D1PROD).

**Results** (MDR; CL 157-168). All gates passed (D1, D1L2, D1P, D1F = D0, 128/128).
- **Dominant cost: round 2 of the ghost loop.** 77.2 of 123.8 s summed round wall (62%) in EQENV, 38.9 of 81.8 s live. Its big-query submit is 60.1 s on the slowest rank vs 4.0 s rank mean (22.2 s live).
- **Cause:** a `BigRangeTalkAgent::getTalkList` cache miss calls `DistributedOctTree::getClosestFurthestPointsByRanks`, which scans every leaf for all 256 ranks (~2.1-2.3 ms per miss), though only the 1-4 intersecting ranks are read.
  - Round 3 is 17x cheaper because `askOnlyClose` is false after a point's first large round (`Voronoi3D.hpp:3173`, `BigRangeAgent.hpp:185-188`), not because of a warm cache (corrected, CL 183-184).
- **Retries:** frozen, AMR invalidates records (17,193 of 17,196 attempt-1 additions). Live, migrations release the whole cache: 607,372 `migration` additions, 11.7 s for two migrations.
- **Refuted or small:** veto drain 3.1-4.2 s frozen / 1.4 s live; flush no effect; rounds 4+ only 4.0 s. Third-shell utility 0.004.
- **Busy profile D1P:** step 611.6 wall, busy max 449.1, busy mean 269.2; ranks busy 44% of wall.
- **Ghost-order digests differ between repeat runs with identical state**, so canonical peer order (C0) is not needed.

**Revision loops** (each model revises its own plan, the other two review) → PMF.
- astra converged; Fable and Carbon hit the 4-round cap.
- Agreed: F1 restricted lookup (bitwise, rank 1), F2 AMR capture (rank 2), F3 migration capture (2 of 3). F4-F9 optional and gated (CL 186-191).

### 2.4 F1 + F2 (s46) and F3 (s47) (2026-11-19)

**`rich_s46_20261119`** = s45f + F1 + F2, both off by default.
- F1 `MADVORO_CLOSEST_RANKS_RESTRICTED` 0/1/2: per-owner leaf index; mode 2 throws `ClosestRanksVerifyError` on every rank.
- F2 `RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE` 0/1/2: capture in `AMR3D::Apply`; 2 = capture only.
- Unit test 10523707: 19,200 pairs, 0 bit differences (CL 193-203).

**LATE results** (F1LATE 10523711, F1PROD 10523709, F2LATE 10523710, F2VER 10523713; CL 227-282):
- **F1 identity pass.** M0/M1/M2/M1R reproduce D0's hashes (128/128) and rounds (155/155); ghost-set digest identical; M2 found no mismatch in 2.16e6 owner evaluations.
- **F1 gain.** Round-2 big submit 60.6 → 4.3 s (-93%; live 23.4 → 2.8, -88%). Individual -80.0 to -81.6 s (13.3-13.6%) vs a 1.6 s spread. Live: individual -40.9 to -44.0 s, step_s -6.0 to -6.3%.
- **F2 (target-changing) pass.**
  - 9 AMR captures, skipped_edges 0; capture cost 1.11 s; attempt-2 builds 30 → 9.
  - Individual -14.2 to -21.1 s (mean 17.7 vs twice the R/RR spread 13.8 s: pass, low end marginal).
  - First difference R vs C at cycle 23771, round-off (aggregates bitwise at 17 digits). Verifier 0 mismatches.
- **F1+F2 on LATE:** individual 601.7 → 502.0-508.9 s (-15.4 to -16.6%); step_s 1142.2 → 1044.1-1048.8 (-8.2 to -8.6%). Live: individual -13.1%, step_s -8.4%.

**MIDF** F1MIDF 10523714 (bigrun, 2:08:04): N1, N2, N1R equal N0 in 135 hashes and 175 attempts. Round-2 submit -92%; individual -63.0 to -69.1 s (4.6-5.0%) vs a 6.1 s spread (CL 352-367).

**MIDL** F1MIDL 10523715 (live, single samples): F1 individual -23.5 s (1.9%); F1+F2 individual -88.4 s (-7.3%), step_s -3.8%. Each arm had 11-12 migrations with a 36-44 s post-migration retry pool (CL 369-387).

**`rich_s47_20261119`** = s46 + F3 `RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE` 0/1/2/3, plus the simpler alternative FF `RICH_INDIVIDUAL_FULL_MESH_AFTER_MIGRATION`.
- F3 captures on the post-migration `MockMesh`, which is exact because generators are unmoved and the old neighbours serve as ghosts.
- Step-0 unit 10523969: 96,000 cells, 1,391,664 pairs, 0 differences (CL 284-316).

**F3 results.**
- F3PROD 10523970 (live): window cost 23.8 s (3 migrations) → 15.4-16.3 s (4 migrations); post-migration attempt-1 migration additions 673,904 → 0. FF also removes the retries but costs 24.2 s. **F3 kept.**
- F3VER 10523971: production verify (mode 3) 0 differences over 1.82e8 edges per migration; 110 builds closed after the parity check.
  - Correction: EQENV has one migration (cycle 23775), so F3 changes EQENV hashes there by round-off (CL 318-350).
- F3EQ 10524103 (same nodes): EA = EB (128/128, 117/117) and EC = EC2 = s46 R. Individual -10.0 to -12.7 s, but only partial -1.1 to -2.6 and post-migration retries -3.0 s are F3's mechanism. The remaining ~8-10 s in all-active events is a property of the round-off-perturbed trajectory (CL 408-427).

**Rollback test** ROLLBK 10524209 (s48 seam, frozen; CL 472-484).
- FR123 = EA and FR0 = M0 (128/128 hashes, all attempts' digests); 136 forced rejections per arm.
- Seam cost +90 / +59 s. The last F2/F3 gate is closed.

**Partial-event breakdown on the stack** (live R and L2P; CL 429-460):
- A partial event costs 2.369 / 2.546 s (16-18% of an all-active event) with under 1% active.
- Shares: mesh 29-34%, gravity 13-14%, hydro O(N) 16-18%, radiation 12%, wake 8-9% (59% of it wake-tree build), AMR 5-6%, commit + suggest 5%.
- Partial events were 62% of F44's step time.

### 2.5 Whole-run confirmations (J8 and the bigrun pair)

Interim at t = 47.068 (CL 486-501): F47 -6.6% vs F44; bigrun pair only -0.3%. Final at t = 50 (CL 519-548):

- **F47 vs F44 (same 16 nodes): pass.** Total **-7.8%** (-1,373 s; wall -7.4%) and partial mesh **-32.1%**.
  - Partial -11.5% (2.532 → 2.215 s/event); all-active -2.0%.
  - Retries 51 vs 66. Min dt after t = 42.2: 8.73684e-4 in both.
- **F47B vs F47O (different bigrun node sets, in parallel):** total **-1.4%**, below 3.5% on its own.
  - Partial -7.6%, partial mesh -29.8%; all-active +11.8%.
  - F47O's all-active radiation was 1,488 s vs 1,983-2,298 s in the other three runs, a trajectory effect. Without all-active radiation the pair differs by -4.6%.
- **Verdict:** J8 passes the adoption rule. J7 (three alternating LATE pairs vs s44) was never run. F1-F3 stay off by default in code.
- **Anchor lock:** F44 and F47 fix `anchor_dt` = 1.74737e-3 at t = 42.175; the bigrun runs 1.72882e-3 / 1.72845e-3.

### 2.6 Three-model bottleneck plan (CL 462-470, 509-517; BP)

**Inputs.** Evidence file EV; loops with Fable, astra and Carbon as authors (13:48). astra converged; the other two hit the cap.

**Merged as BP:**
- Diagnostics D0, D1, D-A, D-B, D-O, D2.
- Bitwise fixes B1-B10.
- Gated behaviour-changing items: A1 re-anchor, K2 stale recheck, K1a checkpointed controller, P1 preconditioner replay.
- Ownership / FMM splitters / third shell.
- User decisions: AMR cadence and A1 parameters.
- The plans disagreed 50x on B5 (6-365 s).

**Checked while merging** (BP §1.3):
- F44/F47 lock `anchor_dt` = 0.00174737 from a depressed reference (0.00183934); a restart at t = 48.946 selects 0.00199746, 14.3% coarser.
- `hdsim_3d.cpp:5206` misses the write-log path because `ConditionExtensiveUpdater3D` wraps a fresh `DefaultExtensiveUpdater`.

### 2.7 Step-1 diagnostics (2026-11-19 19:15-20:40)

All step-1 window jobs used s47 F1-F3 on live LATE (PL). Twelve run dirs were seeded from P1 snap75.

**D0, offline on F47** (CL 565-581):
- FMM `straggler_excess` 378.3 s (4,279 solves), below the 400 s gate: target-weighted splitters stay held. Forward redistribution is 21.3% of those solves' total.
- Threshold full builds 496.6 s = 5.1% of partial step-seconds: the cost-model item O4c is "released, narrowly" (not implemented).
- AMR cadence: at 1.5x the interval 281 passes (passes wait for all-active events). At 2x: 144 passes, 139 fewer, about 800 s at 5.78 s per pass (4.9% of F47), an upper bound since an earlier cadence change raised cells 8%. **User decision U1.**

**D1, MPI microbenchmark** (D1LAT 10525029, d25g, 256 ranks; CL 583-594):
- `MPI_Allreduce` of 1-6 doubles: 15.4-17.1 us mean, 14.7-14.9 us median. Six separate reductions 91-113 us vs fused 15.4-15.8 us.
- `Iallreduce` + wait 22-25 us; barrier 18 us; `Alltoall` of 1 int 44-48 us; sparse 12-peer 1 KiB median 17 us, p99 0.3-0.6 ms.
- Bit identity: Iallreduce = Allreduce, and fused elements = separate, 0 mismatches in 2,000 trials. B5 is bitwise on this library.
- The latency floor of 17 reductions is ~0.26 ms per iteration vs a measured 3.87 ms: mostly arrival skew. B5 is worth ~20 s.

**D-A, anchor margin** (DDA 10525026; CL 634-638):
- A95/A95R (grid 0.0019975) vs A83/A83R (F44's grid): 12.3% fewer events (128 vs 146) but dearer events (partial 2.22 vs 2.02 s, all-active 17.0 vs 15.4 s).
- Net -6.9 s (-1.5%), under twice the spreads (7.1 and 3.2 s). **A1, its limit probe and the REANCHOR shadow dropped.**

**D-O, ownership** (DDO 10525028; CL 644-647): O1 (`RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK=1`) -43.4 s (-8.7%) vs O0, but O0 ran first. O4 -35.4 s. O48 changes the trajectory (144 events).

**D-B, busy profile** (DDB 10525027, BW arm; CL 649-665):

| class | phase | wall | busy max | busy mean | mean/wall | (max-mean)/wall |
|---|---|---|---|---|---|---|
| partial (116) | step | 282.4 | 189.6 | 93.2 | 0.33 | 0.34 |
| partial | hydro | 179.7 | 122.5 | 53.8 | 0.30 | 0.38 |
| partial | radiation | 34.3 | 23.3 | 7.4 | 0.21 | 0.47 |
| partial | AMR | 16.0 | 13.0 | 3.1 | 0.19 | 0.62 |
| partial | active-Hilbert balance | 15.8 | 11.0 | 8.8 | 0.56 | 0.14 |
| all-active (12) | step | 225.3 | 162.9 | 149.1 | 0.66 | 0.06 |
| all-active | radiation | 93.0 | 70.0 | 66.1 | 0.71 | 0.04 |
| all-active | hydro | 65.4 | 49.8 | 46.2 | 0.71 | 0.06 |
| all-active | AMR | 50.1 | 37.5 | 29.6 | 0.59 | 0.16 |

**D-B, solver profile** (BEP, frozen EA + profile; CL 667-679):

| solves | n | mean iterations | ms/iteration (matvec / exchange / reductions / preconditioner / total) | total s |
|---|---|---|---|---|
| global | 68 | 84.7 | 8.98 / 1.86 / 4.60 / 0.65 / 16.63 | 95.8 |
| dense distributed (all-active) | 12 | 256.3 | 9.83 / 1.35 / 4.51 / 0.70 / 17.18 | 52.9 |
| sparse distributed (partial) | 122 | 24.4 | 0.29 / 1.12 / 2.52 / 0.06 / 2.76 | 8.2 |

Dense solves take 3.0x the iterations of global solves: the iteration count is the lever. Partial radiation wall (34.3 s) lies mostly outside the solver.

**OctTree benchmark** (10525032): early exit identical to the full walk; speed-up owned 1.20, wake 1.23, merged 1.50. That is below the 1.3 kill threshold for per-rank trees; kept only inside the bitwise bundle (CL 681-684).

### 2.8 Wave 1: `rich_s49_20261119` (CL 596-740)

**Streams and reports:** impl_{scha,schb,hyd,rad,drv,vorfmm}_s49. Every switch defaults to 0.
- **SCH-A:** `RICH_D2_TIMERS`, `RICH_INDIVIDUAL_LAZY_GENERATORS` (B2), `RICH_INDIVIDUAL_SKIP_UNREAD_REDUCTIONS` (B4), `RICH_STEP_REPORT_FUSED` (B4), `RICH_INDIVIDUAL_WAKE_SUMMARY_VECTOR` (B7 wake), `RICH_INDIVIDUAL_REANCHOR` (shadow; =2 aborts without a limit probe).
- **SCH-B:** `RICH_INDIVIDUAL_CLOSURE_SCAN` (B3a), `RICH_INDIVIDUAL_SCHEDULER_COUNTS` (B4).
- **HYD:** `RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD` (B1), `RICH_ROUNDCELLS_SKIP_EMPTY_STICKERS` (B4).
- **RAD:** `RICH_MG_DISTRIBUTED_ACTIVE_TWO_STAGE` (B5), `RICH_RADIATION_ALL_ACTIVE_SKIP_PASSIVE`, `RICH_RADIATION_REMAP_MINIMAL`, `RICH_MG_CAPTURE_SYSTEMS/_DIR`.
- **DRV:** `RICH_TDE_AMR_SHARED_VOLUMES` (B6) and AMR D2 timers.
- **VORFMM:** `RICH_OCTTREE_HEIGHT_EARLY_EXIT` (B7), `RICH_FMM_FORWARD_DEDUP` (B8).

**Identity and timing results.**
- **S49Z** 10525031 (frozen LATE): Z0 (all 0) and Z1 (all fixes at 1) equal EA, 128/128 and 117/117. Every wave-1 fix is bitwise, B5 included.
  - Timing Z1 vs Z0: -8.1 s (-1.7%), but partial AMR +6 s from the closure scan (CL 686-696).
- **ZT (D2 split)** (CL 698-709):
  - Partial: closure 17.7 s (exchange 16.0); wake 36.5 s (an EQENV reuse artefact); flux + slopes 18.9; extensive 15.0; point motion 6.8; cell update 4.3; radiation 32.4 (setup 12.3, post 6.1, solver 3.3).
  - All-active: radiation 82.4 (solver 51.8: matvec 30.2, reductions 13.0); AMR callback 43.2.
  - 15 full AMR passes: 71.3 s (remove selection 29.4, rebuild 25.4, post 7.7, cache refresh 6.0, slopes 5.2).
- **ZV (all verify modes):** pass (CL 711-727).
  - The **closure scan was rejected**. 116 of 120 scans were dirty and all dirty scans were followed by a bin change; the scan is 5x cheaper than the closure (2.3 vs 11.9 s), but the closure changes bins in 97% of partial events.
  - Closure: 430 iterations, 188 (44%) with no outgoing request; 39 ms of exchange per iteration vs D1's 45 us all-to-all, i.e. waiting on the slowest rank's local work.
  - B5 shadow is bitwise (max_relative_difference 0): sparse 3.46 → 2.31 s, dense 49.99 → 48.23 s (-3.5%, under the 3% kill line). Kept as exact.
- **S49M** 10525034: M49 = M48 (135/135, 126/126) (CL 731-732).
- **S49L** 10525033 (live LATE, same nodes, alternating): L0/L0R 468.9/472.5 vs L1/L1R 455.8/460.6, i.e. **-12.5 s (-2.7%)**, above twice the larger spread (9.6 s). Partial -5.2%. The closure scan leaves the bundle (CL 733-736).
- **DDO2** 10525047 (candidate first): P1/P1R 456.1/451.4 vs P0/P0R 482.9/488.1, i.e. **β=1 -31.7 s (-6.5%)**, above twice the spread (10.4 s). Partial 271.5 → 236.3 s; all-active +1.6%; decomposition-changing (CL 737-740).

### 2.9 Step 3 and wave 2: `rich_s50_20261119` (CL 742-813)

- **UNIT49** 10525388: 4-rank suite PASS under defaults, the s47 stack, the s49 fixes (closure scan and scheduler counts excluded; test.cpp:1927 edits scheduler states directly) and every verify mode. The 1-rank pre-existing failure persists.
- **Wave 2 switches:**
  - `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK_AUTO` (ledger chooses β)
  - `RICH_INDIVIDUAL_CLOSURE_FAST` (exact fast closure)
  - `RICH_AMR_REMOVE_SELECT_FAST`
  - `RICH_RADIATION_PARTIAL_SETUP_FAST` (five exact items)
  - `RICH_INDIVIDUAL_HYDRO_TARGET_PASSES` (B10, restricted RoundCells passes)
  - `RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY` (B9)
- **Findings from ZT while coding:**
  - Closure local time is proportional to rank targets: ~2.2 us per target per iteration. The slowest rank holds 7.4x the mean targets (rank 147 in 81 of 120 events).
  - Radiation setup ≈ 27 ms + 1.8 us/target + 11 us/active; post ≈ 15 ms + 2.1 us/target.
  - RoundCells `apply_fix` correlates 1.00 with the busiest rank's targets and `cell_update` 0.99.
  - AMR removal selection is uniform (max/mean 1.01-1.02) (CL 762-771; impl_schb_s50, impl_rad_s50, impl_hyd_s50, impl_drv_s50).
- **S50X** 10525584 / **S50M** 10525586: X0, X1, XV, XT = EA; MF, MV = M48 (CL 790-792).
- **S50K** 10525585 (β=1 in all, live): -8.0 s (-1.8%), under the gate. The AUTO selector explored β=0 for events 41-73 and switched back on a 0.5% cost difference (2.817 vs 2.833): **AUTO excluded for decision noise** (CL 793-798).
- **S50K2** 10525762 (no AUTO): K2/K2R 411.9/408.1 vs K0B/K0BR 436.1/434.2, i.e. **-25.1 s (-5.8%)** vs twice the spread 7.6 s. Partial -13.6 s, all-active -11.5 s: **s50 fixes pass** (CL 877-880).
- **P1 replay** 10525591 (4 min).
  - It reproduces production counts exactly (sparse 14/15/43; dense 135/210/169).
  - Dense median net savings vs Jacobi: GS -9%/+4%/-32%; SGS -13%/-21%/-38%; ILU(0) +4%/-17%/-18%. Overhead c = 0.22-1.15.
  - **P1 not released.**
  - Side finding: Jacobi counts change with summation order alone (111-135, 124-210, 169-343) (CL 808-813).

### 2.10 The F49 crash and s51 (CL 742-751, 799-837)

**What failed.** F49 10525389 ran the whole run with s49 fixes (closure scan off) + β=1 (`f49_long_env.txt`).
- It failed at 1:09:34, t = 43.849, cycle 20828: rank 103 trapped FE_INVALID in `Diffusion::PostCG` (from `RadiationDriver::stepIndividual`).
- This was the first partial event after an **individual-mode box growth** (11,995 cells). No validation window contained such a growth.

**Bisection.** BXC 10525757, BXV 10525758, BXA 10525759, BXB 10525761, snap70 → 43.95. **No arm crashed**: growth points are seeded by the cycle, so each run adds different points.

**Cause.**
- The trapping instruction (`PostCG+0x1b43`, `vdivsd`) is the diagnostic `std::abs(closure)/closure_scale`. The compiler (`-fp-model precise`, which still allows FP speculation) evaluated it before the `closure_scale > 0` guard.
- A momentum-exchange row with zero scale gives 0/0. The code dates from s39 (positivity), not s49.

**Fix and follow-up jobs.**
- `rich_s51_20261120` (sha b28f973a…) uses `max(closure_scale, DBL_MIN)` and adds the counter `zero_scale_rows` and the line `RICH_RADIATION_MOMENTUM_ZERO_SCALE`.
- Wider hazard noted: unaudited; `-ffp-exception-behavior=maytrap` would remove the class at an unmeasured cost.
- Jobs: F51 10525917, GV51 10525918, Y51 10525919.

### 2.11 Step-5 checks, busy profile, ownership design (CL 839-938)

- **Y51:** equals EA; `zero_scale_rows=0` on all 202 exchange lines.
- **GV51** (bigrun, snap70 → 44.95, verify modes + timers + β=1, 1:57): growths at 41.99, 43.84, 44.87 (the last two in individual mode), every verify counter zero. 3,601 `mismatches=` lines and 1,671 `verify_mismatches=`; 1,671 individual events; 18 retries (CL 942-946).
- **P51** 10525926 (three alternating pairs, s51; C = F51 env, B = F47 env; CL 971-990):

| Pair | C | B | C - B |
|---|---:|---:|---:|
| C1 / B1 | 419.2 | 501.0 | -81.8 |
| B2 / C2 | 411.6 | 488.0 | -76.4 |
| C3 / B3 | 410.3 | 483.7 | -73.4 |

  - Mean **-77.2 s (-15.7%)**; twice the larger spread is 34.6 s. Partial 214.2 vs 275.0 s (-22%); all-active 199.5 vs 215.9 s (-8%). Retries 5 (C) vs 3-4 (B).
  - The FR arm was cut by the time limit at 74% of the window (95/95 hashes equal); rerun as FR51.
- **FR51** 10525972: 136 forced rejections, equals EA (128/128, 117/117): **pass** (CL 1010-1012).
- **Target imbalance** (CL 847-850): summed max/mean targets 6.65 (β=0), 5.08 (β=1), 5.86 (K1). Five-bin active max/mean 11.6 (β 0), 8.2-8.9 (β 1), 6.3 (β 4), 4.4 (β 4, 8 segments). β=1 removes only a quarter of the target imbalance.
- **BW51** 10525927 (busy profile, single samples, BW1 first; CL 914-932):

| Arm | partial wall | busy max/mean | (max-mean)/wall | partial hydro (max-mean)/event | all-active wall | sum |
|---|---:|---:|---:|---:|---:|---:|
| BW1 candidate (s49+s50, β1, S4) | 211.1 | 148.9 / 80.9 | 0.32 | 0.46 s | 200.3 | 411.4 |
| BW0 baseline (F47 env) | 267.2 | 193.4 / 96.6 | 0.36 | 0.61 s | 213.3 | 480.5 |
| BW48 (β4, S8) | 172.9 | 126.1 / 75.6 | 0.29 | 0.35 s | 226.0 | 398.9 |

  - The ownership release screen passes: residual skew 0.46 s/event ≥ 0.35 and imbalance scale 0.32 ≥ 0.20. Rank correlation was not available.
  - BW48 repeats the trade-off: partial -38.2, all-active +25.7.
- **Ownership design loop** (astra author, Fable approved in round 2) → TOD.
  - Measure first; simple target-weighted interleave (weight 1 + β u_p/<u>); fine r < 50 dealer only if needed; one switch `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN`.
  - Pricing: 3.4-3.6 s per LATE window priced vs a 33-69 s optimistic scaling; two migrations cost 4.3-7.4 s.

### 2.12 Wave 3: `rich_s52_20261120`, and THUNDER (CL 875-912, 961-969, 992-1009)

- **Switches** (impl_hyd2_s52, bitwise 0/1/2): `RICH_INDIVIDUAL_FLUX_PASSES`, `RICH_INDIVIDUAL_GHOST_SLOPE_REQUEST` (slopes only for ghosts a peer reads), `RICH_INDIVIDUAL_CELL_UPDATE_SPARSE`. Also includes the AMR3D serial-build fix (`RemoteKey()`).
- **Z52** 10525962 / **M52** 10525963: bitwise on LATE and MIDF; 1.25e10 / 1.27e10 checks, 0 mismatches; ghost slopes sent -53% / -62%.
- **K52** 10525964: K3/K3R 401.1/392.4 vs K2B/K2BR 407.8/413.0, i.e. -13.7 s (-3.3%). The pairs were -6.7 and -20.6 s; twice the spread is 17.4 s, so it is **below the gate and not released**.
- **THUNDER subset:**
  - fmm_gravity_mpi, segmented_hilbert_ownership, suppressed_exchange_ghosts and amr_random_individual (serial + MPI) pass.
  - **individual_box_growth fails one coverage condition** (`growths_after_request = 0`, `requests = 0`) in serial and MPI. It is bit-identical to a build from the s48 source, so the failure is **pre-existing**, a test-coverage problem rather than a regression.
  - The first pass also exposed a serial build error in the s50 verify code (RICH_MPI-only fields), fixed in the source.

### 2.13 `rich_s53_20261120`: target-weighted ownership (CL 940-960, 1001-1004, 1014-1034)

- **Switch:** `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN` 0/1/2 (impl_scha_s53).
- **Z53 identity:** T0 and T1 equal EA.
- **T53** 10525970 (live, alternating, T2 first): T2/T2R 418.7/413.7 vs T0/T0R 409.8/407.9, i.e. **+7.4 s**.
  - Median target max/mean 6.07/6.10 → 3.85/3.92; summed max targets -23%; five-bin active max/mean 8.2 → 4.7; owned max/mean 1.01 → 1.20-1.30.
  - Partial wall unchanged; all-active up slightly.
- **Decision:** stage 1 not adopted and the fine dealer not built. "On the post-fix binary the busiest rank's target count no longer sets partial-event time."

### 2.14 F51: the adopted bundle (CL 1036-1057)

**Run.** F51 10525917 (core, F47's nodes, s51, `f51_long_env.txt` = F47's env + s49 fixes without the closure scan + s50 fixes without AUTO + β=1). COMPLETED in 4:05:32.

| Run | events | total step_s | global | individual | partial (n, s, s/event) | all-active (n, s) | retries (s) | wall |
|---|---:|---:|---:|---:|---|---|---|---:|
| F47 | 4798 | 16220.6 | 1032.2 | 15190.1 | 4369, 9676.9, 2.215 | 297, 5513.1 | 51 (29.3) | 4:42:05 |
| F51 | 4676 | 14037.4 | 1007.6 | 13029.8 | 4251, 7658.9, 1.802 | 293, 5370.9 | 72 (43.8) | 4:05:32 |
| F51 - F47 | -122 | **-2183.2 (-13.5%)** | -2.4% | -14.2% | -20.9% (-18.6% per event) | -2.6% | +21 (+14.5 s) | -13.0% |

- **Adopted under BP §6 as switch settings. Code defaults stay off.**
- Min dt ratio 1.01 (8.83524e-4 vs 8.73683e-4).
- **Retries 72 vs 51**, above the earlier range (51-66) by 6; per unit time 7, 6, 7, 7, 13, 13, 13, 6. This is flagged against the rejection gate, cause undetermined (β=1 vs trajectory).
- `zero_scale_rows=0` throughout.

### 2.15 Radiation stopping rule (CL 1059-1094; STOP)

- **User approved the offline study ("Ok do it").** STOP2 10526028 on the ZT captures.
  - The production rule replayed on traces reproduces all six counts. The step test (max0) binds in 26 of 27 dense stops.
  - Worst per-cell error at today's stop: 4.9e-3 / 5.7e-2 / 9.9e-2, in cells at ~1e-5 of peak Er.
  - max0 1e-4 cut dense iterations 27% at nearly the same accuracy (ZT only).
- **Three more phases** (captures A 10526029, B2 10526035, C2 10526036; B 10526030 and C 10526031 captured nothing because a restart runs ~66 global steps first).
  - Over 13 dense systems: max0 1e-4 gives -18% iterations, but outside ZT the worst error rises 2.3-8.6x in 5 of 10 systems (median up to 26x, volume-weighted up to 5.9x).
  - max0 3e-5 gives -10% with up to 2.9x worse error.
  - "The ZT-only conclusion does not generalize."
- **`rich_s54_20261120`** added `RICH_MG_DISTRIBUTED_STEP_LIMIT`.
  - Y54 (value 0) is bitwise.
  - S54L 10526032 (live): S 391.7/395.8/396.7 vs C 410.4/408.8/413.2, i.e. **-16.1 s (-3.9%)**; whole-run value ~2.5-3% (about 350-400 s).
- **Not adopted.** User at 09:30: "Keep it off and remove it". The source was reverted (equals `s53.patch`); `rich_s54` and `s54.patch` are kept only as the record.

### 2.16 Publication (CL 1096-1104)

User: "Commit and push the changes we have in the source code".
- Submodules: MadVoro 75a0f33, mpi_utils 6d49ebb, spatial_ds 5988a13.
- RICH: 8f53ce7f1 (41 code files) and 4f239cada (gitlinks), on origin/codex/individual-timesteps.
- Not committed: docs, submit.sh, campaign files, .codex.
- Pre-existing gap: the `source/utils/hdf5` gitlink f3c26ed is not on the EasyHDF5 remote.

---

## 3. Master tables

### 3a. Whole runs (snap70 → t = 50, `submit_l50t.sh`, step_s from compare_final.py)

| Run | Job | Binary | Settings | Nodes | Events | Total step_s | Global (s) | Partial n / s (mesh incl. captures) | All-active n / s (radiation, AMR) | Retries (s) | Wall | Min dt after 42.2 | Source |
|---|---|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| J1 (M18G) | 10522402 | rich_s41_20261001 | GLOBAL, positivity on | socket d26g[186-187,193-...] | 4,042 | 35,360.4 | 35,360.4 | - | - | 0 | 10:00:53 | n/a | CL 30, 172-178 |
| J2 (M18R) | 10522403 | rich_s41 | ADAPT, P1 env | core d26g[121,123-137] | 4,732 | 18,919.2 | 132 / 1,045.7 | 4,311 / 12,452.1 | [inferred 289] / 5,421.3 | 63 (33.2) | 5:26:46 (19,606 s) | n/a | CL 31, 176 |
| F44 | 10523035 | rich_s44_20261118 | P1 env + STALE_RECHECK=0 (C1, B1, O3, wake rebuild) | core d26g[121,123-137] | 4,748 | 17,595.4 (17,593.5 in t=50 table) | 1,036.5 | 4,318 / 10,931.8 (4,363) | 298 / 5,627.1 (2,298, 1,641) | 66 (36.9) | 5:04:45 (18,285 s) | 8.73684e-4 | CL 103, 177, 528 |
| F47 | 10524192 | rich_s47_20261119 | F44 env + F1+F2+F3 | same | 4,798 | 16,220.6 | 1,032.2 | 4,369 / 9,676.9 (2,961) | 297 / 5,513.1 (2,235, 1,633) | 51 (29.3) | 4:42:05 | 8.73684e-4 | CL 529-536, 1043 |
| F47B | 10524195 | rich_s47 | F1+F2+F3 | bigrun d25g[89,91-96,98,100-106,108] | 4,782 | 17,655.1 | 1,132.1 | 4,351 / 10,897.6 (3,305) | 299 / 5,625.4 (1,983, 1,840) | 52 | 5:06:32 | 8.6441e-4 | CL 530, 537-542 |
| F47O | 10524196 | rich_s47 | all off | bigrun d25g[109-113,115-117,119-124,126-127] | 4,741 | 17,914.3 | 1,101.1 | 4,307 / 11,795.3 (4,705) | 302 / 5,033.5 (1,488, 1,762) | 59 | 5:10:44 | 8.6422e-4 | CL 531 |
| F49 | 10525389 | rich_s49_20261119 | F47 env + s49 fixes (no closure scan) + β=1 | core d26g[121,123-137] | **FAILED** t = 43.849, cycle 20828 (FE_INVALID in PostCG) | | | | | | 1:09:34 | | CL 799-806 |
| F51 | 10525917 | rich_s51_20261120 | F49 env + s50 fixes w/o AUTO | core d26g[121,123-137] | 4,676 | 14,037.4 | 1,007.6 | 4,251 / 7,658.9 | 293 / 5,370.9 | 72 (43.8) | 4:05:32 | 8.83524e-4 | CL 1041-1051 |

Pre-campaign references on d25g: P1 10234880 (rich_s39) 16,531 s; G50 10233031 29,173 s; F2 10233252 22,749 s (MP §1).

**[inferred] ratios:**
- F51 vs F44 step_s: 14,037.4 / 17,593.5 = 0.798 (-20.2%).
- F51 vs J2: 1.348x.
- F51 vs J1 (different nodes): step_s 2.52x, wall 36,053 / 14,732 s = 2.45x.

### 3b. Key window runs (LATE unless noted; "ind" = individual-phase step-seconds)

| Job | Name / arms | Binary | Env | Result | Verdict | Source |
|---|---|---|---|---|---|---|
| 10522406 / 10522538 | Q41 / Q41A | s41 | frozen (A = aging frozen), F2 seed | ind 535.9; 124 hashes | early references | CL 43-48 |
| 10522413 / 10522539 | QW0 / QW0A | s41 | + wake reuse 0 | wake_s 36.2 → 23.2 | rebuild default | CL 55-58 |
| 10522700/1 | W41 / W43 | s41 / s43 | P1 env, snap70 → 43.2 | 3741 vs 3538 s; +8% events | STALE_RECHECK=0 | CL 85-95 |
| 10522873 | C1 A/B | s44 | frozen → 49.1 | all-active rad 52.7 vs 51.3 | node-set artifact | CL 97-100 |
| 10523298 | OFF/ON/OFF2 flush | s44 | frozen | ind 543.5/545.4/544.4 | flush dropped | CL 110-114 |
| 10523309 | S44, D0 | s44 / s45d | EQENV, F2 seed | 1178.1 / 1157.9 step_s | 1.7% spread; D1 SIGFPE | CL 129-136 |
| 10523341/2/5 | D0, D1, D1P, D1F, D1L2, D1PROD | s45e/f | EQENV / PROD, P1 seed | step 1142.3 / 1137.0 / 1142.1 / 1141.6 / 1125.4 / 1128.0 | trace neutral | MDR §1 |
| 10523711 | M0, M1, M2, M1R | s46 | EQENV + trace | step 1142.2/1070.2/1142.2/1052.1; ind 601.7/521.7/599.3/520.1 | F1 bitwise, -13% | CL 233-238 |
| 10523710 | C, CAP, R, RR | s46 | EQENV + F1 | ind 523.1/522.3/508.9/502.0 | F2 pass | CL 239-242 |
| 10523709 | M0P, M1P, M1PR, F2P | s46 | PROD | ind 584.0/543.1/540.0/507.7 | live F1/F2 gain | CL 243-246 |
| 10523714 | N0, N1, N2, N1R (MIDF, bigrun) | s46 | EQENV | ind 1370.6/1307.6/1376.6/1301.5 | F1 MIDF identity | CL 356-361 |
| 10523715 | L0P, L1P, L2P (MIDL) | s46 | PROD | ind 1209.4/1185.9/1121.0 | single samples | CL 376-380 |
| 10523970 | C, R, RR, FF | s47 | PROD | window cost 23.78/15.42/16.28/24.23 | F3 kept | CL 323-328 |
| 10524103 | EC, EA, EB, EC2 | s47 | EQENV + F1+F2 | ind 469.4/459.5/458.8/471.5 | EA = reference | CL 412-417 |
| 10524209 | FR123, FR0 | s48 | EQENV + forced rejection | = EA / = M0 | rollback bitwise | CL 472-484 |
| 10525026 | A95, A83, A95R, A83R | s47 | PL | ind 465.4/470.4/458.3/467.2 | A1 dropped | CL 622-625 |
| 10525027 | B0, BW, B0R (+BEP) | s47 | PL | ind 520.7/507.7/498.7 | busy split | CL 630-632 |
| 10525028 / 10525047 | O0, O1, O4, O48 / P1, P0, P0R, P1R | s47 | PL | O1 -43.4 s; P1/P1R 456.1/451.4 vs 482.9/488.1 | β=1 -6.5% | CL 626-629, 737-740 |
| 10525031 | Z0, Z1, ZT, ZV | s49 | EQENV (EA env) | = EA; Z1 ind 462.7 vs 470.8 | wave 1 bitwise | CL 686-727 |
| 10525033 | L0, L1, L0R, L1R | s49 | PL | 468.9/455.8/472.5/460.6 | bundle -2.7% passes | CL 733-736 |
| 10525034 | M48, M49 (MIDF) | s48/s49 | EQENV | = | MIDF reference | CL 731-732 |
| 10525584/6 | X0, X1, XV, XT / MF, MV | s50 | EQENV | = EA / = M48 | wave 2 bitwise | CL 790-792 |
| 10525585 | K1, K0, K0R, K1R | s50 | live β=1 | 426.2/429.8/436.2/423.7 | AUTO noisy | CL 793-798 |
| 10525762 | K2, K0B, K0BR, K2R | s50 | live β=1 | 411.9/436.1/434.2/408.1 | s50 -5.8% passes | CL 877-880 |
| 10525757-61 | BXC, BXV, BXA, BXB | s49 | snap70 → 43.95 | no crash | F49 not reproduced | CL 817-821 |
| 10525918 | GV51 (bigrun) | s51 | verify + timers, → 44.95 | zero mismatches, 2 individual-mode growths | pass | CL 942-946 |
| 10525919 / 10525972 | Y51 / FR51 | s51 | EQENV (X1) | = EA | pass | CL 864-865, 1010-1012 |
| 10525926 | C1 B1 B2 C2 C3 B3 (+FR) | s51 | F51 env vs F47 env | mean -77.2 s (-15.7%) | step-5 pairs pass | CL 973-984 |
| 10525927 | BW1, BW0, BW48 | s51 | busy profile | see §2.11 | screen passes | CL 914-932 |
| 10525962/3 | Z52 / M52 | s52 | EQENV | = EA / = M48 | wave 3 bitwise | CL 994-1000 |
| 10525964 | K3, K2B, K2BR, K3R | s52 | F51 env ± wave 3 | 401.1/407.8/413.0/392.4 | -3.3%, not released | CL 1005-1009 |
| 10525969 / 10525970 | T0, T1 / T2, T0, T0R, T2R, TS | s53 | EQENV / F51 env | = EA / +7.4 s | target plan not adopted | CL 1001-1004, 1016-1034 |
| 10526032 / 10526033 | S1 C1 C2 S2 S3 C3 / Y54 | s54 | F51 env / EQENV | -16.1 s (-3.9%) / = EA | rejected (accuracy) | STOP |

---

## 4. Bottleneck picture at the end of the log

### 4.1 Totals on the adopted configuration

- **F51 whole run:** 14,037.4 s = global 1,007.6 + partial 7,658.9 (4,251 events, 1.802 s/event) + all-active 5,370.9 (293 events) (CL 1041-1044). **[inferred]** All-active ≈ 18.3 s/event; partial events 55% of step time.
- **LATE post-fix candidate (P51 C arms):** partial 214.2 s, all-active 199.5 s per window (CL 982-983). All-active events (12 per window) now cost about as much as the 116 partial events. **[inferred]**
- **Global phase:** after a snapshot restart the controller runs ~66 global steps (~0.1 time units) before individual mode (STOP; memory). In F44, global mode cost 1,036.5 s, of which the second dwell after the box growth cost 523.9 s (BP §1.3 item 7). STALE_RECHECK stays off in production after W41/W43.

### 4.2 Partial events

- **Busy picture on the post-fix candidate (BW1):** partial wall 211.1 s, busy max 148.9, busy mean 80.9; (max-mean)/wall 0.32; partial hydro busy max 101.8 vs mean 47.9 s; residual hydro skew 0.46 s/event (CL 922, 1032-1034). Before the fixes (BW, s47) the partial step was 282.4 / 189.6 / 93.2.
- **What scaled with the busiest rank's targets (ZT, frozen s49):** closure (~2.2 us/target/iteration, slowest rank 7.4x mean targets), radiation setup/post, RoundCells `apply_fix` (corr 1.00), `cell_update` (0.99), `flux_slopes` (0.95). `extensive_update` is synchronized by nine internal collectives (impl_hyd_s50 §1; CL 762-771).
  - The fast closure brought the closure slope to ~0.47 us/target/iteration (TOD §4).
- **However, T53** halved the target and active peaks (6.07 → 3.85 and 8.2 → 4.7) without changing partial wall. On the post-fix binary the busiest rank's target count no longer sets partial time. What limits partial events now is **not yet identified**. The log's next step is a phase-level busy profile of the candidate split finer than `hydro` (CL 1029-1034).
- **Residual pools from earlier breakdowns** (pre-s49 stack, live R and L2P, per partial event): mesh 0.68-0.85 s, gravity/source 0.33 s (FMM over all particles, ~2 solves per event, 0.47 s per solve), wake 0.20 s (tree build 59%), hydro O(N) 0.41 s (CL 443-459).
  - The s49-s52 fixes cut some of these; post-fix per-phase numbers for the whole run are not in the log.
- **Threshold full builds:** 496.6 s (5.1%) on F47; the cost-model item O4c was released narrowly but not built (CL 572-575).
- **FMM:** F47 straggler excess 378.3 s, below the 400 s gate; forward redistribution 21.3% of pruned solves' total; B8 dedup is in the bundle (CL 567-570).

### 4.3 All-active events

- **Balanced but MPI-heavy:** busy mean/wall 0.66, imbalance 0.06; about a third of wall is MPI time on every rank (CL 663-665).
- **Radiation is iteration-bound.** Dense solves run 256.3 iterations vs 84.7 global at ~17 ms/iteration; reductions are 26% of an iteration, about 17x D1's latency floor (CL 675-678).
- **AMR:** F44 has 283 passes at 5.78 s; removal selection was the largest stage (29.4 of 71.3 s over 15 ZT passes) and is now fast (`RICH_AMR_REMOVE_SELECT_FAST`); rebuild 25.4 s has no exact saving inside AMR3D (CL 706-709; impl_drv_s50).

### 4.4 Ruled out, and why

| Lever | Evidence | Source |
|---|---|---|
| Coarser anchor grid (A1, re-anchor) | D-A: -6.9 s (-1.5%), under 2x spread; fewer but costlier events | CL 634-638 |
| Preconditioners (GS/SGS/ILU0) | P1 replay: dense median savings mixed (+4% to -38%), overhead c 0.22-1.15; would need a CSR dispatch in the distributed solver | CL 808-813; P1R §3 |
| Target-weighted ownership / fine dealer | T53 +7.4 s with peaks halved | CL 1014-1034 |
| Stopping rule max0 1e-4 | -3.9% live LATE, but accuracy 2.3-8.6x worse outside LATE; user rejected and removed | STOP |
| Closure scan (B3a) | Closure changes bins in 97% of partial events | CL 715-722 |
| SEGMENT_WORK_AUTO | Switched on a 0.5% difference with noisy 32-event samples | CL 795-798 |
| Two-stage reductions (B5) as a large lever | Bitwise but small (dense -3.5%, ~0.5% of F47); kept as exact | CL 723-727 |
| OctTree early exit as a lever | 1.20/1.23x < 1.3x | CL 681-684 |
| Hot-region deal over all radii (B3) | 53% of hot pieces move | B3R |
| Query tail flush, canonical peer order | No effect; order does not reach state | MDR §7 |
| Wave 3 (s52) | -3.3%, below the 2x-spread gate (not ruled out, just unreleased) | CL 1005-1009 |
| More segments (S=8, β4) | Partial gain is offset by all-active radiation and migrations (O48, BW48) | CL 926-931 |

### 4.5 Open levers and user decisions

1. **AMR cadence (U1):** at 2x the interval, ~800 s upper bound (4.9% of F47) before feedback; an earlier change inflated cells by 8%. Fa's option C (criteria when due, rebuild above a candidate fraction or max lag) is the recommended form (BP §3.5; CL 577-581).
2. **Stopping rule:** off and removed by the user. Any revival needs an error-based criterion and multi-phase captures (STOP; memory).
3. **Defaults:** every campaign switch (F1-F3, s49, s50, β=1, s52) is **off by default in code**. The F51 bundle is adopted only as an env (`f51_long_env.txt`). Production `rich` symlink untouched (CL 547-548, 1047-1048).
4. **Retries rise:** F51 had 72 vs 51-66 earlier; the cause (β=1 or trajectory) is undetermined. LATE pairs show 5 per candidate arm vs 3-4 per baseline arm on s51, but DDO (including β=0) had 5 in every arm (CL 1052-1056).
5. **FP speculation audit:** branch-guarded FP ops can be speculated under `-fp-model precise` and trap in the TDE. Not audited; `-ffp-exception-behavior=maytrap` is the class-wide option, cost unmeasured (CL 831-832).
6. **individual_box_growth THUNDER failure:** fails only `growths_after_request = 0` (`requests = 0`) in serial and MPI, identical at s48. The event cadence synchronizes so often that growth never needs a request; the test's coverage needs fixing (CL 961-969).
7. **Wave 3 release:** needs a further pair with D2 timers (CL 1008-1009).
8. **Not done from the plans:**
   - J7 (three LATE pairs s44 vs F1-F3); F4 selective third shell (shadow), F5 (beyond B7), F6 segment screen J6, F7-F9.
   - K2 stale recheck with D-K, K1a checkpointed controller state, O4c threshold cost model.
   - Multigroup census and R-items of the merged plan; the early-epoch A/B of the late-restart profile (MP §3.6-3.7).
   - Unit 1-rank suite pre-existing failure (test.cpp ~6875) (CL 53).

---

## 5. Rules learned

1. **`-fp-model precise` still speculates guarded FP ops, and the TDE traps** FE_DIVBYZERO|FE_INVALID|FE_OVERFLOW (`test.cpp:1680`/`:1831`).
   - Twice a guarded quotient was hoisted: `KindSampled / batches` (s45d) and `abs(closure)/closure_scale` (F49).
   - An inline helper did not help (s45e). Use a non-inlined helper with a never-zero divisor, or `max(x, DBL_MIN)`, and check the disassembly (CL 131-144, 822-832).
2. **Compare timing only on the same nodes.** Cross-node-set differences reached +58% for a +2.7% effect (CL 97-100), and 458-521 s for one configuration (CL 640-642).
3. **Alternate arms, and put the candidate first.** The first arm of a job is slower (B0 vs B0R 4.4%) (CL 640-647).
4. **Freeze every wall-time decision for bitwise tests:** aging (`REBALANCE_AMORTIZATION=1e9`), segment revert, auto rebalance, dwell/probe, FMM resplit. Live runs diverge at ~1e-10 within the first steps (CL 45-48, 371-374).
5. **Frozen windows lie about mid-window cost.** RESPLIT=0 made FMM 3.18 vs 0.49 s per call; take costs from live runs (CL 435-438).
6. **Round-off trajectory changes move all-active radiation/AMR cost by ~5%,** and one off run's all-active radiation was 848/1,488 s against 1,303-2,298 s. Attribute to a fix only its mechanism (EV §3.3; CL 498-501, 539-541).
7. **Single-phase captures mislead.** ZT-only stopping-rule accuracy did not generalize to three other phases (CL 1081-1084).
8. **Validation windows must cover every code path a whole run takes.** No window had an individual-mode box growth, so F49's crash path was unvalidated; GV51 then covered two (CL 801-803, 942-946).
9. **Only the order-independent `ghost_set_digest` is an identity test.** Arrival-order digests vary between identical runs. Verifier arms (`RICH_VERIFY_PARTIAL_BUILD=1`) change round-off and are not hash-comparable (CL 250-253, 276-277).
10. **Adaptive selectors need hysteresis:** AUTO switched on 0.5% with 32-event samples (CL 795-798).
11. **Earlier adoption can cost more than it saves:** the anchor is fixed at entry, and earlier adoption at a depressed dt gave an 8.3% finer cadence for the rest of the run (CL 91-93; BP §1.3).
12. **Phase maxima do not add across ranks;** only integrated pairs measure a bundle (BP §6). (max-mean)/wall from busy profiles is an upper bound (busy_profile.py).
13. **A metric that predicted cost before a fix may stop predicting it after.** Target counts drove partial cost on s49 (ZT fits), but halving them on s53 saved nothing (CL 1029-1034).
14. **Parser hygiene:** RICH_RETRY rows belong to the next event (CL 503-507). Use compare_final.py classes for adoption.
15. **Concurrent agent edits contaminate builds:** a THUNDER or other build that starts after an agent's first edit tests a mixed source and does not count (CL 856-859, 953-954).
16. **Snapshot restarts run ~66 global steps first.** Capture or probe runs must be long enough (B/C captured nothing) (CL 1077-1079).
17. **Prescan every submission,** pin the partition constraint (`--constraint=d26g` on seker), and keep the standing excludes (CL 211-214; MP §5).
18. **Plan the QOS:** four 256-rank jobs maximum. LATE arms fit seker's 2 h four at a time; MID windows go to bigrun/core/socket (BP §4).

**Key files for a successor:**
- `/home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-phase0-2026-11-18/campaign_log.md` (full chronology)
- `/home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-bottleneck-plan-2026-11-19.md`
- `/home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-partial-mesh-plan-final-2026-11-19.md`
- `/home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-phase0-2026-11-18/f51_long_env.txt` (adopted settings)
- `/home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-phase0-2026-11-18/{compare_final.py,hash_compare.py,busy_profile.py,seed_tag.sh,submit_arms.sh}`
- `/home/elads/RICH-ablation-integration/runs/M05R05MBH1e4MGComptonIndividual/submit_l50t.sh`


---

# Part D: Synthesis, operations and next steps

## D1. The current bottleneck (synthesis, end of November)

All numbers are from DIR/campaign_log.md unless noted; Part C gives the runs behind them.

**Where whole-run time goes (F51, snap70 -> 50, 14,037 s of step time):**

| Class | Seconds | Share | Per event |
|---|---:|---:|---|
| Global-mode steps (before entry to individual mode, after box growths) | 1,008 | 7% | - |
| Partial individual events (4,251) | 7,659 | 55% | 1.80 s |
| All-active individual events (293) | 5,371 | 38% | 18.3 s |
| Radiation retries (72) | 44 | 0.3% | - |

**Partial events.** Busy profile of the post-fix candidate on LATE (BW1, `RICH_MPI_WAIT_PROFILE=1`, 116 partial
events): wall 211.1 s, busiest-rank busy time 148.9 s, mean-rank busy 80.9 s, so (max - mean)/wall = 0.32. Partial
hydro alone carries 0.46 s/event of max-minus-mean skew. Before the fixes, most partial-event phases (closure, radiation
setup and post, RoundCells, cell update) scaled with the busiest rank's partial-mesh target count (2.2 us per target per
closure iteration; correlation 0.99-1.00), which is why weighting ownership by update rate (beta = 1) paid 6.5%.

The key negative result: the target-weighted plan (T53, s53) cut the median per-event target max/mean from 6.1 to 3.9,
summed max targets by 23% and active skew from 8.2 to 4.7, yet partial-event wall did not change and all-active events
got slightly slower (owned skew 1.2-1.3). So on the post-fix binary the busiest rank's *target count* no longer sets
partial-event time. Candidates for what does, none measured yet at the needed resolution:

- per-event fixed costs that do not shrink with targets (collectives, ghost rounds, mesh-build rounds; the September
  measurement put a partial mesh at about 7 ghost rounds of ~55 ms per attempt, Part B §3.9);
- imbalance inside phases that is not target-proportional (hydro skew 0.46 s/event remains);
- MPI waiting that follows from the slowest rank of a different phase each time.

The plan's next step is a phase-level busy profile of the F51 configuration split below "hydro" (flux and slopes,
extensive update, point motion, cell update, closure, wake, mesh build rounds), with per-rank data so the rank
correlation of each phase with movable work can be computed. D2 timers (`RICH_D2_TIMERS=1`) and
`RICH_MPI_WAIT_PROFILE=1` already exist; `busy_profile.py` parses the latter.

**All-active events.** Balanced (busy max/mean within 6%) but about a third of their wall is MPI time on every rank
(D-B profile). Radiation is the largest piece (93 s of 225 s on LATE in BW), then hydro and AMR. Dense
distributed-active radiation solves need about 3x the iterations of global solves of the same size at the same cost per
iteration (256 vs 85 on LATE). Levers tried and rejected:

- coarser anchor grid (D-A): fewer events but costlier ones, -1.5% net, inside noise;
- rank-local preconditioners (P1 replay): Gauss-Seidel, SGS and ILU(0) cut iterations but cost more per iteration and
  need new solver plumbing; not released;
- merged reductions (B5): bitwise and kept, but only ~0.5% of a run (the reduction time is arrival skew, not latency);
- looser stopping rule: 3.9% on LATE but faint-cell accuracy 2-9x worse at other times; rejected (D2).

**AMR.** Full AMR passes cost about 5.8 s each, about 280 per run (D0 replay). Doubling the cadence interval would
save at most ~800 s (4.9%) before feedback, but an earlier cadence change inflated the cell count by 8% through catch-up
bursts. A user decision (U1); the recommended form is "evaluate criteria when due, rebuild only above a candidate
fraction or a maximum lag".

**Gravity.** FMM straggler excess on pruned solves totals ~380 s per run (D0), below the 400 s release gate for
target-weighted splitters, so those stay held. Forward redistribution is 21% of pruned solves' time.

**Radiation rejections.** All are cheap momentum-positivity row-sum rejections (F51: 72 costing 44 s). F51 has 6 more
than the range of four earlier whole runs (51-66), concentrated at t = 46-49. Whether beta = 1 or the trajectory causes
it is undetermined.

**Run-to-run variance to keep in mind.** All-active radiation time varied 1,488-2,298 s between whole runs with the
same code; part of that is the round-off sensitivity of the dense solves' iteration count (D2).

---

## D2. Radiation stopping-rule study (2026-11-20)

Full write-up: `DIR/stop_rule_study_2026-11-20.md`; memory note `rich-radiation-stopping-rule-study`.

- **Rule.** `ClassifyHistoricalMG` (`source/Radiation/conj_grad_solve.cpp`, constants in `conj_grad_solve.hpp:103-112`)
  accepts when the squared weighted residual ratio < 1e-11, the largest per-cell step `max0` < 1e-5 (relative to
  |x| + 4e-5 max|x|) and the largest per-cell residual `max1` < 1e-5, rechecked on the true residual; a loose branch
  after 10 iterations takes ratio < 1e-2 with both maxima < 1e-6.
- **Tool.** `DIR/p1_replay.cpp` `--stop-study` mode (binary `p1_replay_stop2`): replays captured distributed-active
  systems (`RICH_MG_CAPTURE_SYSTEMS`), never accepts, logs metrics and the error against a tight reference at every
  half step, in nine summation orders. Analysis `stop_rule_analysis.py`, figure `plot_stop_traces.py`. The replay
  reproduces production iteration counts exactly (all six original systems).
- **Findings.** Dense solves stop on `max0`, which jumps 2-3 decades per half step, so the count is the first lucky
  dip and moves up to 2x with summation order alone. The step is not an error bound: worst per-cell errors at the stop
  are 1e-3 to 1e-1 (on the max0 scale), in cells at ~1e-5 of the peak radiation energy density; volume-weighted errors
  1e-5 to 5e-4.
- **Candidate and verdict.** `max0` 1e-4 (loose 1e-5): -18% dense iterations over 13 systems at four times, -3.9%
  individual phase in live LATE pairs, but worst errors 2.3-8.6x larger in 5 of 10 systems outside LATE. The user
  rejected it and the switch was removed. Lesson: a single-phase capture misled (LATE alone suggested a free lunch).
- **Practical facts learned.** After a snapshot restart the adaptive controller runs ~66 global steps (~0.1 time units)
  before re-entering individual mode, so capture or probe runs need that margin.

---

## D3. Operations cookbook

Everything here was used in November; paths are repo-relative.

**Environment.** Intel compiler + OpenMPI 4.1.6: `unset CPATH`; put
`/software/x86_64/5.14.0/openmpi/4.1.6/Intel/OneApi/2024.2.1/bin` (and the Intel compiler bin) first in PATH. Partition
`bigrun` (d25g) by default; `seker`/`core`/`socket` (d26g, same hardware) when bigrun is busy; seker jobs are capped at
2 h. QOS cap: 1,024 CPUs per user (four 256-rank jobs). Each node has 16 cores.

**Build.** `./build_rich.sh intelReleaseMPI --test_name=runs/BaseTDEComptonIndividual --jobs=32` from the repo root,
log to `DIR/build_sXX.log`; copy `build/intelReleaseMPI/rich_intelReleaseMPI` to `RUN/rich_sXX_<date>`; write
`RUN/rich_sXX_<date>.provenance.txt` (description, source = HEAD + `DIR/sXX.patch`, build command, sha256); make the
patch with `DIR/make_patch.sh DIR/sXX.patch` (includes submodule diffs and untracked submodule sources).

**Prescan before every sbatch** (mandatory): `<scratchpad>/prescan_nodes.sh <partition> <feature> <always-excluded> 64`
(the script lives in an older session scratchpad:
`/home/elads/mpi_tmp/claude-5014/-home-elads-RICH-ablation-integration/e01101c6-e79a-43bd-948e-806c2eefa64f/scratchpad/prescan_nodes.sh`;
copy it somewhere durable if you depend on it). Always exclude d26g13, d26g16 (seker) and d25g2, d25g5, d25g10, d25g58,
d25g73 (bigrun). Pass the printed `EXCLUDE=` list as `--exclude`.

**Seed a run directory:** `DIR/seed_tag.sh TAG ADAPT COUNTER [SRC]` copies `snap_full_<COUNTER>.h5` from
`/data/users/elads/<SRC>/R0.47M0.5BH10000beta1S50n1.5Compton` (default `TDE_P1_ADAPT`; snapshot 75 md5 b71dba20...,
70 md5 3de0dc37...) into `/data/users/elads/<TAG>_ADAPT/...`. F51's own snapshots 70-76 (t = 41.86 ... 49.98) are in
`/data/users/elads/TDE_F51_ADAPT`.

**Window arms (same nodes, sequential):** write an arms file, one line per arm:
`NAME BINARY TAG COUNTER FINAL_TIME RICH_X=v ...`; submit
`sbatch -p seker --exclude=<list> --job-name=X --output=x_%j.out --export=ALL,ARMS_FILE=$PWD/arms_x.txt DIR/submit_arms.sh`.
Outputs: `RUN/exp_ARM_<NAME>_<job>.txt` (stdout), `...err_<job>.txt`, `.env`. A live LATE arm takes ~16 min.

- Frozen bitwise window: use EA's environment (`DIR/eq_env.txt`, or copy the `Y51` line of `DIR/arms_s51_y.txt`,
  which is EA's env plus every s49/s50 fix) and compare with `python3 DIR/hash_compare.py EA=RUN/exp_ARM_EA_10524103.txt
  X=RUN/exp_ARM_<X>_<job>.txt`; must give 128/128 hashes and 117/117 ghost-set digests. MIDF reference:
  `RUN/exp_ARM_M48_10525034.txt` (135/135, 126/126).
- Live timing pairs: F51's env is the `C1` line of `DIR/arms_s51_p.txt`; alternate candidate and control (e.g. S1 C1
  C2 S2 S3 C3); compare with `python3 DIR/compare_final.py C1=... S1=...`; accept a difference only if it exceeds twice
  the larger same-configuration spread.

**Whole run:** `RUN/submit_l50t.sh` with
`ARM=ADAPT LONG_TAG=<TAG> LONG_COUNTER=70 LONG_BIN=<binary> LONG_FINAL_TIME=50 LONG_ENV="$(cat DIR/f51_long_env.txt) ..."`,
`sbatch --export=ALL --partition=core --constraint="ib&d26g" --nodelist=d26g[121,123-137]` for comparisons with
F44/F47/F51 (same 16 nodes); about 4-5 h. Compare with `compare_final.py`.

**Capture and offline solver study:** add `RICH_MG_CAPTURE_SYSTEMS=N RICH_MG_CAPTURE_DIR=/data/users/elads/<dir>` to a
short run (remember the ~0.1 time-unit global stretch after a restart); then
`CAPTURES="<dirs>" SYSTEMS=<list> sbatch -p seker --exclude=<list> --export=ALL DIR/run_stop_study.sh` and
`python3 DIR/stop_rule_analysis.py DIR/stop_study_<job>/<capture>`.

**Unit and regression tests:** `DIR/run_unit49.sh` (4-rank unit suite; the 1-rank suite has a known pre-existing
failure in a 2+-rank case); THUNDER subset (amr_random_individual, individual_box_growth, segmented_hilbert_ownership,
suppressed_exchange_ghosts, fmm_gravity_mpi). `individual_box_growth` fails only its request-coverage condition, the
same at s48 (pre-existing).

**Publication:** nested repos inside-out (submodule commits first, then the parent's code, then the parent's gitlinks
as a separate commit); stage exact paths only; verify local, tracking and remote SHAs; RICH pushes to
`origin/codex/individual-timesteps`.

### F51 adopted settings (`DIR/f51_long_env.txt`)

On top of `submit_l50t.sh`'s base (`RICH_INDIVIDUAL_MASS_LOSS_FRACTION=0.25`, `..._WAKE_CHANGE_FRACTION=0.25`,
`..._THERMAL_LOSS_FRACTION=0.5`, `..._MESH_DRIFT_FRACTION=0.25`, `RICH_INDIVIDUAL_PERF_TRACE=1`, `RICH_FMM_TRACE=1`,
`RICH_TDE_UPDATE_BOX=1`, `RICH_TDE_WRITE_VTU=0`):

```
RICH_ADAPTIVE_STALE_RECHECK=0 RICH_ADAPTIVE_STAY_INDIVIDUAL=1 RICH_INDIVIDUAL_BIN_ANCHOR_MARGIN=0.95
RICH_INDIVIDUAL_CADENCE_TRACE=1 RICH_INDIVIDUAL_CLOSURE_REEXPAND=1 RICH_INDIVIDUAL_MAX_BIN_SPREAD=4
RICH_INDIVIDUAL_RADIATION_ANCHOR_BAND=0.125 RICH_INDIVIDUAL_RADIATION_ANCHOR_SUBCYCLE=1
RICH_INDIVIDUAL_RADIATION_ENTRY_PROBE=1 RICH_INDIVIDUAL_RADIATION_RETRY_LIMITS_BINS=0 RICH_INDIVIDUAL_STATE_HASH=1
RICH_RADIATION_MOMENTUM_POSITIVITY=1 RICH_TDE_RESTART_FROM_SNAPSHOT=1 MADVORO_CLOSEST_RANKS_RESTRICTED=1
RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE=1 RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=1 RICH_INDIVIDUAL_LAZY_GENERATORS=1
RICH_INDIVIDUAL_SKIP_UNREAD_REDUCTIONS=1 RICH_STEP_REPORT_FUSED=1 RICH_INDIVIDUAL_WAKE_SUMMARY_VECTOR=1
RICH_INDIVIDUAL_SCHEDULER_COUNTS=1 RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD=1 RICH_ROUNDCELLS_SKIP_EMPTY_STICKERS=1
RICH_MG_DISTRIBUTED_ACTIVE_TWO_STAGE=1 RICH_RADIATION_ALL_ACTIVE_SKIP_PASSIVE=1 RICH_RADIATION_REMAP_MINIMAL=1
RICH_TDE_AMR_SHARED_VOLUMES=1 RICH_OCTTREE_HEIGHT_EARLY_EXIT=1 RICH_FMM_FORWARD_DEDUP=1
RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK=1 RICH_INDIVIDUAL_CLOSURE_FAST=1 RICH_AMR_REMOVE_SELECT_FAST=1
RICH_RADIATION_PARTIAL_SETUP_FAST=1 RICH_INDIVIDUAL_HYDRO_TARGET_PASSES=1 RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY=1
```

---

## D4. Standing rules and user preferences (from memory notes; follow them)

- **Evidence before fixes:** correlate job, log, core file, binary provenance and source before proposing a fix.
- **Authorization:** standing OK to build, submit and measure for the individual-timestep TDE work. Never touch the
  production `rich` symlink, the production data dirs, or other users' jobs; never cancel jobs without asking (a
  `scancel` was blocked once); never clean or reset checkouts; outputs are never deleted; commit only when asked.
- **Dirty worktrees:** stage exact paths; never stash, reset or wholesale-add; report untracked and nested dirtiness.
- **Adaptive, not hard-coded:** regime rules found by measurement must become runtime criteria in the code that switch
  both ways, not configuration advice.
- **New behaviour behind a switch:** parsed strictly, read once, agreed across ranks; default reproduces the old path
  bit for bit; bitwise fixes 0/1/2 (2 = verify).
- **Static checks are not runtime proof:** a clean diff or exit 0 is not validation.
- **Prescan nodes before every sbatch;** orphan processes on nodes made runs 10-60x slower before.
- **Logging style:** rank 0, aggregate counts plus one representative example, detail behind a flag.
- **C++ style (user):** PascalCase for new names, 4-space indent, braces on the same line, one-line signatures up to
  120 characters; keep existing names.
- **Reviews:** consult `gpt-6.2-astra` at effort high (no fast tier) when unsure; "talk it over with model X" means X
  writes its own plan too (independent converge loops, then merge); mark requirements must-have vs optional.
- **Write-ups:** use the steinberg-writing skill and its checker for reports; no development history in the body.
- **Build command form:** `build_rich.sh intelReleaseMPI --test_name=<dir>`.
- **FP traps:** the TDE enables FE_INVALID, FE_DIVBYZERO and FE_OVERFLOW (`runs/BaseTDEComptonIndividual/test.cpp:1831`);
  Intel `-fp-model precise` still speculates branch-guarded FP operations, so any guarded division can trap. Not
  audited (open).

---

## D5. Open decisions and suggested next steps

1. **Profile partial events below "hydro"** (recommended first). F51 env + `RICH_D2_TIMERS=1` +
   `RICH_MPI_WAIT_PROFILE=1` on LATE, per-rank data; find which phase now bounds partial events.
2. **Make the F51 settings code defaults** (user decision), then commit.
3. **AMR cadence** (user decision U1; up to ~800 s).
4. **Radiation rejections** 72 vs 51-66: accept or bisect (beta = 1 vs trajectory).
5. **Wave 3 (s52)** gave -3.3% on LATE, below its gate; a confirmation pair with D2 timers would settle it.
6. **FP speculation audit** of branch-guarded divisions, or measure `-ffp-exception-behavior=maytrap`.
7. **EasyHDF5 `f3c26ed`**: push to a codex branch so fresh clones of RICH work (user decision).
8. **THUNDER `individual_box_growth`** request-coverage failure (pre-existing; needs a test change).
9. A better stopping rule would need an error estimate (e.g. step size times a convergence-rate factor) validated on
   multi-phase captures; the simple threshold change is rejected.

---

## D6. Suggested skills for the next agent

- **steinberg-writing**: for any report, status note or write-up (memory rule).
- **codex-converge**: for design reviews or multi-model plans (gpt-6.2-astra high; Fable; gemini via agy).
- **codex**: quick second opinion from astra on a diagnosis or patch.
- **dataviz**: before making any figure.
- **mattpocock-skills:diagnosing-bugs**: for crashes or performance regressions.
- **writing-for-agents**: if you edit AGENTS.md or write briefs for sub-agents.
- **code-review** (user-invoked levels only) before publishing large diffs.

---

## D7. Artifact index

- User guide: `docs/user-guide/individual-timesteps.md` (switch reference; not updated since 2026-10-01).
- Plans and status, September-October: `docs/fixes/individual-timesteps-*-2026-09-2*.md`, `...-pause-2026-10-01.md`,
  `...-tde-status-2026-09-25.md`; memory digest `docs/fixes/individual-timesteps-memory-digest-2026-11-18.md`;
  older handoff `HANDOFF_TDE_INDIVIDUAL_2026-09-06.md` (repo root).
- November: `docs/fixes/individual-timesteps-merged-plan-2026-11-18.md`,
  `...-partial-mesh-plan-final-2026-11-19.md`, `...-bottleneck-plan-2026-11-19.md`; DIR (campaign log, evidence,
  implementation reports `impl_*_s49/s50/s52/s53.md`, patches `s42-s54.patch`, arms and env files, prescan logs,
  analysis scripts, stop-rule study).
- Memory notes: `/home/elads/.claude/projects/-home-elads-RICH/memory/` (index `MEMORY.md`), especially
  `rich-bottleneck-plan-2026-11-19`, `rich-partial-mesh-final-plan-2026-11-19`, `rich-radiation-stopping-rule-study`,
  and the `rich-individual-*` notes.
- Run logs: `RUN/exp_ARM_*`, `RUN/exp_L50T*` (whole runs: F44 10523035, F47 10524192, F47B 10524195, F47O 10524196,
  F49 10525389 failed, F51 10525917, L55 10583058).
- Captured systems: `/data/users/elads/capture_s49_ZT`, `capture_s51_A`, `capture_s51_B2`, `capture_s51_C2`.

---

## D8. Wave 1 (`s55`) Results & Updated Baseline (2026-12-06)

Wave 1 (`rich_s55_20261206`, sha256 `ad766cdfe0a0d02d3d1066711107a1cf8cd3d4a67cf57002fcd4ef378028eae2`, `DIR/s55.patch`, 16 source files under `source/`) passed adversarial review, serial (`#ifndef RICH_MPI`) compilation, local 4-rank unit + FPE-armed FMM tests (`run_unit55.sh`, `test_fmm_wave1_mpi.cpp`), all 9 256-rank Slurm gates (`10581755..10581758`, `10581778..10581780`, `10583058..10583059`), and a full 6-snapshot (`snap_full_71..76.h5`) 3D HDF5 physics audit (`DIR/physics_compare.py`) with 0 flags.

### Shipping 5-switch Wave 1 env (on top of `DIR/f51_long_env.txt`)

```
RICH_MG_DISTRIBUTED_SYMMETRIC_SCALING=1
RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY=1
RICH_INDIVIDUAL_ACTIVE_HILBERT_AGING_MODE=1
RICH_FMM_PARTICLE_TARGET_MASK=1
RICH_FMM_COMPACT_RETURN=1
RICH_FMM_LOCAL_PLAN_SLACK=0
```

All 6 switches default to `0` (bit-identical to `4f239cada` on frozen LATE `Z55` and MIDF `M55`, 0 verify mismatches across `Z55`, `M55`, and 3-box-growth `GV55`, and bit-identical forced rejection on `FR55`). `RICH_FMM_LOCAL_PLAN_SLACK` (`F2`) stays `0` because `A55` showed its `0.95*theta` margin inflated M2L (+42%) and P2P (+27%) by `+12..20 s` on LATE; `P55B` (`F2=0`) confirmed `-62.4 s` (`-6.44%`, 18.3x C spread) total and `-44.8 s` (`-10.51%`, 9.0x C spread) individual step time on LATE with `-8.6%` local traversal and `-77.9%` FMM return.

### New whole-run baseline: `L55` (`10583058`) vs `F51` (`10525917`) (`snap_full_70 -> t=50.0`)

- **Slurm wall time:** `4:05:32` (`14,732 s`) -> **`3:36:37` (`12,997 s`)** (**`-28m55s` / `-11.78%`**; cumulative vs `F47` `4:42:05`: **`-1h05m28s` / `-23.2%`**).
- **Total `step_s`:** `14,037.4 s` -> **`12,296.3 s`** (**`-1,741.1 s` / `-12.40%`**; cumulative vs `F47` `16,220.6 s`: **`-3,924.3 s` / `-24.19%`**).
  - **All-active individual:** `5,370.9 -> 4,181.3 s` (**`-1,189.7 s / -22.15%`**), driven by `RICH_MG_DISTRIBUTED_SYMMETRIC_SCALING=1` cutting `all.radiation_s` `2,486.0 -> 1,283.1 s` (`-48.4%`; `radiation-driver` `-50.15%`) and `stderr_rad_max_iters` `552 -> 169` (`-69.4%`).
  - **Partial individual:** `7,658.9 -> 7,116.8 s` (**`-542.1 s / -7.08%`**), driven by FMM (`fmm_total_max 1,841.8 -> 1,227.9 s`, **`-613.9 s / -33.3%`**: `let_plan -67.2%` with `let_rebuilt 103 -> 34`, `return -72.3%`, `local_traversal -20.7%`, `let_execute -15.3%`) and Active-Hilbert aging deferral (`defer-segmented-aging=90`, migrations `132 -> 93`, balance time `469.2 -> 295.7 s`, **`-173.5 s / -37.0%`**).
  - **Stability:** retries `72 -> 66` (`-8.3%`), 5/5 box growths, `min_evt_dt_indiv 8.8352e-4 -> 8.8364e-4`, `unexplained_positive_rows=0`, `matrix_min_row_margin +83.7%`, direct-sum gravity `rms_rel` `-1.64%` (`p99_rel` max `-10.2%`).
- **Verified hydro/gravity/radiation parity (`snap_full_71..76.h5`, `/data/users/elads/TDE_L55_WAVE1_ADAPT`):** 0 flags, 0 NaN/Inf, 0 negative fields; `E_rad` diff stays `0.02x-0.79x` of identical-binary live-repeat `F47/F47B` (`-1.015e-4` at `snap_full_76.h5`, `0.02x` repeat); radial-bin mass-L1 is `4.7x-200x` smaller than `F51 vs M18G_GLOBAL/G50_GLOBAL`; stable-ID mass-L1 matches `F47/F47B` repeat (`0.91x-1.00x`).

### Updated Wave 2 priorities (remaining bottlenecks on `L55 = 12,296 s`)

1. **Partial-event Voronoi mesh & hydro (`part.hydro_s = 4,782 s`, incl. `part.mesh_s = 2,451 s` + `part.source_s = 781 s`):** largest remaining pool (~39% of total `step_s`). Profile `L55` with `RICH_D2_TIMERS=1` + `RICH_MPI_WAIT_PROFILE=1` to rank MadVoro partial-build, flux/slope, and Wave 3 (`s52`: `RICH_INDIVIDUAL_FLUX_PASSES`, `..._GHOST_SLOPE_REQUEST`, `..._CELL_UPDATE_SPARSE`) opportunities.
2. **All-active hydro + AMR (`all.hydro_s = 1,510 s`, `all.amr_s = 1,240 s`, `all.radiation_s = 1,283 s`):** now well balanced (~1.2–1.5 ks each). User decision U1 (AMR cadence) remains ~800 s; remaining all-active radiation solver cost (~1.2 ks) would need stronger preconditioning/fewer reductions or a validated error-controlled stopping rule.
3. **Partial-event radiation + wake + commit (`part.radiation_s = 900 s`, `part.wake_s = 610 s`, `part.commit_s = 229 s`):** sparse partial radiation is latency/setup-bound (`radiation-driver` `627 s` over 4,265 events) and wake is `610 s`.
4. **Remaining FMM (`fmm_total_max = 1,228 s`: `let_execute 493 s`, `local_traversal 394 s`, `fwd 239 s`, `let_plan 125 s`):** FMM is now down to ~10% of total `step_s`; further gains target active-subset forward redistribution and dual-tree traversal balance.
5. **Cleanup / maintenance items carried from D5:** decide whether to make the `L55` settings code defaults; audit branch-guarded FP speculation under `-fp-model precise`; push EasyHDF5 `f3c26ed`; fix pre-existing THUNDER `individual_box_growth` request-coverage test.

---

## D9. Wave 2A (`s56c`) Results & Updated Baseline (2026-12-07)

Wave 2A (`rich_s56c_20261207`, sha256 `e8938e8b9d1e52937bcaf05dc511cf286ee446c1c427e5d58472f8c34d1b1b6c`, `DIR/s56.patch` 13,581 lines vs `f5ddfa09c`, 29 modified source files under `source/`, 0 submodule edits) passed adversarial code review, serial (`#ifndef RICH_MPI`) compilation on all modified `.cpp` files, local 4-rank unit & FPE-armed FMM MPI suites (`run_unit56.sh`, `test_fmm_wave1_mpi.cpp`, `test_fmm_wave2_mpi.cpp`), all 10 256-rank Slurm gates (`10583177`, `10583261..10583265`, `10583288`, `10583312..10583313`, `10583960` — all `COMPLETED 0:0`, 0 crashes/FPEs/NaNs/verify mismatches), and a full 6-snapshot (`snap_full_71..76.h5`) 3D HDF5 physics audit (`DIR/physics_compare.py`, `FLAGS: NONE`) on both whole-run profiles.

### Shipping Wave 2A env (`NODWELL` default, on top of Wave 1 `L55` shipping env)

```
# 13 pure-algorithmic Wave 2A switches (all default 0; mode 2 verifies against baseline):
RICH_INDIVIDUAL_WAKE_FAST=1
RICH_INDIVIDUAL_COMMIT_FAST=1
RICH_INDIVIDUAL_HYDRO_SYNC_FAST=1
RICH_INDIVIDUAL_EXTENSIVE_FAST=1
RICH_ROUND_CELLS_CS_CACHE=1
RICH_RADIATION_MATRIX_FAST=1
RICH_RADIATION_POST_WRAPPER_FAST=1
RICH_MG_SOLVER_FAST=1
RICH_FMM_PARTIAL_DIRECT_TRAVERSAL=1
RICH_FMM_LET_M2L_FAST=1
RICH_FMM_ORDER2_DIRECT_M2L=1
RICH_FMM_FORWARD_FAST=1
RICH_FMM_SIMD_P2P=1

# 4 previously committed s52 / MG switches newly adopted into shipping env:
RICH_INDIVIDUAL_FLUX_PASSES=1
RICH_INDIVIDUAL_GHOST_SLOPE_REQUEST=1
RICH_INDIVIDUAL_CELL_UPDATE_SPARSE=1
RICH_MG_FUSED_REDUCTIONS=1

# Restart dwell policy (default pure-algorithmic = 0; set both = 1 for validated opt-in DWELL profile):
RICH_ADAPTIVE_DWELL_FAST=0
RICH_ADAPTIVE_STALE_RECHECK=0
```

All 14 new Wave 2A switches default to `0` (bit-identical to `f5ddfa09c` on frozen LATE `Z56b` / `Z56C_BITV` and MIDF `M56b`, 13/13 verify modes `mismatches=0`, bit-identical 128/128 forced rejections on `FR56b`, and 0 mismatches across 2,000+ FMM solves in 3-box-growth `GV56`). In `s56c`, `LimitIndividualTreeWakeTimeStepsFast` (`Simulation.cpp:2458-2466`) delegates periodic `full_source_sweep == true` events bitwise to `limitIndividualTreeWakeTimeSteps` (`DistributedOctTree`), eliminating a `+172.7 s` (`L56_NODWELL`) / `+106.6 s` (`L56_DWELL`) sweep routing regression verified by `SWEEP56C` (`10583960`, `sweep_s 57.3 -> 9.26 s`, `-83.8%` / `6.8x` faster per sweep; `max_wake_out 6.63M -> 1.05M`).

### New whole-run baseline (`snap_full_70 -> t=50.0`, 256 ranks / 16 `d26g` nodes)

- **Measured `L56_NODWELL` (`10583312`, `s56b`, `d26g[123-138]`):**
  - **Slurm wall:** **`3:02:25` (`10,945 s`)** (`-34m12s / -15.8%` vs `L55` `3:36:37`; `-1h03m07s / -25.7%` vs `F51` `4:05:32`; `-1h39m40s / -35.3%` vs `F47` `4:42:05`).
  - **Total `step_s`:** **`10,250.4 s`** (`-2,045.9 s / -16.6%` vs `L55` `12,296.3 s`; `-27.0%` vs `F51` `14,037.4 s`; `-36.8%` vs `F47` `16,220.6 s`).
  - **Projected `s56c` `NODWELL`** (applying verified `-160 s` `SWEEP56C` recovery across 32 full-source sweeps): **`~2:59:45` (`~10,785 s` wall) / `~10,090 s` `step_s`** (**`-17.9%` vs `L55`, `-28.1%` vs `F51`, `-37.8%` vs `F47`**).
- **Measured `L56_DWELL` (`10583313`, `s56b`, opt-in `DWELL_FAST=1 STALE_RECHECK=1`, slower `d26g[1-16]`):**
  - **Slurm wall / `step_s`:** **`3:04:25` (`11,065 s`) / `10,351.9 s`** (`global 132/998.2 s -> 26/175.3 s`, `-82.4%`); normalized to `d26g[123-138]` speed + `s56c` sweep recovery (`-104 s`), **`~2:50–2:53` wall (`~9,550–9,700 s` `step_s`)**.
- **Speedup vs single-timestep (global) references (`snap_full_70 -> t=50.0`):**
  - vs **`J1` (`M18G_GLOBAL`, `10522402`, positivity-on `socket d26g[186..]`, `35,360.4 s` `step_s` / `10:00:53` = `36,053 s` wall):** measured `L56_NODWELL` **`3.45x` `step_s` / `3.29x` wall** (`s56c` **`~3.50x` / `~3.34x`**; `s56c` `DWELL` on `d26g[123-138]` **`~3.65–3.70x` / `~3.47–3.53x`**).
  - vs **`G50_GLOBAL` (`10233031`, pre-positivity `bigrun d25g[22-37]` — same Xeon Gold 6534 CPUs, `29,173 s` `step_s` / `08:17:16` = `29,836 s` wall):** measured `L56_NODWELL` **`2.85x` `step_s` / `2.73x` wall** (`s56c` **`~2.89x` / `~2.77x`**; `s56c` `DWELL` **`~3.01–3.05x` / `~2.87–2.93x`**).
- **Phase gains (`L55 -> L56_NODWELL`):** `hydro_s 6,869.3 -> 5,915.7 s (-13.9%)`, `radiation_s 2,565.0 -> 1,955.4 s (-23.8%; -47.4% vs F51)`, `fmm_total_s 1,227.9 -> 675.7 s (-45.0%; -63.3% vs F51)`, `amr_s 1,383.7 -> 1,203.4 s (-13.0%)`, `suggest_s 239.3 -> 79.2 s (-66.9%)`, `wake_s 612.0 -> 427.4 s (-30.2%)`, `commit_s 303.8 -> 184.1 s (-39.4%)`, peak RSS `2,283 -> 2,271 MiB`.
- **Verified hydro/gravity/radiation parity (`snap_full_71..76.h5`, `/data/users/elads/TDE_L56_WAVE2A_ADAPT` & `TDE_L56_WAVE2A_DWELL_ADAPT`):** 0 flags across all 14 3D HDF5 comparisons, 0 NaN/Inf, 0 negative fields, 5/5 identical box growths. `L56_NODWELL` is statistically indistinguishable from the `F47/F47B` identical-binary live repeat (`E_rad +0.17%` at `snap_full_76.h5` vs repeat `+0.50%`, `radML1(Erad)` `~100x` below `M18G_GLOBAL`, `FMM_DIRECT_ERROR` `rms_rel +0.29%` / `p99_rel_max -9.5%`). Opt-in `L56_DWELL` passes with 0 defects, `+5.89%` better `min_dt_indiv`, `+137%` `min_row_margin`, and an understood `-2.65%` `E_rad` / `+2.80%` `dM/dt` shift (`~19x` smaller than adaptive-vs-global).

### Updated Wave 2B / next priorities (remaining bottlenecks on `s56c NODWELL ≈ 10,090 s`)

1. **Wave 2B — MadVoro partial-mesh & Voronoi construction (`M1–M4`, `hydro_s = 5,916 s`, ~59% of total `step_s`):** now the single dominant remaining pool (`~2.5 ks` in partial/full MadVoro Voronoi builds & ghost exchange + `~3.4 ks` in hydro flux/slope/cell passes). Target submodule `source/3D/tessellation/voronoi` (requires clean submodule branch/PR discipline): partial-build active/neighbor search pruning (`M1`), ghost-point & face-list buffer reuse (`M2`), Hilbert/oct-tree query overhead (`M3`), and partial-mesh imbalance (`M4`).
2. **All-active radiation (`~1,200 s`) & AMR (`1,203 s`):** together ~24% of `step_s`. AMR cadence (user decision U1, ~600–800 s) and stronger block/additive-Schwarz preconditioning or error-controlled stopping criteria for all-active BiCGSTAB are the main remaining levers outside hydro/mesh.
3. **Remaining FMM (`676 s`, ~6.7% of `step_s`) & wake (`427 s`, ~4.2%):** both already cut >45–63% vs `F51`; diminishing returns compared to MadVoro/hydro (`5,916 s`).
4. **Cleanup / maintenance:** decide whether to promote validated Wave 1 + Wave 2A switches to code defaults; push EasyHDF5 `f3c26ed`; fix pre-existing THUNDER `individual_box_growth` request-coverage test.

---

## D10. Wave 2B (`s57`) Results & Current Shipping Baseline (2026-12-07)

Wave 2B (`runs/M05R05MBH1e4MGComptonIndividual/rich_s57_20261207`, sha256 `5deeee8d130a876a16ca74ecfe2a053fdda4d370684dce8f6b78b0f0ba926291`, `DIR/s57.patch` + 4 submodule patches `s57_{voronoi,meshdecomposer,spatial_ds,mpi_utils}.patch`, provenance next to binary) delivers strictly **0-ULP bitwise-exact, zero-approximate-math** MadVoro partial- and full-mesh speedups (`M1`, `M2a`, `M3`, `M4`) across `source/newtonian/three_dimensional/hdsim_3d.cpp` and 4 pushed submodules:

- **Pushed submodule commits:**
  - `source/3D/tessellation/voronoi` (`codex/individual-timesteps` -> `git@github.com:maormizrachi/MadVoro.git`): `69833c613b996b0b047114062d395d70bbff1050`
  - `source/3D/tessellation/MeshDecomposer3D` (`codex/baseline-individual-timesteps-20260825` -> `git@github.com:maormizrachi/MeshDecomposer3D.git`): `f18729500dab98b2dee12571fc85f39e38e349d4`
  - `source/utils/spatial_ds` (`codex/individual-timesteps` -> `git@github.com:maormizrachi/spatial_ds.git`): `c32644e313291636aac51a092328bd13a845ae2f`
  - `source/utils/mpi_utils` (`codex/baseline-individual-timesteps-20260825` -> `git@github.com:maormizrachi/mpi_utils.git`): `2a1a2f7f0dd71cd632dc94edf34d3d37eb53d2ab`
  - *(Nested `voronoi/range/finders` untouched; `RUN/rich` untouched.)*

### Shipping Wave 2B env (add on top of shipping Wave 2A `s56c NODWELL` env)

```
# 4 strictly 0-ULP bitwise-exact MadVoro switches (all default 0; strict 0/1/2 MPI-agreed; mode 2 verifies inline):
MADVORO_FLAT_LOCAL_TREE=1   # M1: 80-byte FlatOctTreeFinder, dense uint64_t bitsets, lazy myPointsTree
MADVORO_FLAT_ROUTING=1      # M2a: direct-partition DistributedOctTree, flat bitmask-pruned mirror, O(1) BuffersManager
MADVORO_DELAUNAY_FAST=1     # M3: packed Tetrahedron::isEmpty, cached big-tetra normals, WalkFast, inline Shewchuk filters
MADVORO_VORONOI_FAST=1      # M4: valid-guarded cached tetra_centers_ reuse, CleanSameLineFast, generation-stamped neighs
```

All 4 switches default to `0` and passed adversarial code review, serial (`#ifndef RICH_MPI`) compilation on 5/5 affected TUs, 4-rank `run_unit57.sh` (`UNIT57_DONE FAILS=0` incl. 4x `NEG_INVALID` and `NEG_DISAGREE`), FPE-armed (`FE_DIVBYZERO|FE_INVALID|FE_OVERFLOW`) 4-rank & 1-rank `DIR/test_madvoro_wave2b_mpi.cpp` (0-ULP `memcmp == 0` across multi-scale moving, degenerate exact-lattice/micro-cluster, and `MPI_COMM_SELF` suites), all 7 256-rank Slurm gates (`Z57` `10584628`, `M57` `10584629`, `FR57` `10584630`, `GV57` `10584631`, `P57` `10584685`, `A57` `10584688`, `L57_NODWL` `10584788` — all `COMPLETED 0:0`, `0` verify throws/mismatches, `0` crashes/FPEs, `0` partial-Voronoi fallbacks; `P57` 6/6 `128/128` bitwise exact `-55.79 s / -7.19%` over `s56c`, `12.6x` repeat spread; `A57` 6/6 `128/128` + `116/116` bitwise exact with all 4 switches independently positive across full mesh, partial mesh, and AMR), and full 6-snapshot (`snap_full_71..76.h5`) 3D HDF5 physics QA (`DIR/physics_compare.py`, `FLAGS: NONE`).

### Whole-run benchmark table (`snap_full_70 -> t=50.0`, 256 ranks / 16 nodes)

| Milestone (JobID) | `step_s` | Slurm wall | Partial `s/ev` | vs `J1` global (`step_s` / wall) | vs `G50` global (`step_s` / wall) |
|---|---:|---:|---:|---|---|
| `J1` (`M18G_GLOBAL`, `10522402`, positivity on) | 35,360.4 s | 10:00:53 (36,053 s) | — | 1.00x / 1.00x | — |
| `G50_GLOBAL` (`10233031`, pre-positivity) | 29,173.0 s | 08:17:16 (29,836 s) | — | — | 1.00x / 1.00x |
| `F47` (`10524192`) | 16,220.6 s | 04:42:05 (16,925 s) | 2.215 s | 2.18x / 2.13x | 1.80x / 1.76x |
| `F51` (`10525917`) | 14,037.4 s | 04:05:32 (14,732 s) | 1.802 s | 2.52x / 2.45x | 2.08x / 2.03x |
| `L55` (`10583058`, Wave 1 `s55`) | 12,296.3 s | 03:36:37 (12,997 s) | 1.669 s | 2.88x / 2.77x | 2.37x / 2.30x |
| `L56_NODWELL` (`10583312`, Wave 2A `s56b`) | 10,250.4 s | 03:02:25 (10,945 s) | 1.329 s | 3.45x / 3.29x | 2.85x / 2.73x |
| **`L57_NODWELL` (`10584788`, Wave 2B `s57`)** | **`8,842.3 s`** | **`02:37:39` (`9,459 s`)** | **`1.096 s`** | **`4.00x` (`-75.0%`) / `3.81x` (`-73.8%`)** | **`3.30x` (`-69.7%`) / `3.15x` (`-68.3%`)** |

- **`L57_NODWELL` vs `L56_NODWELL` (`-1,486 s / -24m46s` wall, `-1,408.1 s / -13.74%` `step_s`):** Wave 2B MadVoro cut `mesh_s` `3,715.5 -> 2,809.2 s` (`-906.3 s / -24.39%`: `glob_m -15.7%`, `ind_fm -20.1%`, `ind_pm -28.2%` / `-27.0%`/ev) and `amr_s` `1,203.4 -> 1,125.2 s` (`-78.2 s / -6.50%`), while the first whole-run `s56c` `full_source_sweep` fix recovered `sweep_s` `187.7 -> 13.8 s` (`-174.0 s / -92.7%`). Per-cycle normalized gain over `s56c`-adjusted `L56_NODWELL`: **`-10.8%`** (`2.123 -> 1.893 s/cycle`). Peak RSS `2,382.2 MiB` (median `1,787 MiB`), `rad_failures 58` (`retry_s 29.8 s`, best since `F47`), 5/5 box growths, `0` partial-Voronoi fallbacks.
- **Verified physics parity (`/data/users/elads/TDE_L57_WAVE2B_ADAPT`, `snap_full_71..76.h5`):** 0 flags across all 3 log comparisons and all 8 3D HDF5 comparisons (`E_rad +5.80e-4` log / `-0.26%` `s76` vs `F51`, `0.52x` of `F47/F47B` repeat `+0.50%`; `s76` vs `L56_NODWELL` `E_tot +2.51e-7`, `|P| +1.63e-7`, `E_rad -4.34e-3`; `FMM_DIRECT_ERROR` `p99_rel_max -22.1%`, `max_rel_max -13.2%` vs `F51`).

### Remaining bottlenecks on `L57_NODWELL` (`8,842.3 s` `step_s`)
1. **MadVoro mesh (`2,809 s`, 31.8% of `step_s`) + non-mesh hydro (`2,087 s`, 23.6% incl. FMM `657 s`):** still 55.4% combined (`hydro_s = 4,896 s`). Next bitwise MadVoro opportunities: ghost-round MPI overlap / fewer tail rounds, persistent face/tetra memory pooling across partial builds, and hydro flux/slope vectorization.
2. **Radiation (`1,854 s`, 21.0%) & AMR (`1,125 s`, 12.7%):** together 33.7% of `step_s`. AMR cadence (user decision U1) and stronger all-active preconditioning remain the main levers outside hydro/mesh.
3. **Cleanup / maintenance:** decide whether to promote validated Wave 1 + Wave 2A + Wave 2B switches to code defaults; push EasyHDF5 `f3c26ed`; fix pre-existing THUNDER `individual_box_growth` request-coverage test.
