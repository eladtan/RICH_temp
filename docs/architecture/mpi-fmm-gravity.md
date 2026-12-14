# MPI Fast Multipole Gravity

This document describes the MPI backend for `FastMultipoleAcceleration3D` (`DistributedFmmGravityCalculator` in `source/3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp`), which preserves the Cartesian Taylor expansion convention used by the serial solver (see [FMM Gravity](fmm-gravity.md)). The implementation is C++17 and requires MPI-3 distributed-graph and neighborhood-collective support.

The one-tree-per-rank solver described here is the production MPI default (`FmmDistributedOptions::enablePatchForest = false`). An opt-in multi-patch-per-rank architecture is documented in [MPI FMM Patch Forest](mpi-fmm-patch-forest.md).

## Interaction decomposition

Each active MPI rank builds one adaptive local FMM tree over its owned (or temporarily gravity-redistributed) cells. The local root is an exact, retained cube; it expands only when a local body leaves it. All ranks hold a compact deterministic binary **process tree** over the active local-root cubes.

The process dual-tree traversal assigns every ordered target/source process pair to the owner of the target process node. Every ordered pair of active ranks must terminate in exactly one class:

1. a well-separated process-tree M2L interaction;
2. a same-rank local dual-tree traversal; or
3. a cross-rank Local Essential Tree (LET) traversal.

The regression case `fmm_process_pair_coverage` expands accepted process-node pairs back to rank pairs and checks this exact-one classification explicitly.

## Distributed passes

The solve is separated into these phases:

1. (if `spatiallyRedistributeForGravity = true`, default) redistribute particles along Hilbert keys to temporary gravity owners;
2. rebuild or refit the local tree and compute local P2M/M2M;
3. aggregate local-root multipoles through the distributed process tree (with `replicateProcessMultipoles = true` by default in one-tree-per-rank mode, a single `MPI_Allgather` replicates the small process-tree multipole array);
4. evaluate target-owned process M2L interactions and propagate process local expansions downward to rank leaves;
5. exchange LET payloads (in bounded-memory waves up to `maxLetWaveBytes`, default `256 MiB`) for unresolved cross-rank interactions, including optional remote leaf M2P (`enableLeafM2P = true`);
6. perform the local self traversal and local L2L/L2P pass (skipping non-target subtrees when a `targetMask` is supplied for Individual Time Steps);
7. return accelerations to hydro owners (when redistributed).

Process-pair tasks, dependencies, process coefficients, descriptors, subscriptions, and LET payloads carry protocol magic (`0x52464d4d` / `"RFMM"`), version, packet kind (`FmmPacketKind`), and `topologyEpoch` (`FmmPackets.hpp`). Stale or malformed packets are rejected.

## Communication, compression, and scaling properties

Per-solve payload communication uses cached directed graph communicators (`FmmPeerExchange`) and `MPI_Neighbor_alltoall[v]`. There is no per-solve `MPI_Alltoall`, no rank-sized send-buffer table in the LET or coefficient exchanges, and no globally replicated particle tree.

Topology construction performs:

- one compact `FmmRankRootDescriptor` (alias for `FmmPatchRootDescriptor`) `MPI_Allgather`, so process-tree geometry storage is `O(P)` per rank;
- bounded-wave `MPI_Allreduce` operations while distributed process-pair and descriptor traversal completes; and
- collective validation of numerical options and common domain bounds.

The process tree is intentionally replicated because it contains at most `2 * active_ranks - 1` nodes. Interaction lists and LET descriptors remain rank-local.

### Payload compression and intra-node sharing

Key `FmmDistributedOptions` defaults (`source/3D/gravity/fmm/mpi/FmmDistributedOptions.hpp`):

- `enableLeafM2P = true`: lets an inadmissible target leaf evaluate a remote multipole directly at each of its particles rather than fetching remote near-field particles when target extent alone prevents M2L.
- `compactLetParticlePayload = true` and `quantizedLetParticlePayload = true`: compresses LET near-field particles to three signed 16-bit leaf-relative coordinates plus one signed 16-bit mass fraction with one `double` mass scale per source leaf; all force arithmetic remains in `double`.
- `compactLetMultipolePayload = false`: optional binary32 wire encoding for LET multipole coefficients (restored to `double` before kernels run).
- `maxLetWaveBytes = 256 MiB` and `reuseBoundedLetWavesAcrossLeafCountChanges = true`: splits large LET exchanges into bounded-memory waves while retaining wave assignments across occupancy-only changes.
- `shareLetPayloadsWithinNode = false` (`letPayloadHandlersPerNode = 24`): optional MPI-3 shared-memory deduplication so each remote LET source is delivered once per compute node rather than once per local rank.

## Topology reuse and structural-change batching

The local particle ordering, ranges, radii, and expansions are rebuilt every solve. By default, the distributed solver uses the previous local tree as a hysteresis template (`persistentLocalTreeTopology = true`): an existing leaf splits only above `persistentLeafSplitFactor * leafCapacity`, while an existing internal subtree merges only at or below `persistentLeafMergeFactor * leafCapacity`. The defaults are `4.0` and `0.0`, so a subtree merges only once it is empty. A newly initialized tree still refines at `leafCapacity`; the wider thresholds apply only to later refits, and a rank whose root cube changes starts from scratch.

Because a structural split on even one rank triggers a global LET rebuild, capacity-driven splits and merges are batched by `minSolvesBetweenStructuralChanges` (default `32`, overridden at runtime by `RICH_FMM_STRUCTURAL_INTERVAL`): a rank makes capacity-driven splits/merges only when at least that many all-active solves have elapsed since the previous structural-window rebuild. Geometric splits (`maxLeafHalfSize` / `maxLeafHalfSizeLevel`), root changes, and merging an emptied subtree are never deferred and do not restart the window. Setting `minSolvesBetweenStructuralChanges = 0` restores per-solve splitting.

Every persistent internal node materializes all eight spatial children, including empty leaf children. A particle crossing into or out of an octant therefore changes occupancy without creating or deleting a child. Empty source subscriptions are omitted from each per-solve LET payload and contribute no P2P pairs.

The full tree is only a stable address space and interaction superset. Hot execution is occupancy-masked on every solve: empty nodes skip P2M/M2M/L2L, local and LET interactions with an empty source or target skip operator resolution and kernel execution, and active LET interactions use compact source and geometry indices. Setting `persistentLocalTreeTopology = false` restores the fresh sparse tree built independently on every solve.

Distributed communication plans are split into two levels:

1. the rank-root process tree, process interaction plan, and process communication graphs;
2. the local-leaf-dependent LET plan.

A changed exact local-root cube or rank activation change rebuilds both levels. `rebuildTopologyEverySolve` also forces both levels to rebuild (and disables local interaction-plan reuse), reported separately from actual root/leaf changes. A changed exact local node structure with unchanged rank roots rebuilds only the LET.

Reuse is decided by comparing exact lists of node spatial keys, child masks, leaf status, and depths (not by a probabilistic hash). `FmmDistributedOptions::reuseInteractionPlansAcrossLeafCountChanges` defaults to `true`, so particle-count changes with unchanged tree structure reuse interaction plans.

MPI distributed-graph communicators are also retained when every rank reports the same normalized peer set.

## Diagnostics, tracing, and runtime overrides

`FmmSolveStats` (`source/3D/gravity/fmm/FmmDiagnostics.hpp`) reports root/leaf change counts, separate process/LET rebuild counters, communicator reuse, target-pruning counters, and detailed subphase timings.

- **Per-solve trace (`fmm_solve_trace`)**: `FmmDistributedOptions::emitSolveTrace` defaults to `true`, so constructing `FastMultipoleAcceleration3D(numerical, distributed, G)` emits one maximum-rank `fmm_solve_trace` line per gravity solve unless `distributed.emitSolveTrace = false`. The two-argument constructor `FastMultipoleAcceleration3D(numerical, G)` enables the trace only when `RICH_FMM_TRACE` is set (non-empty and not `"0"`). Setting `RICH_FMM_TRACE=1` also enables the extra print-only load-balance summary (`diagFilled` / `traceFmmBalance`).
- **Environment overrides** (read once collectively on rank 0 at `DistributedFmmGravityCalculator` construction and broadcast on the calculator's communicator):
  - `RICH_FMM_TRACE`: enable solve trace and load-balance diagnostics
  - `RICH_FMM_GRAVITY_RESPLIT=0|1`: override `resampleGravitySplitters` (default `true`)
  - `RICH_FMM_STRUCTURAL_INTERVAL=<N>`: override `minSolvesBetweenStructuralChanges` (default `32`)
  - `RICH_FMM_DIRECT_ERROR_SAMPLES=<N>` and `RICH_FMM_DIRECT_ERROR_EVERY=<K>`: override `directErrorSampleCount` and `directErrorSamplePeriod` (when samples > 0, `EVERY` must be >= 1)

The trace splits the two most expensive parts of a LET rebuild:
- `let_subscription`: `let_sub_build`, `let_sub_wave_sync` (wave-count `MPI_Allreduce`, including waiting for the slowest rank), `let_sub_pack`, `let_sub_exchange`, `let_sub_receive`.
- `let_finalize`: `let_fin_sort`, `let_fin_sources`, `let_fin_geometry` (M2L operator grouping), and `let_fin_p2p`.

Every solve reports `let_plan_age_solves`, `process_plan_age_solves`, and remote source counts. With `FmmDistributedOptions::letStalenessDiagnostics = true` (off by default; changes no result; requires `persistentLocalTreeTopology` in one-tree-per-rank mode), it also reports:
- `g_growth_beyond_<eps>_ranks`: ranks where some node's planning radius `g` grew by more than `1 + eps` (`eps` in `{0, 0.1, 0.3, 0.6}`) since the LET rebuild;
- `root_radius_growth_ratio_max`: rank-root growth since the process rebuild;
- optimistic (lower bound) and cube-radius (upper bound) counts of executed M2L/M2P interactions that would fail their build-time admissibility test today.

To measure force error during a run, set `directErrorSampleCount` (or `RICH_FMM_DIRECT_ERROR_SAMPLES`). On solve `directErrorSampleSolve` (one-based, default `2`), and every `directErrorSamplePeriod` solves thereafter when non-zero, a deterministic stratified sample of target accelerations is compared against a distributed direct sum over all particles; rank 0 prints mean, RMS, median, p90, p99, and maximum relative errors.

## Gravity-owner redistribution

With `spatiallyRedistributeForGravity = true` (the default) and `useHilbertGravityRedistribution = true` (default; `hilbertGravityVolumeWeight = 0.0` blends count and volume quantiles), every solve moves particles to temporary gravity owners using level-20 Hilbert keys normalized by the solve domain, with `size - 1` frozen splitters.

When `resampleGravitySplitters = true` (default, overridden by `RICH_FMM_GRAVITY_RESPLIT`), splitters are resampled when:

- the solve domain changes (e.g., `UpdateBox`), which also forces every rank onto the new dyadic lattice;
- the worst owner would receive more than `gravityOwnerImbalanceTrigger` (default `8.0`) times the sampled imbalance (at least the mean);
- accumulated warm-solve straggler excess time beyond baseline pays for the measured cost of a process-topology rebuild (ski-rental criterion); or
- the worst owner would exceed `maxGravityOwnerBytesPerRank` (default and maximum `INT_MAX`).

Load is measured with a reduce-scatter of per-destination counts before the exchange. Rank 0 logs `FMM gravity splitters sampled` on the first solve and `FMM gravity splitters resampled: reason=...` on each resample. An owner still over `maxGravityOwnerBytesPerRank` after resampling throws a collective `UniversalError`.

## Target pruning for Individual Time Steps

`DistributedFmmGravityCalculator::solve` accepts an optional `const std::vector<unsigned char>* targetMask = nullptr` parameter (used by `FastMultipoleAcceleration3D::EvaluateIndividualTargets` in one-tree-per-rank mode). Non-target entries are left at zero, and subtrees/leaves holding no active targets skip local/LET M2L, P2P, M2P, and downward L2L/L2P work, with pruned counts reported in `FmmSolveStats`.

## Identity

Application `ComputationalCell3D::ID` values are transported only for troubleshooting and are not assumed globally unique. Exact self identity is the solver-owned pair `(ownerRank, ownerLocalIndex)`, so duplicate application IDs do not remove physical interactions.

## Memory controls

`FmmDistributedOptions::maxRemoteBytes` (default `2 GiB`) limits the dominant simultaneous LET working storage (encoded send buffers, contiguous MPI send scratch, received wire bytes, flat decoded payload tables, and decoded multipole/particle arrays). Payload sizes are planned before packing and preflighted before decoding. Counts/displacements beyond MPI's `int` limit are rejected (payload chunking beyond `INT_MAX` is not implemented).

Protocol corruption, impossible peer routing, or a remote-memory-budget breach inside a sparse collective calls `MPI_Abort` so peers are not stranded in subsequent collectives. `FmmSolveStats::bytesOwned` estimates persistent solver-owned storage; `peakRemoteBytes` and `peakProcessBytes` track working storage peaks.

## Construction and API requirements

Construction and `solve` are collective on the supplied communicator. All ranks must supply identical numerical and distributed options and identical domain bounds. MPI must be initialized before construction, and the solver must be destroyed before `MPI_Finalize`.

```cpp
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"

FmmGravityOptions numerical;
numerical.expansionOrder = 4;
numerical.thetaCritical = 0.5;
numerical.leafCapacity = 64;

FmmDistributedOptions distributed;
distributed.rootSlackFactor = 1.25;
distributed.maxRemoteBytes = 2ull * 1024ull * 1024ull * 1024ull;

FastMultipoleAcceleration3D gravity(numerical, distributed, G);
```

`FastMultipoleAcceleration3D` is acceleration-only and rejects `computePotential = true`. Call `DistributedFmmGravityCalculator::solve` directly when the positive `1/r` potential is needed.

The wire protocol transmits trivially-copyable native records and enforces IEEE-754 binary64 `double`, 64-bit `uint64_t`, 32-bit `int`, `size_t` <= 64 bits, and exact no-padding record sizes at compile time; all ranks must share ABI and endianness.

## Threading and remaining performance work

Host-side OpenMP threading is integrated via VOLT (`rich.gravity.fmm`) for upward/downward level passes, target-grouped M2L/P2P execution, and redistribution key/sort/unpack loops. Remaining performance work for future patches includes:

- real MPI strong/weak scaling at thousands of ranks and reducing replicated `O(P)` process-tree metadata at extreme rank counts;
- MPI-4 persistent neighborhood collectives and payload chunking beyond `INT_MAX`;
- explicit SIMD vectorization and GPU/offload kernels for P2P, M2L, and translation passes;
- gravity-aware hydro/gravity combined repartitioning weights; and
- heterogeneous-ABI wire serialization.

## Regression coverage

- `fmm_gravity_mpi_guard`: verifies construction after `MPI_Init` and verifies that `FastMultipoleAcceleration3D` rejects `computePotential = true`.
- `fmm_gravity_mpi`: compares acceleration and potential against direct summation, duplicates application cell IDs, includes an empty rank, tests mass-only plan reuse, forced topology rebuild, collective domain-bound mismatch rejection, and `FmmPatchForest` lifecycle checks.
- `fmm_gravity_mpi_redistribute`: tests gravity-owner redistribution lifecycle (domain change, drift, owner byte limit, record-exchange count validation, stale-lattice root rebuild).
- `fmm_trace_smoke`: runs three hydro steps of a self-gravitating sphere through `FastMultipoleAcceleration3D` and validates `fmm_solve_trace` records and LET reuse diagnostics.
- `fmm_let_staleness`: verifies `letStalenessDiagnostics` active/inactive/stale counts, growth flags, and root growth ratio across four solves with one and eight LET waves.
- `fmm_process_pair_coverage`: checks exact ordered-rank-pair coverage for separated, overlapping/empty-rank, and irregular process geometries.
- `fmm_peer_exchange_rebuild`: exercises repeated graph communicator rebuilds on a persistent `FmmPeerExchange`.
- `lane_self_gravity_fmm`: manual/benchmark MPI self-gravitating Lane–Emden validation (`128` tasks).
- Standalone harnesses (built directly via `build_rich.sh`, not registered in `run_all.sh`): `gravity_threads` (`regression_tests/cases/gravity_threads/`) for VOLT host-threaded consistency and `lane_genoa_fmm_30m_20c` (`regression_tests/cases/lane_genoa_fmm_30m_20c/`) for 30M-particle performance benchmarking.
