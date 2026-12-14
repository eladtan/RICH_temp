# MPI FMM Patch Forest

This document describes the multi-patch-per-rank distributed FMM solver (`FmmPatchDistributedSolver`, `FmmPatchForest`, `FmmPatchLetPlan` under `source/3D/gravity/fmm/mpi/`) layered on top of the patch-aware process tree and LET infrastructure.

## Opt-in Configuration and Defaults

The one-tree-per-rank solver ([MPI FMM Gravity](mpi-fmm-gravity.md)) is the **production MPI default** (`enablePatchForest = false`). Patch-forest mode is opt-in and enabled by setting `FmmDistributedOptions::enablePatchForest = true`.

Current defaults in `source/3D/gravity/fmm/mpi/FmmDistributedOptions.hpp`:

```cpp
enablePatchForest = false;                           // opt-in; one-tree-per-rank is the MPI default
minimumPatchLevel = 7;
maximumPatchLevel = 7;
targetParticlesPerPatch = 0;                         // 0 = fixed level; > 0 enables adaptive splitting
maxLocalPatchCount = 65536;
maxTargetPatchesPerWave = 65536;
useLocalPatchLet = true;
maxReplicatedDescriptorBytes = 256ull * 1024ull * 1024ull;
globallyBalanceProcessNodeOwners = false;
```

The fixed level-7 partition (`minimumPatchLevel = maximumPatchLevel = 7`) is deliberately conservative; adaptive count-based patch splitting is enabled by setting `maximumPatchLevel > minimumPatchLevel` and `targetParticlesPerPatch > 0`.

The replicated descriptor guard (`maxReplicatedDescriptorBytes`, default `256 MiB`) is intentionally lower than the LET working budget (`maxRemoteBytes`, default `2 GiB`). Crossing it fails cleanly rather than growing an unbounded replicated patch directory across all ranks.

## Interaction decomposition

Each rank partitions its particles on one global dyadic lattice (`FmmGlobalDyadicLattice`) and builds an adaptive FMM tree for every occupied patch (`FmmLocalPatch`). The replicated process tree has one leaf per `(ownerRank, patchId)`. Every ordered patch pair terminates in exactly one class:

1. process-tree M2L;
2. same-patch local self traversal;
3. same-rank cross-patch dual-tree traversal;
4. cross-rank patch-aware LET traversal.

## Persistent patch objects

Patch objects persist by stable patch ID (`FmmPatchForest::preparePersistent` in `FmmPatchForestPersistent.cpp`). An existing patch whose root lattice cube is unchanged is refit with the same split/merge hysteresis used by the one-tree-per-rank solver (`persistentLeafSplitFactor`, `persistentLeafMergeFactor`, `persistentRadiusSlackFactor`). Its particle buffers, tree storage, coefficient arrays, and local interaction plan are retained where valid; removed patches release their owned storage.

Each persistent patch carries a monotonic topology generation that advances on a root/structure change or conservative-radius growth and remains unchanged under occupancy-only changes or radius contraction. Remote target subplans compare this generation rather than relying on a probabilistic geometry hash, preventing false plan retention from hash collisions.

Local self-interaction plans are reused only when node identity, leaf status, centers, half sizes, and conservative admissibility bounds remain valid. Particle-count changes alone do not invalidate a local plan.

## Three-level invalidation model

`FmmPatchForest` tracks three independent change classes:

1. **Patch geometry**: patch set, owner, root center/half size, or tight-root radius growth beyond the retained conservative bound.
2. **Patch structure**: node spatial keys, child masks, leaf status, or node radius growth that could invalidate LET admissibility.
3. **Patch occupancy**: current particle membership and counts in retained leaves.

Collective invalidation rules:

- patch-set or root-geometry expansion: rebuild process topology and LET;
- structure-only change: retain process topology and rebuild LET;
- occupancy-only change: retain process topology and LET while every particle payload fits its reserved capacity;
- retained particle leaf exceeds reserved capacity: retain process topology but refresh/rebuild the LET wave layout before communication begins.

Radius contractions retain the previous larger geometry in cached topology and are therefore conservative; expansions trigger invalidation.

## Incremental target-patch LET rebuilds

A structure-only LET rebuild does not discard every target plan (`FmmPatchLetPlan`). A cached target subplan is retained when:

- the target patch identity and topology are unchanged;
- its set of remote source patches is unchanged;
- every source patch has the same conservative topology signature/generation.

Only invalidated targets repeat descriptor traversal. The combined retained and rebuilt terminal interactions are then compacted, and the global wave assignment and subscription exchange are regenerated. Source payloads remain deduplicated within each wave.

Particle occupancy is payload state rather than topology state. Payload headers carry the current count, reservations include slack (`letParticlePayloadSlackFactor = 1.10`, `letParticlePayloadSlackCount = 8`), and a collective preflight checks payload sizing before each wave.

## Memory accounting and diagnostics

In patch mode, `maxRemoteBytes` bounds persistent LET plan and target-subplan cache storage plus peak transient send, receive, wire-validation, and decoded storage for one wave. A solve fails collectively if the persistent plan leaves less than the minimum transient exchange budget. `peakRemoteBytes` reports persistent LET bytes plus the measured transient peak.

`FmmSolveStats` (`source/3D/gravity/fmm/FmmDiagnostics.hpp`) reports patch-specific counters including:

- `localPatchCount`, `globalPatchCount`, `reusedPatchCount`, `reusedLocalPatchPlanCount`, `rebuiltLocalPatchPlanCount`;
- `patchRetainedBytes`, `patchReleasedBytes`, `replicatedDescriptorBytes`, `processTreeBytes`, `processPlanBytes`;
- `processOwnedNodeCountMax`, `processOwnedNodeImbalance`, `processOwnedM2LCountMax`, `processOwnedM2LImbalance`, `processOwnershipGloballyBalanced`;
- `letTargetSubplansReused`, `letTargetSubplansRebuilt`, `letSourceTriggeredInvalidations`, `letWavePlanRebuildCount`, `letDescriptorTraversalSkippedCount`, `letPayloadShapeTriggeredRebuild`.

These counters appear in `fmm_solve_trace` output (controlled by `emitSolveTrace` / `RICH_FMM_TRACE=1`) and can be summarized with `analysis_files/analyze_fmm_patch_trace.py`. Note that compat-only LET staleness fields (`letStalenessDiagnostics`, `let_sub_*`, `let_fin_*`) are populated only by the one-tree-per-rank solver and remain zero in patch mode; likewise, `targetMask` pruning for Individual Time Steps is currently applied only in the one-tree-per-rank solver.

## Deterministic process ownership

Patch leaves remain on their owning ranks. By default (`globallyBalanceProcessNodeOwners = false`), internal process nodes are assigned bottom-up to whichever child owner has less accumulated process-node work (with rank as deterministic tie-break). Setting `globallyBalanceProcessNodeOwners = true` allows internal process nodes to be assigned deterministically to the least-loaded active rank across the communicator to mitigate imbalance on strongly non-uniform decompositions.

## Regression coverage

- `fmm_gravity_mpi` (`regression_tests/cases/fmm_gravity_mpi/test.cpp`) runs `exercisePatchForestLifecycle` with `enablePatchForest = true`, verifying initial patch creation, identical-state stability, count-only classification, motion stability, node-geometry change detection, and patch creation/removal transitions.
- `fmm_process_pair_coverage` verifies deterministic process-tree construction and exact-one ordered-pair classification using `FmmPatchRootDescriptor`.
