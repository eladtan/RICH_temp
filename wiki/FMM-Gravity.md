# Fast Multipole Method (FMM) Gravity

RICH provides an adaptive dual-tree Fast Multipole Method (FMM) self-gravity solver alongside the Barnes-Hut octree solver. Both serial (`SerialFmmGravityCalculator`) and MPI-distributed (`DistributedFmmGravityCalculator`) backends share the same symmetric Cartesian Taylor expansion convention, integrate with hydrodynamics via `FastMultipoleAcceleration3D` + `ConservativeForce3D`, support individual timesteps (`EvaluateIndividualTargets`), and parallelize host loops via VOLT (`rich.gravity.fmm`).

## Public Entry Points

| Class | Header | Scope |
|-------|--------|-------|
| `FastMultipoleAcceleration3D` | `source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp` | `Acceleration3D` adapter for `ConservativeForce3D` (serial and MPI, plus individual-timestep target evaluation) |
| `SerialFmmGravityCalculator` | `source/3D/gravity/fmm/SerialFmmGravityCalculator.hpp` | Serial adaptive dual-tree FMM solver |
| `DistributedFmmGravityCalculator` | `source/3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp` | MPI-3 distributed FMM solver (one-tree-per-rank default and optional patch forest) |
| `FmmGravityOptions` | `source/3D/gravity/fmm/FmmConfig.hpp` | Numerical expansion order, opening angle, leaf capacity, and cache options |
| `FmmDistributedOptions` | `source/3D/gravity/fmm/mpi/FmmDistributedOptions.hpp` | MPI redistribution, persistent topology, LET compression, wave budgets, and patch-forest options |

## Numerical Method

The solver implements an adaptive dual-tree FMM with a complete symmetric Cartesian Taylor basis through total degree $p$ (`FMM_MAX_ORDER = 8`, `FMM_MAX_TREE_DEPTH = 21`):

- **Passes:** Leaf **P2M** and internal **M2M** form source multipole expansions $\sum m s^\alpha / \alpha!$; well-separated node pairs use **M2L** (with Cartesian derivatives of $1/r$ cached by scale-free canonical direction keys up to `maxOperatorCacheBytes`); **L2L** propagates local expansions downward; **L2P** evaluates potential and analytic gradient; non-admissible leaf pairs use exact **P2P** (or optional leaf **M2P** when `enableLeafM2P = true`).
- **Conventions:** Kernel sum $u(x) = \sum_j m_j / |x - x_j|$, unscaled acceleration $\nabla u = -\sum_j m_j (x - x_j) / |x - x_j|^3$. `FastMultipoleAcceleration3D` multiplies by $G$ once. Distinct particles at identical coordinates throw `UniversalError`.
- **Admissibility:** Non-overlapping cubes satisfying `(target.radius + source.radius) / separation <= thetaCritical`; otherwise the larger-radius nonterminal node splits (with target-side tie-breaking).
- **Potential vs. acceleration:** `FastMultipoleAcceleration3D` is acceleration-only and rejects `computePotential = true`. Call `SerialFmmGravityCalculator::solve` or `DistributedFmmGravityCalculator::solve` directly when gravitational potential output is needed.

## Usage Example

```cpp
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

FmmGravityOptions numerical;
numerical.expansionOrder = 4;
numerical.thetaCritical = 0.5;
numerical.leafCapacity = 64;

#ifdef RICH_MPI
FmmDistributedOptions distributed;
distributed.rootSlackFactor = 1.25;
distributed.maxRemoteBytes = 2ull * 1024ull * 1024ull * 1024ull;
FastMultipoleAcceleration3D fmm_acc(numerical, distributed, /*G=*/1.0);
#else
FastMultipoleAcceleration3D fmm_acc(numerical, /*G=*/1.0);
#endif

auto gravity_force = std::make_shared<ConservativeForce3D>(fmm_acc, false);
```

Construction and `solve` are collective on the MPI communicator; all ranks must pass identical options and domain bounds, and the solver must be destroyed before `MPI_Finalize()`.

## Configuration Options

### `FmmGravityOptions` (`source/3D/gravity/fmm/FmmConfig.hpp`)

| Option | Default | Description |
|--------|---------|-------------|
| `expansionOrder` | `4` | Cartesian Taylor expansion degree $p \le 8$ |
| `thetaCritical` | `0.5` | Dual-tree MAC opening parameter |
| `leafCapacity` | `64` | Maximum particles per leaf during initial refinement |
| `maxDepth` | `21` (`FMM_MAX_TREE_DEPTH`) | Maximum octree depth |
| `maxLeafHalfSize` | `0.0` | Optional physical half-size cap for non-empty leaves (`0` disables) |
| `computePotential` | `false` | Compute $1/r$ kernel potential (direct calculator API only) |
| `validateFinite` | `true` | Validate finite inputs and outputs |
| `persistentRadiusSlackFactor` | `1.05` | Conservative retained radius headroom for moving-mesh plan reuse (`1.0` disables) |
| `maxOperatorCacheBytes` | `64 MiB` | Persistent M2L canonical-direction operator cache cap |

### Key `FmmDistributedOptions` (`source/3D/gravity/fmm/mpi/FmmDistributedOptions.hpp`)

| Option | Default | Description |
|--------|---------|-------------|
| `spatiallyRedistributeForGravity` | `true` | Temporarily redistribute particles to compact Hilbert/Morton gravity owners and return accelerations to hydro owners |
| `useHilbertGravityRedistribution` | `true` | Use level-20 Hilbert curve splitters (rather than Morton) for temporary gravity ownership |
| `resampleGravitySplitters` | `true` | Resample frozen gravity splitters on domain change or severe drift (`gravityOwnerImbalanceTrigger = 8.0`) |
| `persistentLocalTreeTopology` | `true` | Retain local octree as a hysteretic template (`persistentLeafSplitFactor = 4.0`, `persistentLeafMergeFactor = 0.0`) |
| `minSolvesBetweenStructuralChanges` | `32` | Batch capacity-driven splits/merges across ranks to amortize LET rebuilds (`0` disables) |
| `reuseInteractionPlansAcrossLeafCountChanges` | `true` | Reuse process and LET plans across occupancy-only moving-mesh changes |
| `enableLeafM2P` | `true` | Allow remote multipole-to-particle evaluation at inadmissible target leaves |
| `compactLetParticlePayload` / `quantizedLetParticlePayload` | `true` / `true` | Compact/quantized leaf-relative P2P wire encoding (forces remain double precision) |
| `replicateProcessMultipoles` | `true` | Replicate compact process-tree multipoles via `MPI_Allgather` |
| `maxLetWaveBytes` | `256 MiB` | Cap per-rank LET exchange wave size to bound peak remote memory |
| `maxRemoteBytes` | `2 GiB` | Hard per-rank budget for LET wire/decoded storage |
| `emitSolveTrace` | `true` | Emit detailed `fmm_solve_trace` diagnostics |
| `shareLetPayloadsWithinNode` | `false` | Optional MPI-3 shared-memory deduplication of LET payloads per compute node |
| `enablePatchForest` | `false` | Opt-in patch-forest mode (`minimumPatchLevel = 7`, `maximumPatchLevel = 7`, `maxReplicatedDescriptorBytes = 256 MiB`) |

## MPI Distributed Architecture

The MPI backend requires MPI-3 distributed-graph and neighborhood collectives (`MPI_Neighbor_alltoall[v]`):

1. **Gravity-owner redistribution (default):** Particles are temporarily mapped to compact Hilbert intervals (resampled on domain changes such as `UpdateBox` or when worst-owner imbalance exceeds `gravityOwnerImbalanceTrigger`) so overlapping moving-mesh Voronoi domains do not inflate LET fanout.
2. **Interaction decomposition:** Every ordered pair of active ranks (or `(ownerRank, patchId)` leaves in patch-forest mode) terminates in exactly one class:
   - Process-tree M2L across a compact replicated binary process tree (`<= 2 * active_ranks - 1` nodes);
   - Same-rank local dual-tree traversal;
   - Cross-rank Local Essential Tree (LET) traversal, exchanged in memory-bounded waves over cached directed graph communicators.
3. **Topology reuse:** Persistent local trees materialize all eight children of retained internal nodes with occupancy masking on hot passes, avoiding LET rebuilds when particles merely cross octants. Exact node-structure signatures (not probabilistic hashes) decide whether the process topology and LET plan are reused.
4. **Optional patch-forest mode (`enablePatchForest = true`):** Partitions each rank's particles on a global dyadic lattice (default level 7) with per-patch persistent objects, monotonic topology generations, and incremental target-patch LET subplan rebuilds.

## Runtime Environment Variables

Read once per calculator at construction and validated collectively across ranks:

| Variable | Effect |
|----------|--------|
| `RICH_FMM_TRACE` | Enable per-solve `fmm_solve_trace` timing, rebuild, and memory diagnostics |
| `RICH_FMM_GRAVITY_RESPLIT` | `0` or `1` override for `resampleGravitySplitters` |
| `RICH_FMM_STRUCTURAL_INTERVAL` | Unsigned integer override for `minSolvesBetweenStructuralChanges` |
| `RICH_FMM_DIRECT_ERROR_SAMPLES` | Number of deterministic target particles compared against a distributed direct sum |
| `RICH_FMM_DIRECT_ERROR_EVERY` | Period (in solves, `>= 1`) for repeating the direct-sum error sample |

## Threading and Regression Tests

- **VOLT OpenMP threading:** FMM passes, interactions, and redistribution run under the `rich.gravity.fmm` VOLT feature (serial or OpenMP; see [GPU and Threading](GPU-and-Threading)).
- **Regression coverage:** Registered THUNDER tests: `fmm_gravity_serial`, `fmm_gravity_mpi` (including `exercisePatchForestLifecycle`), `fmm_gravity_mpi_guard`, `fmm_gravity_mpi_redistribute`, `fmm_let_staleness`, `fmm_operator_cache`, `fmm_peer_exchange_rebuild`, `fmm_process_pair_coverage`, `fmm_quadrupole_benchmark`, `fmm_trace_smoke`, and `lane_self_gravity_fmm`. Standalone threaded benchmark/parity harness (built via `build_rich.sh`): `regression_tests/cases/gravity_threads`. See [Regression Test Catalog](Regression-Test-Catalog).

## See Also

- [Gravity](Gravity) -- Overview of all gravity solvers (Barnes-Hut, FMM, TDE, analytic)
- [MPI Parallelism](MPI-Parallelism) -- Distributed communication and load balancing
- [GPU and Threading](GPU-and-Threading) -- Configuring `rich.gravity.fmm` via `VOLT_CONFIG`
- [Individual Timesteps](Individual-Timesteps) -- Active-target gravity evaluation
