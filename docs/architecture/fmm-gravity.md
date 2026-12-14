# Fast Multipole Method (FMM) Self-Gravity

RICH provides an adaptive dual-tree Fast Multipole Method (FMM) self-gravity backend alongside the Barnes–Hut tree solver (`GravityAcceleration3D`). The public entry points are:

- `SerialFmmGravityCalculator` in `source/3D/gravity/fmm/SerialFmmGravityCalculator.hpp`
- `DistributedFmmGravityCalculator` in `source/3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp` (MPI builds; see [MPI FMM Gravity](mpi-fmm-gravity.md))
- `FastMultipoleAcceleration3D` in `source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp` (hydrodynamics `Acceleration3D` adapter for `ConservativeForce3D`, supporting both serial and `RICH_MPI` builds as well as Individual Time Steps)

## Algorithm Overview

The solver implements an adaptive dual-tree FMM:

- **Upward pass (`FmmPasses::upward`)**: Leaf P2M and internal M2M form source multipole expansions bottom-up by tree level.
- **Interaction pass (`FmmDualTreeTraversal`)**: Admissible source/target node pairs accumulate via M2L; non-admissible leaf pairs use the exact P2P kernel. Separate target and source trees are accepted so distributed orchestration can reuse the same traversal without reinterpreting remote multipoles as particles.
- **Downward pass (`FmmPasses::downward`)**: Parent local expansions propagate through L2L top-down by tree level, and leaf L2P evaluates the potential and analytic gradient.

## Mathematical and API Conventions

- **Kernel sum**: `u(x) = sum_j m_j / |x - x_j|`.
- **Unscaled acceleration**: `grad u = -sum_j m_j (x - x_j) / |x - x_j|^3`.
- **Gravitational constant**: `FastMultipoleAcceleration3D` multiplies the returned unscaled acceleration by `G` exactly once.
- **No softening**: Distinct particles at identical coordinates throw `UniversalError`.
- **Owned cells only**: `FastMultipoleAcceleration3D` extracts only owned physical cells through `tess.GetPointNo()`, using `tess.GetCellCM(i)` and `cells[i].density * tess.GetVolume(i)`.
- **Acceleration-only adapter**: `FastMultipoleAcceleration3D` rejects `FmmGravityOptions::computePotential = true`. Callers needing the positive `1/r` kernel potential should call `SerialFmmGravityCalculator::solve` or `DistributedFmmGravityCalculator::solve` directly and supply a `positiveKernelPotential` output vector. When calling those calculators directly, `computePotential` must match whether a potential output pointer is supplied.

## Expansion Basis and Operator Cache

The production expansion basis (`FmmTaylorExpansion`) is a complete symmetric Cartesian Taylor basis through total degree `p` (up to `FMM_MAX_ORDER = 8`). Multipoles store `sum(m s^alpha / alpha!)`; local coefficients multiply ordinary target monomials. M2L uses Cartesian derivatives of `1/r`, truncated at total degree `p`. This convention makes P2M, M2M, M2L, L2L, and the analytic L2P gradient independently testable.

`FmmM2LOperatorCache` caches M2L translation operators by scale-free canonical direction keys up to `FmmGravityOptions::maxOperatorCacheBytes` (default `64 MiB`) so repeated octree offsets reuse derivatives and coefficient layouts; misses beyond the budget compute in reusable scratch storage. The compact real solid-harmonic utility (`LaplaceSolidHarmonics`) uses `C_n^m = r^n P_n^m(cos(theta)) exp(i m phi)` without the Condon–Shortley phase and stores `m = 0`, followed by real/imaginary parts for positive `m`.

## Configuration (`FmmGravityOptions`)

Defined in `source/3D/gravity/fmm/FmmConfig.hpp`:

| Option | Default | Description |
|--------|---------|-------------|
| `expansionOrder` | `4` | Cartesian Taylor degree `p` (`<= FMM_MAX_ORDER = 8`) |
| `thetaCritical` | `0.5` | Multipole acceptance parameter |
| `leafCapacity` | `64` | Maximum particles per leaf before splitting |
| `maxDepth` | `21` (`FMM_MAX_TREE_DEPTH`) | Maximum octree depth |
| `maxLeafHalfSize` | `0.0` | Optional physical half-size cap for non-empty leaves (`0` disables) |
| `computePotential` | `false` | Compute positive `1/r` kernel potential (rejected by `FastMultipoleAcceleration3D`) |
| `validateFinite` | `true` | Validate finite inputs and outputs |
| `persistentRadiusSlackFactor` | `1.05` | Conservative radius headroom for persistent moving-mesh trees (`1.0` disables) |
| `maxOperatorCacheBytes` | `64 MiB` | Persistent M2L operator cache memory cap |

## Tree Structure and Admissibility

`FmmTree` (`source/3D/gravity/fmm/FmmTree.hpp`) is a flat octree using RICH's octant bit order (`x`, `y`, `z` as bits 2, 1, 0), deterministic child masks, checked particle ranges, spatial keys, and explicit pre/post orders. It continues same-octant subdivision until capacity, depth, or floating-point resolution stops it, validating domain containment and all narrowing/storage bounds.

Admissibility requires non-overlapping cubes and:

```
(target.radius + source.radius) / separation <= thetaCritical
```

Otherwise the larger-radius nonterminal node is split, with target-side tie breaking. Diagnostics (`FmmSolveStats` in `source/3D/gravity/fmm/FmmDiagnostics.hpp`) report real M2L/P2P counts, upward/interaction/downward timings from a monotonic clock, root mass from the root monopole, retained solver memory (`bytesOwned`), leaf occupancy, operator-cache hit/miss/bypass counts, and rejection reasons.

## VOLT Host Threading and Individual Time Steps

- **VOLT Threading (`rich.gravity.fmm`)**: Upward P2M/M2M and downward L2L/L2P level loops (`FmmPasses.cpp`), target-grouped M2L/P2P execution (`FmmTargetGroups.hpp`), MPI redistribution key/sort/unpack loops (`DistributedFmmGravityCalculator.cpp`), and `FastMultipoleAcceleration3D` extraction/scaling all run via `VOLT::HostParallelFor("rich.gravity.fmm", ...)` on `Serial` or `OpenMP` host threads.
- **Individual Time Steps**: `FastMultipoleAcceleration3D` overrides `SupportsIndividualTargetEvaluation()` (`true`) and `EvaluateIndividualTargets(...)`, matching active target positions to canonical source centroids via a reusable open-addressing hash table and (in MPI builds) passing a per-source `targetMask` to prune non-target subtrees and leaves.

## Regression and Benchmark Coverage

- `fmm_gravity_serial`: verifies serial FMM accuracy, potential calculation, error handling, and diagnostics against `DirectGravityReference`.
- `fmm_operator_cache`: validates M2L operator cache keys, reuse, and memory-budget bypass behavior.
- `fmm_quadrupole_benchmark`: compares complete serial FMM and production quadrupole-tree (`GravityTree`) build+walk time at 256, 512, 1024, 2048, and 16384 particles (both using `theta = 0.5`; FMM using `p = 4` and `leafCapacity = 32`). Timings are medians of five post-warm-up measurements with alternating method order; accuracy is measured against the same long-double direct sum with a cancellation-safe force-scale denominator. At 16384 particles, FMM runtime must be within 25% of the quadrupole tree, its growth from 2048 particles must be smaller, and its scaled error must not exceed 1.25× the quadrupole-tree error.
- `gravity_threads` (`regression_tests/cases/gravity_threads/`, standalone harness built via `build_rich.sh`): checks thread-independence of host-threaded gravity calculations under VOLT.

For distributed MPI execution, persistent topology reuse, LET exchanges, and gravity-owner redistribution, see [MPI FMM Gravity](mpi-fmm-gravity.md) and [MPI FMM Patch Forest](mpi-fmm-patch-forest.md).
