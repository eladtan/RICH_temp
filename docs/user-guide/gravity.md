# Gravity

RICH provides tree-based (Barnes-Hut) and Fast Multipole Method (FMM) self-gravity solvers in both serial and MPI, as well as analytic, radial multipole, tabulated-profile, and tidal disruption event (TDE) gravity models. All gravity accelerations plug into hydrodynamics as `Acceleration3D` objects wrapped in `ConservativeForce3D`.

## Self-Gravity Solvers

### Barnes-Hut Tree (`GravityAcceleration3D`)

`GravityAcceleration3D` (`source/newtonian/three_dimensional/GravityAcc3D.hpp`) computes self-gravity using a Barnes-Hut octree with optional quadrupole moments:

```cpp
#include "source/newtonian/three_dimensional/GravityAcc3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

// Parameters: (opening angle theta, quadrupole = false, G = 1.0)
GravityAcceleration3D grav_acc(0.7, /* quadrupole */ true, /* G */ 1.0);

// Wrap as a conservative force (2nd arg: mass_flux = false)
auto gravity_force = std::make_shared<ConservativeForce3D>(grav_acc, false);
```

- **Serial builds**: builds a `GravityTree<Vector3D>` (`source/3D/gravity/GravityTree.hpp`) and evaluates accelerations in parallel on host threads.
- **MPI builds**: uses `DistributedGravityCalculator` (`source/3D/gravity/DistributedGravityCalculator.hpp`), which exchanges top-level node summaries, prunes distant ranks, compiles local and remote trees into `FlatGravityTree` arrays, and overlaps local tree walks with non-blocking sparse MPI exchanges. Set `RICH_GRAVITY_STREAM_REMOTE_PAYLOAD=1` to stream remote payloads per peer instead of buffering all peers at once.
- **Individual timesteps**: implements `SupportsIndividualTargetEvaluation()` and `EvaluateIndividualTargets(...)`, evaluating accelerations only at active cells while summing over all canonical source masses.
- **Diagnostics**: `grav_acc.getLastWalkTime()` returns the walk wall time; `RICH_RUNTIME_LOG=detailed` or `RICH_INDIVIDUAL_PERF_TRACE=1` prints `INDIVIDUAL_GRAVITY_PHASE_TIMING` breakdowns.

The underlying tree primitives `GravityTree<Vector3D>(ll, ur, theta, quadrupole = false)` (`source/3D/gravity/GravityTree.hpp`) and `DistributedGravityCalculator` (`source/3D/gravity/DistributedGravityCalculator.hpp`) can also be used directly in standalone benchmarks or custom acceleration classes.

### Fast Multipole Method (`FastMultipoleAcceleration3D`)

`FastMultipoleAcceleration3D` (`source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp`) provides an O(N) adaptive dual-tree Fast Multipole Method in **both serial and MPI builds**, with full support for individual timesteps (`EvaluateIndividualTargets`):

```cpp
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

FmmGravityOptions options;
options.expansionOrder = 4;    // Taylor order p (up to FMM_MAX_ORDER = 8)
options.thetaCritical = 0.5;   // MAC opening parameter
options.leafCapacity = 64;     // target particles per leaf
options.computePotential = false;

#ifdef RICH_MPI
FmmDistributedOptions dist_options;
dist_options.spatiallyRedistributeForGravity = true;
dist_options.useHilbertGravityRedistribution = true;
FastMultipoleAcceleration3D acceleration(options, dist_options, /* G */ 1.0);
#else
FastMultipoleAcceleration3D acceleration(options, /* G */ 1.0);
#endif

ConservativeForce3D force(acceleration, false);
```

#### Core FMM Options (`FmmGravityOptions`, `source/3D/gravity/fmm/FmmConfig.hpp`)

| Field | Default | Description |
|-------|---------|-------------|
| `expansionOrder` | `4` | Multipole/Taylor truncation order `p` (`<= FMM_MAX_ORDER = 8`) |
| `thetaCritical` | `0.5` | Multipole acceptance criterion; smaller values accept fewer far-field pairs and approach direct sum |
| `leafCapacity` | `64` | Target leaf capacity |
| `maxDepth` | `21` | Maximum octree depth (`FMM_MAX_TREE_DEPTH`) |
| `maxLeafHalfSize` | `0.0` | Optional physical half-size cap for non-empty leaves (`0` disables) |
| `computePotential` | `false` | Also evaluate gravitational potential (rejected by `FastMultipoleAcceleration3D`; supported only via direct `SerialFmmGravityCalculator::solve` / `DistributedFmmGravityCalculator::solve`) |
| `validateFinite` | `true` | Validate finite accelerations/potentials |
| `persistentRadiusSlackFactor` | `1.05` | Conservative radius envelope for persistent moving-mesh trees (`1.0` disables) |
| `maxOperatorCacheBytes` | `64 MiB` | Memory cap for persistent canonical M2L operator cache |

#### MPI FMM Options (`FmmDistributedOptions`, `source/3D/gravity/fmm/mpi/FmmDistributedOptions.hpp`)

In MPI builds, `DistributedFmmGravityCalculator` defaults to a persistent one-tree-per-rank solver with Hilbert spatial redistribution and bounded Local Essential Tree (LET) waves:

| Field | Default | Description |
|-------|---------|-------------|
| `spatiallyRedistributeForGravity` | `true` | Temporarily repartition sources onto spatially compact gravity domains and scatter accelerations back to hydro owners |
| `useHilbertGravityRedistribution` | `true` | Use Hilbert intervals (instead of Morton) for temporary gravity ownership |
| `resampleGravitySplitters` | `true` | Resample gravity splitters when the domain changes or straggler imbalance grows (`RICH_FMM_GRAVITY_RESPLIT=0\|1`) |
| `persistentLocalTreeTopology` | `true` | Retain local tree topology and LET plans across moving-mesh steps |
| `minSolvesBetweenStructuralChanges` | `32` | Batch capacity-driven leaf splits/merges across solves (`RICH_FMM_STRUCTURAL_INTERVAL`) |
| `enableLeafM2P` | `true` | Evaluate remote multipoles directly on inadmissible leaf targets to avoid P2P transfers |
| `compactLetParticlePayload` / `quantizedLetParticlePayload` | `true` / `true` | Leaf-relative compact/16-bit-quantized wire encoding for near-field LET particles (force math stays in `double`) |
| `maxLetWaveBytes` / `maxRemoteBytes` | `256 MiB` / `2 GiB` | Per-rank LET exchange wave cap and total remote storage budget |
| `shareLetPayloadsWithinNode` | `false` | Deduplicate remote LET payloads per compute node via MPI-3 shared-memory windows (`letPayloadHandlersPerNode = 24`) |
| `enablePatchForest` | `false` | Opt-in multi-patch forest solver (`minimumPatchLevel`, `maximumPatchLevel`, `targetParticlesPerPatch`) |
| `emitSolveTrace` | `true` | Emit `fmm_solve_trace` diagnostics (also controlled by `RICH_FMM_TRACE`) |
| `directErrorSampleCount` | `0` | Stratified distributed direct-sum error validation (`RICH_FMM_DIRECT_ERROR_SAMPLES`, `RICH_FMM_DIRECT_ERROR_EVERY`) |

Phase timings and interaction counters are exposed via `acceleration.getLastStats()`. For algorithmic details, see [FMM Gravity](../architecture/fmm-gravity.md), [MPI FMM Gravity](../architecture/mpi-fmm-gravity.md), and [MPI FMM Patch Forest](../architecture/mpi-fmm-patch-forest.md).

## Gravity as a Source Term (`ConservativeForce3D`)

Wrap any `Acceleration3D` implementation in `ConservativeForce3D` (`source/newtonian/three_dimensional/ConservativeForce3D.hpp`):

```cpp
ConservativeForce3D force(grav_acc, /* mass_flux */ false);
```

- `ConservativeForce3D` applies the gravitational momentum kick and work term in the energy equation.
- The second argument `mass_flux` (default `false`) selects whether to include the face mass-flux gravitational work coupling (Arepo Eq. 94 when `true`, Eq. 82 when `false`).
- In individual-timestep mode, `ConservativeForce3D` implements kick-drift-kick integration with cached accelerations and skips interval-start mesh builds when cached half-kicks are available.

## Other Gravity Models

### Constant Acceleration

```cpp
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

ConstantAcceleration3D acc(Vector3D(0, 0, -9.81));
ConservativeForce3D force(acc);
```

Supports both global and individual timesteps.

### Radial Monopole and Quadrupole Self-Gravity

For nearly spherical systems, 1D radial-shell expansions avoid full 3D tree walks:

```cpp
#include "source/newtonian/three_dimensional/MonopoleSelfGravity3D.hpp"
#include "source/newtonian/three_dimensional/QuadrupoleGravity3D.hpp"

MonopoleSelfGravity3D mono(resolution, smoothlength);
QuadrupoleGravity3D quad(resolution, smoothlength, /* output */ false);
```

### Tabulated Moving-Profile Gravity (`MovingProfileGravity3D`)

Applies `-G M(<r) / r^2` from a tabulated enclosed-mass profile centered on a point that stays at `Centre0` until `StartTime` and then moves with constant `Velocity` (`source/newtonian/three_dimensional/MovingProfileGravity3D.hpp`):

```cpp
#include "source/newtonian/three_dimensional/MovingProfileGravity3D.hpp"

MovingProfileGravity3D acc(r_table, m_table, G, /* ZeroZ */ false);
acc.SetPath(centre0, velocity, start_time);
```

Setting `ZeroZ = true` drops the `z` acceleration component for axisymmetric wedge simulations.

### TDE Gravity (`TDEGravity`)

`TDEGravity` (`source/newtonian/three_dimensional/TDE_force.hpp`) combines a self-gravity `Acceleration3D` with the Paczynski-Wiita pseudo-Newtonian potential of a central black hole:

```text
Phi(r) = -M_BH / (r - Rg),    Rg = 4.21 * M_BH / 1e6
```

```cpp
#include "source/newtonian/three_dimensional/TDE_force.hpp"

TDEGravity acc(Mbh, M, R, beta, self_gravity, /* tide_on */ true);
auto gravity_force = std::make_shared<ConservativeForce3D>(acc, false);
```

Behavior:

1. Evaluates `self_gravity` on all cells.
2. When `tide_on == true`, integrates the center-of-mass orbit using Boost's adaptive Runge-Kutta-Cash-Karp 5(4) ODE stepper and adds the tidal difference between cell and center-of-mass Paczynski-Wiita accelerations (co-moving frame). When `tide_on == false`, applies full black-hole + self-gravity in the lab frame.
3. Softens black-hole gravity inside `smooth = 60` (code units) and floors cell radius at `10.0`.
4. Zeroes acceleration on ambient / very low-density cells (`density < mindensity` or `tracers[1] < 0.1`).

## Combining Sources and Zero Gravity

Combine multiple `SourceTerm3D` instances with `SeveralSources3D` (`source/newtonian/three_dimensional/SeveralSources3D.hpp`), or disable external forces with `ZeroForce3D`:

```cpp
#include "source/newtonian/three_dimensional/SeveralSources3D.hpp"

std::vector<std::shared_ptr<SourceTerm3D>> forces;
forces.push_back(gravity_force);
// forces.push_back(other_source);
SeveralSources3D combined(forces);

// Or, for runs without external forces:
ZeroForce3D no_force;
```

## CPU Threading (`VOLT_CONFIG`)

Self-gravity kernels are host-threaded through VOLT (`VOLT::HostParallelFor`; host-only, no GPU device backend). Without `VOLT_CONFIG`, VOLT's built-in runtime default is `openmp` using `OMP_NUM_THREADS` threads (or `1` thread when `OMP_NUM_THREADS` is unset, and `serial` if built without OpenMP), whereas the `rich-submit` manifest (`submit/features/rich.json`) defaults `rich.gravity` to `serial`. To configure gravity threading explicitly, point `VOLT_CONFIG` at a configuration file containing 4-column whitespace-separated lines (`feature backend threads gpus`):

| VOLT Feature | Scope |
|--------------|-------|
| `rich.gravity` | Parent feature controlling all gravity subfeatures below |
| `rich.gravity.tree` | Point/mass gathering, `GravityTree` construction, clearing, and mass summation |
| `rich.gravity.walk` | Local and remote Barnes-Hut tree walks (`GravityAcceleration3D`, `DistributedGravityCalculator`) |
| `rich.gravity.fmm` | FMM passes, interactions, and redistribution (`FastMultipoleAcceleration3D`, `source/3D/gravity/fmm/`) |

For example:

```bash
cat > volt.conf <<'EOF'
rich.gravity openmp 8 0
EOF
VOLT_CONFIG=./volt.conf mpirun -np 4 ./rich
```

The standalone `gravity_threads` benchmark and validation harness (`regression_tests/cases/gravity_threads/test.cpp`, built directly with an MPI configuration via `./build_rich.sh gnuReleaseMPI --test_name=regression_tests/cases/gravity_threads` and not registered in `run_all.sh`) exercises threaded Barnes-Hut (`GRAVITY_SOLVER=quad`) and FMM (`GRAVITY_SOLVER=fmm`) solves.

## Example: Lane-Emden Star

The Lane-Emden regression test (`regression_tests/cases/lane_self_gravity/test.cpp`) and [Lane-Emden Star](../examples/lane-emden.md) demonstrate self-gravity for a polytropic star in hydrostatic equilibrium:

1. Initial conditions from Lane-Emden tables (`data/xsi32.txt`, `data/theta32.txt`)
2. `GravityAcceleration3D(0.7, true, gravity_strength)` (or `FastMultipoleAcceleration3D` in `lane_self_gravity_fmm`)
3. `ConservativeForce3D` wrapping the acceleration object

## Performance Notes

- In Barnes-Hut (`GravityAcceleration3D`), smaller opening angles `theta` improve accuracy at higher walk cost; enabling `quadrupole = true` improves accuracy for a given `theta`.
- For large particle counts (`>= 10^5`--`10^7` cells) and high MPI rank counts, `FastMultipoleAcceleration3D` scales as O(N) and amortizes tree/LET construction across steps via persistent topology and Hilbert redistribution.
- Using VOLT OpenMP threads (e.g., `rich.gravity openmp N 0` in the `VOLT_CONFIG` file) reduces MPI rank count per node and cuts LET/tree exchange overhead.
