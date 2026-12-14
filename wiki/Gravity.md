# Gravity

RICH provides tree-based Barnes-Hut and Fast Multipole Method (FMM) self-gravity solvers, analytic/multipole approximations, and tidal disruption event (TDE) gravity models. All gravity implementations derive from `Acceleration3D` and couple to hydrodynamics through `ConservativeForce3D`.

## Self-Gravity Solvers

### Barnes-Hut Octree (`GravityAcceleration3D`)

Computes gravitational accelerations using a Barnes-Hut octree with optional quadrupole moments:

```cpp
#include "source/newtonian/three_dimensional/GravityAcc3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

// Arguments: opening angle theta, enable quadrupole moments, gravitational constant G
GravityAcceleration3D grav_acc(0.7, true, 1.0);
auto gravity_force = std::make_shared<ConservativeForce3D>(grav_acc, false);
```

Internally, `GravityAcceleration3D` dispatches to:
- `GravityTree<Vector3D>` (`source/3D/gravity/GravityTree.hpp`) in serial builds
- `DistributedGravityCalculator` (`source/3D/gravity/DistributedGravityCalculator.hpp`, backed by `DistributedGravityTree.hpp` and `FlatGravityTree.hpp`) in MPI builds

Both paths support individual-timestep active-target evaluation (`SupportsIndividualTargetEvaluation() == true`) and OpenMP threading via VOLT features `rich.gravity.tree` and `rich.gravity.walk`. Set `RICH_GRAVITY_STREAM_REMOTE_PAYLOAD=1` to stream remote tree payloads in `DistributedGravityCalculator`.

### Fast Multipole Method (`FastMultipoleAcceleration3D`)

An adaptive dual-tree Cartesian Taylor FMM solver offering $O(N)$ scaling in both serial (`SerialFmmGravityCalculator`) and MPI (`DistributedFmmGravityCalculator`) builds, with persistent moving-mesh topology reuse, Hilbert gravity-owner redistribution, individual-timestep target evaluation, and OpenMP threading via `rich.gravity.fmm`:

```cpp
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

FmmGravityOptions opts;
opts.expansionOrder = 4;
opts.thetaCritical = 0.5;
opts.leafCapacity = 64;

FastMultipoleAcceleration3D fmm_acc(opts, /*G=*/1.0);
auto gravity_force = std::make_shared<ConservativeForce3D>(fmm_acc, false);
```

See [FMM Gravity](FMM-Gravity) for full serial/MPI architecture, `FmmDistributedOptions`, patch-forest mode, and `RICH_FMM_*` environment variables. Note that `FastMultipoleAcceleration3D` is acceleration-only and rejects `computePotential = true` (use `SerialFmmGravityCalculator::solve` or `DistributedFmmGravityCalculator::solve` directly when gravitational potential output is needed).

### Spherical / Multipole Self-Gravity

For problems where approximate spherical or low-order multipole self-gravity is sufficient:

| Class | Header | Description |
|-------|--------|-------------|
| `MonopoleSelfGravity3D` | `source/newtonian/three_dimensional/MonopoleSelfGravity3D.hpp` | Spherically symmetric radial-shell monopole self-gravity (`MonopoleSelfGravity3D(resolution, smoothlength)`) |
| `QuadrupoleGravity3D` | `source/newtonian/three_dimensional/QuadrupoleGravity3D.hpp` | Radial-shell quadrupole expansion (`QuadrupoleGravity3D(res, smoothlength, output=false)`) |
| `MovingProfileGravity3D` | `source/newtonian/three_dimensional/MovingProfileGravity3D.hpp` | Analytic moving-profile external gravity |
| `ConstantAcceleration3D` | `source/newtonian/three_dimensional/ConservativeForce3D.hpp` | Uniform constant acceleration vector |

## Wrapping Gravity as a Source Term

Wrap any `Acceleration3D` in `ConservativeForce3D` so gravitational work is applied consistently in the momentum and energy equations:

```cpp
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"

auto gravity_force = std::make_shared<ConservativeForce3D>(grav_acc, false);
```

The second boolean argument (`mass_flux`, default `false`) selects whether mass-flux potential energy corrections are included.

### Combining Multiple Source Terms

Combine gravity with other forces (such as `DiffusionForce`) using `SeveralSources3D`:

```cpp
#include "source/newtonian/three_dimensional/SeveralSources3D.hpp"

std::vector<std::shared_ptr<SourceTerm3D>> forces;
forces.push_back(gravity_force);
forces.push_back(radiation_force);
SeveralSources3D combined(forces);
```

For pure hydrodynamics without external forces, use `ZeroForce3D`.

## TDE Gravity (`TDEGravity`)

`TDEGravity` (`source/newtonian/three_dimensional/TDE_force.hpp`) wraps any self-gravity `Acceleration3D` together with a central black-hole tidal field:

```cpp
#include "source/newtonian/three_dimensional/TDE_force.hpp"

TDEGravity tde_acc(Mbh, M_star, R_star, beta, self_gravity_acc, /*tide_on=*/true);
auto gravity_force = std::make_shared<ConservativeForce3D>(tde_acc, false);
```

| Parameter | Description |
|-----------|-------------|
| `Mbh` | Central black hole mass |
| `M`, `R`, `beta` | Stellar mass, stellar radius, and penetration factor |
| `sg` | Underlying self-gravity `Acceleration3D` (e.g., `GravityAcceleration3D` or `FastMultipoleAcceleration3D`) |
| `tide` | `true` for co-moving tidal frame during approach; `false` for lab-frame full gravity after disruption |

## OpenMP Threading (VOLT)

Self-gravity host loops are controlled at runtime via the `VOLT_CONFIG` file (see [GPU and Threading](GPU-and-Threading)). Without `VOLT_CONFIG`, VOLT's built-in default is OpenMP with `OMP_NUM_THREADS` threads (`1` when unset), whereas `submit/features/rich.json` defaults features to `serial`:

- `rich.gravity` -- parent feature for all self-gravity loops (`serial` or `openmp`)
- `rich.gravity.tree` -- tree construction, mass gathering, and summation
- `rich.gravity.walk` -- Barnes-Hut local and remote tree walks
- `rich.gravity.fmm` -- FMM passes, interactions, and redistribution

To benchmark and verify threaded Barnes-Hut vs. FMM parity, build the standalone harness `regression_tests/cases/gravity_threads` with `build_rich.sh` (not registered in `run_all.sh`).

## Example: Lane-Emden Star

See [Example: Lane-Emden Star](Example-Lane-Emden) and `regression_tests/cases/lane_self_gravity/test.cpp` (Barnes-Hut) / `regression_tests/cases/lane_self_gravity_fmm/test.cpp` (FMM) for complete self-gravitating hydrostatic equilibrium setups using the polytropic tables `data/xsi32.txt` and `data/theta32.txt`.

## Performance Notes

- Opening angle `theta` trades accuracy against speed (smaller `theta` is more accurate and slower; typical values are `0.5--1.0` for Barnes-Hut with quadrupoles, or `0.5--0.9` with `p = 3--4` for FMM).
- For large particle counts and multi-rank MPI runs, FMM (`FastMultipoleAcceleration3D`) reduces asymptotic scaling compared to Barnes-Hut and reuses persistent tree/LET plans across moving-mesh steps.
- With [Individual Timesteps](Individual-Timesteps), both `GravityAcceleration3D` and `FastMultipoleAcceleration3D` evaluate accelerations only for active target cells and reuse cached first-half kicks.

## See Also

- [FMM Gravity](FMM-Gravity) -- Detailed FMM architecture, options, and MPI scaling
- [GPU and Threading](GPU-and-Threading) -- Configuring `rich.gravity.*` OpenMP threads
- [Individual Timesteps](Individual-Timesteps) -- Kick-drift-kick integration with cached accelerations
- [Example: Lane-Emden Star](Example-Lane-Emden) -- Complete self-gravity walkthrough
