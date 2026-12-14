# Boundary Conditions

RICH handles physical domain boundaries through three composable mechanisms: **ghost cell generators** (`Ghost3D`), **condition-action flux and extensive updaters**, and **tessellation-level periodic or wedge symmetry**.

## 1. Ghost Cell Generators (`source/newtonian/three_dimensional/Ghost3D.hpp`)

Passed to spatial reconstruction (`LinearGauss3D`, `PCM3D`, `SphericalLinearGauss3D`) to synthesize virtual states and gradients outside the computational box:

| Class | Behavior | Typical Use Cases |
|-------|----------|-------------------|
| `RigidWallGenerator3D` | Reflects normal velocity; preserves tangential velocity and scalars | Enclosed domains, blast waves (`sedov_3d`) |
| `FreeFlowGenerator3D` | Zero-gradient extrapolation from interior cell | Outflows, expanding envelopes |
| `ConstantPrimitiveGenerator3D(cell)` | Supplies a fixed constant `ComputationalCell3D` state | Supersonic inflows, wind tunnels, radiative shocks |
| `SeveralGhostGenerator3D(ghosts, criteria)` | Selects among multiple `Ghost3D*` generators per boundary point via `GhostCriteria3D` (e.g., `WedgeGhostCriteria3D` in `wedge/Wedge3D.hpp`) | Mixed inflow/outflow/wall/wedge boundaries |

`Ghost3D` implements both whole-mesh ghost generation (`BuildGhostCells`, threaded on host via VOLT) and face-local `GetGhostCell(tess, cells, real_index, ghost_index, time, face_index)` required by partial tessellations in [Individual Timesteps](Individual-Timesteps).

## 2. Condition-Action Fluxes (`ConditionActionFlux1`)

`ConditionActionFlux1` (`source/newtonian/three_dimensional/ConditionActionFlux1.hpp`) evaluates an ordered sequence of `(Condition3D*, Action3D*)` pairs on each face; the first matching condition computes the flux. Boundary conditions must therefore precede bulk conditions:

```cpp
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"

Hllc3D rs;
RigidWallGenerator3D ghost;
LinearGauss3D interp(eos, ghost);

std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                      const ConditionActionFlux1::Action3D*>> sequence;
sequence.push_back({new IsBoundaryFace3D(), new RigidWallFlux3D(rs)});
sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});

ConditionActionFlux1 flux(sequence, interp);
```

### Common Conditions and Actions

| Condition | Matches |
|-----------|---------|
| `IsBoundaryFace3D` | Faces on the outer domain boundary |
| `IsBulkFace3D` | Interior faces between two real cells |
| `RegularSpecialEdge3D(sticker)` | Faces where exactly one neighbor carries `sticker` |
| `BothSpecialEdge3D(sticker)` | Faces where both neighbors carry `sticker` |
| `TwoSpecialEdge3D(s1, s2)` | Faces separating cells with stickers `s1` and `s2` |

| Action | Behavior |
|--------|----------|
| `RegularFlux3D(rs)` | Standard Riemann solve between left and right states |
| `RigidWallFlux3D(rs)` | Reflective wall Riemann flux |
| `FreeFlowFlux3D(rs)` | Open / zero-gradient outflow flux |
| `ZeroFlux3D` | Zero flux across the face |
| `LagrangianFlux3D(...)` | Lagrangian-interface flux |

When `interp` is `LinearGauss3D` and face actions are `RegularFlux3D`/`RigidWallFlux3D` with `Hllc3D`, `ConditionActionFlux1` executes its portable VOLT/Kokkos kernel (`rich.hydro.fluxes`, supporting Serial, OpenMP, and GPU). Custom `Condition3D` and `Action3D` subclasses can override `ThreadSafe() const` to return `true` for OpenMP host execution.

## 3. Extensive Updater Conditions (`ConditionExtensiveUpdater3D`)

`ConditionExtensiveUpdater3D` applies optional per-cell overrides after flux integration (for example, freezing tagged boundary cells with `StickerChoose("frozen")` + `NoExtensiveUpdate3D`):

```cpp
std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                      const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
// Leave empty for standard flux integration on all cells:
ConditionExtensiveUpdater3D eu(eu_sequence);
```

## 4. Periodic Boundaries and Wedge / Planar Symmetry

- **Periodic boxes:** Configure per-axis periodicity on RICH's `Voronoi3D` adapter (`source/3D/tessellation/Voronoi3D.hpp`) before building:
  ```cpp
  tess.SetPeriodic(true, true, true);
  // Query via tess.GetPeriodic(), tess.HasPeriodic(), tess.WrapPeriodicPoint(...)
  // (delegates to SetPeriodicBoundaries / GetPeriodicBoundaries on tess.engine())
  ```
  Periodic image cells wrap seamlessly across opposing faces in both serial and MPI builds (verified by `voronoi_volume_periodic`, `voronoi_mock_mesh_periodic`, and `linear_gauss_periodic_mpi`).
- **Wedge / planar symmetry (`Wedge3D`):** `source/newtonian/three_dimensional/wedge/Wedge3D.hpp` provides `WedgeVoronoi3D` (`WedgeMesh::{Generic, InPlaneSearch, PlaneFaces, PlaneMesh}`), `WedgeGhostCriteria3D`, `IsWedgeWallFace3D`, `WedgeWallFlux3D`, `WedgePointMotion3D`, `WedgeCellUpdater3D`, `WedgeCFL3D`, and `DiffusionWedgeBoundary`, paired with `LinearGauss3D::SetLimiterFaceSkip(...)` so mirror wall faces stay on the Barth-Jespersen bound without forcing shocked cells to first order.
- **Lagrangian 1D x-boundaries:** Use `LagrangianHydroStep` (`source/newtonian/three_dimensional/simulation/steps/LagrangianHydroStep.hpp`) with optional left/right exterior states (`nullptr` = vacuum).

## 5. Radiation Boundary Conditions

- **Diffusion:** Subclass `DiffusionBoundaryCalculator` (`DiffusionSideBoundary`, `DiffusionDirichletBoundary`, `DiffusionClosedBox`, `DiffusionMovingMarshakBoundary`, `DiffusionXInflowBoundary`, `DiffusionOpenBoundary`, `DiffusionWedgeBoundary`) or `MultigroupDiffusionBoundaryCalculator`.
- **STORM Monte Carlo:** Implementations under `source/monte/boundary/` (`RigidBoundary`, `Vacuum`, `SideTemperature`, `TwoSidesTemperature`, `MovingSideTemperature`).

## 6. MPI Inter-Rank Boundaries

Inter-process boundaries in MPI builds are handled automatically by `Voronoi3D::BuildParallel` (and `BuildPartiallyParallel`) via ghost-point exchange. They are transparent to physical boundary conditions.

## See Also

- [Simulation Setup](Simulation-Setup) -- Wiring `Ghost3D` and `ConditionActionFlux1`
- [Mesh and Tessellation](Mesh-and-Tessellation) -- Periodic and wedge tessellation APIs
- [Hydrodynamics](Hydrodynamics) -- Reconstruction, fluxes, and `LagrangianHydroStep`
- [Radiation Transport](Radiation-Transport) -- Diffusion and STORM boundary conditions
