# Boundary Conditions

RICH supports multiple boundary conditions on the 3D Voronoi mesh through ghost cell generators (`Ghost3D`), the condition-action flux pattern (`ConditionActionFlux1`), periodic tessellation wrapping, axisymmetric wedge geometry, and 1D Lagrangian boundaries.

## Overview

Physical boundary conditions in 3D hydrodynamics are configured through two cooperating mechanisms:

1. **Ghost generators (`Ghost3D`)**: Construct virtual states (and gradients) outside the domain boundary for spatial reconstruction (`LinearGauss3D`).
2. **Condition-action flux (`ConditionActionFlux1`)**: Select the Riemann flux calculation for each face (boundary vs interior, or tagged special cells).

## Available Boundary Conditions

### Rigid Wall (Reflective)

Reflects the flow at the boundary: the normal velocity component is reversed while tangential components are preserved, preventing mass flow across the boundary.

```cpp
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"

RigidWallGenerator3D ghost;
LinearGauss3D interp(eos, ghost);

std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
    const ConditionActionFlux1::Action3D*>> sequence;
sequence.push_back({new IsBoundaryFace3D(), new RigidWallFlux3D(rs)});
sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});
ConditionActionFlux1 flux(sequence, interp);
```

Use cases: enclosed domains, blast wave containment, Sedov tests.

### Periodic

Periodic boundaries are configured directly on `Voronoi3D` per coordinate axis before building the mesh:

```cpp
Voronoi3D tess(ll, ur);
tess.SetPeriodic(true, true, true);  // periodic in x, y, and z
```

Any combination of axes may be periodic (e.g., `(false, true, true)` for periodic transverse boundaries in a 1D shock tube). When periodic, `Voronoi3D` creates periodic image ghosts across the wrapped box faces so flow exiting one side enters from the opposite side. Helper methods on RICH's `Voronoi3D` adapter include `GetPeriodic()`, `HasPeriodic()`, and `WrapPeriodicPoint()` (which forward to `SetPeriodicBoundaries` / `GetPeriodicBoundaries` / `HasPeriodicBoundaries` on the underlying `MadVoro::Voronoi3D<Vector3D>` accessible via `tess.engine()`).

Use cases: turbulence simulations, infinite-medium problems, Gresho vortex, 1D slabs.

### Free Flow (Outflow)

Extrapolates the interior cell state into the ghost cell without reflecting the velocity, allowing material to flow freely across the boundary:

```cpp
FreeFlowGenerator3D ghost;
LinearGauss3D interp(eos, ghost);

sequence.push_back({new IsBoundaryFace3D(), new FreeFlowFlux3D(rs)});
sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});
ConditionActionFlux1 flux(sequence, interp);
```

Use cases: expanding outflows, open-box simulations.

### Fixed Inflow / Constant Boundary State

Use `ConstantPrimitiveGenerator3D` to impose a fixed primitive state on ghost cells outside the boundary:

```cpp
ComputationalCell3D inflow_cell;
inflow_cell.density = rho_upstream;
inflow_cell.pressure = P_upstream;
inflow_cell.internal_energy = eos.dp2e(rho_upstream, P_upstream,
                                       inflow_cell.tracers, ComputationalCell3D::tracerNames);
inflow_cell.velocity = Vector3D(v_upstream, 0, 0);

ConstantPrimitiveGenerator3D inflow_ghost(inflow_cell);
```

### Mixed Boundaries (`SeveralGhostGenerator3D`)

Different faces of the domain can use different ghost generators (e.g., fixed inflow on `-x` and free flow on `+x`) by combining them with `SeveralGhostGenerator3D` and a custom `SeveralGhostGenerator3D::GhostCriteria3D`:

```cpp
class MyGhostCriteria : public SeveralGhostGenerator3D::GhostCriteria3D {
public:
    size_t GhostChoose(Tessellation3D const& tess, size_t index) const override {
        // Return index into the ghosts vector based on tess.GetMeshPoint(index)
        return (tess.GetMeshPoint(index).x < x_mid) ? 0 : 1;
    }
};

std::vector<Ghost3D*> ghosts = {&inflow_ghost, &outflow_ghost};
MyGhostCriteria criteria;
SeveralGhostGenerator3D ghost(ghosts, criteria);
```

Use cases: wind tunnels, radiative shock problems (e.g., Mach 2 shock), wedge domains.

### Axisymmetric 3D Wedge (`Wedge3D`)

For 2D axisymmetric (cylindrical) flows run with the 3D solver, `source/newtonian/three_dimensional/wedge/Wedge3D.hpp` provides a thin wedge (`XMin <= x <= XMax`, `0 <= y <= YMax`, `|z| <= y * TanAlpha`) with reflecting tilted walls and outflow outer faces:

- `WedgeGeometry3D(XMin, XMax, YMax, TanAlpha)` — geometry predicates and meridional cell width
- `WedgeVoronoi3D(geometry, WedgeMesh::PlaneMesh)` — specialized `Voronoi3D` subclass supporting `WedgeMesh::Generic`, `InPlaneSearch`, `PlaneFaces`, and `PlaneMesh` (2D Delaunay + exact extruded faces)
- `IsWedgeWallFace3D` + `WedgeWallFlux3D` — place before `IsBoundaryFace3D` in `ConditionActionFlux1`
- `WedgeGhostCriteria3D` — pairs with `SeveralGhostGenerator3D` (`0` = wall mirrors, `1` = outer faces)
- `WedgePointMotion3D`, `WedgeCellUpdater3D`, `WedgeCFL3D`, and `DiffusionWedgeBoundary` — keep generators on `z = 0`, suppress `z`-momentum growth, use meridional CFL widths, and match wall reflection in grey FLD.

### 1D Lagrangian x-Boundaries (`LagrangianHydroStep`)

For 1D moving-boundary problems where the left and/or right x-boundaries move with the fluid (against vacuum or a fixed exterior state), use `LagrangianHydroStep` (`source/newtonian/three_dimensional/simulation/steps/LagrangianHydroStep.hpp`):

```cpp
#include "source/newtonian/three_dimensional/simulation/steps/LagrangianHydroStep.hpp"

// nullptr indicates a vacuum exterior boundary
auto hydroStep = std::make_shared<LagrangianHydroStep>(sim, /* left_external */ nullptr,
                                                       /* right_external */ nullptr);
simulation.addPhysics(hydroStep);
```

## Condition-Action Flux Pattern

`ConditionActionFlux1` (`source/newtonian/three_dimensional/ConditionActionFlux1.hpp`) tests each face against `(Condition3D*, Action3D*)` pairs in order; the first matching condition computes the face flux.

### Built-in Conditions

| Condition | Matches |
|-----------|---------|
| `IsBoundaryFace3D` | Faces on the domain boundary |
| `IsBulkFace3D` | Interior faces between two real cells |
| `RegularSpecialEdge3D(sticker)` | Faces between a cell with `sticker` and one without |
| `BothSpecialEdge3D(sticker)` | Faces where both cells carry `sticker` |
| `TwoSpecialEdge3D(sticker1, sticker2)` | Faces between a `sticker1` cell and a `sticker2` cell |
| `IsWedgeWallFace3D(geometry)` | Tilted symmetry walls of a `WedgeGeometry3D` domain |

### Built-in Actions

| Action | Behavior |
|--------|----------|
| `RegularFlux3D(rs)` | Standard Riemann-solver flux |
| `RigidWallFlux3D(rs)` | Reflective rigid-wall flux |
| `FreeFlowFlux3D(rs)` | Free-flow (extrapolated) boundary flux |
| `ZeroFlux3D()` | Identically zero flux |
| `LagrangianFlux3D(rs, rs2, criteria)` | Switches between no-mass-flux and mass-flux `LagrangianHLLC3D` solvers |
| `WedgeWallFlux3D(rs)` | Tangentialized rigid-wall reflection for wedge walls |

Custom `Condition3D` and `Action3D` subclasses can override `ThreadSafe()` to return `true` when stateless so `ConditionActionFlux1` can evaluate faces concurrently under VOLT host threading (`rich.hydro.fluxes`).

## Ghost Cell Generator Interface

All ghost generators implement `Ghost3D` (`source/newtonian/three_dimensional/Ghost3D.hpp`):

- `operator()(tess, cells, time, res)` — populates a `boost::container::flat_map<size_t, ComputationalCell3D>` for all outer faces (built-in generators use `Ghost3D::BuildGhostCells` for host-threaded construction)
- `GetGhostGradient(...)` — computes boundary ghost gradients
- `GetGhostCell(tess, cells, real_index, ghost_index, time, face_index)` — face-local ghost state construction (required when partial tessellations in individual-timestep mode reuse a geometric ghost point across faces)

Built-in `Ghost3D` implementations: `RigidWallGenerator3D`, `FreeFlowGenerator3D`, `ConstantPrimitiveGenerator3D`, and `SeveralGhostGenerator3D`.

## Extensive Updater Conditions

`ConditionExtensiveUpdater3D` (`source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp`) performs a standard `DefaultExtensiveUpdater` update and then runs optional per-cell `(Condition3D*, Action3D*)` overrides:

| Built-in Class | Kind | Behavior |
|----------------|------|----------|
| `ChooseAll` | Condition | Matches every cell |
| `StickerChoose(sticker_name)` | Condition | Matches cells with the named boolean sticker set |
| `RegularExtensiveUpdate3D` | Action | Standard extensive update |
| `NoExtensiveUpdate3D` | Action | Skips / holds cell extensives unchanged (e.g. frozen boundary layers) |

```cpp
std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
    const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
ConditionExtensiveUpdater3D eu(eu_sequence);
```

## MPI Domain Boundaries

In MPI simulations, inter-process boundaries are handled automatically by `Voronoi3D::BuildParallel` (and `BuildPartiallyParallel` in individual-timestep mode). Ghost cells from neighboring MPI ranks are exchanged during tessellation, reconstruction, and flux computation; they are distinct from physical domain boundaries (`IsBoundaryFace3D` returns `false` on MPI inter-rank faces).
