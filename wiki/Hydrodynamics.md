# Hydrodynamics

RICH solves the 3D compressible Euler equations on a moving Voronoi mesh using a second-order Godunov-type finite-volume scheme, orchestrated through `Simulation` and `HydroStep` (wrapping `HDSim3D`), with portable Serial, OpenMP, and GPU (Kokkos) execution via VOLT.

## Governing Equations

In conservative form:

```text
∂ρ/∂t + ∇·(ρv) = 0                          (mass)
∂(ρv)/∂t + ∇·(ρv⊗v + P I) = f               (momentum)
∂E/∂t + ∇·((E + P)v) = f·v + S              (energy)
```

where $\rho$ is density, $\mathbf{v}$ is velocity, $P$ is pressure, $E = \rho e + \frac{1}{2}\rho v^2$ is total energy density, $\mathbf{f}$ is external force density, and $S$ represents radiation or other energy source terms.

On a moving Voronoi cell $V(t)$ with face velocities $\mathbf{w}$:

```text
d/dt ∫_V U dV = -∮_∂V F(U, w)·n dA + ∫_V S dV
```

Subtracting the face velocity in the Riemann problem gives a Galilean-invariant Arbitrary Lagrangian-Eulerian (ALE) formulation.

## Solver Components

### Spatial Reconstruction (`SpatialReconstruction3D`)

| Class | Header | Order | Notes |
|-------|--------|-------|-------|
| `LinearGauss3D` | `source/newtonian/three_dimensional/LinearGauss3D.hpp` | 2nd | Centroid-corrected Green-Gauss gradients (`LinearGaussKernels.hpp`) with Barth-Jespersen / shock slope limiting, optional `apply_principal_limit`, `SetLimiterFaceSkip` for wedge walls, `InterpolateIndividual`, flat VOLT/Kokkos arrays (`LinearGaussArrays`, `rich.hydro.slopes`), and a zero-copy `Backend::Serial` fast path when both `slopes` and `fluxes` run serially |
| `SphericalLinearGauss3D` | `source/newtonian/three_dimensional/SphericalLinearGauss3D.hpp` | 2nd | Spherical-coordinate linear reconstruction (radial/tangential) |
| `SphericalBackgroundLinearGauss3D` | `source/newtonian/three_dimensional/SphericalBackgroundLinearGauss3D.hpp` | 2nd | Background-subtracted spherical reconstruction |
| `PCM3D` | `source/newtonian/three_dimensional/PCM3D.hpp` | 1st | Piecewise constant (no slopes) |

### Riemann Solvers (`RiemannSolver3D`)

| Class | Description |
|-------|-------------|
| `Hllc3D` | Three-wave HLLC approximate Riemann solver capturing shocks and contact discontinuities (standard default) |
| `Hllc3DEnergy` | Total-energy HLLC variant |
| `LagrangianHLLC3D` | Lagrangian-mesh HLLC variant |
| `Hllc3D_SR` | Special-relativistic HLLC solver |

### Flux Calculation (`ConditionActionFlux1`)

Dispatches face fluxes according to an ordered list of `(Condition3D*, Action3D*)` pairs (see [Boundary Conditions](Boundary-Conditions)). When paired with `LinearGauss3D` and `Hllc3D` (`RegularFlux3D` / `RigidWallFlux3D`), `ConditionActionFlux1` reads `LinearGaussArrays` directly and runs the flux kernel through VOLT (`ConditionActionFluxArrays`, feature `rich.hydro.fluxes`) on Serial, OpenMP, or GPU.

### Extensive and Cell Updaters

- **Extensive integration (`ExtensiveUpdater3D`):** `DefaultExtensiveUpdater` (`default_extensive_updater.hpp`, supporting `UpdateIndividual` and `IndividualCanonicalWriteLog`), `ConditionExtensiveUpdater3D` (`ConditionExtensiveUpdater3D.hpp`), and `LagrangianExtensiveUpdater3D`. Integrates fluxes into `Conserved3D` (mass, momentum, total energy, dual internal energy, radiation energy `Erad`/`Eg`, tracers) via `ExtensiveUpdaterKernels.hpp` with a zero-copy `Backend::Serial` fast path.
- **Primitive recovery (`CellUpdater3D`):** `DefaultCellUpdater` (`default_cell_updater.hpp`) converts `Conserved3D` back to `ComputationalCell3D` via the EOS (with dual-energy handling, optional temperature computation, minimum temperature floor, `UpdateIndividual`, and radiation coupling); `WedgeCellUpdater3D` wraps a base updater for axisymmetric wedges.
- Both updates run under VOLT feature `rich.hydro.update` (Serial, OpenMP, or GPU).

### Axisymmetric Wedge Mode (`Wedge3D`)

For 2D axisymmetric (cylindrical) flows run with the 3D solver, `source/newtonian/three_dimensional/wedge/Wedge3D.hpp` provides `WedgeGeometry3D`, `WedgeVoronoi3D`, `IsWedgeWallFace3D`, `WedgeWallFlux3D`, `WedgeGhostCriteria3D`, `WedgePointMotion3D`, `WedgeCellUpdater3D`, `WedgeCFL3D`, and `DiffusionWedgeBoundary`.

### Source Terms (`SourceTerm3D`)

| Class | Description |
|-------|-------------|
| `ZeroForce3D` | No external force |
| `ConservativeForce3D` | Wraps an `Acceleration3D` (`GravityAcceleration3D`, `FastMultipoleAcceleration3D`, `TDEGravity`, `ConstantAcceleration3D`, `QuadrupoleGravity3D`, `MonopoleSelfGravity3D`, `MovingProfileGravity3D`) |
| `DiffusionForce` | Radiation pressure gradient from grey diffusion |
| `SeveralSources3D` | Composite source applying multiple `SourceTerm3D` objects in sequence |

## Time Integration (`HydroStep` & `LagrangianHydroStep`)

`Simulation` advances hydrodynamics via `HydroStep` (`source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp`), which wraps `HDSim3D`:

| `HydroStep::StepType` | Underlying `HDSim3D` Method | Order | Notes |
|-----------------------|-----------------------------|-------|-------|
| `TIMEADVANCE` | `timeAdvance()` | 1st | Forward Euler |
| `TIMEADVANCE_2` | `timeAdvance2()` | 2nd | Predictor-corrector (recommended default; **required for Individual Timesteps**) |
| `TIMEADVANCE_1D_LAGRANGIAN` | `timeAdvanceLagrangian1D()` | 2nd | Used via `LagrangianHydroStep` with optional left/right exterior states |
| `TIMEADVANCE_3` / `_32` / `_33` | `timeAdvance3*()` | 3rd | SSP-RK3 variants |
| `TIMEADVANCE_4` | `timeAdvance4()` | 4th | SSP-RK4 |

For multi-scale problems, enable power-of-two per-cell stepping with `simulation.EnableIndividualTimeSteps(options)` (or adaptive switching with `SetAdaptiveIntegrationMode`). See [Individual Timesteps](Individual-Timesteps).

### CFL Time Step (`CourantFriedrichsLewy`)

```cpp
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"

auto tsf = std::make_shared<CourantFriedrichsLewy>(0.3, 1.0, force);
simulation.SetTimeStepFunction(tsf);
```

Combines the hydrodynamic wave-speed CFL (`hydro_cfl`, typically `0.2--0.3`) with source-term acceleration limits (`force_cfl`) and exposes `CellTimeSteps(...)` for individual-timestep bin selection and adaptive gain bounds.

## VOLT Threading and GPU Execution

Hydrodynamic phases map to VOLT features configurable at runtime via `VOLT_CONFIG` (see [GPU and Threading](GPU-and-Threading)):

- `rich.hydro.motion` (host: Serial / OpenMP) -- point & face velocities, `RoundCells3D`, point movement
- `rich.hydro.timestep` (host: Serial / OpenMP) -- `CourantFriedrichsLewy`
- `rich.hydro.slopes` (Serial / OpenMP / **GPU**) -- ghosts, `LinearGauss3D` gradients and face extrapolation
- `rich.hydro.fluxes` (Serial / OpenMP / **GPU**) -- `ConditionActionFlux1` + HLLC Riemann fluxes
- `rich.hydro.update` (Serial / OpenMP / **GPU**) -- extensive updates, averages, and cell updates
- `rich.hydro.sources` (host: Serial / OpenMP) -- source terms
- `rich.hydro.exchange` (host: Serial / OpenMP) -- MPI neighbor pack/unpack

## 1D and 2D Solvers

RICH also retains standalone 1D and 2D finite-volume drivers sharing the same solver concepts:

- **1D:** `source/newtonian/one_dimensional/hdsim.hpp` (e.g., [Example: Sod Shock Tube](Example-Sod-Shock-Tube))
- **2D:** `source/newtonian/two_dimensional/hdsim2d.hpp` (standalone 2D moving-Voronoi hydrodynamics and 2D AMR; note that regression cases such as `gresho_euler`, `gresho_lagrangian`, and `yee_vortex_64`/`128` run on 3D `HDSim3D` 1-cell-thick slabs)

## See Also

- [Code Architecture](Code-Architecture) -- Complete class hierarchy and time-step data flow
- [Mesh and Tessellation](Mesh-and-Tessellation) -- `Voronoi3D`, `RoundCells3D`, and MadVoro builders
- [Individual Timesteps](Individual-Timesteps) -- Event-driven per-cell hydro integration
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos backend selection
