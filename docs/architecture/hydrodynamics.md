# Hydrodynamics

RICH solves the compressible Euler equations on a moving 3D Voronoi (or static Cartesian) mesh using a Godunov-type Arbitrary Lagrangian–Eulerian (ALE) finite-volume scheme.

## Governing Equations

The Euler equations in conservative form:

```
∂ρ/∂t + ∇·(ρv) = 0                          (mass)
∂(ρv)/∂t + ∇·(ρv⊗v + PI) = f                (momentum)
∂E/∂t + ∇·((E + P)v) = f·v + S              (energy)
```

where `ρ` is mass density, `v` is fluid velocity, `P` is pressure, `E = ρe + ½ρ|v|²` is total energy density, `f` is external body force density, and `S` includes radiation energy source terms. Passive scalars (`tracers`) and radiation energy (`Erad` / multigroup `Eg`) are advected alongside the hydrodynamic variables.

## Finite-Volume ALE Formulation

On a moving mesh, integrating the conservation laws over a moving control volume `V(t)` gives:

```
d/dt ∫_V(t) U dV = -∮_∂V(t) (F(U) - U ⊗ w_f)·n dA + ∫_V(t) S dV
```

where `U` is the vector of conserved densities, `F(U)` is the Euler flux tensor, `n` is the outward face unit normal, and `w_f` is the face velocity computed from the two adjacent mesh-generator velocities (`Tessellation3D::CalcFaceVelocity`). The Riemann problem at each face is solved in the frame moving at `w_f`.

## Riemann Solver: HLLC

The HLLC (Harten–Lax–van Leer–Contact) approximate Riemann solver computes the inter-cell flux at each face:

```cpp
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
Hllc3D rs;
```

HLLC resolves three waves: left and right acoustic waves plus the contact discontinuity, capturing both shocks and contact surfaces accurately. Other `RiemannSolver3D` implementations include:

- `Hllc3DEnergy` (`Hllc3D_energy.hpp`) — energy-focused HLLC variant
- `LagrangianHLLC3D` (`source/newtonian/common/LagrangianHLLC3D.hpp`) — Lagrangian-interface HLLC solver used by `LagrangianFlux3D`

The core HLLC arithmetic is also factored into `HllcKernels.hpp` so `ConditionActionFlux1` can execute HLLC fluxes directly on flat VOLT arrays across `Serial`, `OpenMP`, and `Device` (GPU) backends.

## Spatial Reconstruction: `LinearGauss3D`

Second-order spatial accuracy is achieved via piecewise-linear reconstruction using a **centroid-corrected Green–Gauss gradient** (`source/newtonian/three_dimensional/LinearGauss3D.hpp`, kernels in `LinearGaussKernels.hpp`):

```cpp
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"

RigidWallGenerator3D ghost;
LinearGauss3D interp(eos, ghost);
```

Constructor signature:

```cpp
LinearGauss3D(EquationOfState const& eos, Ghost3D const& ghost,
              bool slf = true, double delta_v = 0.2, double theta = 0.5,
              double delta_P = 0.7, bool SR = false,
              const vector<string>& calc_tracers = {},
              const string& skip_key = {}, bool pressure_calc = true,
              bool apply_principal_limit = false);
```

The reconstruction pipeline:
1. Populates boundary ghost states via `Ghost3D` (e.g., `RigidWallGenerator3D`, `FreeFlowGenerator3D`, `ConstantPrimitiveGenerator3D`, `SeveralGhostGenerator3D`).
2. Computes each cell's Green–Gauss gradient relative to the cell center of mass by inverting the 3×3 centroid-offset correction matrix.
3. Applies slope limiting (Barth–Jespersen monotonicity bounds, shock-based diffusive blending controlled by `delta_v` / `theta` / `delta_P`, and optional principal-frame velocity limiting) to prevent oscillations near discontinuities. `SetLimiterFaceSkip(...)` allows wedge runs to keep wall faces on the Barth–Jespersen bound alone.
4. Extrapolates primitive states from cell centroids to face centers (and optionally recalculates pressure from the EOS).

### VOLT Execution and `Backend::Serial` Fast Path

`LinearGauss3D` stores flat SoA buffers in `LinearGaussArrays` (`GetArrays()`) and runs under the `rich.hydro.slopes` VOLT feature on `Serial`, `OpenMP`, or `Device` (GPU). When both `rich.hydro.slopes` and `rich.hydro.fluxes` resolve to `VOLT::Backend::Serial`, a zero-copy L1-resident fast path runs `gauss::CellSlope` directly without allocating or populating the flat stage arrays while staying bit-exact with the host `VOLT::Stage` path.

Other `SpatialReconstruction3D` implementations include `PCM3D` (first-order piecewise constant), `SphericalLinearGauss3D`, and `SphericalBackgroundLinearGauss3D`.

## Flux Calculator: `ConditionActionFlux1`

`ConditionActionFlux1` (`source/newtonian/three_dimensional/ConditionActionFlux1.hpp`) dispatches face flux calculations based on an ordered list of `(Condition3D*, Action3D*)` pairs. It takes ownership of the dynamically allocated condition and action pointers and deletes them on destruction:

```cpp
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"

std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                      const ConditionActionFlux1::Action3D*>> sequence;
sequence.push_back({new IsBoundaryFace3D(), new RigidWallFlux3D(rs)});
sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});

ConditionActionFlux1 flux(sequence, interp);
```

Built-in conditions: `IsBoundaryFace3D`, `IsBulkFace3D`, `RegularSpecialEdge3D`, `BothSpecialEdge3D`, `TwoSpecialEdge3D`, and (in `wedge/Wedge3D.hpp`) `IsWedgeWallFace3D`.
Built-in actions: `RegularFlux3D`, `RigidWallFlux3D`, `FreeFlowFlux3D`, `ZeroFlux3D`, `LagrangianFlux3D`, and `WedgeWallFlux3D`.

### Fast Kernel Path and Thread Safety

- When the reconstruction is `LinearGauss3D` and faces use `RegularFlux3D` or `RigidWallFlux3D` with `Hllc3D`, `ConditionActionFlux1::KernelFluxes` evaluates fluxes directly in `VOLT::Stage("rich.hydro.fluxes")` (supporting `Serial`, `OpenMP`, and `Device` GPU) using `LinearGauss3D::GetArrays()` and `HllcKernels.hpp`.
- Custom `Condition3D` and `Action3D` subclasses can override `ThreadSafe()` (default `false`) to allow concurrent execution across faces via `VOLT::HostParallelFor("rich.hydro.fluxes", ...)`; actions with per-face scratch can also override `Reset(size_t faces)`.

## Time Integration and `HydroStep`

`HDSim3D` (`source/newtonian/three_dimensional/hdsim_3d.hpp`) implements multiple global time-advance schemes, exposed to `Simulation` through `HydroStep::StepType` (`source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp`) and `LagrangianHydroStep` (`LagrangianHydroStep.hpp`):

| `HDSim3D` Method | `HydroStep::StepType` | Order | Description |
|------------------|-----------------------|-------|-------------|
| `timeAdvance()` | `HydroStep::TIMEADVANCE` | 1st | Forward Euler |
| `timeAdvance2()` | `HydroStep::TIMEADVANCE_2` | 2nd | Predictor-corrector (standard production scheme; supports Individual Time Steps) |
| `timeAdvanceLagrangian1D(...)` | `HydroStep::TIMEADVANCE_1D_LAGRANGIAN` | 2nd | Second-order advance with Lagrangian x-boundaries via `LagrangianHydroStep(sim, left_ext, right_ext)` |
| `timeAdvance3()` | `HydroStep::TIMEADVANCE_3` | 3rd | Three-stage third-order advance |
| `timeAdvance32()` | `HydroStep::TIMEADVANCE_32` | 3rd | Third-order variant |
| `timeAdvance33()` | `HydroStep::TIMEADVANCE_33` | 3rd | Third-order variant |
| `timeAdvance4()` | `HydroStep::TIMEADVANCE_4` | 4th | Four-stage fourth-order advance |

In each predictor-corrector stage:
1. Mesh point velocities are computed and regularized (`PointMotion3D::operator()` and `ApplyFix`).
2. Mesh generators advance and the tessellation is rebuilt (with MPI migration if enabled).
3. Ghost primitives are exchanged and face states are reconstructed (`SpatialReconstruction3D`).
4. Face fluxes are computed (`FluxCalculator3D`).
5. Conserved quantities are updated from fluxes (`ExtensiveUpdater3D`) and source terms (`SourceTerm3D`).
6. Primitive variables are recovered from conserved variables (`CellUpdater3D`).

### Individual Time Steps (ITS)

When `Simulation::EnableIndividualTimeSteps(...)` is active and `HydroStep` uses `TIMEADVANCE_2`, `HDSim3D::timeAdvanceIndividual(const IndividualStepContext&)` advances only active cells and their interaction neighborhood on a power-of-two tick hierarchy, using partial mesh builds (`ActiveMeshView`), flux-consistent updates to passive neighbor cells, and conserved-change wake detection. See [Individual Time Steps](../user-guide/individual-timesteps.md) for the full scheduler, closure, and adaptive-mode architecture.

## CFL Time Step

`CourantFriedrichsLewy` (`source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp`) enforces both acoustic/advective CFL and external-source stability limits (threaded via `rich.hydro.timestep`):

```cpp
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"

double hydro_cfl = 0.3;   // Hydrodynamic CFL number
double force_cfl = 1.0;   // Source-term CFL number
auto tsf = std::make_shared<CourantFriedrichsLewy>(hydro_cfl, force_cfl, force);
```

Full constructor signature:

```cpp
explicit CourantFriedrichsLewy(double cfl, double SourceCFL,
                               SourceTerm3D const& source,
                               std::vector<std::string> no_calc = {},
                               bool debug = false);
```

The global timestep is bounded by:

```
dt = min( cfl * min_i( R_i / (c_{s,i} + |v_i - w_i|) ),
          SourceCFL * source.SuggestInverseTimeStep(...)^{-1} )
```

where `R_i` is the effective cell width (`tess.GetWidth(i)`), `c_{s,i}` is the local sound speed, and `v_i - w_i` is the gas velocity relative to mesh motion. `CourantFriedrichsLewy` also provides `CellTimeSteps(...)` and `SuggestIndividualTimeSteps(...)` for per-cell limits used by Individual Time Steps and the adaptive mode controller. Additional `TimeStepFunction3D` implementations are `WedgeCFL3D`, `CFL1D`, and `ManualTimeStep`.

## Extensive Updater

Flux integration into conserved variables (`Conserved3D`) is handled by `ExtensiveUpdater3D`:

- **`DefaultExtensiveUpdater`** (`source/newtonian/three_dimensional/default_extensive_updater.hpp`): standard finite-volume flux accumulation over all cell faces, plus `UpdateIndividual(...)` and `IndividualCanonicalWriteLog` support for Individual Time Steps.
- **`ConditionExtensiveUpdater3D`** (`source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp`): runs `DefaultExtensiveUpdater` first, then applies custom `(Condition3D*, Action3D*)` overrides (such as `ChooseAll`, `StickerChoose`, `RegularExtensiveUpdate3D`, `NoExtensiveUpdate3D`):

```cpp
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"

std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                      const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
ConditionExtensiveUpdater3D eu(eu_sequence);
```

- **`LagrangianExtensiveUpdater3D`** (`LagrangianExtensiveUpdater3D.hpp`): extensive updater paired with `LagrangianFlux3D`.

The flux-integration loops are factored into `ExtensiveUpdaterKernels.hpp` and run under the `rich.hydro.update` VOLT feature (`Serial`, `OpenMP`, or `Device` GPU), with a zero-copy `Backend::Serial` fast path.

## Cell Update

After conserved variables are updated, `DefaultCellUpdater` (`source/newtonian/three_dimensional/default_cell_updater.hpp`) converts `Conserved3D` back to `ComputationalCell3D`:

```cpp
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"

DefaultCellUpdater cu;
// Full constructor:
// DefaultCellUpdater(bool SR = false, double G = 0,
//                    bool includes_temperature = false,
//                    double min_temperature = 0,
//                    const RadiationDriver* diffusion = nullptr);
```

`DefaultCellUpdater` divides extensive quantities by the new cell volume, recovers thermal energy (falling back to the tracked internal-energy / entropy switch for cold supersonic flows where kinetic energy dominates total energy), queries the `EquationOfState` for pressure (and temperature when `includes_temperature` is enabled), and supports `UpdateIndividual(...)` for active-subset updates. For axisymmetric wedges, `WedgeCellUpdater3D` wraps a base `CellUpdater3D` and removes round-off `z`-momentum into internal energy.

## Source Terms

External forces (gravity, radiation pressure) implement `SourceTerm3D` (`source/newtonian/three_dimensional/SourceTerm3D.hpp`):

| Class | Header | Description |
|-------|--------|-------------|
| `ZeroForce3D` | `SourceTerm3D.hpp` | No external force |
| `ConservativeForce3D` | `ConservativeForce3D.hpp` | Energy-consistent wrapper around any `Acceleration3D` (e.g., `GravityAcceleration3D`, `FastMultipoleAcceleration3D`, `MonopoleSelfGravity3D`, `QuadrupoleGravity3D`, `TDEGravity`) |
| `DiffusionForce` | `source/Radiation/DiffusionForce.hpp` | Radiation pressure gradient force |
| `SeveralSources3D` | `SeveralSources3D.hpp` | Combines multiple `SourceTerm3D` instances |

Source-term loops execute under the `rich.hydro.sources` VOLT host feature (`Serial` or `OpenMP`).

## Axisymmetric Wedge Mode (`Wedge3D`)

For 2D axisymmetric (cylindrical) flows run with the 3D solver, `source/newtonian/three_dimensional/wedge/Wedge3D.hpp` provides a complete set of wedge-aware adapters around a thin domain `XMin <= x <= XMax`, `0 <= y <= YMax`, `|z| <= y * tan(alpha)` with generators on `z = 0`:

- `WedgeGeometry3D` & `WedgeVoronoi3D` (meridional 2D width and MadVoro plane-mesh/plane-faces support)
- `IsWedgeWallFace3D` & `WedgeWallFlux3D` (exact reflecting hoop-pressure wall flux)
- `WedgeGhostCriteria3D`, `WedgePointMotion3D`, `WedgeCellUpdater3D`, `WedgeCFL3D`, and `DiffusionWedgeBoundary`

## VOLT Execution Features in Hydrodynamics

Each hydrodynamic phase maps to a subfeature under `rich.hydro` (configured via `VOLT_CONFIG` or `VOLT::SetExecution`):

| Feature | Operations | Backends |
|---------|------------|----------|
| `rich.hydro.motion` | Point/face velocities, `RoundCells3D`, point updates | `serial`, `openmp` |
| `rich.hydro.timestep` | Per-cell CFL evaluation (`CourantFriedrichsLewy`) | `serial`, `openmp` |
| `rich.hydro.slopes` | `Ghost3D`, `LinearGauss3D` gradients and face states, EOS calls | `serial`, `openmp`, `gpu` |
| `rich.hydro.fluxes` | `ConditionActionFlux1` and `HllcKernels` face fluxes | `serial`, `openmp`, `gpu` |
| `rich.hydro.update` | `DefaultExtensiveUpdater` / `ConditionExtensiveUpdater3D`, cell updates | `serial`, `openmp`, `gpu` |
| `rich.hydro.sources` | `ConservativeForce3D` and source-term loops | `serial`, `openmp` |
| `rich.hydro.exchange` | Parallel MPI pack/unpack per neighbor rank (`mpi_commands_3d.hpp`) | `serial`, `openmp` |

## 1D and 2D Support

RICH also includes standalone 1D and 2D Newtonian hydrodynamics solvers:

- **1D**: `source/newtonian/one_dimensional/hdsim.hpp` (`hdsim1D`, with 1D `PLM1D`, `EOSConsistent`, `Hllc`, `Eulerian1D`, `RigidWall1D` — used for the [Sod Shock Tube](../examples/sod-shock-tube.md) example)
- **2D**: `source/newtonian/two_dimensional/hdsim2d.hpp` (2D moving-Voronoi hydrodynamics and 2D AMR)
