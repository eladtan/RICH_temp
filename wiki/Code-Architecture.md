# Code Architecture

RICH is a modular C++17 astrophysical radiation-hydrodynamics code built around pluggable interfaces, a moving 3D Voronoi (or static Cartesian) mesh, and runtime-selectable Serial, OpenMP, and GPU (Kokkos) execution via **VOLT** (`source/utils/VOLT/`).

## High-Level Hierarchy

RICH separates multi-physics orchestration (`Simulation`) from physics packages (`PhysicsStep`), while `HDSim3D` composes pluggable hydrodynamic components:

```text
Simulation (multi-physics driver, global or individual timesteps, MPI load balancing)
  ├── HydroStep / LagrangianHydroStep ──► HDSim3D
  │     ├── Tessellation3D               (Voronoi3D, WedgeVoronoi3D, Cartesian3D)
  │     ├── EquationOfState              (IdealGas, IdealGas_SR, Tillotson, TillotsonOrg, OndrejEOS, MixedEOS)
  │     ├── PointMotion3D                (Lagrangian3D, Eulerian3D, RoundCells3D, LMotion3D, WedgePointMotion3D)
  │     ├── TimeStepFunction3D           (CourantFriedrichsLewy, WedgeCFL3D, CFL1D, ManualTimeStep)
  │     ├── FluxCalculator3D             (ConditionActionFlux1 → SpatialReconstruction3D + RiemannSolver3D)
  │     ├── CellUpdater3D                (DefaultCellUpdater, WedgeCellUpdater3D)
  │     ├── ExtensiveUpdater3D           (DefaultExtensiveUpdater, ConditionExtensiveUpdater3D, LagrangianExtensiveUpdater3D)
  │     └── SourceTerm3D                 (ZeroForce3D, ConservativeForce3D → Acceleration3D, DiffusionForce, SeveralSources3D)
  ├── RadiationStep                      (grey Diffusion or MultigroupDiffusion)
  ├── RadiationMCStep                    (STORM WaveTransport / IMC / DDMC via RadiationIMC)
  └── RemeshStep                         (custom point-generator mesh rebuilds)
```

Optional modules called from the driver or registered as callbacks:
- **`AMR3D`** (`AMR3D::operator()(Simulation&)` for global mode, `AMR3D::ApplyIndividual(...)` for individual timesteps), with distributed `clipCells` load balancing.
- **`UpdateBox`** / **`UpdateBoxSynchronized`** (`source/3D/GeometryCommon/UpdateBox.hpp`) for dynamic domain expansion.

---

## Core Orchestration: `Simulation` and `HDSim3D`

### `Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`)

`Simulation` owns the canonical primitive cells (`std::vector<ComputationalCell3D>`), conserved extensives (`std::vector<Conserved3D>`), `ProgressTracker`, MPI load balancers (`storeLoadBalance`, `setCurrentLoadBalance`, `PresetLoadBalance`, `addMigrationBuffer`), and ordered `PhysicsStep` pipeline (`addPhysics`, `step()`). It also hosts the optional power-of-two [Individual Timesteps](Individual-Timesteps) scheduler (`EnableIndividualTimeSteps`, `SetAdaptiveIntegrationMode`).

```cpp
Simulation simulation(tess, cells, eos);
simulation.SetTimeStepFunction(tsf);

HDSim3D hdsim(tess, simulation.getCells(), simulation.getExtensives(), eos,
              simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
              std::make_pair(ComputationalCell3D::tracerNames,
                             ComputationalCell3D::stickerNames));

auto hydroStep = std::make_shared<HydroStep>(hdsim, HydroStep::TIMEADVANCE_2);
simulation.addPhysics(hydroStep);
simulation.SetTimeStep(initial_dt);
#ifdef RICH_MPI
simulation.PresetLoadBalance("hydro");
#endif

while (simulation.GetTime() < final_time) {
    simulation.step();
}
```

Self-gravity is attached as a `SourceTerm3D` (`ConservativeForce3D` wrapping `GravityAcceleration3D` or `FastMultipoleAcceleration3D`) passed to `HDSim3D` rather than as a standalone `PhysicsStep`.

### `PhysicsStep` Implementations (`source/newtonian/three_dimensional/simulation/steps/`)

| Class | Step Name | Role |
|-------|-----------|------|
| `HydroStep` | `"hydro"` | Wraps `HDSim3D` (`TIMEADVANCE`, `TIMEADVANCE_2`, `TIMEADVANCE_3`, `TIMEADVANCE_32`, `TIMEADVANCE_33`, `TIMEADVANCE_4`) |
| `LagrangianHydroStep` | `"hydro"` | Subclass of `HydroStep` for `TIMEADVANCE_1D_LAGRANGIAN` with optional left/right exterior states |
| `RadiationStep` | `"radiation"` / multigroup | Wraps grey `Diffusion` or `MultigroupDiffusion` (`RadiationDriver`) |
| `RadiationMCStep` | `"radiation-mc"` | Wraps STORM IMC/DDMC (`MonteCarloManager3D` + `MonteCarloRadiationPhysics3D`; global timesteps only) |
| `RemeshStep` | `"remesh"` | Standalone remeshing with custom point generator and post-rebuild callback |

---

## Data Model

### `ComputationalCell3D` (`source/newtonian/three_dimensional/computational_cell.hpp`)

Stores primitive per-cell variables: `density`, `pressure`, `internal_energy`, `velocity` (`Vector3D`), `temperature`, `ID` (`size_t`), `dt`, `cs`, `Erad` (grey radiation energy per unit mass), `Eg` (`boost::container::small_vector<double, ENERGY_GROUPS_NUM>`), `Erad_dt`, `Erad_dt_dt`, `tracers` (`std::array<double, MAX_TRACERS>`), and `stickers` (`std::array<bool, MAX_STICKERS>`). Static vectors `tracerNames`, `stickerNames`, and `energyBoundaries` store shared metadata.

### `Conserved3D` (`source/newtonian/three_dimensional/conserved_3d.hpp`)

Stores extensive conserved cell quantities (`Primitive * Volume`): `mass`, `momentum` (`Vector3D`), `energy` (total kinetic + thermal), `internal_energy` (dual-energy backup), `Erad`, `Eg`, and `tracers`.

### `Slope3D` (`source/newtonian/three_dimensional/computational_cell.hpp`)

Stores spatial derivatives (`xderivative`, `yderivative`, `zderivative` as `ComputationalCell3D`) produced by `LinearGauss3D` and consumed by reconstruction and time prediction.

---

## Abstract Interfaces and Concrete Implementations

| Interface | Header | Key Implementations |
|-----------|--------|---------------------|
| `Tessellation3D` | `source/3D/tessellation/Tessellation3D.hpp` | `Voronoi3D` (MadVoro adapter), `WedgeVoronoi3D` (axisymmetric wedge), `Cartesian3D` (MadCart adapter) |
| `EquationOfState` | `source/newtonian/common/equation_of_state.hpp` | `IdealGas`, `IdealGas_SR`, `Tillotson`, `TillotsonOrg`, `OndrejEOS`, `MixedEOS` (dispatches on `tracers[i] > 0.5`) |
| `PointMotion3D` | `source/newtonian/three_dimensional/point_motion_3d.hpp` | `Lagrangian3D`, `Eulerian3D`, `RoundCells3D`, `LMotion3D`, `WedgePointMotion3D` |
| `TimeStepFunction3D` | `source/newtonian/three_dimensional/time_step_function3D.hpp` | `CourantFriedrichsLewy`, `WedgeCFL3D`, `CFL1D`, `ManualTimeStep` |
| `SpatialReconstruction3D` | `source/newtonian/three_dimensional/SpatialReconstruction3D.hpp` | `LinearGauss3D` (centroid-corrected Green-Gauss + VOLT kernels), `PCM3D`, `SphericalLinearGauss3D`, `SphericalBackgroundLinearGauss3D` |
| `Ghost3D` | `source/newtonian/three_dimensional/Ghost3D.hpp` | `RigidWallGenerator3D`, `FreeFlowGenerator3D`, `ConstantPrimitiveGenerator3D`, `SeveralGhostGenerator3D` (incl. `WedgeGhostCriteria3D`) |
| `FluxCalculator3D` | `source/newtonian/three_dimensional/flux_calculator_3d.hpp` | `ConditionActionFlux1` (`IsBulkFace3D`, `IsBoundaryFace3D`, `IsWedgeWallFace3D`, `*SpecialEdge3D`; `RegularFlux3D`, `RigidWallFlux3D`, `FreeFlowFlux3D`, `ZeroFlux3D`, `LagrangianFlux3D`, `WedgeWallFlux3D`) |
| `RiemannSolver3D` | `source/newtonian/three_dimensional/RiemannSolver3D.hpp` | `Hllc3D` (`HllcKernels.hpp`), `Hllc3DEnergy`, `LagrangianHLLC3D`, `Hllc3D_SR` |
| `ExtensiveUpdater3D` | `source/newtonian/three_dimensional/extensive_updater3d.hpp` | `DefaultExtensiveUpdater` (`ExtensiveUpdaterKernels.hpp`), `ConditionExtensiveUpdater3D`, `LagrangianExtensiveUpdater3D` |
| `CellUpdater3D` | `source/newtonian/three_dimensional/cell_updater_3d.hpp` | `DefaultCellUpdater`, `WedgeCellUpdater3D` |
| `SourceTerm3D` | `source/newtonian/three_dimensional/SourceTerm3D.hpp` | `ZeroForce3D`, `ConservativeForce3D`, `DiffusionForce`, `SeveralSources3D` |
| `Acceleration3D` | `source/newtonian/three_dimensional/ConservativeForce3D.hpp` | `GravityAcceleration3D` (Barnes-Hut), `FastMultipoleAcceleration3D` (FMM), `TDEGravity`, `ConstantAcceleration3D`, `MonopoleSelfGravity3D`, `QuadrupoleGravity3D`, `MovingProfileGravity3D` |
| `RadiationDriver` | `source/Radiation/RadiationDriver.hpp` | `Diffusion` (grey FLD), `MultigroupDiffusion` (multigroup FLD + MACE/CMMC Compton + Doppler + CellBlockJacobi) |
| `STORM::MonteCarloPhysics` | `source/3D/radiation/MonteCarloPhysics3D.hpp` | `MonteCarloRadiationPhysics3D` -> `STORM::RadiationIMC` (IMC/DDMC/`WaveTransport`/polarization/observers) |
| `AMR3D` | `source/newtonian/three_dimensional/AMR3D.hpp` | User `CellsToRefine3D::ToRefine` & `CellsToRemove3D::ToRemove`, `SimpleAMRCellUpdater[SR]3D`, `SimpleAMRExtensiveUpdater[SR]3D` |

---

## Data Flow in a Global Time Step

Inside `Simulation::step()` with `HydroStep::TIMEADVANCE_2`:

```text
1. Compute point velocities & RoundCells3D regularization (PointMotion3D)
        │
2. Compute CFL / source time step (TimeStepFunction3D)
        │
3. Move generators & rebuild Voronoi3D (MadVoro DistributedBuilder + MPI migration)
        │
4. Exchange ghost cells (MPI, rich.hydro.exchange) & reconstruct face states (LinearGauss3D)
        │
5. Evaluate face fluxes (ConditionActionFlux1 → Hllc3D / HllcKernels)
        │
6. Integrate fluxes into Conserved3D (ExtensiveUpdater3D)
        │
7. Apply source terms (SourceTerm3D: gravity / radiation pressure)
        │
8. Recover primitives from conserved state (CellUpdater3D)
        │
9. Run subsequent PhysicsSteps (RadiationStep / RadiationMCStep / RemeshStep)
        │
10. Optional AMR pass (AMR3D) and MPI load rebalancing
```

When [Individual Timesteps](Individual-Timesteps) are active (`EnableIndividualTimeSteps`), `Simulation::step()` advances cells on power-of-two integer ticks using `HDSim3D::timeAdvanceIndividual`, partial Voronoi builds (`ActiveMeshView`), active-target gravity, and active-row diffusion solves.

---

## Execution Backends: VOLT and Kokkos

RICH, MadVoro, and STORM share **VOLT** (`source/utils/VOLT/`) so loops run from one C++17 source across `VOLT::Backend::Serial` (`serial`), `VOLT::Backend::OpenMP` (`openmp`), and `VOLT::Backend::Device` (`gpu` via Kokkos CUDA/HIP when built with `--with-gpu`), selected per feature at runtime by the `VOLT_CONFIG` file:

| Feature Tree | Scope | Supported Backends |
|--------------|-------|--------------------|
| `rich.hydro` | `.slopes`, `.fluxes`, `.update` (GPU-capable); `.motion`, `.timestep`, `.sources`, `.exchange` (host) | `serial`, `openmp`, `gpu` (for `slopes`/`fluxes`/`update`) |
| `rich.gravity` | `.tree`, `.walk`, `.fmm` | `serial`, `openmp` (host-only) |
| `madvoro.build` | `.points`, `.ghosts`, `.subdomains`, `.cells` (host); `.clipping` (GPU-capable `ClippingLocalBuilder`) | `serial`, `openmp`, plus `gpu` for `.clipping` |
| `madvoro.geometry` | `.circumcenters`, `.faces`, `.moments` | `serial`, `openmp`, `gpu` (when subdomains off) |
| `storm.transport` | `WaveTransport` stages (`storm.transport`); host helpers (`.remap`, `.sources`, `.comb`, `.staging`) | `serial`, `openmp`, `gpu` (host fallback for Compton/polarization/observers/post-processing) |

`source/CMakeLists.txt` separates files that directly `#include "VOLT/VOLT.hpp"` into the `rich_stages` object library (`VOLT::volt`, routed to `nvcc_wrapper`/`hipcc` in GPU builds), keeping all other files (`VOLT::volt_host`) on the host compiler. See [GPU and Threading](GPU-and-Threading) and [Build System](Build-System).

---

## Directory Layout

```text
source/
├── 3D/                                    # 3D geometry, mesh, gravity, radiation, I/O
│   ├── elementary/                        # Vector3D, Face, Tetrahedron, Mat33, Mat44
│   ├── GeometryCommon/                    # RoundGrid3D, UpdateBox
│   ├── tessellation/                      # 3D mesh adapters and submodules
│   │   ├── Tessellation3D.hpp             # Abstract 3D mesh interface
│   │   ├── Voronoi3D.hpp                  # RICH adapter for MadVoro::Voronoi3D<Vector3D>
│   │   ├── Cartesian3D.hpp                # RICH adapter for MadCart::CartesianMesh3D<Vector3D>
│   │   ├── voronoi/                       # MadVoro submodule (Delaunay/Clipping builders, subdomains, wedge)
│   │   ├── cartesian/                     # MadCart submodule (static 3D Cartesian mesh)
│   │   ├── MeshDecomposer3D/              # MeshDecomposer3D submodule (Hilbert/1D balancers, env agents)
│   │   ├── loadBalancing/                 # ParMETISLoadBalancer stub
│   │   ├── utils/                         # PolyClip (conservative AMR polyhedron clipping)
│   │   └── io/                            # Tessellation I/O helpers
│   ├── gravity/                           # GravityTree, FlatGravityTree, DistributedGravityCalculator, fmm/
│   ├── output/                            # write3D.hpp, read3D.hpp, Snapshot3D.hpp, write_vtu_3d.hpp, sim/, MC/
│   ├── monte/                             # RICH-STORM adapters (MonteCarloManager3D, STORMVoronoi3DMovement)
│   └── radiation/                         # MonteCarloRadiationPhysics3D, RadiationIMC, opacities, observers, postprocess/
├── monte/                                 # STORM submodule (WaveTransport, IMC/DDMC, MACE Compton, polarization, RDMA/P2P)
├── newtonian/
│   ├── common/                            # EquationOfState, IdealGas, Tillotson, MixedEOS, HLLC
│   ├── one_dimensional/                   # 1D hydro solver (hdsim1D)
│   ├── two_dimensional/                   # 2D hydro solver and 2D AMR (hdsim2d)
│   └── three_dimensional/                 # HDSim3D, LinearGauss3D, ConditionActionFlux1, AMR3D, FastMultipoleAcceleration3D,
│                                          # GravityAcc3D, TDE_force.hpp, OndrejEOS, wedge/Wedge3D.hpp, simulation/ & steps/
├── Radiation/                             # Diffusion, MultigroupDiffusion, RadiationDriver, DiffusionForce,
│                                          # conj_grad_solve, STAgreyOpacity, planck_integral/ submodule
├── mpi/                                   # mpi_commands[_3d].hpp, ExchangeChain.hpp, SmartCollectives.hpp
├── utils/                                 # VOLT/, mpi_utils/, spatial_ds/, hdf5/ (EasyHDF5), rma/ (EasyRMA), arguments/, debug/
├── misc/                                  # mesh_generator3D.hpp, universal_error.hpp, simple_io.hpp
├── tessellation/                          # 2D tessellation
├── relativistic/                          # Special-relativistic hydro utilities
└── opt/                                   # Third-party libraries (clipper, vcl submodule)
```

---

## Compile-Time Configuration

Key preprocessor defines controlled via `build_rich.sh` / CMake (`config/compiler_flags.cmake`, `source/CMakeLists.txt`):

| Define | Build Flag / Source | Effect |
|--------|---------------------|--------|
| `RICH_MPI` | `*MPI` config (plus `__WITH_MPI`, `STORM_WITH_MPI`, `MADVORO_WITH_MPI`, `SPATIAL_DS_WITH_MPI`) | Enable MPI distributed parallelism |
| `ENERGY_GROUPS_NUM` | `--energy_groups_num=<N>` (default `1`) | Compile-time multigroup radiation energy group count |
| `MONTECARLO_POLARIZATION` | `--montecarlo-polarization` | Enable Stokes linear polarization state on MC packets |
| `RICH_IMC_DDMC_ENABLED` | Always defined in `source/CMakeLists.txt` | Enable DDMC in STORM IMC |
| `VOLT_WITH_KOKKOS` | `--with-gpu` (`-DVOLT_WITH_KOKKOS=ON`) | Enable Kokkos GPU device backend in VOLT |
| `DEBUG` / `NDEBUG` | `*Debug*` vs `*Release*` (`--assert` omits `NDEBUG`) | Debug checks and assertions |
| `STORM_DEBUG` | `--mc_debug` | Enable STORM Monte Carlo debug assertions |
| `STORM_WITH_TRACING_HISTORY` | `--mc_trace_debug=<N>` | Record last `N` packet events per particle |
| `HIGH_RES` | `--high-res` | Enable high-resolution compile-time settings |
| `TIMING` | `--timing` | Enable internal stage timing output |
| `MEMORY_DEBUG` / `MEMORY_PROFILE` | `--memory_debug` / `--memory_profile` | Memory logging and scoped profiling |
| `WITH_VTUNE` | Auto-detected VTune SDK | Enable Intel VTune ITT annotations |

## Error Handling

RICH uses `UniversalError` (`source/misc/universal_error.hpp`) to attach key-value diagnostic entries (cell index, coordinates, thermodynamic state). Always wrap `simulation.step()` and `RoundGrid3D(...)` in `try/catch (UniversalError const& e)` and call `reportError(e)`.

## See Also

- [Hydrodynamics](Hydrodynamics) -- Godunov ALE scheme, `LinearGauss3D`, `ConditionActionFlux1`, and `Wedge3D`
- [Mesh and Tessellation](Mesh-and-Tessellation) -- MadVoro builders, thread subdomains, and `WedgeVoronoi3D`
- [MPI Parallelism](MPI-Parallelism) -- `MeshDecomposer3D`, `mpi_utils`, `ExchangeChain`, and parallel I/O
- [FMM Gravity](FMM-Gravity) -- Serial and MPI-3 Fast Multipole gravity
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos feature hierarchy and `VOLT_CONFIG`
