# Code Architecture Overview

RICH is a modular astrophysical radiation-hydrodynamics code built around pluggable C++17 components, a moving 3D Voronoi mesh, and runtime-selectable CPU/GPU execution backends via VOLT. This document describes the high-level architecture, directory layout, key abstractions, and build/execution model.

## Directory Layout

```
source/
├── 3D/                                  # 3D geometry, mesh, gravity, radiation, I/O
│   ├── elementary/                      # Vector3D, Face, Tetrahedron, Mat33, Mat44
│   ├── GeometryCommon/                  # RoundGrid3D, UpdateBox
│   ├── tessellation/                    # 3D mesh adapters and submodules
│   │   ├── Tessellation3D.hpp           # Abstract 3D mesh interface
│   │   ├── Voronoi3D.hpp                # RICH adapter for MadVoro::Voronoi3D<Vector3D>
│   │   ├── Cartesian3D.hpp              # RICH adapter for MadCart::CartesianMesh3D<Vector3D>
│   │   ├── voronoi/                     # MadVoro submodule (Delaunay & Clipping builders, subdomains, wedge)
│   │   ├── cartesian/                   # MadCart submodule (static 3D Cartesian mesh)
│   │   ├── MeshDecomposer3D/            # MeshDecomposer3D submodule (Hilbert curves, load balancers, env agents)
│   │   ├── loadBalancing/               # ParMETISLoadBalancer placeholder
│   │   ├── utils/                       # PolyClip (conservative AMR polyhedron clipping)
│   │   └── io/                          # Tessellation I/O helpers
│   ├── gravity/                         # Self-gravity backends
│   │   ├── GravityTree.hpp              # Barnes-Hut monopole/quadrupole octree
│   │   ├── FlatGravityTree.hpp          # Cache-friendly flat tree representation
│   │   ├── DistributedGravityTree.hpp   # Distributed rank-level gravity tree
│   │   ├── DistributedGravityCalculator.hpp # MPI Barnes-Hut gravity driver
│   │   ├── SerialGravityCalculator.hpp  # Serial Barnes-Hut gravity driver
│   │   └── fmm/                         # Adaptive Fast Multipole Method (serial + mpi/)
│   ├── output/                          # HDF5 & VTU snapshots and Simulation checkpoints
│   │   ├── write3D.hpp / read3D.hpp     # WriteSnapshot3D[Parallel], ReadSnapshot3D[Parallel], Write/ReadSimulation
│   │   ├── Snapshot3D.hpp               # Snapshot container
│   │   ├── write_vtu_3d.hpp             # VTU/PVTU output
│   │   ├── sim/                         # Simulation-level checkpoint I/O
│   │   └── MC/                          # Monte Carlo packet I/O
│   ├── monte/                           # RICH-STORM adapters (MonteCarloManager3D, STORMVoronoi3DMovement)
│   └── radiation/                       # MonteCarloRadiationPhysics3D, RadiationIMC, opacities, observers
│       └── postprocess/                 # IMC post-processing application and restart/variance-reduction modules
├── monte/                               # STORM submodule (WaveTransport, IMC/DDMC, MACE Compton, polarization, RDMA/P2P)
├── newtonian/                           # Hydrodynamics
│   ├── common/                          # EquationOfState, IdealGas, Tillotson, MixedEOS, HLLC
│   ├── one_dimensional/                 # 1D hydro solver (hdsim1D)
│   ├── two_dimensional/                 # 2D hydro solver and 2D AMR (hdsim2d)
│   └── three_dimensional/               # Main 3D hydrodynamics
│       ├── hdsim_3d.hpp/.cpp            # HDSim3D: core 3D hydro advance engine
│       ├── computational_cell.hpp       # ComputationalCell3D, Slope3D
│       ├── conserved_3d.hpp             # Conserved3D
│       ├── Hllc3D.hpp / HllcKernels.hpp # HLLC Riemann solver and VOLT kernels
│       ├── LinearGauss3D.hpp / LinearGaussKernels.hpp # Second-order Green-Gauss reconstruction
│       ├── ConditionActionFlux1.hpp     # Condition-action face flux dispatch
│       ├── default_extensive_updater.hpp / ExtensiveUpdaterKernels.hpp # Conserved flux integration
│       ├── ConditionExtensiveUpdater3D.hpp # Conditional conserved update overrides
│       ├── default_cell_updater.hpp     # Conserved -> primitive conversion
│       ├── Lagrangian3D.hpp             # Lagrangian mesh motion
│       ├── RoundCells3D.hpp             # Arepo-style mesh regularization
│       ├── eulerian_3d.hpp              # Static (Eulerian) mesh motion
│       ├── CourantFriedrichsLewy.hpp    # CFL + source timestep limiter
│       ├── ConservativeForce3D.hpp      # Energy-consistent Acceleration3D -> SourceTerm3D wrapper
│       ├── GravityAcc3D.hpp             # Barnes-Hut Acceleration3D adapter
│       ├── FastMultipoleAcceleration3D.hpp # FMM Acceleration3D adapter (serial & MPI)
│       ├── AMR3D.hpp/.cpp               # 3D adaptive mesh refinement (with distributed clipCells)
│       ├── OndrejEOS.hpp                # Tabulated/EOS implementation
│       ├── wedge/                       # Wedge3D.hpp: axisymmetric 3D wedge components
│       ├── timing/                      # Distributed timing utilities
│       └── simulation/                  # Modular Simulation orchestration and Individual Time Steps
│           ├── Simulation.hpp/.cpp      # Multi-physics Simulation driver
│           ├── IndividualTimeStep.hpp   # Power-of-two hierarchical timestep scheduler
│           ├── ActiveMeshView.hpp       # Partial-mesh active/buffer view for ITS
│           └── steps/                   # PhysicsStep, HydroStep, LagrangianHydroStep, RadiationStep, RadiationMCStep, RemeshStep
├── Radiation/                           # Diffusion radiation transport
│   ├── RadiationDriver.hpp              # Abstract implicit diffusion matrix builder
│   ├── Diffusion.hpp/.cpp               # Grey FLD diffusion and boundary calculators
│   ├── MultigroupDiffusion.hpp/.cpp     # Multigroup FLD diffusion
│   ├── DiffusionForce.hpp               # Radiation pressure gradient SourceTerm3D
│   ├── conj_grad_solve.hpp              # Preconditioned conjugate gradient linear solver
│   ├── STAgreyOpacity.hpp               # Tabulated grey opacity
│   └── planck_integral/                 # planck_integral submodule
├── mpi/                                 # RICH-level MPI wrappers
│   ├── mpi_commands.hpp / mpi_commands_3d.hpp # Tessellation ghost/cell exchange wrappers
│   ├── ExchangeChain.hpp                # Composable multi-step cell migration tracker
│   └── SmartCollectives.hpp             # Collective communication helpers
├── utils/                               # Core utility libraries & submodules
│   ├── VOLT/                            # VOLT submodule (Serial / OpenMP / Kokkos GPU execution)
│   ├── mpi_utils/                       # mpi_utils submodule (Serializer, MPI_Spread, all-to-all, query agents)
│   ├── spatial_ds/                      # spatial_ds submodule (OctTree, DistributedOctTree, KDTree, RangeTree)
│   ├── hdf5/                            # EasyHDF5 submodule (HDF5Reader, HDF5Writer)
│   ├── rma/                             # EasyRMA submodule (MPI RMA / IBV RDMA transport)
│   ├── arguments/, debug/, io/, printing/ # CLI, VTune/memory debug, I/O helpers
├── misc/                                # Mesh generators (mesh_generator3D.hpp), UniversalError, I/O helpers
├── tessellation/                        # 2D tessellation
├── relativistic/                        # Special-relativistic hydro utilities
└── opt/                                 # Third-party libraries (clipper, vcl submodule)
```

## Key Abstractions

RICH separates simulation orchestration (`Simulation`) from physics packages (`PhysicsStep`) and plugs modular hydrodynamic building blocks into `HDSim3D`:

```
Simulation (multi-physics driver, global or individual timesteps, MPI load balancing)
  ├── HydroStep / LagrangianHydroStep ──► HDSim3D
  │     ├── Tessellation3D               (Voronoi3D, WedgeVoronoi3D, Cartesian3D)
  │     ├── EquationOfState              (IdealGas, Tillotson, OndrejEOS, MixedEOS)
  │     ├── PointMotion3D                (Lagrangian3D, Eulerian3D, RoundCells3D, LMotion3D, WedgePointMotion3D)
  │     ├── TimeStepFunction3D           (CourantFriedrichsLewy, WedgeCFL3D, CFL1D, ManualTimeStep)
  │     ├── FluxCalculator3D             (ConditionActionFlux1 → RiemannSolver3D)
  │     ├── CellUpdater3D                (DefaultCellUpdater, WedgeCellUpdater3D)
  │     ├── ExtensiveUpdater3D           (DefaultExtensiveUpdater, ConditionExtensiveUpdater3D, LagrangianExtensiveUpdater3D)
  │     └── SourceTerm3D                 (ZeroForce3D, ConservativeForce3D, DiffusionForce, SeveralSources3D)
  ├── RadiationStep                      (grey Diffusion or MultigroupDiffusion)
  ├── RadiationMCStep                    (STORM WaveTransport / IMC / DDMC via RadiationIMC)
  └── RemeshStep                         (custom point-generator mesh rebuilds)
```

### Core Data & Mesh Classes

| Class | Header | Responsibility |
|-------|--------|---------------|
| `Simulation` | `source/newtonian/three_dimensional/simulation/Simulation.hpp` | Owns cells, extensives, `ProgressTracker`, `PhysicsStep` pipeline, MPI load balancers, and optional individual-timestep scheduler |
| `HDSim3D` | `source/newtonian/three_dimensional/hdsim_3d.hpp` | Drives finite-volume hydrodynamic stages (`timeAdvance*`, `timeAdvanceIndividual`) |
| `Tessellation3D` | `source/3D/tessellation/Tessellation3D.hpp` | Abstract 3D mesh interface |
| `Voronoi3D` | `source/3D/tessellation/Voronoi3D.hpp` | Concrete 3D Voronoi tessellation wrapping `MadVoro::Voronoi3D<Vector3D>` |
| `Cartesian3D` | `source/3D/tessellation/Cartesian3D.hpp` | Static 3D Cartesian mesh wrapping `MadCart::CartesianMesh3D<Vector3D>` |
| `ComputationalCell3D` | `source/newtonian/three_dimensional/computational_cell.hpp` | Primitive state (`density`, `pressure`, `internal_energy`, `velocity`, `temperature`, `Erad`, `Eg`, `tracers`, `stickers`, `ID`) |
| `Conserved3D` | `source/newtonian/three_dimensional/conserved_3d.hpp` | Extensive conserved state (`mass`, `momentum`, `energy`, `internal_energy`, `Erad`, `Eg`, `tracers`) |

### Hydrodynamic Solver Components

| Interface | Key Implementations | Purpose |
|-----------|---------------------|---------|
| `FluxCalculator3D` | `ConditionActionFlux1` | Face flux computation (with flat-array VOLT kernel fast path) |
| `RiemannSolver3D` | `Hllc3D`, `Hllc3DEnergy`, `LagrangianHLLC3D` | Approximate Riemann solver at cell interfaces |
| `SpatialReconstruction3D` | `LinearGauss3D`, `PCM3D`, `SphericalLinearGauss3D`, `SphericalBackgroundLinearGauss3D` | Gradient estimation and face-state reconstruction |
| `CellUpdater3D` | `DefaultCellUpdater`, `WedgeCellUpdater3D` | Conserved-to-primitive conversion (with entropy-based cold-flow recovery) |
| `ExtensiveUpdater3D` | `DefaultExtensiveUpdater`, `ConditionExtensiveUpdater3D`, `LagrangianExtensiveUpdater3D` | Flux integration into conserved cell quantities |
| `PointMotion3D` | `Lagrangian3D`, `Eulerian3D`, `RoundCells3D`, `LMotion3D`, `WedgePointMotion3D` | Mesh generator velocities and regularization |
| `TimeStepFunction3D` | `CourantFriedrichsLewy`, `WedgeCFL3D`, `CFL1D`, `ManualTimeStep` | CFL and source-term timestep control |
| `SourceTerm3D` | `ZeroForce3D`, `ConservativeForce3D`, `DiffusionForce`, `SeveralSources3D` | External forces (gravity via `Acceleration3D`, radiation pressure) |
| `Acceleration3D` | `GravityAcceleration3D`, `FastMultipoleAcceleration3D`, `MonopoleSelfGravity3D`, `QuadrupoleGravity3D` | Gravitational acceleration providers wrapped by `ConservativeForce3D` |
| `EquationOfState` | `IdealGas`, `Tillotson`, `TillotsonOrg`, `OndrejEOS`, `MixedEOS` | Thermodynamic closure |

### Radiation Components

| Interface | Implementations | Purpose |
|-----------|-----------------|---------|
| `RadiationDriver` | `Diffusion`, `MultigroupDiffusion` | Implicit flux-limited grey and multigroup radiation diffusion (`source/Radiation/`) |
| `STORM::MonteCarloPhysics<Vector3D, Tessellation3D>` | `MonteCarloRadiationPhysics3D` → `RadiationIMC` | Implicit Monte Carlo (IMC) / DDMC / Compton / polarized transport driven by STORM (`source/3D/radiation/`, `source/monte/`) |

## Data Flow

A single global time step in `Simulation::step()` executes registered `PhysicsStep` instances in order. Inside a second-order hydrodynamic stage (`HDSim3D::timeAdvance2()`), each stage performs:

```
1. Compute mesh point velocities & apply rounding fix (PointMotion3D)
        │
2. Compute CFL / source time step (TimeStepFunction3D)
        │
3. Move mesh points and rebuild tessellation (Voronoi3D / MadVoro)
        │
4. Exchange ghost cells (MPI) and reconstruct face states (LinearGauss3D)
        │
5. Compute face fluxes (ConditionActionFlux1 → Hllc3D)
        │
6. Integrate fluxes into conserved variables (ExtensiveUpdater3D)
        │
7. Apply source terms (SourceTerm3D: self-gravity, radiation forces)
        │
8. Convert conserved → primitive variables (CellUpdater3D)
        │
9. Subsequent PhysicsSteps (RadiationStep / RadiationMCStep / RemeshStep)
        │
10. Optional AMR pass (AMR3D) and MPI load rebalancing
```

For higher-order time integration (`timeAdvance3`, `timeAdvance32`, `timeAdvance33`, `timeAdvance4`), steps 1–8 repeat across the multi-stage Runge–Kutta/predictor-corrector substeps. When Individual Time Steps are enabled (`Simulation::EnableIndividualTimeSteps`), `Simulation::step()` advances cells on power-of-two hierarchical time bins with partial mesh builds; see [Individual Time Steps](../user-guide/individual-timesteps.md).

## The `Simulation` Class

New simulations should use `Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`), which manages the cell/extensive state, `ProgressTracker`, MPI data migration (`addMigrationBuffer`, `PresetLoadBalance`), and ordered `PhysicsStep` execution:

```cpp
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"

Simulation simulation(tess, cells, eos);
simulation.SetTimeStepFunction(tsf);

HDSim3D hdsim(tess, simulation.getCells(), simulation.getExtensives(), eos,
              simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
              std::make_pair(ComputationalCell3D::tracerNames,
                             ComputationalCell3D::stickerNames));

auto hydroStep = std::make_shared<HydroStep>(hdsim, HydroStep::TIMEADVANCE_2);
simulation.addPhysics(hydroStep);
// Optional: simulation.addPhysics(radStep);   // RadiationStep or RadiationMCStep
simulation.SetTimeStep(initial_dt);
#ifdef RICH_MPI
simulation.PresetLoadBalance("hydro");
#endif

while (simulation.GetTime() < final_time) {
    simulation.step();
}
```

Self-gravity is attached as a `SourceTerm3D` (`ConservativeForce3D` wrapping `GravityAcceleration3D` or `FastMultipoleAcceleration3D`) passed to `HDSim3D`, rather than as a standalone `PhysicsStep`. For 1D-slab Lagrangian x-boundaries, use `LagrangianHydroStep` (`source/newtonian/three_dimensional/simulation/steps/LagrangianHydroStep.hpp`) in place of `HydroStep`.

## Execution Backends: VOLT and Kokkos

RICH, MadVoro, and STORM share the **VOLT** execution library (`source/utils/VOLT/`) so compute loops run from a single C++17 source on three backends:

| `VOLT::Backend` | `VOLT_CONFIG` name | Execution target |
|-----------------|--------------------|------------------|
| `VOLT::Backend::Serial` | `serial` | Single-threaded host loop (enables zero-copy bit-exact fast paths in hydro and MadVoro) |
| `VOLT::Backend::OpenMP` | `openmp` | Host multi-threading via OpenMP |
| `VOLT::Backend::Device` | `gpu` (or `device`) | GPU offload via Kokkos CUDA/HIP (requires `./build_rich.sh ... --with-gpu` / `-DVOLT_WITH_KOKKOS=ON`; falls back to host threads when Kokkos is absent) |

Execution placement is chosen **per feature at runtime** via the `VOLT_CONFIG` environment variable (or `VOLT::SetExecution` / `VOLT::Configure`). Feature names form a dot-separated hierarchy where unconfigured subfeatures inherit their nearest parent:

| Feature Tree | Scope | Supported Backends |
|--------------|-------|--------------------|
| `rich.hydro` | Hydrodynamics (`motion`, `timestep`, `slopes`, `fluxes`, `update`, `sources`, `exchange`) | `slopes`, `fluxes`, `update`: `serial`, `openmp`, `gpu`; others: `serial`, `openmp` |
| `rich.gravity` | Self-gravity (`tree`, `walk`, `fmm`) | `serial`, `openmp` (host-only) |
| `madvoro.build` | Voronoi build (`points`, `ghosts`, `subdomains`, `cells`, `clipping`) | `clipping`: `serial`, `openmp`, `gpu`; others: `serial`, `openmp` |
| `madvoro.geometry` | Voronoi geometry (`circumcenters`, `faces`, `moments`) | `serial`, `openmp`, `gpu` |
| `storm.transport` | Monte Carlo IMC/DDMC wave transport (`remap`, `sources`, `comb`, `staging` host-only) | `storm.transport`: `serial`, `openmp`, `gpu` (host fallback for Compton/polarization/observers/post-processing) |

In `source/CMakeLists.txt`, translation units that include `VOLT/VOLT.hpp` (i.e., run `VOLT::Stage` kernels) are automatically separated into the `rich_stages` object library linked against `VOLT::volt` (compiled with Kokkos's `nvcc_wrapper`/`hipcc` in GPU builds), while all remaining files include `VOLT/Host.hpp` and link `VOLT::volt_host` on the regular host compiler so VTK and HDF5 never pass through the device compiler.

## Compile-Time Configuration

Key preprocessor defines controlled via `build_rich.sh` / CMake (`config/compiler_flags.cmake` and `source/CMakeLists.txt`):

| Define | Build Flag / CMake Option | Effect |
|--------|---------------------------|--------|
| `RICH_MPI` | `*MPI` config (also defines `__WITH_MPI`, `STORM_WITH_MPI`, `MADVORO_WITH_MPI`, `SPATIAL_DS_WITH_MPI`) | Enable MPI distributed parallelism |
| `ENERGY_GROUPS_NUM` | `--energy_groups_num=<N>` (default `1`) | Number of multigroup radiation energy groups |
| `MONTECARLO_POLARIZATION` | `--montecarlo-polarization` (`-DRICH_MONTECARLO_POLARIZATION=ON`) | Enable Stokes linear polarization state on MC packets |
| `RICH_IMC_DDMC_ENABLED` | Always defined in `source/CMakeLists.txt` | Enable Discrete Diffusion Monte Carlo (DDMC) in IMC |
| `VOLT_WITH_KOKKOS` | `--with-gpu` (`-DVOLT_WITH_KOKKOS=ON`) | Enable Kokkos GPU device backend in VOLT |
| `DEBUG` / `NDEBUG` | `*Debug*` vs `*Release*` (`--assert` omits `NDEBUG`) | Debug assertions and checks |
| `STORM_DEBUG` | `--mc_debug` (`-DMC_DEBUG=1`) | Enable STORM Monte Carlo debug checks |
| `STORM_WITH_TRACING_HISTORY` | `--mc_trace_debug=<N>` | Record last `N` packet events for debugging |
| `HIGH_RES` | `--high-res` | Enable high-resolution compile-time settings |
| `TIMING` | `--timing` | Enable detailed stage timing output |
| `MEMORY_DEBUG` / `MEMORY_PROFILE` | `--memory_debug` / `--memory_profile` | Memory usage logging and scoped profiling |
| `WITH_VTUNE` | Auto-detected VTune SDK | Enable Intel VTune ITT annotations |

Address/Undefined-Behavior sanitization is enabled via `--with_asan` (`-DASAN=1`, adding `-fsanitize=address,undefined,bounds`).

## Error Handling

RICH uses `UniversalError` (`source/misc/universal_error.hpp`) for structured error reporting:

```cpp
try {
    simulation.step();
} catch (UniversalError const& e) {
    reportError(e);  // prints message and attached key-value diagnostics
    throw;
}
```

`UniversalError` carries contextual key–value entries (cell index, coordinates, thermodynamic values, etc.) to diagnose failures cleanly across serial and MPI runs.
