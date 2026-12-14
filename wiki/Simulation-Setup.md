# Simulation Setup

This guide explains how to write a `main.cpp` driver for a 3D RICH simulation, walking through the tracked public example `runs/sedov_3d/main.cpp` and the modern `Simulation` + `PhysicsStep` orchestration API.

## Anatomy of a RICH Simulation

Every 3D RICH simulation follows the same sequence:

1. **Initialize MPI** (guarded by `#ifdef RICH_MPI`)
2. **Generate and relax mesh points** (`RandRectangular` / `RandSphereR` + `RoundGrid3D`) and build `Voronoi3D`
3. **Create the equation of state** (`IdealGas`, `OndrejEOS`, `Tillotson`, `MixedEOS`)
4. **Populate initial primitive states** (`std::vector<ComputationalCell3D>`)
5. **Configure hydro numerics** (Riemann solver, reconstruction + ghost generator, condition-action flux calculator, extensive updater, cell updater, source terms, CFL timestep function, point motion)
6. **Assemble `Simulation` and physics steps** (`HDSim3D` wrapped in `HydroStep`, plus optional `RadiationStep`, `RadiationMCStep`, `RemeshStep`, and optional `EnableIndividualTimeSteps`)
7. **Run the time loop** (`simulation.step()`), optional AMR/box updates, and output
8. **Finalize MPI**

## Step-by-Step Walkthrough (`runs/sedov_3d/main.cpp`)

### 1. Includes

```cpp
#include <algorithm>
#include <fstream>
#include <vector>
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/3D/GeometryCommon/RoundGrid3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
```

### 2. Domain, MPI Initialization, and Point Generation

```cpp
int main(void)
{
    Vector3D ll(-1, -1, -1), ur(1, 1, 1);
    int rank = 0;
    int world_size = 1;
#ifdef RICH_MPI
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif
    size_t const Np = (world_size > 1) ? static_cast<size_t>(5e6) : static_cast<size_t>(1e5);

    std::vector<Vector3D> points;
    if (rank == 0) {
        points = RandRectangular(Np, ll, ur);
    }
#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
    try {
        points = RoundGrid3D(points, ll, ur, 10);
    } catch (UniversalError const& e) {
        reportError(e);
        throw;
    }
```

Available mesh generators in `source/misc/mesh_generator3D.hpp` include `RandRectangular`, `RandSphereR`, `RandSphereR2`, and `CartesianMesh`. `RoundGrid3D` applies Lloyd relaxation iterations to smooth initial cell shapes.

### 3. Build the Voronoi Tessellation

```cpp
    Voronoi3D tess(ll, ur);
    try {
#ifdef RICH_MPI
        tess.BuildParallel(points);
#else
        tess.Build(points);
#endif
    } catch (UniversalError const& eo) {
        reportError(eo);
        throw;
    }
```

### 4. Equation of State and Initial Conditions

```cpp
    IdealGas eos(5. / 3.);
    size_t const Nlocal = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(Nlocal);

    ComputationalCell3D inner_cell, outer_cell;
    inner_cell.velocity = Vector3D(0, 0, 0);
    inner_cell.density = 1;
    inner_cell.internal_energy = 8e5;
    inner_cell.pressure = eos.de2p(inner_cell.density, inner_cell.internal_energy,
                                   inner_cell.tracers, ComputationalCell3D::tracerNames);

    outer_cell.velocity = Vector3D(0, 0, 0);
    outer_cell.density = 1;
    outer_cell.internal_energy = 0.1;
    outer_cell.pressure = eos.de2p(outer_cell.density, outer_cell.internal_energy,
                                   outer_cell.tracers, ComputationalCell3D::tracerNames);

    for (size_t i = 0; i < Nlocal; ++i) {
        if (abs(tess.GetMeshPoint(i)) < 0.1)
            cells[i] = inner_cell;
        else
            cells[i] = outer_cell;
    }
```

Always initialize `pressure` consistently with `density` and `internal_energy` through `eos.de2p(...)`. Key `ComputationalCell3D` fields:

| Field | Type | Description |
|-------|------|-------------|
| `density` | `double` | Mass density |
| `pressure` | `double` | Thermal pressure |
| `internal_energy` | `double` | Specific internal energy |
| `velocity` | `Vector3D` | Fluid velocity |
| `temperature` | `double` | Material temperature |
| `Erad` | `double` | Grey radiation energy per unit mass |
| `Eg` | `boost::container::small_vector<double, ENERGY_GROUPS_NUM>` | Per-group radiation energy per unit mass |
| `tracers` | `std::array<double, MAX_TRACERS>` | Passive scalar tracers (`tracerNames` maps indices) |
| `stickers` | `std::array<bool, MAX_STICKERS>` | Boolean cell tags (`stickerNames` maps indices) |
| `ID` | `size_t` | Stable cell identifier |

### 5. Hydrodynamics Numerics

```cpp
    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);

    std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                          const ConditionActionFlux1::Action3D*>> sequence;
    sequence.push_back({new IsBoundaryFace3D(), new RigidWallFlux3D(rs)});
    sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});
    ConditionActionFlux1 flux(sequence, interp);

    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
    ConditionExtensiveUpdater3D eu(eu_sequence);
    DefaultCellUpdater cu;
    ZeroForce3D force;
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.3, 1.0, force);
    Lagrangian3D bpm;
    RoundCells3D pm(bpm, eos);
```

See [Boundary Conditions](Boundary-Conditions), [Equations of State](Equations-of-State), [Gravity](Gravity), and [Mesh and Tessellation](Mesh-and-Tessellation) for alternatives.

### 6. Assemble `Simulation` and `HydroStep`

`Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`) owns the canonical cells, conserved extensives, progress tracker, load-balance presets, and registered `PhysicsStep` objects. Construct `Simulation` first, then pass its state references to `HDSim3D` and wrap it in a `HydroStep`:

```cpp
    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);

    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(),
                eos, simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames,
                               ComputationalCell3D::stickerNames));

    auto hydroStep = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    simulation.addPhysics(hydroStep);
    simulation.SetTimeStep(1.0);
#ifdef RICH_MPI
    simulation.PresetLoadBalance("hydro");
#endif
```

Available `PhysicsStep` implementations under `source/newtonian/three_dimensional/simulation/steps/`:

| Class | Step Name | Role |
|-------|-----------|------|
| `HydroStep` | `"hydro"` | Wraps `HDSim3D` (`TIMEADVANCE`, `TIMEADVANCE_2`, `TIMEADVANCE_3`, `TIMEADVANCE_32`, `TIMEADVANCE_33`, `TIMEADVANCE_4`) |
| `LagrangianHydroStep` | `"hydro"` | Second-order hydro with Lagrangian x-boundaries (`TIMEADVANCE_1D_LAGRANGIAN`) |
| `RadiationStep` | `"radiation"` / multigroup | Wraps `Diffusion` or `MultigroupDiffusion` (`RadiationDriver`) |
| `RadiationMCStep` | `"radiation-mc"` | Wraps STORM IMC/DDMC Monte Carlo radiation transport |
| `RemeshStep` | `"remesh"` | Standalone mesh rebuild with custom point generator and post-rebuild hook |

To enable power-of-two individual timesteps (for `HydroStep::TIMEADVANCE_2` + gravity + diffusion), call `simulation.EnableIndividualTimeSteps(options)` or `simulation.SetAdaptiveIntegrationMode(true, options)` before the time loop. See [Individual Timesteps](Individual-Timesteps).

### 7. Time Loop and Output

```cpp
    double old_time = simulation.GetTime();
    while (simulation.GetTime() < 0.0075) {
        try {
            if (rank == 0) {
                std::cout << "Cycle " << simulation.GetCycle()
                          << " dt " << simulation.GetTime() - old_time
                          << " time " << simulation.GetTime() << std::endl;
            }
            old_time = simulation.GetTime();
            simulation.step();
        } catch (UniversalError const& eo) {
            reportError(eo);
            throw;
        }
    }
```

At the end of `runs/sedov_3d/main.cpp`, radial profiles are reduced across MPI ranks and written to `sedov_profile.txt`. For full 3D snapshots and restarts, call `WriteSnapshot3D(...)` (see [Output and Visualization](Output-and-Visualization)).

```cpp
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return 0;
}
```

## Creating a New Local Simulation

The public repository tracks only `runs/sedov_3d/main.cpp`. New local run directories under `runs/` are ignored by Git:

1. Create `runs/<my_simulation>/main.cpp`.
2. Build:
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=<my_simulation>
   ```
3. Run locally (serial) or submit via SLURM / `runner/rich-runner` / `submit/rich-submit` (MPI/OpenMP/GPU).

## Checkpointing and Restart Patterns

For `Simulation`-based runs, the recommended restart API is `WriteSimulation` / `ReadSimulation` (`source/3D/output/write3D.hpp`, `source/3D/output/read3D.hpp`), which saves and restores cells, conserved extensives, mesh points, MPI load balancers, physics step state (including MC particles), and the `/individual_time_steps` scheduler group. For long HPC runs, trigger periodic checkpoints using `MPI_Wtime()` synchronized via `MPI_Bcast` from rank 0:

```cpp
#include "source/3D/output/write3D.hpp"
#include "source/3D/output/read3D.hpp"

double const restart_wtime = 15000.0; // seconds
double last_checkpoint = MPI_Wtime();

int do_checkpoint = 0;
if (rank == 0 && MPI_Wtime() - last_checkpoint > restart_wtime)
    do_checkpoint = 1;
MPI_Bcast(&do_checkpoint, 1, MPI_INT, 0, MPI_COMM_WORLD);
if (do_checkpoint) {
    WriteSimulation(simulation, "restart.h5");
    last_checkpoint = MPI_Wtime();
}
```

When individual timesteps are enabled, call `WriteSimulation` only between completed `simulation.step()` calls so `/individual_time_steps` is saved cleanly; on restart, construct `Simulation` with the same `PhysicsStep` objects and call `ReadSimulation("restart.h5", simulation)`. For simpler hydro-only snapshots or post-processing output (which do not include `/individual_time_steps`), use `WriteSnapshot3D(sim, "snap.h5", appendices, true)` and `ReadSnapshot3D("snap.h5")`.

## Diagnostic Appendices

Write custom per-cell fields into HDF5 snapshots by subclassing `DiagnosticAppendix3D` (e.g., numerical dissipation via `source/newtonian/three_dimensional/Dissipation.hpp` or unlimited spatial gradients from `interp.GetSlopesUnlimited()`):

```cpp
class MyDiagnostic : public DiagnosticAppendix3D {
public:
    std::vector<double> operator()(const HDSim3D& sim) const override {
        // return one double per local cell
    }
    std::string getName() const override { return "MyField"; }
};
```

Pass a `std::vector<DiagnosticAppendix3D*>` to `WriteSnapshot3D(sim, "snap.h5", appendices, true)`.

## Runtime Arguments and Environment Parsing

Drivers can parse CLI options, environment variables, or parameter files without recompiling:

- **`ArgumentParser` / `EnvironmentParser`** (`source/utils/arguments/ArgumentParser.hpp`, `source/utils/arguments/EnvironmentParser.hpp`): Declares typed CLI options and required/optional environment variables; both `runner/rich-runner` and `submit/rich-submit` inspect these declarations directly from the driver's source code.
- **Simple text files** (`source/misc/simple_io.hpp`): `read_number("param.txt")` and `read_int("n.txt")`.

## See Also

- [Example: 3D Sedov Blast Wave](Example-Sedov-Blast-Wave) -- Compiling and running `runs/sedov_3d/main.cpp`
- [Code Architecture](Code-Architecture) -- Complete interface and class reference
- [Individual Timesteps](Individual-Timesteps) -- Power-of-two per-cell timestepping
- [Output and Visualization](Output-and-Visualization) -- HDF5 snapshots, VTK, and Python analysis
