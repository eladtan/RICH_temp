# Simulation Setup

This guide explains how to create a `main.cpp` file for a new RICH simulation, using the 3D Sedov blast wave (`runs/sedov_3d/main.cpp`) as a walkthrough.

## Anatomy of a RICH Simulation

Every RICH simulation follows the same pattern:

1. **Initialize MPI** (if enabled)
2. **Generate mesh points** and build the Voronoi tessellation
3. **Set up the equation of state**
4. **Define initial conditions** (fill cells with primitive variables)
5. **Configure the solver** (Riemann solver, reconstruction, flux calculator)
6. **Set boundary conditions**
7. **Configure mesh motion** (Lagrangian, Eulerian, or RoundCells)
8. **Create the `Simulation` driver and `PhysicsStep` objects** (e.g. `HDSim3D` + `HydroStep`, plus optional radiation/remesh steps)
9. **Run the time loop** with `simulation.step()` and output
10. **Finalize MPI** (if enabled)

## Step-by-Step Walkthrough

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

### 2. Domain and MPI Initialization

```cpp
int main(void)
{
    Vector3D ll(-1, -1, -1), ur(1, 1, 1);  // domain bounds
    int rank = 0;
    int world_size = 1;

#ifdef RICH_MPI
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif
    size_t const Np = (world_size > 1) ? static_cast<size_t>(5e6) : static_cast<size_t>(1e5);
```

The `RICH_MPI` macro is defined automatically when building with an MPI configuration. Wrap all MPI calls in `#ifdef RICH_MPI` blocks so the same code compiles in serial.

### 3. Mesh Generation

```cpp
    // Generate random points on rank 0, then distribute
    std::vector<Vector3D> points;
    if (rank == 0)
        points = RandRectangular(Np, ll, ur);

#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif

    // Smooth the mesh (Lloyd iteration)
    points = RoundGrid3D(points, ll, ur, 10);
```

Available 3D mesh generators (`source/misc/mesh_generator3D.hpp`):

| Function | Description |
|----------|-------------|
| `RandRectangular(PointNum, ll, ur)` | Uniform random points in a box (also accepts a `boost::mt19937_64&` RNG) |
| `CartesianMesh(nx, ny, nz, ll, ur, degeneracy_break = 0.0)` | Regular Cartesian grid; optional small hash perturbation removes co-spherical Delaunay ties |
| `RandSphereR(PointNum, ll, ur, Rmin, Rmax, center = Vector3D())` | Random points in a spherical shell (uniform in radius) |
| `RandSphereR1(PointNum, ll, ur, Rmin, Rmax, center = Vector3D())` | Random points in a spherical shell with `1/r` weighting |
| `RandSphereR2(PointNum, ll, ur, Rmin, Rmax, center = Vector3D())` | Random points biased toward the center (`1/r^2` weighting) |
| `RandSphereRa(PointNum, ll, ur, Rmin, Rmax, a, center)` | Power-law radial density slope `a` |
| `CubedSphereSurface(Radius, N_per_edge, center, Niterations)` | Relaxed cubed-sphere surface points (`~6 * N_per_edge^2`) |
| `GenerateSphericalShellMesh3D(ll, ur, options, diagnostics = nullptr)` | Deterministic spherical shell mesh with guard shells |
| `fibonacci_sphere_directions(n)` | Near-uniform unit-sphere directions (golden-angle lattice) |

For 1D utility grids, `linspace(xl, xh, n)` and `arange(x_min, x_max, dx)` are declared in `source/misc/utils.hpp`.

`RoundGrid3D` smooths the point distribution using Lloyd iteration (repeated Voronoi-centroid relaxation) to produce more uniform cells. The last argument is the number of iterations.

### 4. Build the Tessellation

```cpp
    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(points);
#else
    tess.Build(points);
#endif
```

Optional tessellation configuration before building:

- **Periodic boundaries**: `tess.SetPeriodic(x, y, z)` enables per-axis periodicity (forwarding to `tess.engine().SetPeriodicBoundaries(x, y, z)`).
- **Cell builder**: `tess.engine().SetCellBuilder(MadVoro::Voronoi3D<Vector3D>::CellBuilder::Delaunay)` (default) or `MadVoro::Voronoi3D<Vector3D>::CellBuilder::Clipping` (per-cell clipping via VOLT stages, GPU-capable).
- **Host thread subdomains**: `tess.SetThreadSubdomains(count)` splits each rank's domain into `count` threaded subdomains (when running with VOLT OpenMP).
- **Axisymmetric wedge**: `WedgeVoronoi3D` (`source/newtonian/three_dimensional/wedge/Wedge3D.hpp`) models 2D cylindrical symmetry inside a thin 3D wedge.

### 5. Equation of State

```cpp
    IdealGas eos(5.0 / 3.0);  // gamma = 5/3
```

See [Equations of State](equations-of-state.md) for other options (`OndrejEOS`, `Tillotson`, `MixedEOS`, `IdealGas_SR`).

### 6. Initial Conditions

```cpp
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

    for (size_t i = 0; i < Nlocal; ++i)
    {
        if (abs(tess.GetMeshPoint(i)) < 0.1)
            cells[i] = inner_cell;
        else
            cells[i] = outer_cell;
    }
```

The `ComputationalCell3D` struct (`source/newtonian/three_dimensional/computational_cell.hpp`) holds primitive variables and per-cell metadata:

| Field | Type | Description |
|-------|------|-------------|
| `density` | `double` | Mass density |
| `pressure` | `double` | Pressure |
| `internal_energy` | `double` | Specific internal energy |
| `temperature` | `double` | Material temperature |
| `ID` | `size_t` | Stable unique cell ID |
| `velocity` | `Vector3D` | Velocity vector |
| `dt`, `cs` | `double` | Cell timestep and sound speed cache |
| `Erad` | `double` | Total radiation energy per unit mass |
| `Eg` | `boost::container::small_vector<double, ENERGY_GROUPS_NUM>` | Per-group radiation energy per unit mass |
| `Erad_dt`, `Erad_dt_dt` | `double` | Time derivatives of `Erad` |
| `tracers` | `std::array<double, MAX_TRACERS>` | Passive scalar tracers (names in static `ComputationalCell3D::tracerNames`) |
| `stickers` | `std::array<bool, MAX_STICKERS>` | Boolean markers (names in static `ComputationalCell3D::stickerNames`) |

Static class members `ComputationalCell3D::tracerNames`, `ComputationalCell3D::stickerNames`, and `ComputationalCell3D::energyBoundaries` (`std::array<double, ENERGY_GROUPS_NUM + 1>`) store the global field names and multigroup boundaries.

### 7. Riemann Solver and Flux Calculator

```cpp
    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);

    // Condition-action flux: boundary faces use rigid wall, bulk faces use regular flux
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
        const ConditionActionFlux1::Action3D*>> sequence;

    sequence.push_back({new IsBoundaryFace3D(), new RigidWallFlux3D(rs)});
    sequence.push_back({new IsBulkFace3D(), new RegularFlux3D(rs)});

    ConditionActionFlux1 flux(sequence, interp);
```

The condition-action pattern lets you apply different flux calculations to different faces (boundaries vs interior). Note that `ConditionActionFlux1` takes ownership of the heap-allocated `Condition3D*` and `Action3D*` pointers in `sequence` and deletes them in its destructor. See [Boundary Conditions](boundary-conditions.md) for all built-in conditions, actions, and ghost generators.

### 8. Cell and Extensive Updaters

```cpp
    // Extensive updater (maps fluxes to conserved variable changes)
    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
        const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
    ConditionExtensiveUpdater3D eu(eu_sequence);

    // Cell updater (converts conserved back to primitive)
    DefaultCellUpdater cu;
```

### 9. External Forces and Time Step

```cpp
    ZeroForce3D force;

    double const hydro_cfl = 0.3;
    double const force_cfl = 1.0;
    auto tsf = std::make_shared<CourantFriedrichsLewy>(hydro_cfl, force_cfl, force);
```

### 10. Mesh Motion

```cpp
    Lagrangian3D bpm;                  // base: move with fluid
    RoundCells3D pm(bpm, eos);         // wrapper: smoothing for rounder cells
```

Options:

| Class | Motion |
|-------|--------|
| `Lagrangian3D` | Points move with the local fluid velocity |
| `Eulerian3D` | Points stay fixed (static mesh) |
| `RoundCells3D` | Base motion + smoothing toward cell centroids (supports `SetRelativeVelocitySpeed(true)` for Galilean-invariant rounding and `SetBoundarySpeed(...)` for wedge axes) |
| `WedgePointMotion3D` | Decorator keeping generators on `z = 0` with axis and outer-face guards for wedge runs |

### 11. Create Simulation and Physics Steps

RICH orchestrates physics modules through `Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`), which owns the canonical `cells`, `extensives`, `ProgressTracker`, and MPI load balancers, and advances registered `PhysicsStep` objects in order:

```cpp
    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);

    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
                simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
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

| Step Class | Header | Purpose |
|------------|--------|---------|
| `HydroStep` | `steps/HydroStep.hpp` | 3D moving-mesh hydrodynamics wrapping `HDSim3D` |
| `LagrangianHydroStep` | `steps/LagrangianHydroStep.hpp` | 2nd-order hydrodynamics with Lagrangian x-boundaries (`timeAdvanceLagrangian1D`) and optional left/right exterior states |
| `RadiationStep` | `steps/RadiationStep.hpp` | Implicit grey or multigroup radiation diffusion (`Diffusion`, `MultigroupDiffusion`) |
| `RadiationMCStep` | `steps/RadiationMCStep.hpp` | STORM Monte Carlo IMC / DDMC radiation transport |
| `RemeshStep` | `steps/RemeshStep.hpp` | Scheduled full mesh rebuild from a user-supplied `PointGenerator` |

`HydroStep::StepType` selects which `HDSim3D` time integrator runs:

| `HydroStep::StepType` | Order | Underlying Method |
|-----------------------|-------|-------------------|
| `TIMEADVANCE` | 1st | `HDSim3D::timeAdvance()` |
| `TIMEADVANCE_2` | 2nd | `HDSim3D::timeAdvance2()` (required for individual timesteps) |
| `TIMEADVANCE_1D_LAGRANGIAN` | 2nd | `HDSim3D::timeAdvanceLagrangian1D()` (used by `LagrangianHydroStep`) |
| `TIMEADVANCE_3` | 3rd | `HDSim3D::timeAdvance3()` |
| `TIMEADVANCE_32` | 3rd | `HDSim3D::timeAdvance32()` |
| `TIMEADVANCE_33` | 3rd | `HDSim3D::timeAdvance33()` |
| `TIMEADVANCE_4` | 4th | `HDSim3D::timeAdvance4()` |

For simulations with a wide spread in local cell timesteps, call `simulation.EnableIndividualTimeSteps(options)` after adding supported steps; see [Individual Timesteps](individual-timesteps.md).

### 12. Time Loop and Output

```cpp
    double old_time = simulation.GetTime();
    while (simulation.GetTime() < 0.0075)
    {
        if (rank == 0)
            std::cout << "Cycle " << simulation.GetCycle()
                      << " dt " << simulation.GetTime() - old_time
                      << " time " << simulation.GetTime() << std::endl;
        old_time = simulation.GetTime();

        if (simulation.GetCycle() % 100 == 0)
            WriteSimulation(simulation, "sedov_" + std::to_string(simulation.GetCycle()) + ".h5");

        simulation.step();
    }
    WriteSimulation(simulation, "sedov_final.h5");

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return 0;
}
```

In `runs/sedov_3d/main.cpp`, the time loop concludes by binning the final cells into radial shells and writing `sedov_profile.txt`. For HDF5/VTK visualization or restart checkpoints, use `WriteSimulation` or `WriteSnapshot3D` (see [Output and Visualization](output-and-visualization.md)).

## Creating a New Run

Only `runs/sedov_3d/main.cpp` is tracked in the public repository. Additional run directories under `runs/` are local.

1. Create a directory under `runs/`:
   ```bash
   mkdir runs/my_simulation
   ```

2. Create `main.cpp` in the new directory, following the pattern above.

3. Build (add `--with-gpu` to enable VOLT/Kokkos GPU offload, `--energy_groups_num=N` for multigroup radiation, or `--montecarlo-polarization` for polarized MC):
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=my_simulation
   ```

4. Run locally or via your cluster scheduler:
   ```bash
   cd runs/my_simulation
   mpirun -np 4 ../../build/gnuReleaseMPI/rich
   ```
   (Each build directory contains `rich_<CONFIG>` and a convenience symlink `rich`.) For CPU threading or GPU execution via `VOLT_CONFIG` and HPC submission helpers, see [Running Simulations](../running-simulations.md), [`submit/README.md`](../../submit/README.md), and [`runner/README.md`](../../runner/README.md).

## Restart Support

### Full `Simulation` Checkpoints (`WriteSimulation` / `ReadSimulation`)

The recommended restart mechanism for `Simulation`-based runs saves and restores cells, conserved extensives, mesh points, MPI load balancers, physics step state (including MC particles for `RadiationMCStep`), and individual-timestep scheduler state:

```cpp
#include "source/3D/output/write3D.hpp"
#include "source/3D/output/read3D.hpp"

// Save checkpoint (parallel=true writes per-rank files with an HDF5 master link file)
WriteSimulation(simulation, "restart.h5");

// On restart, construct Simulation and add the same PhysicsStep objects, then load:
ReadSimulation("restart.h5", simulation);
```

### Legacy `HDSim3D` Snapshots (`WriteSnapshot3D` / `ReadSnapshot3D`)

For simpler hydro-only runs or post-processing workflows, save and load `Snapshot3D` data:

```cpp
#include "source/3D/output/write3D.hpp"
#include "source/3D/output/read3D.hpp"

// Save
WriteSnapshot3D(sim, "restart.h5");

// Load
Snapshot3D snap = ReadSnapshot3D("restart.h5");
```

### Wall-Time Checkpointing (HPC)

For batch jobs with wall-clock limits, trigger checkpoints collectively using `MPI_Wtime()` on rank 0:

```cpp
double const restart_wtime = 15000;  // seconds (~4 hours)
double last_start = MPI_Wtime();

// Inside the time loop:
int restart_dump = 0;
if (rank == 0 && MPI_Wtime() - last_start > restart_wtime)
    restart_dump = 1;
MPI_Bcast(&restart_dump, 1, MPI_INT, 0, MPI_COMM_WORLD);
if (restart_dump)
{
    WriteSimulation(simulation, "restart.h5");
    last_start = MPI_Wtime();
}
```

### Smart Restart Selection

Compare modification timestamps of the latest snapshot and restart checkpoint to always resume from the newest file:

```cpp
auto last_time_restart = std::filesystem::last_write_time(restart_name);
auto last_time_snap = std::filesystem::last_write_time(snap_name);
if (last_time_snap < last_time_restart)
    ReadSimulation(restart_name, simulation);
else
    ReadSimulation(snap_name, simulation);
```

## Diagnostic Appendices

Custom per-cell diagnostic fields can be written alongside each `WriteSnapshot3D` HDF5 snapshot by implementing `DiagnosticAppendix3D` (`source/3D/output/DiagnosticAppendix3D.hpp`):

```cpp
class DissipationDiag : public DiagnosticAppendix3D {
    Dissipation const& dissipation_;
public:
    explicit DissipationDiag(Dissipation const& d) : dissipation_(d) {}

    std::vector<double> operator()(const HDSim3D& sim) const override {
        return dissipation_.CalcDissipation(sim);
    }

    std::string getName() const override { return "Dissipation"; }
};
```

Pass appendices to `WriteSnapshot3D` or `WriteSnapshot3DParallel`:

```cpp
std::vector<DiagnosticAppendix3D*> appendices;
appendices.push_back(&my_diagnostic);

#ifdef RICH_MPI
WriteSnapshot3D(sim, "snap_0.h5", appendices, true, true);
#else
WriteSnapshot3D(sim, "snap_0.h5", appendices, true);
#endif
```

### Built-in Diagnostics

The `Dissipation` class computes per-cell numerical dissipation from `Hllc3D`:

```cpp
#include "source/newtonian/three_dimensional/Dissipation.hpp"

Dissipation dissipation(rs, eos);

// Populate face values before writing:
interp(tess, sim.getCells(), sim.getTime(), dissipation.face_values);
```

For large meshes, `LinearGauss3D::CalcDissipationStreamingFromPreparedSlopes(tess, cells, time, rs, eos)` (after `interp.BuildSlopes(tess, cells, time)`) computes the same dissipation without allocating the full `face_values` vector.

### Gradient Diagnostics

You can write spatial gradients of any cell variable by extracting slopes from `LinearGauss3D`:

```cpp
std::vector<Slope3D>& slopes = interp.GetSlopesUnlimited();
// Access: slopes[i].xderivative.density, .pressure, .internal_energy, .velocity
```

One diagnostic appendix can write tensor-gradient components plus velocity divergence.

## Runtime Configuration via Text Files

Instead of hardcoding parameters, read them from text files at runtime using `source/misc/simple_io.hpp`. This allows the same binary to run different configurations without recompilation:

```cpp
#include "source/misc/simple_io.hpp"

double R    = read_number("Rstar.txt");
double M    = read_number("Mstar.txt");
double Mbh  = read_number("Mbh.txt");
double beta = read_number("beta.txt");
int    n    = read_int("n.txt");
```

This pattern is recommended for any production simulation with tunable parameters.

## Further Examples

- **3D Sedov blast wave**: `runs/sedov_3d/main.cpp` and [Sedov Blast Wave](../examples/sedov-blast-wave.md)
- **Sod shock tube**: [Sod Shock Tube](../examples/sod-shock-tube.md)
- **Marshak wave**: [Marshak Wave](../examples/marshak-wave.md)
- **Lane-Emden star**: [Lane-Emden Star](../examples/lane-emden.md)
