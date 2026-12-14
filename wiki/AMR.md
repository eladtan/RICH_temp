# Adaptive Mesh Refinement (AMR)

RICH supports conservative 3D adaptive mesh refinement on moving Voronoi meshes, allowing cells to be refined (split) or removed (merged) dynamically during both global and individual-timestep simulations.

## Overview

AMR operates directly on the Voronoi generators and conservatively remaps mass, momentum, total/internal energy, radiation energy (grey and multigroup), and tracers:

- **Refinement:** Inserts new mesh-generating points to split cells meeting user-defined criteria.
- **Removal (coarsening):** Deletes mesh points and conservatively redistributes their cell volumes and states onto surviving neighbors, including simultaneous removal of adjacent cell pairs using a saved two-hop neighbor map and source-centered convex-hull clipping.
- **Distributed `clipCells` load balancing (MPI):** Offloads polyhedron clipping work from busy ranks to idle ranks (`distribute_clips = true` by default).

## Key Classes (`source/newtonian/three_dimensional/AMR3D.hpp`)

| Class | Purpose |
|-------|---------|
| `AMR3D` | Main AMR driver for global (`operator()(Simulation&)`) and individual (`ApplyIndividual(...)`) modes |
| `CellsToRefine3D` | Abstract base: selects cells to refine and optional split directions or absolute positions |
| `CellsToRemove3D` | Abstract base: selects cells to remove and priority merits |
| `AMRCellUpdater3D` | Converts conserved variables to primitives on newly created cells (`SimpleAMRCellUpdater3D`, `SimpleAMRCellUpdaterSR3D`) |
| `AMRExtensiveUpdater3D` | Converts primitives to conserved variables (`SimpleAMRExtensiveUpdater3D`, `SimpleAMRExtensiveUpdaterSR3D`) |

## Refinement Criteria (`CellsToRefine3D`)

Subclass `CellsToRefine3D` and implement `ToRefine`, returning a pair of `(cell_indices, split_directions)` (the direction vector may be empty to use default splitting, or contain absolute new-point positions when `absolute_refine_positions = true`):

```cpp
#include "source/newtonian/three_dimensional/AMR3D.hpp"

class MassRefine : public CellsToRefine3D {
    double max_mass_;
public:
    explicit MassRefine(double max_mass) : max_mass_(max_mass) {}

    std::pair<std::vector<size_t>, std::vector<Vector3D>> ToRefine(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<size_t> to_refine;
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i].density * tess.GetVolume(i) > max_mass_)
                to_refine.push_back(i);
        }
        return {to_refine, {}};
    }
};
```

## Removal Criteria (`CellsToRemove3D`)

Subclass `CellsToRemove3D` and implement `ToRemove`, returning a pair of `(cell_indices, merits)` (merits break ties when neighboring cells are both candidates):

```cpp
class VolumeRemove : public CellsToRemove3D {
    double min_volume_;
public:
    explicit VolumeRemove(double min_volume) : min_volume_(min_volume) {}

    std::pair<std::vector<size_t>, std::vector<double>> ToRemove(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<size_t> to_remove;
        std::vector<double> merits;
        for (size_t i = 0; i < cells.size(); ++i) {
            double const vol = tess.GetVolume(i);
            if (vol < min_volume_) {
                to_remove.push_back(i);
                merits.push_back(min_volume_ / vol);
            }
        }
        return {to_remove, merits};
    }
};
```

## Using `AMR3D` in a Simulation

### Global Timesteps

```cpp
#include "source/newtonian/three_dimensional/AMR3D.hpp"

MassRefine refiner(max_mass);
VolumeRemove remover(min_volume);

// Constructor:
// AMR3D(eos, refine, remove, interp,
//       cu = nullptr, eu = nullptr,
//       distribute_clips = true,
//       absolute_refine_positions = false)
AMR3D amr(eos, refiner, remover, interp);

// In the time loop (passes Simulation&, not HDSim3D&):
if (simulation.GetCycle() % 10 == 0) {
    amr(simulation);
}
```

When using `RadiationMCStep` (STORM Monte Carlo radiation) alongside AMR, call `mc_step->afterMeshChange()` after the mesh changes so photons are relocated into the updated Voronoi cells.

### Individual Timesteps (`ApplyIndividual`)

Register event-local AMR on `Simulation` via `SetIndividualAMR`. `AMR3D::ApplyIndividual(simulation, context)` refines/removes active cells and returns an `IndividualAMRChangeSet` keyed by stable cell IDs so the scheduler remaps bins, predictors, accelerations, and adjacency caches conservatively:

```cpp
simulation.SetIndividualAMR([&](IndividualStepContext const& ctx) {
    return amr.ApplyIndividual(simulation, ctx);
});
```

See [Individual Timesteps](Individual-Timesteps) for scheduler remapping rules and `RICH_AMR` runtime log output.

## Distributed `clipCells` Load Balancing (MPI)

In MPI simulations where only a few ranks refine or remove cells, polyhedron clipping (`clipCells`) can leave most ranks idle. By default (`distribute_clips = true`), `AMR3D` balances clip tasks across all ranks using `DistributeAndComputeClips`:

1. **Census:** `MPI_Allgather` collects per-rank clip task counts and computes `fair_share = ceil(total_tasks / world_size)`.
2. **Deterministic assignment:** Every rank computes the same overloaded-to-underloaded task assignment without extra communication.
3. **Exchange & compute:** Excess packed polyhedra, planes, and bounding boxes are exchanged via `MPI_Exchange_all_to_all`, clipped in parallel across ranks, and non-trivial overlap volumes/centroids are returned to the owning ranks.

Control offloading via the constructor or `amr.SetDistributeClips(false)`.

### Adjacent-Cell Removal and High-Coordinate Robustness

Cell removal uses `LocalRemoveWithTargets` (serial) and `MPIRemoveWithTargets` (MPI):

- Saves a two-hop survivor map before rebuilding so adjacent cell pairs can be removed conservatively in one step.
- Translates each removed polyhedron to source-local coordinates, canonicalizes faces with a true projected monotone-chain convex hull, and builds target half-space bisectors directly from generator midpoints (eliminating floating-point cancellation at large coordinates).
- Reconciles zeroth and first moments (volume and centroid) within the configurable relative partition tolerance `amr.SetRemovalPartitionLimit(limit)` (default `1e-5`), aborting if raw discrepancies indicate a missing target or invalid geometry.

## Dynamic Domain Box (`UpdateBox`)

For expanding flows (blast waves, disrupted stars), expand the computational box dynamically with `source/3D/GeometryCommon/UpdateBox.hpp`:

```cpp
#include "source/3D/GeometryCommon/UpdateBox.hpp"

// Global timesteps (e.g. every 7 cycles):
UpdateBox(tess, sim,
    0.5,             // min_velocity: track cells moving faster than this
    1e-5,            // volume_fraction: controls cell density in expanded region
    reference_cell   // state for newly inserted outer cells
);
```

In individual-timestep mode, check `BoxGrowthDue(sim, min_velocity)`, call `simulation.RequestSynchronizedIndividualEvent()`, and invoke `UpdateBoxSynchronized(...)` on the synchronized event (delegating to `Simulation::GrowDomainAtSynchronizedIndividualState` and calling `simulation.NotifyDomainChanged()`).

## Conservation & Regression Coverage

- `amr_random` -- Random refine/remove conservation (serial `<= 1e-8`, MPI `<= 1e-6`)
- `amr_distributed_clip` -- Imbalanced 64-rank distributed `clipCells` conservation (`<= 1e-6`)
- `amr_neighbor_remove_high_coordinate` -- Cross-rank adjacent removal at coordinates near `3000` and convex-hull verification
- `amr_random_individual` -- Event-local `AMR3D::ApplyIndividual` conservation on partial meshes
- `individual_box_growth` -- Synchronized box growth under individual timesteps

## See Also

- [Individual Timesteps](Individual-Timesteps) -- Local AMR and synchronized domain growth
- [Mesh and Tessellation](Mesh-and-Tessellation) -- Voronoi tessellation and MadVoro builders
- [MPI Parallelism](MPI-Parallelism) -- Load balancing and migration buffers
- [Regression Test Catalog](Regression-Test-Catalog) -- AMR regression test details
