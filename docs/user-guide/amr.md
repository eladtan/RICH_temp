# Adaptive Mesh Refinement (AMR)

RICH supports adaptive mesh refinement in 3D, allowing cells to be refined (split) or removed (merged) during a simulation to concentrate resolution where it is needed.

## Overview

AMR in RICH operates directly on the 3D Voronoi mesh (`source/newtonian/three_dimensional/AMR3D.hpp`):

- **Refinement:** Splitting a cell by inserting a new mesh point along a chosen direction (or at an explicit position)
- **Removal (coarsening):** Merging unnecessary or overly small cells by removing mesh points and conservatively redistributing their overlapping volume to neighboring cells

Both operations remap conserved quantities (mass, momentum, energy, radiation energy, and tracers) via exact 3D polyhedral clipping (`PolyClip`).

## Key Classes

| Class | Purpose |
|-------|---------|
| `AMR3D` | Main AMR driver orchestrating refinement, removal, polyhedral clipping, and remapping |
| `CellsToRefine3D` | Abstract base class selecting cells to refine and split directions/positions |
| `CellsToRemove3D` | Abstract base class selecting cells to remove with priority merits |
| `AMRCellUpdater3D` / `SimpleAMRCellUpdater3D` | Converts remapped conserved variables back to primitives (relativistic variant: `SimpleAMRCellUpdaterSR3D`) |
| `AMRExtensiveUpdater3D` / `SimpleAMRExtensiveUpdater3D` | Converts primitives + slopes to conserved extents on split children (relativistic variant: `SimpleAMRExtensiveUpdaterSR3D`) |

## Refinement Criteria

Implement `CellsToRefine3D::ToRefine`, returning a pair of `(indices, directions)` where `directions` gives the split direction per cell (or may be left empty to use the default offset, or specify absolute new-point coordinates when `absolute_refine_positions = true` in `AMR3D`):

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
        std::vector<Vector3D> directions;
        for (size_t i = 0; i < tess.GetPointNo(); ++i) {
            double mass = cells[i].density * tess.GetVolume(i);
            if (mass > max_mass_)
                to_refine.push_back(i);
        }
        return {to_refine, directions};
    }
};
```

Common refinement strategies:

| Strategy | Criterion |
|----------|-----------|
| Mass-based | Refine cells exceeding a target mass threshold |
| Gradient-based | Refine near strong gradients (density, pressure, radiation) |
| Region-based | Refine within a geometric region of interest |
| Jeans-based | Refine to resolve the Jeans length in self-gravitating flows |

## Removal Criteria

Implement `CellsToRemove3D::ToRemove`, returning a pair of `(indices, merits)`. When two neighboring cells are both marked for removal, the merit breaks ties (preventing adjacent simultaneous removals):

```cpp
class RemoveSmall : public CellsToRemove3D {
    double min_volume_;
public:
    explicit RemoveSmall(double min_volume) : min_volume_(min_volume) {}

    std::pair<std::vector<size_t>, std::vector<double>> ToRemove(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& /*cells*/,
        double /*time*/) const override
    {
        std::vector<size_t> to_remove;
        std::vector<double> merits;
        for (size_t i = 0; i < tess.GetPointNo(); ++i) {
            double vol = tess.GetVolume(i);
            if (vol < min_volume_) {
                to_remove.push_back(i);
                merits.push_back(min_volume_ / vol);
            }
        }
        return {to_remove, merits};
    }
};
```

## Using AMR in a Simulation

`AMR3D::operator()` operates on a `Simulation` object (updating `cells`, `extensives`, and the tessellation in place):

```cpp
#include "source/newtonian/three_dimensional/AMR3D.hpp"

// Define criteria
MassRefine refiner(max_mass);
RemoveSmall remover(min_volume);

// Create AMR driver
AMR3D amr(eos, refiner, remover, interp);

// In the time loop: apply AMR periodically
if (simulation.GetCycle() % 10 == 0)
    amr(simulation);
```

### Constructor Options and Tuning

```cpp
AMR3D(EquationOfState const& eos,
      CellsToRefine3D const& refine,
      CellsToRemove3D const& remove,
      SpatialReconstruction3D& interp,
      AMRCellUpdater3D* cu = nullptr,
      AMRExtensiveUpdater3D* eu = nullptr,
      bool distribute_clips = true,
      bool absolute_refine_positions = false);
```

- `distribute_clips` (default `true`, toggled via `amr.SetDistributeClips(bool)`): offloads expensive 3D polyhedral clipping across idle MPI ranks when refinement/removal is spatially concentrated. See [Distributed AMR Clip Cells](../distributed_amr_clipcells.md) for details.
- `absolute_refine_positions` (default `false`): when `true`, the vectors returned by `CellsToRefine3D::ToRefine` are interpreted as absolute coordinates for the inserted generators rather than unit split directions (useful for strongly anisotropic cells such as 1D slabs).
- `amr.SetRemovalPartitionLimit(double limit)`: sets the maximum allowed relative volume-overlap mismatch before removal throws (default `1e-5`; below the limit, overlaps are rescaled to conserve exactly).
- `amr.GetLastChangeSet()`: returns the `IndividualAMRChangeSet` of topology changes accepted in the most recent call.
- **Individual timesteps**: register an event-local callback via `simulation.SetIndividualAMR(...)` calling `amr.ApplyIndividual(simulation, context)`. See [Individual Timesteps > Local AMR](individual-timesteps.md#local-amr).
- **Coupled Monte Carlo radiation**: if using `RadiationMCStep`, call `mc_step->afterMeshChange()` after an AMR call so photons are relocated into their new cells.
- **Scheduled remeshing**: for full-mesh regeneration from a custom point generator (rather than local split/merge), register a `RemeshStep` (`source/newtonian/three_dimensional/simulation/steps/RemeshStep.hpp`).

## Conservation Properties

AMR operations in RICH conservatively remap:

- **Mass**: Total mass before and after refinement/removal is preserved
- **Momentum**: Total momentum is conserved
- **Energy**: Total energy (kinetic + internal) and radiation energies are conserved

The `amr_random` regression test (`regression_tests/cases/amr_random/test.cpp`) verifies this property, requiring maximum relative drift below `1e-8` (serial) or `1e-6` (MPI) and bounding volume growth below `3.0`.

## Dynamic Domain Box

For simulations where the region of interest expands over time (e.g., blast waves or disrupted stars), `UpdateBox` (`source/3D/GeometryCommon/UpdateBox.hpp`) expands the computational box dynamically:

```cpp
#include "source/3D/GeometryCommon/UpdateBox.hpp"

// Global stepping (e.g. every 7 cycles):
UpdateBox(tess, simulation,
    0.5,             // min_velocity -- track cells moving faster than this
    1e-5,            // volume_fraction -- target volume fraction for fill cells
    reference_cell   // primitive state for new fill cells
);

// After box update, recalculate box volume if needed by your criteria
auto box = simulation.getTessellation().GetBoxCoordinates();
double newvol = (box.second.x - box.first.x)
              * (box.second.y - box.first.y)
              * (box.second.z - box.first.z);
```

When any cell faster than `min_velocity` comes within five times the largest such cell width of a domain wall, `UpdateBox` moves that wall outward by the same distance, fills the newly opened volume with `reference_cell`, rebuilds the tessellation with rebalancing, and recomputes extensives.

In individual-timestep mode, use `BoxGrowthDue(simulation, min_velocity)` to detect when growth is needed, request a synchronized event (`simulation.RequestSynchronizedIndividualEvent()`), and call `UpdateBoxSynchronized(tess, simulation, min_velocity, volume_fraction, reference_cell, &report)` at the synchronized event (see [Individual Timesteps > Box growth](individual-timesteps.md#box-growth)).

## Performance Notes

- AMR rebuilds the Voronoi tessellation; balance refinement frequency against accuracy needs (typically every ~10 cycles in production runs).
- Over-refinement can rapidly increase cell count and memory usage; pair refinement criteria with hysteretic removal criteria and/or cell-count caps.
- Keep `distribute_clips = true` (default) in MPI runs with localized refinement so clip work is shared across ranks.
