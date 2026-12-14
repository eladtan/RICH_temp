# Mesh and Tessellation

RICH uses a 3D Voronoi tessellation (**MadVoro**) as its primary computational mesh, and also supports a static 3D Cartesian mesh (**MadCart**, `Cartesian3D`) and axisymmetric 3D wedges (`WedgeVoronoi3D`) through the same `Tessellation3D` interface. Domain decomposition and spatial search live in **MeshDecomposer3D** (`source/3D/tessellation/MeshDecomposer3D/`) and **spatial_ds** (`source/utils/spatial_ds/`).

## Tessellation Adapters (`source/3D/tessellation/`)

- **`Tessellation3D`** (`source/3D/tessellation/Tessellation3D.hpp`): abstract 3D mesh interface consumed by all RICH physics modules.
- **`Voronoi3D`** (`source/3D/tessellation/Voronoi3D.hpp`): RICH adapter wrapping `MadVoro::Voronoi3D<Vector3D>` (`source/3D/tessellation/voronoi/`). Access the underlying MadVoro engine via `tess.engine()`.
- **`Cartesian3D`** (`source/3D/tessellation/Cartesian3D.hpp`): RICH adapter wrapping `MadCart::CartesianMesh3D<Vector3D>` (`source/3D/tessellation/cartesian/`), providing a static uniform 3D Cartesian grid (`Cartesian3D(ll, ur, nx, ny, nz)`).
- **`WedgeVoronoi3D`** (`source/newtonian/three_dimensional/wedge/Wedge3D.hpp`): specialized `Voronoi3D` subclass for thin 3D axisymmetric wedges.

```cpp
#include "source/3D/tessellation/Voronoi3D.hpp"

Vector3D ll(-1, -1, -1), ur(1, 1, 1);
Voronoi3D tess(ll, ur);

#ifdef RICH_MPI
tess.BuildParallel(points);
#else
tess.Build(points);
#endif
```

### Key `Tessellation3D` Methods

| Method | Description |
|--------|-------------|
| `GetPointNo()` | Number of local owned mesh points |
| `GetMeshPoint(i)` | Position of generator `i` |
| `GetVolume(i)` | Volume of cell `i` |
| `GetCellCM(i)` | Center of mass (centroid) of cell `i` |
| `GetCellFaces(i)` | Face indices belonging to cell `i` |
| `GetNeighbors(i)` | Neighboring cell indices of cell `i` |
| `GetFaceNeighbors(face)` | Pair of cell indices sharing `face` |
| `GetTotalFacesNumber()` | Total number of faces |
| `GetArea(face)` | Area of `face` |
| `CalcFaceVelocity(point_velocities)` | Face velocities induced by generator motion |
| `GetBoxCoordinates()` | Domain bounding box `(ll, ur)` |
| `BoundaryFace(face)` / `NearBoundary(i)` | Boundary queries |

## MadVoro Builders, Thread Subdomains, and VOLT Backends

MadVoro organizes parallel and local Voronoi construction through `DistributedBuilder` (`builder/DistributedBuilder.hpp`) and pluggable local builders:

### Cell Builders (`SetCellBuilder`)

Select how local Voronoi cells are constructed on the underlying MadVoro engine via `tess.engine().SetCellBuilder(...)`:

```cpp
tess.engine().SetCellBuilder(MadVoro::Voronoi3D<Vector3D>::CellBuilder::Clipping);
```

| Builder | Class | Description |
|---------|-------|-------------|
| `CellBuilder::Delaunay` (default) | `DelaunayLocalBuilder` | Builds a 3D Delaunay tetrahedralization (`Delaunay3D`, exact Shewchuk geometric predicates in `utils/Predicates3D.hpp`), extracts `FlatMesh`, and computes circumcenters, raw faces, areas, volumes, and centroids through VOLT geometry stages (`Geometry.cpp`, `FaceStage.hpp`, `FlatVoronoi`). When `madvoro.geometry.circumcenters` and `madvoro.geometry.faces` run on `VOLT::Backend::Serial`, a zero-copy fast path skips building `FlatMesh` and computes circumcenters and raw faces directly. |
| `CellBuilder::Clipping` | `ClippingLocalBuilder` | Constructs each Voronoi cell independently by half-space plane clipping (`ClipExecutor.hpp`, VOLT feature `madvoro.build.clipping`) on `Serial`, `OpenMP`, or `Device` (GPU) without a global Delaunay tetrahedralization. |

### Thread Subdomains (`SetThreadSubdomains`)

```cpp
tess.SetThreadSubdomains(num_threads);  // 0 or 1 builds as one domain
```

Splits each MPI rank's local domain along a Hilbert curve into `num_threads` spatial subdomains built concurrently on OpenMP threads (`madvoro.build.subdomains`) and merged (`subdomains/MergeSubdomains.hpp`). Each subdomain builds its own geometry serially on its assigned thread; when thread subdomains are disabled, the VOLT geometry stages (`madvoro.geometry.circumcenters`, `.faces`, `.moments`) can run on OpenMP threads or GPU (`VOLT_CONFIG`). Wedge mode automatically falls back to a single-domain `DelaunayLocalBuilder`.

See [GPU and Threading](GPU-and-Threading) for configuring `madvoro.build.*` (including `madvoro.build.clipping`) and `madvoro.geometry.*` via `VOLT_CONFIG`.

### Partial Builds (`BuildPartially` / `BuildPartiallyParallel`)

Used by [Individual Timesteps](Individual-Timesteps) (`AutoPartial` policy) to construct Voronoi cells only for active cells and their two-cell reconstruction closure while keeping all predicted generators geometrically eligible:

```cpp
tess.BuildPartially(allPoints, indicesToBuild);
// MPI: BuildPartiallyParallel(...)
```

During suppressed-exchange partial parallel builds, `MeshDecomposer3D` routes ghost sphere-range queries through a distributed octree of actual point positions so drifting generators never miss cross-rank neighbors.

### Periodic Boundaries and Wedge / Plane-Mesh Mode

- **Periodic boxes:** On RICH's `Voronoi3D` adapter (`source/3D/tessellation/Voronoi3D.hpp`), configure per-axis periodicity with `tess.SetPeriodic(bool x, bool y, bool z)` (query with `tess.GetPeriodic()`, `tess.HasPeriodic()`, `tess.WrapPeriodicPoint(...)`, `tess.IsPeriodicImage(...)`, `tess.ResolvePeriodicImageIndex(...)`; these delegate to `SetPeriodicBoundaries` etc. on `tess.engine()`).
- **Axisymmetric wedge / plane-mesh modes (`WedgeVoronoi3D`):** For thin 3D wedges (`source/newtonian/three_dimensional/wedge/Wedge3D.hpp`) with generators on `z = 0` between walls `z = ±y tan(alpha)`, `WedgeVoronoi3D` configures MadVoro's `SetGeneratorPlane`, `SetAlwaysMirroredFaces`, `SetPlaneFaces`, and `SetPlaneMesh` via four `WedgeMesh` modes:
  - `WedgeMesh::Generic` — standard 3D MadVoro build
  - `WedgeMesh::InPlaneSearch` — mirrors generators across both walls up front and searches MPI ghosts via `z = 0` circumsphere intersections
  - `WedgeMesh::PlaneFaces` — `InPlaneSearch` plus exact cell faces constructed by extending each 2D Voronoi polygon between the wedge walls (`BuildPlaneFacesRaw`), eliminating thin sliver faces
  - `WedgeMesh::PlaneMesh` — `PlaneFaces` plus a 2D Delaunay triangulation (`delaunay/Delaunay2D.hpp`) on `z = 0` instead of a degenerate 3D Delaunay with co-spherical wall mirrors

## Point Motion Strategies (`PointMotion3D`)

| Class | Header | Behavior |
|-------|--------|----------|
| `Lagrangian3D` | `source/newtonian/three_dimensional/Lagrangian3D.hpp` | Points move at fluid velocity; minimal advection error, natural resolution concentration, but cells can elongate in shear flows |
| `Eulerian3D` | `source/newtonian/three_dimensional/eulerian_3d.hpp` | Static mesh (`MovedPoints() == false`, skips rebuilds); no tangling, higher advection diffusion |
| `RoundCells3D` | `source/newtonian/three_dimensional/RoundCells3D.hpp` | **Recommended default:** Wraps a base motion (typically `Lagrangian3D`) and adds a centroid-centering correction (Springel 2010 / Arepo style) to keep cells round |
| `LMotion3D` | `source/newtonian/three_dimensional/Lmotion3D.hpp` | Lloyd centroid-relaxation motion |

```cpp
Lagrangian3D base_motion;
RoundCells3D pm(base_motion, eos);
```

## Mesh Generation and Relaxation

Point generators live in `source/misc/mesh_generator3D.hpp` (and `mesh_generator.hpp` for 1D):

| Function | Description |
|----------|-------------|
| `RandRectangular(N, ll, ur)` | Random points in `[ll, ur]` |
| `RandSphereR(N, ll, ur, Rmin, Rmax, center)` | Random points in a spherical shell |
| `RandSphereR2(N, ll, ur, Rmin, Rmax, center)` | $r^2$-weighted spherical distribution |
| `CartesianMesh(nx, ny, nz, ll, ur)` | Regular 3D Cartesian grid |
| `linspace(xmin, xmax, N)` | Uniform 1D grid |

Smooth random initial point distributions with Lloyd relaxation (`source/3D/GeometryCommon/RoundGrid3D.hpp`):

```cpp
points = RoundGrid3D(points, ll, ur, 10);  // 10 Lloyd iterations
```

## Load Balancing and Spatial Data Structures

- **Hilbert curve (default):** Space-filling curve ordering via `MeshDecomposer3D` (`HilbertOrder3D`, `HilbertPointsManager`, `HilbertLoadBalancer`). Fast, preserves spatial locality, no external dependencies. Supports rectangular Hilbert convertors, geometric kernels, and segmented Hilbert ownership for individual timesteps.
- **1D slab balancer:** `OneDimensionalLoadBalancer` (`MeshDecomposer3D/load_balancing/OneDimensionalLoadBalancer.hpp`) partitions points along `Axis::X`, `Axis::Y`, or `Axis::Z`.
- **ParMETIS note:** `source/3D/tessellation/loadBalancing/ParMETISLoadBalancer.hpp` is currently an unimplemented stub; active MPI runs use `MeshDecomposer3D`'s Hilbert or 1D load balancers.
- **Spatial queries:** Octree, KD-tree, and range-tree finders live in the `spatial_ds` submodule (`source/utils/spatial_ds/`) and MadVoro's `range/FlatOctTreeFinder.hpp` / `range/finders/`.
- **Memory management:** `tess.engine().ReleaseMemory()` and `tess.engine().ShrinkToFit()` release spare capacity after rebuilds. Build stage timings can be printed with `--timing` (`-DTIMING`).

## See Also

- [GPU and Threading](GPU-and-Threading) -- `madvoro.build.*` and `madvoro.geometry.*` VOLT backends
- [MPI Parallelism](MPI-Parallelism) -- Distributed Voronoi construction and ghost exchanges
- [Individual Timesteps](Individual-Timesteps) -- `AutoPartial` Voronoi construction
- [AMR](AMR) -- Refining, removing, and `UpdateBox`
