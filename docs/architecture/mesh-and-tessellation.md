# Mesh and Tessellation

RICH uses a 3D Voronoi tessellation (**MadVoro**) as its primary computational mesh, and also supports a static 3D Cartesian mesh (**MadCart**) through the same `Tessellation3D` interface. Voronoi mesh generators can move with the fluid (Lagrangian), remain fixed (Eulerian), or use hybrid regularization (`RoundCells3D`).

## Tessellation Adapters and Submodules

The 3D mesh stack lives under `source/3D/tessellation/`:

- **`Tessellation3D`** (`source/3D/tessellation/Tessellation3D.hpp`): abstract 3D mesh interface consumed by all RICH physics modules.
- **`Voronoi3D`** (`source/3D/tessellation/Voronoi3D.hpp`): RICH adapter wrapping `MadVoro::Voronoi3D<Vector3D>` (from the **MadVoro** submodule in `source/3D/tessellation/voronoi/`). Access the underlying MadVoro engine via `tess.engine()`.
- **`Cartesian3D`** (`source/3D/tessellation/Cartesian3D.hpp`): RICH adapter wrapping `MadCart::CartesianMesh3D<Vector3D>` (from the **MadCart** submodule in `source/3D/tessellation/cartesian/`), providing a static uniform 3D Cartesian grid (`Cartesian3D(ll, ur, nx, ny, nz)`).
- **`WedgeVoronoi3D`** (`source/newtonian/three_dimensional/wedge/Wedge3D.hpp`): specialized `Voronoi3D` subclass for thin 3D axisymmetric wedges.

### Basic `Voronoi3D` Usage

```cpp
#include "source/3D/tessellation/Voronoi3D.hpp"

Vector3D ll(-1, -1, -1), ur(1, 1, 1);  // computational domain box
Voronoi3D tess(ll, ur);

#ifdef RICH_MPI
tess.BuildParallel(points);
#else
tess.Build(points);
#endif
```

### `Tessellation3D` Interface

Key methods on `Tessellation3D`:

| Method | Description |
|--------|-------------|
| `GetPointNo()` | Number of owned local mesh points (built in the current mesh) |
| `GetAllPointsNo()` | Total owned local points (including unbuilt cells during partial builds) |
| `GetTotalPointNumber()` | Owned points + 4 bounding/unused slots + ghosts |
| `GetMeshPoint(i)` | Generator coordinates of point `i` |
| `GetVolume(i)` | Volume of cell `i` |
| `GetWidth(i)` | Effective cell width of cell `i` |
| `GetCellCM(i)` | Center of mass of cell `i` |
| `GetCellFaces(i)` | List of face indices bounding cell `i` |
| `GetNeighbors(i)` | List of neighbor cell/ghost indices sharing a face with cell `i` |
| `GetTotalFacesNumber()` | Total number of faces |
| `GetFaceNeighbors(face)` | Pair `(first, second)` of cells sharing `face` |
| `GetArea(face)` | Area of `face` |
| `FaceCM(face)` / `Normal(face)` | Face centroid and unit normal |
| `BoundaryFace(face)` / `IsGhostPoint(i)` | Domain-boundary face and ghost-point predicates |
| `Build` / `BuildPartially` | Serial full and partial mesh builds |
| `BuildParallel` / `BuildPartiallyParallel` | MPI full and partial mesh builds (with optional weights and rebalance/exchange flags) |
| `SetPeriodic(px, py, pz)` | Configure periodic boundary axes |
| `SetThreadSubdomains(count)` | Configure intra-rank thread subdomain count |

## MadVoro Architecture

Inside `source/3D/tessellation/voronoi/`, MadVoro separates distributed ghost orchestration from local cell construction and geometry extraction:

### `DistributedBuilder` and Selectable `LocalBuilder`s

`MadVoro::DistributedBuilder<PointT>` (`source/3D/tessellation/voronoi/builder/DistributedBuilder.hpp`) builds each rank's Voronoi cells through a `LocalBuilder<PointT>` strategy, bringing needed ghost points round by round (from carried ghosts, local/mirror/periodic points, and remote MPI ranks via `GhostSearch` and `GhostExchange`), then finishing raw faces into `FlatVoronoi` via `Geometry::FaceStage`.

Two local cell builders are selectable via `MadVoro::Voronoi3D<Vector3D>::SetCellBuilder(...)`:

1. **`CellBuilder::Delaunay`** (default) — **`DelaunayLocalBuilder`** (`builder/DelaunayLocalBuilder.hpp`):
   - Builds the 3D Delaunay tetrahedralization (`delaunay/Delaunay3D.hpp`) using exact adaptive geometric predicates (`utils/Predicates3D.hpp`) and derives Voronoi vertices as tetrahedron circumcenters (with high-precision fallback in `geometry/HiPrecisionCircumcenter.hpp`).
   - Geometry extraction (`ComputeCircumcenters`, `BuildRawFaces`, `FaceStage`) runs via VOLT (`madvoro.geometry.*`) on `Serial`, `OpenMP`, or `Device` (GPU).
   - **Zero-copy `Backend::Serial` fast path**: When `madvoro.geometry.circumcenters` and `madvoro.geometry.faces` run on `VOLT::Backend::Serial`, `DelaunayLocalBuilder::Finish` skips building `FlatMesh`, computes circumcenters and builds raw faces in a single direct pass (`BuildPointRawFaces` + `RawFacePushSink`), and `DistributedBuilder::OneDomainOutput` releases temporary `FlatVoronoi`/`FlatMesh` buffers immediately.

2. **`CellBuilder::Clipping`** — **`ClippingLocalBuilder`** (`builder/ClippingLocalBuilder.hpp`):
   - Constructs each Voronoi cell independently by clipping an initial bounding cube against domain walls and neighbor half-space bisectors (Ray et al. 2018), executed in `VOLT::Stage("madvoro.build.clipping")` via `Geometry::ClipExecutor`.
   - Allows the entire per-cell clipping stage (`madvoro.build.clipping`) to run on `Serial`, `OpenMP`, or `Device` (GPU) without a global Delaunay tetrahedralization.

```cpp
// Opt into the clipping builder on the underlying MadVoro engine:
tess.engine().SetCellBuilder(MadVoro::Voronoi3D<Vector3D>::CellBuilder::Clipping);
```

### Intra-Rank Thread Subdomains (`SetThreadSubdomains`)

Each MPI rank can further partition its owned cells along a Hilbert curve into `count` subdomains built concurrently on host threads and merged (`subdomains/MergeSubdomains.hpp`):

```cpp
tess.SetThreadSubdomains(8);  // 0 or 1 builds as a single domain
```

This is also driven by the `madvoro.build.subdomains` VOLT feature (`voronoi-subdomains` in `submit/features/madvoro.json`). Note:
- Each thread subdomain builds its own geometry serially on its assigned host thread regardless of `madvoro.geometry` (GPU geometry runs only when thread subdomains are disabled).
- Wedge mode automatically falls back to a single-domain `DelaunayLocalBuilder`.

### Wedge Plane-Mesh and Plane-Faces Modes

For thin 3D axisymmetric wedges (`source/newtonian/three_dimensional/wedge/Wedge3D.hpp`), all generators lie on `z = 0` between two tilted walls `z = ±y tan(alpha)`. `WedgeVoronoi3D` exposes four `WedgeMesh` modes configuring MadVoro's `SetGeneratorPlane`, `SetAlwaysMirroredFaces`, `SetPlaneFaces`, and `SetPlaneMesh`:

| `WedgeMesh` Mode | Behavior |
|------------------|----------|
| `WedgeMesh::Generic` | Standard 3D MadVoro build |
| `WedgeMesh::InPlaneSearch` | Mirrors every local generator across both walls up front and searches MPI ghosts using circumsphere intersections on `z = 0` |
| `WedgeMesh::PlaneFaces` | `InPlaneSearch` plus exact cell faces constructed by extending each 2D in-plane Voronoi polygon between the two wedge walls (`BuildPlaneFacesRaw`), eliminating thin sliver faces |
| `WedgeMesh::PlaneMesh` | `PlaneFaces` plus a 2D Delaunay triangulation (`delaunay/Delaunay2D.hpp`) of the `z = 0` generators instead of a degenerate 3D Delaunay with co-spherical wall mirrors |

### VOLT Features in MadVoro

| Feature | Scope | Backends |
|---------|-------|----------|
| `madvoro.build.points` | Point distribution, Hilbert ordering, octree / `FlatOctTreeFinder` | `serial`, `openmp` |
| `madvoro.build.ghosts` | Initial radii and remote ghost search replies | `serial`, `openmp` |
| `madvoro.build.subdomains` | Intra-rank Hilbert thread subdomains | `serial`, `openmp` |
| `madvoro.build.cells` | Cell/face copy and output packing | `serial`, `openmp` |
| `madvoro.build.clipping` | Per-cell half-space clipping (`ClippingLocalBuilder` / `ClipExecutor`) | `serial`, `openmp`, `gpu` |
| `madvoro.geometry.circumcenters` | Tetrahedron circumcenters (Voronoi vertices) | `serial`, `openmp`, `gpu` |
| `madvoro.geometry.faces` | Voronoi face vertices, areas, centroids | `serial`, `openmp`, `gpu` |
| `madvoro.geometry.moments` | Cell volumes and centers of mass | `serial`, `openmp`, `gpu` |

## Point Motion Strategies

Mesh generator velocities are set via the `PointMotion3D` interface (`source/newtonian/three_dimensional/point_motion_3d.hpp`):

### `Lagrangian3D`

Points move at the local fluid velocity (`source/newtonian/three_dimensional/Lagrangian3D.hpp`), minimizing numerical advection errors and naturally adapting resolution in compressed regions.

### `Eulerian3D`

Points remain fixed (`source/newtonian/three_dimensional/eulerian_3d.hpp`), eliminating mesh distortion at the cost of Eulerian advection diffusion.

### `RoundCells3D`

Hybrid Arepo-style regularization (`source/newtonian/three_dimensional/RoundCells3D.hpp`): starts from a base motion (typically `Lagrangian3D`) and adds a steering correction toward cell centroids plus a Jacobi neighbor-approach `SlowDownAll` pass so cells stay round without tangling:

```cpp
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"

Lagrangian3D base_motion;
RoundCells3D pm(base_motion, eos);
// Optional: pm.SetRelativeVelocitySpeed(true); // Galilean-invariant relative speed scaling
// Optional: pm.SetBoundarySpeed(...);          // extra speed scale (e.g., wedge axis)
```

Other `PointMotion3D` implementations include `LMotion3D` (`Lmotion3D.hpp`) and `WedgePointMotion3D` (`wedge/Wedge3D.hpp`).

## Mesh Generation and Smoothing

Initial 3D generator distributions are provided in `source/misc/mesh_generator3D.hpp` (and 1D `linspace` in `source/misc/mesh_generator.hpp`):

| Function | Description |
|----------|-------------|
| `CartesianMesh(nx, ny, nz, ll, ur, degeneracy_break = 0.0)` | Uniform 3D Cartesian lattice with optional deterministic hash jitter to break co-spherical Delaunay ties |
| `RandRectangular(PointNum, ll, ur)` | Uniform random points in a box `[ll, ur]` |
| `RandSphereR(PointNum, ll, ur, Rmin, Rmax, center = Vector3D())` | Random points in a spherical shell (uniform in `r`) |
| `RandSphereR1(...)` / `RandSphereR2(...)` / `RandSphereRa(..., a, center)` | Power-law radial distributions inside a spherical shell |
| `CubedSphereSurface(Radius, N_per_edge, center, Niterations)` | Relaxed cubed-sphere surface points |
| `GenerateSphericalShellMesh3D(ll, ur, options, diagnostics)` | Deterministic concentric spherical shells with guard layers |
| `RandSphereSurface` / `RandSphereSurfaceRounded` / `fibonacci_sphere_directions` | Uniform or Fibonacci-lattice directions on a sphere |
| `linspace(xmin, xmax, N)` (`mesh_generator.hpp`) | Uniform 1D grid |

### Mesh Smoothing: `RoundGrid3D`

`source/3D/GeometryCommon/RoundGrid3D.hpp` provides Lloyd-like Voronoi relaxation (`RoundGrid3D`, `RoundGrid3DSingle`, and `RoundGridSphere3D`):

```cpp
#include "source/3D/GeometryCommon/RoundGrid3D.hpp"

// 10 iterations of Voronoi centroid relaxation
points = RoundGrid3D(points, ll, ur, 10);
```

## MPI Distribution and Load Balancing

In MPI builds, domain decomposition, space-filling-curve ordering, and load balancing live in the **MeshDecomposer3D** submodule (`source/3D/tessellation/MeshDecomposer3D/`):

- **Hilbert Curve Load Balancing (default)**: `HilbertLoadBalancer<PointT>` (`load_balancing/HilbertLoadBalancer.hpp`) and `HilbertPointsManager` (`points_manager/HilbertPointsManager.hpp`) order points along a 3D Hilbert curve (`hilbert/HilbertOrder3D.hpp`), partition weighted work across ranks, and maintain routing via `EnvironmentAgent` (`environment/hilbert/DistributedOctEnvAgent.hpp`, `HilbertTreeEnvAgent.hpp`). `HilbertLoadBalancer` also supports rectangular Hilbert convertors, geometric indexing kernels (`kernels/`), and segmented ownership for Individual Time Steps.
- **1D Slab Load Balancing**: `OneDimensionalLoadBalancer<PointT>` (`load_balancing/OneDimensionalLoadBalancer.hpp`) partitions points along a single coordinate axis (`Axis::X`, `Axis::Y`, or `Axis::Z`).
- **ParMETIS note**: `source/3D/tessellation/loadBalancing/ParMETISLoadBalancer.hpp` is currently only an unimplemented stub header; active MPI runs use `MeshDecomposer3D`'s Hilbert or 1D load balancers.

## Spatial Data Structures

Reusable spatial trees live in the **spatial_ds** submodule (`source/utils/spatial_ds/`) and MadVoro's range-finder layer:

- `source/utils/spatial_ds/OctTree/OctTree.hpp` & `DistributedOctTree/DistributedOctTree.hpp`
- `source/utils/spatial_ds/KDTree/KDTree.hpp`
- `source/utils/spatial_ds/RangeTree/RangeTree.hpp`, `GroupTree/GroupTree.hpp`, `GroupRangeTree/GroupRangeTree.hpp`, `AVLTree/AVL.hpp`
- `source/3D/tessellation/voronoi/range/FlatOctTreeFinder.hpp` (thread-safe flat octree used during MadVoro ghost searches)

These structures underpin Voronoi ghost queries, Barnes-Hut gravity trees, and Monte Carlo particle lookups.
