# MPI Parallelism

RICH supports distributed-memory parallelism via MPI, and composes cleanly with intra-rank CPU threading (`OpenMP`) and GPU offload (`Device`/Kokkos) through VOLT. This document describes the parallel domain decomposition, load balancing, communication primitives, parallel I/O, and parallel physics backends.

## Overview

When built with an MPI configuration (any `CONFIG` containing `MPI`, e.g. `gnuReleaseMPI` or `intelReleaseMPI`), CMake defines `RICH_MPI` together with the submodule macros `__WITH_MPI`, `STORM_WITH_MPI`, `MADVORO_WITH_MPI`, and `SPATIAL_DS_WITH_MPI`. MPI-specific code is guarded by `#ifdef RICH_MPI`, allowing the same application code to build in both serial and parallel modes.

## Domain Decomposition

RICH uses spatial domain decomposition: each MPI rank owns a disjoint subset of mesh generators and their associated cells.

### Initial Point Distribution

Initial points are typically generated on rank 0 and spread evenly across all ranks with `MPI_Spread` (from `source/utils/mpi_utils/mpi_collectives.hpp`, included via `source/mpi/mpi_commands.hpp`), then partitioned by `Voronoi3D::BuildParallel`:

```cpp
std::vector<Vector3D> points;
if (rank == 0)
    points = RandRectangular(Np, ll, ur);

#ifdef RICH_MPI
points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif

Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
tess.BuildParallel(points);
#else
tess.Build(points);
#endif
```

### Ghost Cells

Across MPI rank boundaries, MadVoro automatically determines and imports remote neighbor generators (ghost points) needed to close every owned Voronoi cell:
- Owned cells are indexed `0 .. tess.GetPointNo() - 1`.
- Four unused/bounding point slots sit at `GetPointNo() .. GetPointNo() + 3`.
- Ghost points (MPI neighbors, domain-wall mirrors, and periodic images) follow up to `tess.GetTotalPointNumber() - 1`.
- `MPI_exchange_data(tess, cells, true)` synchronizes primitive/state values into ghost slots using `tess.GetDuplicatedProcs()`, `tess.GetDuplicatedPoints()`, and `tess.GetGhostIndeces()`, packing and unpacking each correspondent concurrently via `VOLT::HostParallelFor("rich.hydro.exchange", ...)`.

## Load Balancing (`MeshDecomposer3D`)

Domain partitioning, routing, and weighted load balancing are implemented in the **MeshDecomposer3D** submodule (`source/3D/tessellation/MeshDecomposer3D/`):

### Hilbert Curve Load Balancer (Default)

`HilbertLoadBalancer<PointT>` (`source/3D/tessellation/MeshDecomposer3D/load_balancing/HilbertLoadBalancer.hpp`) maps 3D points to a 1D space-filling Hilbert curve (`hilbert/HilbertOrder3D.hpp`, `hilbert/rectangular/HilbertRectangularConvertor3D.hpp`) and divides the curve into equal-weight intervals (one or more segments per rank):

- `points_manager/HilbertPointsManager.hpp` manages point migration and imbalance checks (`ShouldRebalance`, `Rebalance`).
- `environment/hilbert/DistributedOctEnvAgent.hpp` and `HilbertTreeEnvAgent.hpp` answer spatial rank-ownership and range-intersection queries during parallel tessellation and gravity solves.
- `kernels/` provides geometric coordinate transformations (`IndexingKernel3D`) for non-cubic or spherical domains.
- Supports weighted rebalancing (e.g., driven by `CostCalculator3D` / IMC measured costs) and segmented Hilbert ownership for Individual Time Steps.

### 1D Slab Load Balancer

`OneDimensionalLoadBalancer<PointT>` (`source/3D/tessellation/MeshDecomposer3D/load_balancing/OneDimensionalLoadBalancer.hpp`) partitions points into contiguous slabs along `Axis::X`, `Axis::Y`, or `Axis::Z`, useful for quasi-1D problems.

### `Simulation` Load-Balance Coordination

`Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`) lets multiple physics packages share or switch load balancers (`storeLoadBalance`, `setCurrentLoadBalance`, `PresetLoadBalance`) and register extra per-cell arrays (`addMigrationBuffer`) so all cell-aligned state migrates together whenever cells change rank.

> **Note:** `source/3D/tessellation/loadBalancing/ParMETISLoadBalancer.hpp` is currently only an empty placeholder stub; production MPI runs use `MeshDecomposer3D`'s Hilbert or 1D load balancers.

## Communication Primitives

### `mpi_utils` Submodule (`source/utils/mpi_utils/`)

Low-level, type-safe MPI primitives live in the header-only **mpi_utils** submodule (`source/utils/mpi_utils/mpi_commands.hpp`):

- **Serialization** (`serialize/Serializer.hpp`, `serialize/Serializable.hpp`): packs/unpacks trivial types, STL containers, and custom `Serializable` types (`ComputationalCell3D`, `Conserved3D`, `Slope3D`, `GravityNodeData`) with `dump()` / `load()`.
- **Point-to-point & indexed exchange** (`mpi_exchange.hpp`): `MPI_exchange_data`, `MPI_exchange_data_indexed` (pairwise exchange with explicit correspondent ranks).
- **All-to-all & ownership routing** (`mpi_alltoall.hpp`, `exchange.hpp`): `MPI_Exchange_all_to_all`, `MPI_Exchange_all_to_all_sparse`, `MPI_Exchange_by_ownership`, `MPI_Ask_data`, `MPI_Distribute`, `dataExchange`.
- **Collectives & reductions** (`mpi_collectives.hpp`, `mpi_reduce.hpp`): `MPI_Spread`, `MPI_All_cast`, `MPI_Bcast_serializable`, `MPI_Gatherv_serializable`, `MPI_Min_loc`, `MPI_Max_loc`.
- **Query agents** (`queryAgent/`): asynchronous/multi-phase remote query protocols (`ThreePhasesQueryAgent`, `ThreadsQueryAgent`, `BuffersManagerQueryAgent`, `WaitUntilAnsweredQueryAgent`) used by MadVoro's ghost exchange.

### RICH MPI Wrappers (`source/mpi/`)

- **`mpi_commands.hpp` / `mpi_commands_3d.hpp`**: tessellation-aware `MPI_exchange_data(tess, buffer, ghost_or_sent)` (both ghost-value sync and migrated-cell exchange, parallelized across correspondents via `rich.hydro.exchange`), plus `MPI_Timed_barrier`.
- **`ExchangeChain`** (`source/mpi/ExchangeChain.hpp`): a composable cell-migration tracker. Each mesh rebuild or rebalance records where owned cells moved (`Exchange(ranks, indices, localIndices)`), maintaining forward (`globalTransfer`: original index → `(rank, index)`) and reverse (`globalTransferOrigins`: current index → `(origin_rank, origin_index)`) maps. Calling `MPI_exchange_data(chain, buffer)` replays the net multi-step migration onto any auxiliary per-cell `std::vector<T>` in a single `MPI_Exchange_all_to_all` (used by `Simulation::buildDataTransfer` and `PhysicsStep::GetExchangeChain`).
- **`SmartCollectives.hpp`**: collective utility wrappers.
- **RMA / RDMA (`source/utils/rma/`)**: the **EasyRMA** submodule provides MPI-3 RMA and InfiniBand Verbs (IBV) RDMA transports used by STORM's `RadiationMCStep` parallel managers (`RDMA`, `RDMA_IBV`, `P2P`, etc.).

## Parallel Tessellation (MadVoro)

A parallel Voronoi build (`Voronoi3D::BuildParallel` / `BuildPartiallyParallel`) executes inside `MadVoro::DistributedBuilder`:

1. **Ownership & migration** (`PrepareToBuildParallel` / `HilbertPointsManager`): migrates points that crossed rank boundaries (unless suppressed) and rebalances when weight imbalance exceeds tolerance.
2. **Carried ghosts**: proactively exchanges points that served as remote ghosts on the previous build (`CarryGhosts`) to reduce subsequent search rounds.
3. **Search tree setup**: builds a thread-safe `FlatOctTreeFinder` over the rank's owned points.
4. **Local construction**: builds cells via `DelaunayLocalBuilder` or `ClippingLocalBuilder`, optionally split across intra-rank Hilbert thread subdomains (`SetThreadSubdomains`).
5. **Iterative ghost exchange**: `GhostSearch` and `GhostExchange` query `EnvironmentAgent` to discover and fetch any remote points whose spheres overlap open local cells until every owned cell is geometrically closed.
6. **Voronoi finalization**: `FaceStage` extracts clean faces, areas, centroids, and volumes (on `Serial`, `OpenMP`, or `Device` GPU via `madvoro.geometry`), mirrors wall-ghost centroids, and synchronizes MPI ghost tables (`duplicatedProcs`, `duplicatedPoints`, `ghostIndices`).

## Parallel I/O

RICH provides HDF5 snapshot and simulation checkpoint I/O in `source/3D/output/` (backed by **EasyHDF5** in `source/utils/hdf5/`):

### HDF5 Snapshots (`write3D.hpp` / `read3D.hpp`)

- **Sequential single-file mode (`WriteSnapshot3D(..., mpi_write = true)`)**: rank 0 creates the HDF5 file and writes global metadata (`/Box`, `/Time`, `/Cycle`), then ranks `0 .. N-1` write their local cell datasets sequentially into `/rank0/`, `/rank1/`, ... groups via token passing (`MPI_Send`/`MPI_Recv`) to avoid HDF5 write contention.
- **Parallel multi-file mode (`WriteSnapshot3DParallel`)**: every rank writes `<stem>/<rank>.h5` concurrently, and after an `MPI_Barrier`, rank 0 creates `<stem>.h5` containing `/Box`, `/Time`, `/Cycle` and HDF5 external links (`/rank0`, `/rank1`, ...) pointing to each per-rank file.
- **Restarting (`ReadSnapshot3D` / `ReadSnapshot3DParallel`)**: transparently detects either sidecar `<stem>/<rank>.h5` files or embedded `/rank<i>` groups. When restarting with more MPI ranks than the snapshot contains, extra ranks read metadata only (tracer/sticker names) and start with zero cells until the mesh rebalances. `ReadSnapshot3DParallelAllPieces` also covers the opposite case (single-file snapshots with embedded `/rank<i>` groups): with fewer MPI ranks than pieces, it splits the pieces between the ranks in contiguous blocks. The IMC post-processor loads its snapshot this way.
- **Full simulation checkpoints (`WriteSimulation` / `ReadSimulation`)**: `source/3D/output/sim/` persists the complete `Simulation` state, including physics-step IO handlers (`HydroStepIOHandler`, `RadiationStepIOHandler`, `RadiationMCStepIOHandler`) and Individual Time Step scheduler state.

## Parallel Self-Gravity

RICH provides two MPI-parallel self-gravity backends (both implementing `Acceleration3D` for `ConservativeForce3D` and supporting `EvaluateIndividualTargets` for Individual Time Steps):

- **Barnes–Hut tree** (`GravityAcceleration3D` → `DistributedGravityCalculator` in `source/3D/gravity/DistributedGravityCalculator.hpp`, together with `GravityTree`, `FlatGravityTree`, and `DistributedGravityTree`): builds local octrees, exchanges pruned remote multipole/particle payloads with active exchange neighbors, and evaluates local and remote flat-tree walks concurrently via VOLT (`rich.gravity.tree` and `rich.gravity.walk`).
- **Fast Multipole Method** (`FastMultipoleAcceleration3D` → `DistributedFmmGravityCalculator` in `source/3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp`): uses MPI-3 distributed-graph communicators (`MPI_Neighbor_alltoall[v]`), temporary Hilbert gravity-owner redistribution, persistent hysteretic trees, and reusable LET plans. See [FMM Gravity](fmm-gravity.md), [MPI FMM Gravity](mpi-fmm-gravity.md), and [MPI FMM Patch Forest](mpi-fmm-patch-forest.md).

## Parallel AMR

During MPI AMR steps (`AMR3D`), `clipCells` work is dynamically load-balanced across all ranks via `DistributeAndComputeClips` (`distribute_clips_ = true` by default). See [Distributed AMR clipCells Load Balancing](../distributed_amr_clipcells.md).

## Writing MPI-Compatible Simulations

```cpp
#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"

int main(void)
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

    Vector3D ll(-1, -1, -1), ur(1, 1, 1);
    std::vector<Vector3D> points;
    if (rank == 0)
        points = RandRectangular(Np, ll, ur);

#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif

    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(points);
#else
    tess.Build(points);
#endif

    // ... set up cells, EOS, HDSim3D, Simulation, and step loop ...

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return 0;
}
```

## Scaling Considerations

- **Hybrid MPI + VOLT threading / GPU**: On high-core-count nodes or GPU nodes, combining fewer MPI ranks with intra-rank OpenMP threads (`VOLT_CONFIG` + `SetThreadSubdomains`) or Kokkos GPU offload reduces ghost-layer surface-to-volume overhead and per-rank memory duplication.
- **Load imbalance**: AMR, clustered self-gravity, and Monte Carlo photon concentration can skew per-rank cost. Use weighted `HilbertLoadBalancer` rebalancing (e.g., `IMCMeasuredLoadBalance` for MC, `spatiallyRedistributeForGravity` for FMM) and distributed AMR `clipCells`.
- **Collective consistency**: All ranks must enter collective calls (`BuildParallel`, `Simulation::step`, `DistributedFmmGravityCalculator::solve`, `AMR3D::operator()`) together with matching domain bounds and options.

## Running MPI Simulations

Submit multi-rank jobs through your cluster's batch scheduler (e.g., SLURM) or via the `submit/rich-submit` / `runner/rich-runner` tools:

```bash
sbatch --wait --exclusive --partition=<partition> --ntasks=<N> \
  --wrap "mpirun -np <N> ./build/gnuReleaseMPI/rich"
```

See [Running Simulations](../running-simulations.md) for launcher, `VOLT_CONFIG`, and cluster job details.
