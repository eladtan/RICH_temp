# MPI Parallelism

RICH supports distributed-memory parallelism with MPI, optionally combined with per-rank OpenMP threading and GPU offloading through VOLT/Kokkos (MPI + OpenMP + GPU).

## Build and Compile-Time Guards

Building with any MPI configuration (`gnuReleaseMPI`, `intelReleaseMPI`, `gnuDebugMPI`, etc.) defines `-DRICH_MPI`, `-D__WITH_MPI`, `-DSTORM_WITH_MPI`, `-DMADVORO_WITH_MPI`, and `-DSPATIAL_DS_WITH_MPI` (`config/compiler_flags.cmake`, `config/select_mpi.cmake`). All MPI-only code paths are guarded with `#ifdef RICH_MPI`, allowing the same driver to compile for serial and parallel execution.

## Parallel Submodules & Communication Infrastructure

RICH delegates core distributed primitives to dedicated submodules and `source/mpi/`:

| Module | Path | Role |
|--------|------|------|
| `mpi_utils` | `source/utils/mpi_utils/` | Serialization (`Serializer`, `Serializable`), `MPI_exchange_data`, `MPI_Exchange_all_to_all`, `MPI_Spread`, collectives, `AmountManager`, asynchronous `queryAgent/` protocols |
| `MeshDecomposer3D` | `source/3D/tessellation/MeshDecomposer3D/` | 3D Hilbert ordering, `HilbertPointsManager`, `HilbertLoadBalancer`, `OneDimensionalLoadBalancer`, distributed octree & Hilbert routing agents |
| `spatial_ds` | `source/utils/spatial_ds/` | Distributed and local OctTree, KDTree, RangeTree |
| `EasyRMA` | `source/utils/rma/` | One-sided MPI-3 RMA and IBV/OFI RDMA transport used by STORM |
| `source/mpi/` | `source/mpi/mpi_commands[_3d].hpp`, `ExchangeChain.hpp`, `SmartCollectives.hpp` | Tessellation ghost/cell exchange wrappers (threaded via `rich.hydro.exchange`), composable multi-step cell-migration tracker (`ExchangeChain`: `globalTransfer` / `MPI_exchange_data(chain, buf)`), and collective helpers |

## Domain Decomposition and Parallel Voronoi Construction

Each MPI rank owns a contiguous subset of Voronoi generators and constructs ghost cells from neighboring ranks automatically during `tess.BuildParallel(points)`:

1. **Initial distribution:** Rank 0 generates initial points and distributes them via `MPI_Spread(points, 0, MPI_COMM_WORLD)`.
2. **Decomposition & point exchange:** `MeshDecomposer3D` partitions points across ranks along a 3D Hilbert space-filling curve (`HilbertLoadBalancer`, default) or 1D slabs (`OneDimensionalLoadBalancer`). (`source/3D/tessellation/loadBalancing/ParMETISLoadBalancer.hpp` is currently an unimplemented stub.)
3. **Local tessellation & ghost exchange:** MadVoro's `DistributedBuilder` builds local geometry (`DelaunayLocalBuilder` or `ClippingLocalBuilder`, optionally split across OpenMP `SetThreadSubdomains`), searches neighboring ranks for boundary-sphere overlaps (`madvoro.build.ghosts`), exchanges ghost generators/centroids/volumes, and finalizes Voronoi faces.
4. **Partial parallel builds (`BuildPartiallyParallel`):** Used by [Individual Timesteps](Individual-Timesteps) to rebuild only active cells and their two-cell reconstruction closure. Because partial builds suppress point migration, `MeshDecomposer3D` switches ghost range-query routing to a distributed octree of actual point positions so drifting meshes never lose cross-rank neighbors.

## Load Balancing in `Simulation`

`Simulation` (`source/newtonian/three_dimensional/simulation/Simulation.hpp`) manages named load-balancing presets and per-cell data migration across physics steps:

- `simulation.PresetLoadBalance("hydro")` -- installs the default hydro load balancer.
- `simulation.storeLoadBalance(name, lb)` / `simulation.setCurrentLoadBalance(name)` -- register and switch custom `LoadBalancer<Vector3D>` instances (Hilbert or 1D slab).
- `simulation.addMigrationBuffer(vec)` -- registers auxiliary per-cell vectors so they migrate automatically with cells during load balancing.
- `simulation.setForceRebalanceSteps(n)` -- forces periodic rebalancing.
- **Physics-step weights:** `HydroStep`, `RadiationStep`, and `RadiationMCStep` (e.g., `IMCMeasuredLoadBalance`, `IMCParticleCountCostCalculator`, `IMCStepCounterCostCalculator`, `IMCMemoryCostCalculator`) provide per-cell work weights and `beforeLB()` / `afterLB()` hooks.
- **Active-Hilbert caching (individual timesteps):** Caches Hilbert cut coordinates keyed by the global set of nonempty active time bins, enforcing owned-cell skew and nonempty-rank guards before migrating cells.

## Parallel Subsystems

- **Parallel Self-Gravity:**
  - **Barnes-Hut:** `DistributedGravityCalculator` (`source/3D/gravity/DistributedGravityCalculator.hpp`) exchanges remote tree nodes and walks local + remote trees (`rich.gravity.tree`, `rich.gravity.walk`).
  - **FMM (MPI-3):** `DistributedFmmGravityCalculator` (`source/3D/gravity/fmm/mpi/`) uses Hilbert gravity-owner redistribution, a replicated compact process tree, cached directed graph communicators (`MPI_Neighbor_alltoall[v]`), memory-bounded Local Essential Tree (LET) waves, persistent moving-mesh topology reuse, and optional patch-forest mode (`enablePatchForest`). See [FMM Gravity](FMM-Gravity).
- **Parallel AMR (`clipCells` offloading):** `AMR3D` offloads excess polyhedron clipping tasks from busy ranks to idle ranks via `DistributeAndComputeClips` (`distribute_clips = true` default) and handles cross-rank adjacent-cell removal conservatively (`MPIRemoveWithTargets`). See [AMR](AMR).
- **Parallel Radiation Transport:**
  - **Diffusion (`RadiationStep`):** Distributed CG / BiCGSTAB solves with ghost vector exchanges and zero-extra-communication cell-block Jacobi preconditioning (plus active-only distributed row maps in individual mode).
  - **Monte Carlo (`RadiationMCStep` / STORM):** `RDMACommunicationEngine` (native OFI/libfabric RDMA on Slingshot CXI / InfiniBand verbs, with auto fallback to `P2PCommunicationEngine` two-sided MPI). GPU-resident `WaveTransport` stages rank hops through host memory (GPU-aware MPI is not required). Post-processing shards learned cell scores across ranks by cell-ID hash. See [Radiation Transport](Radiation-Transport).
- **Parallel I/O:** `WriteSnapshot3D` (token-passing single file with `/rank0/`, `/rank1/`, ...), `WriteSnapshot3DParallel` (concurrent per-rank `<stem>/<rank>.h5` files plus master file with external links and `.pvtu` VTK collection), and `WriteSimulation` / `ReadSimulation` (full simulation checkpoints including `PhysicsStepIOHandler` and individual-timestep state). Restarts support changing rank counts transparently.

## Hybrid MPI + OpenMP + GPU Execution

Combine MPI ranks across nodes/sockets with OpenMP threads and GPUs per rank via `VOLT_CONFIG` and `OMP_NUM_THREADS`:

- Keep each rank's OpenMP threads inside a single NUMA socket (`--cpus-per-task` matching `OMP_NUM_THREADS`).
- In multi-rank GPU jobs, bind each rank to its local GPU(s) using `submit/bind_gpus.sh` (or automatically via `runner/rich-runner` / `submit/rich-submit`).
- For MadVoro parallel ghost searches with OpenMP (`madvoro.build.ghosts`), ensure MPI thread support is `MPI_THREAD_FUNNELED` or higher when threads interact with MPI.

See [GPU and Threading](GPU-and-Threading) and [Running Simulations](Running-Simulations) for SLURM submission workflows and `rich-runner` / `rich-submit` usage.

## Writing MPI-Compatible Drivers

```cpp
int rank = 0;
#ifdef RICH_MPI
MPI_Init(NULL, NULL);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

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

// ... Simulation setup, PresetLoadBalance("hydro"), time loop ...

#ifdef RICH_MPI
MPI_Finalize();
#endif
```

## Scaling Guidelines

- Aim for roughly `10,000--100,000+` Voronoi cells per MPI rank (or fewer ranks with more OpenMP threads / GPUs per rank) so local compute outweighs ghost-exchange and collective latency.
- Use `--exclusive` SLURM allocations to avoid node contention.
- For multi-scale problems with severe CFL disparities, combine MPI with [Individual Timesteps](Individual-Timesteps) or adaptive integration mode.

## See Also

- [GPU and Threading](GPU-and-Threading) -- Hybrid MPI + OpenMP + GPU with VOLT/Kokkos
- [FMM Gravity](FMM-Gravity) -- MPI-3 distributed Fast Multipole gravity
- [Running Simulations](Running-Simulations) -- SLURM scripts, `rich-runner`, and `rich-submit`
- [Troubleshooting](Troubleshooting) -- Diagnosing MPI aborts, deadlocks, and serial-vs-MPI differences
