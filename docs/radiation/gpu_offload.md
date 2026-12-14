# STORM GPU Offloading and WaveTransport

This document describes the portable wave-transport and GPU offload path in
STORM (`source/monte/wave/` and `source/monte/radiation/wave/`), how it is
configured through VOLT, which physics modes are eligible, and what stays on
the host.

Related historical design plans: [DDMC GPU offload plan](ddmc_gpu_offload_plan.md),
[Monte Carlo manager refactoring](../monte_carlo_manager_refactoring_plan.md).

GPU support is enabled at build time via VOLT/Kokkos using
`./build_rich.sh <CONFIG> --with-gpu` (CMake `-DVOLT_WITH_KOKKOS=ON`). Kokkos
is owned exclusively by VOLT, and host (`serial`, `openmp`) and device (`gpu`,
e.g. CUDA or HIP) execute the **same** portable `WaveTransport` physics kernels
selected at runtime through `VOLT_CONFIG`.

## Runtime Configuration (`VOLT_CONFIG`)

`VOLT_CONFIG` points to a **configuration file** (not an inline string; passing a non-existent path throws `VOLT: cannot read VOLT_CONFIG file ...`). Each non-comment line specifies four whitespace-separated columns: `feature backend threads gpus` (`#` begins a comment; `default` sets the fallback; `threads = 0` lets OpenMP use `OMP_NUM_THREADS`). When `VOLT_CONFIG` is unset, VOLT's built-in runtime default is `openmp` with `OMP_NUM_THREADS` threads (or `1` thread if `OMP_NUM_THREADS` is unset, and `serial` when built without OpenMP), whereas the `rich-submit` manifest (`submit/features/storm.json`) defaults `storm.transport` to `serial`.

| VOLT Feature | Backends | Scope |
|---|---|---|
| `storm.transport` | `serial`, `openmp`, `gpu` | Wave transport stages (source emission, wave advance, survivor compaction, census promotion, comb activation, tallies) — all run on the same backend because they share device/host pointers |
| `storm.transport.remap` | `serial`, `openmp` | Census cell remapping after mesh motion (`VoronoiMeshMovement`) |
| `storm.transport.sources` | `serial`, `openmp` | Host boundary source initialization (`IMCLifecycleProcess`) |
| `storm.transport.comb` | `serial`, `openmp` | Per-cell comb shuffle (`WaveComb`) |
| `storm.transport.staging` | `serial`, `openmp` | Parallel packing of host arrivals into the wave pool (`WaveTransport::Ingest`) |

Example:

```bash
cat > volt.conf <<'EOF'
# GPU wave transport + OpenMP host staging/remap
storm.transport         gpu    0 1
storm.transport.staging openmp 8 0
storm.transport.remap   openmp 8 0
EOF
VOLT_CONFIG=./volt.conf mpirun -np 4 ./rich
```

## Architecture in One Picture

```text
preStep (Host)
  opacities, Fleck factors, spectral tables, DDMC precompute, RW eligibility
  IMCWaveTransport::prepareStep()  -->  GreyIMCData upload (VOLT::vector)
  source Plan (Host)  -->  WaveSources (fills active WaveTransport slots)
  WaveComb on resident census (optional)

MonteCarloManager transport loop (Serial, P2P, or RDMA engine)
  host arrivals  --parallel pack (storm.transport.staging)-->  WaveTransport resident pool
  AdvanceWave (VOLT::Stage("storm.transport")):
    LaunchTransport      (AdvanceOne per packet; bounded inner steps on GPU)
    CompactSurvivors     (two-pass ExclusiveScan prefix sum)
    HarvestWaveCensus    (promote DONE packets into resident census pool)
    ExpandInterfaceSplits (materialize DDMC moving-interface split copies)
    copy back only packets that left the wave (terminals, remotes, fallbacks)
  ApplyTransportEvent on host for terminals, remotes, HostOnly, REMOVE

postStep (Host)
  AddTallies, AddDDMCDiagnostics, copyCensusTallies, Comb, hydro feedback
```

The design separates concerns cleanly: **`WaveTransport` owns local packet
transport** (on GPU, OpenMP host threads, or serial), while the host owns MPI
communication, polymorphic boundary conditions, population-control policy, and
non-POD callbacks.

---

## Current Implementation

### Shared Portable Physics Kernels

| Kernel | Location (`source/monte/`) | Execution |
|---|---|---|
| Grey and multigroup IMC | `radiation/transport/AdvanceIMC.hpp` | Portable (`VOLT_INLINE_FUNCTION`). Counter-based RNG, atomic (or private per-thread on OpenMP) tallies, comoving frame, momentum deposit, post-process compression clock and provenance tracking. |
| Random walk (PGRW) | `radiation/random_walk/AdvanceRandomWalk.hpp` | Portable, dispatched from `GreyIMCKernel::AdvanceOne`. |
| DDMC event + IMC↔DDMC interface | `radiation/ddmc/AdvanceDDMC.hpp` | Portable when `withDDMC && ddmcWaveEnable`, including moving-interface Wollaeger `G_U` factor, upwind advection, compression clock limit, thermalizing external-source leaks, and opacity-CDF in-group sampling. |
| Thermal source emission | `radiation/source/SourceCore.hpp` + `wave/WaveSources.hpp` | Planning runs on host; packet creation writes directly into resident `WaveTransport` slots. |
| Comb activation | `population/CombCore.hpp` + `wave/WaveComb.hpp` | Operates on the resident census pool without forcing a full D2H copy. |

`wave/GreyIMCKernel.hpp::AdvanceOne` checks `ddmcOnlyTransport` and
`NeedsPostProcessWeightSplitFallback`, then dispatches RW → DDMC → IMC,
followed by `ApplyDDMCInterface` on IMC `CELL_MOVE`. Local `CELL_MOVE` and
reflecting rigid walls stay in the wave (`TryKeepPacketOnDevice`). Census
(`DONE`) stays in the resident census pool until Comb or host materialization.
Rank hops, `REMOVE`, `HostOnly` boundaries, weight-split candidates, kernel
errors, and explicit `HostFallback` return to the host.

### Data, Pool, and Bridge Classes

- **`wave/GreyIMCData.hpp` (`STORM::wave::GreyIMCData`)**: stores transport
  data in `VOLT::vector<T>`: flattened directed-face grid (`FlatGridView`),
  source tetrahedra, packed opacity/Fleck tables, hydro velocities, spectral
  tables, DDMC CSR graph + interface + Wollaeger quadrature table + compression
  clock rates, random-walk tables, post-process weight-window/provenance shadow
  arrays (`UploadPostProcessWindow`), and atomic tally buffers. Grid
  connectivity is versioned with `GetBuildGeneration()`; physics tables upload
  each radiation step.
- **`wave/WaveTransport.hpp` (`STORM::wave::WaveTransport`)**: owns the
  resident packet pool (hot `WaveParticle` + cold `WaveParticleCold` from
  `wave/WaveParticle.hpp`) and census pool.
  - On `gpu`: launches up to `maximumWaveParticles = 4M` packets per wave with
    an inner-step cap (`MonteCarloConfig::waveMaxInnerSteps`, default `64`).
  - On `openmp` / `serial`: launches `localTransportBatchSize * threads`
    packets per wave (`localTransportBatchSize`, default `4096`), advancing
    each packet until it leaves the wave so host threads return promptly to MPI
    progress; supports thread-private energy tallies (`EnablePrivateEnergyTallies()`).
  - Uses `DiscardElements` between waves (retaining allocated capacity without
    shrinking to zero), `ReservePoolCapacity` / `ReleaseExcess` at step start
    using `wavePoolHeadroomFactor` (default `1.25`), and two-pass
    `stage.ExclusiveScan` survivor compaction (`CompactSurvivors`).
  - Packs host arrivals in chunks via `VOLT::HostParallelFor("storm.transport.staging", ...)`.
- **`radiation/wave/IMCWaveTransport.hpp` (`IMCWaveTransport`)**: owns all
  eligibility predicates and the `prepareStep()` upload bridge.

### Manager and Communication Integration

`WaveTransport` is owned directly by the unified `MonteCarloManager`
(`source/monte/manager/MonteCarloManager.hpp`, `MonteCarloLifecycle.hpp`,
`MonteCarloTransport.hpp`). It works across **all** communication engines —
`SerialCommunicationEngine`, `P2PCommunicationEngine`, and
`RDMACommunicationEngine` (OFI/libfabric, IBV, or MPI RMA). Remote rank-hop packets stage
through pinned host memory (`CompletedTransport`).

Relevant `MonteCarloConfig` (`source/monte/manager/MonteCarloConfig.hpp`) fields:

| Field | Default | Meaning |
|---|---|---|
| `waveMaxInnerSteps` | `64` | Maximum inner events per packet per GPU wave (bounds wavefront tail latency) |
| `wavePoolHeadroomFactor` | `1.25` | Pre-reservation multiplier over estimated peak active population (`0` disables pre-reservation) |
| `wavePoolMinCapacity` | `0` | Optional minimum reserved slot count |
| `waveIngestCapacity` | `0` | Pinned-host ingest buffer capacity (`0` picks `max(262144, localTransportBatchSize)`) |
| `localTransportBatchSize` | `4096` | Host batch size and packets per host thread per wave |
| `maxGeneratedParticlesPerRank` | `0` | Host generation batching cap (works with both host transport and `WaveTransport` when source generation runs on host; disabled when `SupportsWaveSourceGeneration()` emits directly into the wave pool) |

### Eligibility Matrix (`IMCWaveTransport`)

`IMCWaveTransport` evaluates eligibility at `prepareStep()`:

- **Grey IMC (`GreyKernelEligible`)**: no multigroup opacity, no DDMC, no
  Compton, no `withHydro && withRandomWalk`, no `postProcess && useCellVelocities && withRandomWalk`,
  no external-source post-process, no observer, no polarization, and neither
  `STORM_DEBUG` nor `STORM_WITH_TRACING_HISTORY`.
- **Multigroup IMC (`WaveIMCEligible` + `PortableSpectralEligible`)**:
  multigroup opacity opting into portable absorption and thermal-frequency laws
  (`OpacityCalculator::GetPortableAbsorptionLaw`,
  `GetPortableThermalFrequencyLaw`), with the same exclusions.
- **Full IMC + DDMC (`WaveDDMCEligible`)**: `withDDMC && ddmcWaveEnable` (default
  `ddmcWaveEnable = true`), no Compton, no external-source post-process, no
  observer, no polarization, portable spectral and thermal sampling.
- **DDMC-only wave events (`WaveDDMCEventEligible`)**: `withDDMC && ddmcWaveEnable`,
  no Compton, no polarization, portable thermal sampling. Permits post-process
  runs with observers, external sources, cell velocities, compression clock
  limits, weight windows, and packet provenance: resident DDMC packets advance
  in the wave kernel (`ddmcOnlyTransport = 1`), while IMC packets and
  overweight split candidates return to the host via `HostFallback`.
- **Wave source emission (`SupportsWaveSourceGeneration`)**: enabled for
  non-Compton, non-post-process, non-adaptive-group-score runs when one of
  `GreyKernelEligible`, `WaveIMCEligible && PortableSpectralEligible`, or
  `WaveDDMCEligible` holds.
- **Wave census tallies (`SupportsWaveCensusTallies`)**: enabled whenever
  `UsesWaveTransport()` holds and neither Compton nor post-process is active.
- **Static 1D slab transport (`withSlabTransport`)**: opt-in for static axis-aligned
  slabs with reflecting transverse walls, folding `y`/`z` reflections analytically.

When eligibility fails, `MonteCarloManager` runs the host transport path
transparently.

---

## What Remains on the Host (by Design)

| Subsystem | Reason |
|---|---|
| Voronoi tessellation (Delaunay), AMR, point motion | Host mesh APIs, irregular topology updates, MPI generator exchange (note: MadVoro's `CellBuilder::Clipping` and `madvoro.geometry` are separate VOLT features). |
| MPI / P2P / RDMA protocol and termination | `MonteCarloManager` + `CommunicationEngine` remain the single owners of cross-rank transfers; `WaveTransport` never invokes MPI. |
| Polymorphic boundary conditions (other than rigid reflect) | `FlatGridView` stores only `DeviceBoundaryFaceBehavior`; observers, inflows, and custom `HostOnly` faces run in host `ApplyTransportEvent`. |
| Compton scattering (MACE / CMMC) | Group-coupled scattering tables, stimulated occupation caps, pair throttling, and thinned settlement stay on the host path. |
| Linear polarization (Stokes `Q`, `U`) | Extra cold packet state and polarized scattering kernels remain on the host path (`polarizationEnabled()` forces host fallback). |
| Observers, full post-process IMC tallies, tracing history, `STORM_DEBUG` | Side-channel I/O, observer bin tallies, and debug tracing execute on the host. |
| Opacity / EOS virtual objects & DDMC precompute | Host snapshots cell tables and precomputed DDMC CSR/interface arrays once per step and uploads the result into `GreyIMCData`. |
| Population-control policy (Comb targets / global reductions) | Collective bookkeeping runs on host; `WaveComb` executes the decided activation on the resident census pool. |

---

## Remaining Optimization Opportunities

With VOLT unification, Serial/P2P/RDMA parity, persistent scratch reservations
(`DiscardElements` / `ReleaseExcess`), two-pass `ExclusiveScan` survivor
compaction, parallel `storm.transport.staging` ingest packing, and post-process
DDMC wave integration in place, the main remaining GPU performance levers are:

1. **Compact rank-hop serialization**: avoid unpacking remote rank hops to full
   host `Particle<PointT>` objects before packing them into RDMA/P2P send
   buffers, and overlap remote D2H/MPI transfers with subsequent waves.
2. **Physics-specialized wave kernels**: split the combined `AdvanceOne` launch
   into specialized grey-IMC, multigroup-IMC, and IMC+DDMC dispatchers (still
   sharing the single `AdvanceIMC` / `AdvanceDDMC` / `AdvanceRandomWalk`
   implementations) to lower register pressure on pure-grey runs.
3. **Combined `withHydro && withRandomWalk`**: lift the remaining eligibility
   exclusion once differential host/device comoving RW tests are in place.
