# Radiation Transport

RICH supports two major families of 3D radiation transport, both coupled to hydrodynamics via `Simulation` physics steps:

1. **Implicit Flux-Limited Diffusion (`RadiationStep`)**: Grey (`Diffusion`) and multigroup (`MultigroupDiffusion`) implicit diffusion with Compton scattering (MACE or CMMC tables), Doppler terms, cell-block Jacobi preconditioning, and full [Individual Timesteps](Individual-Timesteps) support.
2. **Monte Carlo Radiation Transport (`RadiationMCStep` / STORM)**: Implicit Monte Carlo (IMC) and Discrete Diffusion Monte Carlo (DDMC) powered by the **STORM** submodule (`source/monte`), supporting grey/multigroup transport, MACE Compton scattering, linear polarization (`--montecarlo-polarization`), GPU/OpenMP `WaveTransport` offload via VOLT/Kokkos, OFI/libfabric RDMA and P2P MPI engines, and an adaptive IMC post-processing suite (`source/3D/radiation/postprocess/`).

---

## 1. Grey Diffusion (`Diffusion`)

Single-group flux-limited diffusion solved implicitly via conjugate gradient (`source/Radiation/Diffusion.hpp`, `source/Radiation/conj_grad_solve.hpp`):

- **Key classes:** `Diffusion`, `OpacityCalculator` (`source/Radiation/OpacityCalculator.hpp`, with `PowerLawOpacity`, `STAgreyOpacity`), `DiffusionBoundaryCalculator` (`DiffusionSideBoundary`, `DiffusionDirichletBoundary`, `DiffusionClosedBox`, `DiffusionMovingMarshakBoundary`, `DiffusionXInflowBoundary`, `DiffusionOpenBoundary`, `DiffusionWedgeBoundary`), and `RadiationDriver` (`source/Radiation/RadiationDriver.hpp`).
- **Hydro coupling:** Wrapped in `RadiationStep` (`source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp`) and paired with `DiffusionForce(diffusion, eos, momentum_limit)` (`source/Radiation/DiffusionForce.hpp`) for radiation-pressure momentum transfer.
- **Grey opacity tables:** Reference STA tables live in `data/STA/` (`rho.txt`, `T.txt`, `planck.txt`, `ross.txt`, `scatter.txt`).
- **Notable options:** `convergence_floor_factor_` (default `4e-5`), `clamp_conservative_negative_` (default `false`), `compton_tracer_gate_` (default `1`), `implicit_enthalpy_advection_` (default `false`; global-step opt-in only, throws with individual timesteps), and `RICH_RADIATION_MOMENTUM_POSITIVITY` (default `1`; set `0` to disable) for positivity-preserving lumping and energy-conserving kinetic/thermal caps on stiff velocity-coupled grey diffusion solves (see [Individual Timesteps](Individual-Timesteps)).

## 2. Multigroup Diffusion (`MultigroupDiffusion`)

Extends implicit diffusion to `ENERGY_GROUPS_NUM` frequency groups (configured at compile time via `--energy_groups_num=<N>`):

```cpp
#include "source/Radiation/MultigroupDiffusion.hpp"

MultigroupDiffusion mg_diffusion(
    energy_groups_center,        // center frequency per group
    energy_groups_boundary,      // group boundary frequencies (N+1 entries)
    opacity,                     // MultigroupDiffusionCoefficientCalculator
    boundary,                    // MultigroupDiffusionBoundaryCalculator
    eos,                         // EquationOfState
    zero_cells,                  // sticker names for cells with zero radiation
    flux_limiter,                // enable flux limiter
    hydro_on,                    // radiation-matter energy exchange
    compton_on,                  // enable Compton scattering
    doppler_on,                  // enable Doppler corrections
    minimum_temperature,         // temperature floor (-1 disables)
    protections_on,              // numerical protections (default: true)
    cooling_time_limiter_on,     // optional cooling-time limiter (default: false)
    CG::PreconditionerKind::CellBlockJacobi,  // default cell-block Jacobi preconditioner
    100000                       // compton_matrix_samples
);
```

### Key Features of `MultigroupDiffusion`

- **Cell-block Jacobi preconditioner (default):** Factors each cell's `N_groups x N_groups` block via row-equilibrated LU with partial pivoting (falling back to scalar Jacobi for singular/unsafe blocks, zero extra MPI communication). Pass `CG::PreconditionerKind::ScalarJacobi` to request scalar Jacobi explicitly.
- **MACE Compton tables (default):** Call `mg_diffusion.SetComptonTableSource(mace, cache_dir, angle_bins, exact_solver, threads, mode, master_table_path)` (or `SetComptonTableMode` / `SetComptonMasterTablePath`) before the first step (`mace = true`, `mode = ComptonTableMode::Auto`, `angle_bins = 0` by default). By default, tables collapse in milliseconds from the shipped master HDF5 table (`data/compton/mace_compton_master_128g_64T_12a.h5`: 128 groups over $10^{-6}\text{–}10^{4}\text{ keV}$, 64 temperatures, 12 angle bins, exact solver; rank-0 read + MPI broadcast). Setting `STORM_COMPTON_TABLE_MODE=build` (or requesting a grid outside the master range / incompatible `angle_bins` in `auto` mode) builds/reads a cached `.tbl` in `cache_dir` (or `$STORM_COMPTON_TABLE_DIR`, else the working directory). Passing `mace = false` selects legacy CMMC tables.
- **Additional Compton controls:** `SetComptonInGroupTransport`, `SetScatteringInRosseland`, `SetComptonTopGroupTerm`, `SetComptonOccupationCapFactor`, `SetComptonOccupationMax`, `SetComptonPairThrottleOccupation` (default `100`), `SetComptonPlanckFallback` (default `true`).
- **Unit scaling:** Set `length_scale_`, `time_scale_`, and `mass_scale_` on the driver when running in code units.
- **Planck integrals:** Provided by the `planck_integral` submodule at `source/Radiation/planck_integral/planck_integral.hpp`:
  ```cpp
  #include "source/Radiation/planck_integral/planck_integral.hpp"

  for (size_t g = 0; g < Ng; ++g)
      cell.Eg[g] = planck_integral::planck_energy_density_group_integral(
          energy_groups_boundary[g], energy_groups_boundary[g + 1], T) / cell.density;
  ```
- **Per-group opacity tables:** Tabulated STA multigroup tables in `data/STA/MG/` (`frequency_edges.txt`, `T.txt`, `rho.txt`, `sigma_rossland_N.txt`, `sigma_absorption_rossland_N.txt`, `sigma_scattering_planck_N.txt`).
- **Individual timesteps:** Both `Diffusion` and `MultigroupDiffusion` support individual timesteps (`RICH_MG_INDIVIDUAL_PASSIVE_POLICY=dirichlet|legacy|shadow`, transactional fractional retry, Compton split retry, and all-active global fast path). See [Individual Timesteps](Individual-Timesteps).

---

## 3. Monte Carlo Transport (STORM: IMC & DDMC)

RICH integrates the **STORM** submodule (`source/monte`) through `RadiationMCStep` (`source/newtonian/three_dimensional/simulation/steps/RadiationMCStep.hpp`) and RICH's 3D physics/opacity adapters under `source/3D/radiation/`:

| Component | Location | Role |
|-----------|----------|------|
| `RadiationMCStep` | `source/newtonian/three_dimensional/simulation/steps/RadiationMCStep.hpp` | `PhysicsStep` (`"radiation-mc"`) integrating STORM with `Simulation` (global timesteps only; throws if combined with `EnableIndividualTimeSteps()`) |
| `MonteCarloManager` | `source/monte/manager/MonteCarloManager.hpp` | Unified manager with injected communication engine (`SerialCommunicationEngine`, `P2PCommunicationEngine`, `RDMACommunicationEngine`) |
| `RadiationIMC` | `source/3D/radiation/RadiationIMC.hpp` & `source/monte/radiation/RadiationIMC.hpp` | Grey and multigroup Implicit Monte Carlo with Random Walk (PGRW), DDMC, Compton (MACE), and polarization |
| `WaveTransport` | `source/monte/wave/` | Portable VOLT/Kokkos wave-based transport pool (`FlatGridView`, `GreyIMCData`, `GreyIMCKernel`, `WaveComb`, `WaveSources`, `WaveTransport`) |
| Load balancing | `source/3D/radiation/IMC*CostCalculator.hpp`, `IMCMeasuredLoadBalance.hpp` | Particle-count, step-counter, memory, and measured IMC load-balancing weights (`setRebalanceInterval`, default `10`) |

### MPI Communication Engines (`RadiationMCStep::ManagerType`)

- **`AUTO_RDMA` (`LEGACY_AUTO_RDMA`, default) / `RDMA` (`NEW_RDMA`):** Selects `STORM::ManagerType::Auto` over `STORM::RDMAEngine::OFI` (tries native hardware OFI/libfabric providers such as Slingshot CXI or InfiniBand verbs; software TCP/sockets are rejected and auto mode falls back cleanly to two-sided MPI P2P).
- **`MPI_RMA` (`LEGACY_MPI_RMA`):** Uses `RDMACommunicationEngine` over one-sided MPI RMA (`STORM::RDMAEngine::MPI`).
- **`P2P`:** Uses `P2PCommunicationEngine` (`STORM::ManagerType::P2P`, two-sided non-blocking MPI buffers).
- **`RDMA_IBV` (`LEGACY_IBV_RDMA` / `IBV_RDMA` / `NEW_IBV_RDMA`):** Uses `RDMACommunicationEngine` over direct libibverbs RDMA (`STORM::RDMAEngine::IBV`).
- **Serial builds:** Uses `SerialCommunicationEngine` automatically.
- After mesh changes outside load-balancing (such as AMR), call `mc_step->afterMeshChange()` to re-locate photons into updated Voronoi cells.

### GPU and OpenMP Offloading (`WaveTransport`)

STORM runs `WaveTransport` stages (`storm.transport`) on **Serial**, **OpenMP**, or **GPU (CUDA/HIP via Kokkos)** through VOLT (`--with-gpu`, configured at runtime via `VOLT_CONFIG`). Host-only helper phases (`storm.transport.remap`, `.sources`, `.comb`, `.staging`) run on Serial or OpenMP:

- **Device-resident transport (`IMCWaveTransport`):** Keeps active packets, census, source emission (`WaveSources`), Comb activation (`WaveComb`), and atomic (or thread-private OpenMP) cell tallies in the wave pool (`MonteCarloConfig::waveMaxInnerSteps = 64`, `wavePoolHeadroomFactor = 1.25`); remote rank hops stage through pinned host memory so GPU-aware MPI is not required.
- **Shared portable kernels:** Grey IMC, multigroup IMC, Random Walk (PGRW), and DDMC (`ddmcWaveEnable = true`) execute through the same portable physics headers (`AdvanceIMC`, `AdvanceDDMC`, `AdvanceRandomWalk`) across `serial`, `openmp`, and `gpu`. Static axis-aligned slabs can also opt into `withSlabTransport = true`.
- **Automatic host fallback:** Runs using Compton scattering, polarization, `STORM_DEBUG`, or tracing history automatically execute on the host transport path; post-process runs with observers/external sources can still run DDMC resident events in the wave kernel (`WaveDDMCEventEligible`) while returning IMC and weight-split candidates to the host.

See [GPU and Threading](GPU-and-Threading) for `VOLT_CONFIG` setup and GPU binding.

### Discrete Diffusion Monte Carlo (DDMC)

Compiled in by default (`-DRICH_IMC_DDMC_ENABLED`), DDMC accelerates optically thick low-frequency regions using the contiguous grey-band construction of Densmore, Thompson & Urbatsch (2012) and the moving-interface treatment of Wollaeger et al. (2013):

- **Reciprocal internal leakage:** Uses two-sided diffusion resistance $R_{ij} = d_{iF}/D_i + d_{jF}/D_j$, guaranteeing $V_i \lambda_{i \to j} = V_j \lambda_{j \to i} = A_F / R_{ij}$ across both local and MPI ghost faces.
- **Moving IMC--DDMC interfaces:** Applies the exact 192-point Gauss-Legendre quadrature factor $G_U(\mu) = 1 + 2(U_n/c)K(\mu)$ via weight adjustment (and safe splitting), falling back to IMC if $|U_n|/c$ exceeds `ddmcMaxInterfaceVelocityOverC`.
- **Gas advection & compression:** Includes explicit upwind DDMC advection (`ddmcAdvection`, default on; Peclet reporting and optional `ddmcMaxCellAdvectionPeclet` limit) and Doppler compression tracking (with `transport.ddmc-compression-max-dynamical-times` bounding frozen-snapshot compression in post-processing, supported in both host and shared portable wave kernels).
- **Compton exclusion:** `withCompton && withDDMC` is explicitly rejected as a configuration error.

### Linear Polarization (`--montecarlo-polarization`)

Build with `./build_rich.sh ... --montecarlo-polarization` (`-DRICH_MONTECARLO_POLARIZATION=ON` -> `-DMONTECARLO_POLARIZATION`) to carry Stokes linear polarization state on photon packets (`source/3D/radiation/IMCPolarization.hpp`, `PolarizationStatistics.hpp`, `source/monte/radiation/Polarization.hpp`). Validated by STORM's `shapiro_sutherland_polarization` and `hillier_polarization` regression benchmarks and visualized with `visualisation/plot_band_polarization.py`.

---

## 4. Monte Carlo Post-Processing (`source/3D/radiation/postprocess/`)

RICH includes a distributed IMC post-processing framework for computing observer light curves, spectra, and linear polarization from hydro/radiation snapshots across multiple independent final generations (`SphericalObserver`, adaptive Neyman source allocation, forward multigroup + grey passes):

- **Restart & continuation (Schema 3):** Continue finished HDF5 post-process results with `--restart.from <file> --transport.generations <N>` (and `--restart.in-place true` to overwrite). Validates all physics-affecting settings and FLD/CER luminosities, reloads `/passes/{forward,grey}/{statistics_state,learned_state,load_balance}` without rerunning burn-in/probes, and advances deterministic per-generation hash seeds (`transport.seed-offset` for independent replicates).
- **Per-group weight window & packet provenance:** Extends scalar weight-window splitting (`transport.split-observer-fraction`) to per-group thresholds (`transport.split-per-group`, `split-group-scale`, `split-group-floor`, `split-importance-floor`), adds zero-perturbation packet provenance diagnostics (`diagnostics.packet-provenance`), per-band summaries (`diagnostics.band-reports`), and per-generation raw Stokes records (`diagnostics.generation-stokes`).
- **Volume-emission cooling limit (`volume-emission.cooling-limit`, default on):** Caps net volume emission/absorption in cells whose radiative cooling time is much shorter than the hydro timestep (`CoolingLimit.cpp`), supporting `emission` (default, preserves snapshot temperature/spectrum while scaling gross emission) and `temperature` modes, per-pass grey/multigroup limits (`cooling-limit-per-pass`), and explicit `cooling-limit-dt` or CFL-derived `cooling-limit-cfl`.
- **Generation batches (`transport.generation-batch-packets`, default `4,000,000`):** Splits large generations into per-rank emission/transport batches (`MonteCarloConfig::maxGeneratedParticlesPerRank`) to cap peak per-rank packet memory on high-rank-count nodes while preserving single-generation tallies and statistics (works with both host transport and `WaveTransport` whenever source generation runs on host; disabled only for direct `SupportsWaveSourceGeneration()`).
- **Sharded learned-cell scores:** Shards `AdaptiveSourceState::scoreByCellID` and `AdaptiveGroupSourceState` across MPI ranks by hashed cell ID (`AdaptiveCellOwner`), performing distributed Neyman allocation and localizing only owned-cell scores to STORM so memory does not scale with `learned_cells x ranks_per_node`.

## Examples & Regression Tests

- **Diffusion examples:** [Example: Marshak Wave](Example-Marshak-Wave), `marshak_wave_1_diffusion`..`_4`, `mach2_diffusion`, `mach2_multigroup`, `till_compton`, `compton_marshak_wave_diffusion`, `eulerian_diffusion_freefree_*`.
- **STORM IMC/DDMC & polarization tests:** `densmore2012`, `densmore2012_ddmc`, `crooked_pipe`, `hohlraum_parallel`, `moving_slab`, `moving_slab_mc_32`, `till_compton_mc`, `compton_marshak_wave`, `ddmc_mpi_zero_cell`, `ddmc_advection_pulse`, `ddmc_advection_interface`, `shapiro_sutherland_polarization`, `hillier_polarization`.
- **Post-processing tests:** `imc_postprocess_cooling_limit`, `imc_postprocess_moving_frame`, `imc_postprocess_weight_split(_mpi)`, `imc_postprocess_band_window_unit`, `imc_postprocess_group_adaptation(_mpi)`, `imc_postprocess_restart(_mpi)`, `imc_postprocess_nearest_cell_mpi`.

## See Also

- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos `storm.transport` configuration
- [Individual Timesteps](Individual-Timesteps) -- Diffusion in individual mode and MC exclusion
- [Build System](Build-System) -- `--energy_groups_num`, `--montecarlo-polarization`, `--with-gpu`, `--mc_debug`, `--mc_trace_debug`
- [Regression Test Catalog](Regression-Test-Catalog) -- Full list of diffusion, STORM, and post-processing tests
