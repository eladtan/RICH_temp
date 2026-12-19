# Radiation Transport

RICH supports three radiation transport methods — **grey flux-limited diffusion (FLD)**, **multigroup flux-limited diffusion**, and **STORM Implicit Monte Carlo (IMC) / Discrete Diffusion Monte Carlo (DDMC)** — coupled to hydrodynamics through `Simulation` physics steps (`RadiationStep` and `RadiationMCStep`), plus a standalone Monte Carlo post-processing framework (`source/3D/radiation/postprocess/`).

## Grey Diffusion (`Diffusion`)

Single-group implicit flux-limited diffusion (`source/Radiation/Diffusion.hpp`) solves the coupled radiation and material energy equations on the 3D Voronoi mesh using an implicit BiCGSTAB/CG linear solver (`source/Radiation/conj_grad_solve.hpp`).

```cpp
#include "source/Radiation/Diffusion.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"

Diffusion diffusion(
    opacity,                    // OpacityCalculator
    boundary,                   // DiffusionBoundaryCalculator
    eos,                        // EquationOfState
    /* zero_cells */ {},        // sticker names for cells skipped by radiation
    /* flux_limiter */ true,    // enable flux limiter
    /* hydro_on */ true,        // couple radiation momentum/velocity terms
    /* compton_on */ false,     // enable grey Compton coupling
    /* cooling_time_limiter_on */ false,
    /* max_planck_opacity_factor */ 100.0
);

// Optional unit scales (code units -> CGS)
diffusion.length_scale_ = 7e10;   // cm
diffusion.time_scale_   = 1603;   // s
diffusion.mass_scale_   = 2e33;   // g

auto rad_step = std::make_shared<RadiationStep>(
    tess, simulation.getCells(), simulation.getExtensives(),
    simulation.getTracker(),
#ifdef RICH_MPI
    nullptr,
#endif
    diffusion, /* no_hydro */ false);
simulation.addPhysics(rad_step);
```

### Key Grey Diffusion Classes

| Class | Header | Purpose |
|-------|--------|---------|
| `Diffusion` | `source/Radiation/Diffusion.hpp` | Grey FLD driver (`RadiationDriver` subclass) |
| `RadiationDriver` | `source/Radiation/RadiationDriver.hpp` | Abstract base class for diffusion drivers |
| `OpacityCalculator` | `source/Radiation/OpacityCalculator.hpp` | Abstract opacity interface (`CalcDiffusionCoefficient`, `CalcPlanckOpacity`, `CalcScatteringOpacity`, plus `*AtTemperature`) |
| `PowerLawOpacity` | `source/Radiation/Diffusion.hpp` | Analytic `D = D0 * rho^alpha * T^beta`, `sigma_P = planck0 * rho^alpha_p * T^beta_p` |
| `STAgreyOpacity` | `source/Radiation/STAgreyOpacity.hpp` | Tabulated grey STA opacities (`data/STA/`) |
| `GraySTAopacity`, `GrayPowerLawOpacity` | `source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp` | Energy-argument-compatible grey opacity wrappers |
| `DiffusionBoundaryCalculator` | `source/Radiation/Diffusion.hpp` | Abstract radiation boundary interface; built-ins: `DiffusionSideBoundary`, `DiffusionDirichletBoundary`, `DiffusionClosedBox`, `DiffusionMovingMarshakBoundary`, `DiffusionXInflowBoundary`, `DiffusionOpenBoundary` (and `DiffusionWedgeBoundary` in `Wedge3D.hpp`) |

### Notable `Diffusion` Tuning & Positivity Options

- `convergence_floor_factor_` (default `4e-5`) and `clamp_conservative_negative_` (default `false`): control solver floor handling for unresolved negative cell energies.
- `compton_tracer_gate_` (default `1`; set `-1` to apply implicit grey Compton to every cell regardless of tracer 1).
- `implicit_enthalpy_advection_` (default `false`; global-step opt-in only, throws if enabled with individual timesteps): moves isotropic radiation enthalpy advection into the implicit solve.
- `RICH_RADIATION_MOMENTUM_POSITIVITY=0|1` (runtime env var, default `1`): enables positivity-preserving upwind lumping of the velocity/momentum coupling and kinetic/thermal exchange caps (`L = 0.5`; set `0` to disable); see [Individual Timesteps > Momentum positivity](individual-timesteps.md#momentum-positivity-grey-diffusion).

### Grey Opacity Tables (`data/STA/`)

| File | Content |
|------|---------|
| `rho.txt`, `T.txt` | Density and temperature table grids |
| `planck.txt` | Planck mean opacity |
| `ross.txt` | Rosseland mean opacity |
| `scatter.txt` | Scattering opacity |

## Multigroup Diffusion (`MultigroupDiffusion`)

Extends implicit FLD to `ENERGY_GROUPS_NUM` frequency groups (`source/Radiation/MultigroupDiffusion.hpp`), solving an `N_cells * ENERGY_GROUPS_NUM` system with cell-block Jacobi preconditioning (`CG::PreconditionerKind::CellBlockJacobi`, default; or `ScalarJacobi`), optional Doppler shifts, and implicit Compton redistribution.

### Compile-Time Group Count

Set `ENERGY_GROUPS_NUM` at build time:

```bash
./build_rich.sh gnuReleaseMPI --test_name=my_run --energy_groups_num=32
```

Per-group radiation energy per unit mass is stored in `ComputationalCell3D::Eg[g]` (`0 <= g < ENERGY_GROUPS_NUM`), and global group edges in `ComputationalCell3D::energyBoundaries`.

### Constructor and Options

```cpp
#include "source/Radiation/MultigroupDiffusion.hpp"

MultigroupDiffusion mg_diffusion(
    energy_groups_center,        // center energy per group (size N)
    energy_groups_boundary,      // group boundary energies (size N + 1)
    opacity,                     // OpacityCalculator (alias: MultigroupDiffusionCoefficientCalculator)
    boundary,                    // MultigroupDiffusionBoundaryCalculator
    eos,                         // EquationOfState
    zero_cells,                  // sticker names for cells skipped by radiation
    /* flux_limiter */ true,     // enable flux limiter
    /* hydro_on */ true,         // enable radiation-matter coupling
    /* compton_on */ true,       // enable Compton scattering between groups
    /* doppler_on */ true,       // enable Doppler corrections
    /* minimum_temperature */ -1.0,
    /* protections_on */ true,
    /* cooling_time_limiter_on */ false,
    CG::PreconditionerKind::CellBlockJacobi,
    /* compton_matrix_samples */ 100000
);
```

Register `mg_diffusion` with `Simulation` via `RadiationStep`, just like grey `Diffusion`. Both `Diffusion` and `MultigroupDiffusion` support [Individual Timesteps](individual-timesteps.md).

### Multigroup Opacity Interface and Tables

`MultigroupDiffusionCoefficientCalculator` is a type alias for `OpacityCalculator` (`source/Radiation/OpacityCalculator.hpp`, `source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp`). Custom multigroup opacities override the energy-dependent virtual methods:

```cpp
class MyMultigroupOpacity : public OpacityCalculator {
public:
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override;
    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override;
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double T) const override;
    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override;
};
```

Built-in multigroup opacity calculators include `AnalyticOpacity`, `FreeFreeAbsorptionOpacityMultigroup`, and `ZeroAbsorptionZeroDiffusionMultigroup` (`source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp`), plus the thermal group-sampling wrapper `MultigroupOpacity` (`source/3D/radiation/MultigroupOpacity.hpp`).

Multigroup STA opacity tables are stored under `data/STA/MG/`:

| File | Content |
|------|---------|
| `frequency_edges.txt` | Group boundary energies |
| `rho.txt`, `T.txt` | Density (CGS) and temperature grids |
| `sigma_rossland_<g>.txt`, `sigma_rossland_total.txt` | Rosseland mean opacity per group and total |
| `sigma_absorption_rossland_<g>.txt` | Absorption Rosseland opacity per group |
| `sigma_scattering_planck_<g>.txt` | Scattering Planck opacity per group |
| `sigma_planck.txt` | Grey Planck mean opacity |

### Initializing Per-Group Radiation Energy (`planck_integral`)

Use `source/Radiation/planck_integral/planck_integral.hpp` to compute Planck group integrals in CGS:

```cpp
#include "source/Radiation/planck_integral/planck_integral.hpp"

for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
    cell.Eg[g] = planck_integral::planck_energy_density_group_integral(
        energy_groups_boundary[g], energy_groups_boundary[g + 1], T) / cell.density;
```

## Compton Scattering (MACE and CMMC)

Both `MultigroupDiffusion` and STORM `RadiationIMC` support multigroup Compton redistribution with stimulated scattering and detailed balance:

- **MACE tables (default)**: Deterministic number-weighted effective-rate tables built via the MACE submodule (`source/monte/deps/MACE`, `MACEComptonBackend`). By default (`ComptonTableMode::Auto`, `angleBins = 0`), RICH collapses the user's energy grid in milliseconds from the shipped master HDF5 table (`data/compton/mace_compton_master_128g_64T_12a.h5`: 128 log-uniform groups over $10^{-6}\text{–}10^{4}\text{ keV}$, 64 temperatures over $10^3\text{–}1.2\times 10^{10}\text{ K}$, 12 scattering cosine bins, exact MACE solver; read once on MPI rank 0 and broadcast). Aligned subgrids collapse algebraically with zero approximation, and unaligned subgrids use shift-invariant sub-cell collapse. Use `STORM_COMPTON_TABLE_MODE=auto|collapse|build` (or `mg_diffusion.SetComptonTableMode(...)` / `params.comptonTableMode`), `STORM_COMPTON_MASTER_TABLE=<path>`, or `STORM_COMPTON_TABLE_DIR=<dir>` to force fresh/cached `.tbl` builds (`build_compton_table` can prebuild custom `.tbl` files offline, and `convert_compton_master_h5` converts a `.tbl` into a master `.h5`).
- **CMMC tables (optional)**: Monte Carlo sampled tables selected via:
  - `mg_diffusion.SetComptonTableSource(/* mace */ false)` in `MultigroupDiffusion`, or
  - `params.comptonTableSource = STORM::ComptonTableSource::CMMC` in `RadiationIMCParameters`.

Key Compton tuning controls shared conceptually between `MultigroupDiffusion` and STORM:

- **Pair throttle**: `SetComptonPairThrottleOccupation(100.0)` / `comptonPairThrottleOccupation = 100.0` (`<= 0` disables) symmetrically throttles stimulated pair rates at high occupation numbers while preserving detailed balance.
- **Occupation caps**: `SetComptonOccupationCapFactor(10.0)` / `SetComptonOccupationMax(0.0)` (`comptonOccupationCapFactor`, `comptonOccupationMax`).
- **Scattering accounting (`MultigroupDiffusion`)**: `SetScatteringInRosseland(bool)` and `SetComptonInGroupTransport(bool)` prevent double-counting electron scattering in the diffusion coefficient.
- **STORM event modes**: `ComptonEventMode::Thinned` (default, photon-neutral settlement with log-uniform grids), `Exact`, or `Mean`.

## Coupling Diffusion to Hydrodynamics (`DiffusionForce`)

Add the radiation pressure gradient as a hydrodynamic source term via `DiffusionForce` (`source/Radiation/DiffusionForce.hpp`):

```cpp
#include "source/Radiation/DiffusionForce.hpp"

DiffusionForce rad_force(diffusion, eos, /* momentum_limit */ true);
```

Combine `rad_force` with gravity or other source terms using `SeveralSources3D`.

## STORM Monte Carlo Radiation Transport

RICH integrates the **STORM** submodule (`source/monte/`) for 3D Implicit Monte Carlo (IMC) radiation transport coupled to moving-mesh Voronoi hydrodynamics (`source/3D/radiation/`, `source/3D/monte/`).

### Key Classes

| Class | Header | Purpose |
|-------|--------|---------|
| `RadiationMCStep` | `source/newtonian/three_dimensional/simulation/steps/RadiationMCStep.hpp` | `PhysicsStep` wrapper coupling STORM into `Simulation` (global timesteps only; call `afterMeshChange()` after AMR) |
| `MonteCarloRadiationPhysics3D` | `source/3D/radiation/MonteCarloPhysics3D.hpp` | 3D physics base connecting STORM to `Tessellation3D`, `ComputationalCell3D`, `Conserved3D`, and `OpacityCalculator` |
| `STORM::RadiationIMC` | `source/monte/radiation/RadiationIMC.hpp` | Core IMC transport engine configured via `RadiationIMCParameters<NumGroups>` |
| `MonteCarloManager3D` / `STORM::MonteCarloManager` | `source/3D/monte/MonteCarloManager3D.hpp` | Particle lifecycle, communication engine, population control (`CombPopulationControl`), and `WaveTransport` dispatch |
| `STORM::MonteCarloConfig` | `source/monte/manager/MonteCarloConfig.hpp` | Communication buffer sizing, batching (`maxGeneratedParticlesPerRank`), and wave transport tuning (`waveMaxInnerSteps`, `wavePoolHeadroomFactor`) |

### MPI Communication Modes

Under `RICH_MPI`, `RadiationMCStep::ManagerType` selects the particle-exchange engine independently of the compute backend (`SerialCommunicationEngine` is used in serial builds):

| `ManagerType` | Transport Engine |
|---------------|------------------|
| `AUTO_RDMA` (`LEGACY_AUTO_RDMA`, default), `RDMA` (`NEW_RDMA`) | `STORM::ManagerType::Auto` over `STORM::RDMAEngine::OFI` — tries one-sided OFI/libfabric hardware RDMA (`RDMACommunicationEngine`) and falls back to two-sided MPI P2P (`P2PCommunicationEngine`) |
| `MPI_RMA` (`LEGACY_MPI_RMA`) | One-sided MPI RMA engine (`STORM::ManagerType::RDMA` with `STORM::RDMAEngine::MPI`) |
| `RDMA_IBV` (`NEW_IBV_RDMA`, `IBV_RDMA`, `LEGACY_IBV_RDMA`) | One-sided InfiniBand Verbs RDMA engine (`STORM::ManagerType::RDMA` with `STORM::RDMAEngine::IBV`) |
| `P2P` | Two-sided MPI point-to-point engine (`STORM::ManagerType::P2P` / `P2PCommunicationEngine`) |

In the post-processing CLI, `--transport.communication` accepts `auto`, `rdma`, or `p2p` (alias `two-sided`).

### Acceleration Methods (DDMC, Random Walk, Slab)

Configured on `STORM::RadiationIMCParameters<NumGroups>` (`source/monte/radiation/RadiationIMCParameters.hpp`):

- **Discrete Diffusion Monte Carlo (DDMC)**: `withDDMC = true`, `withMultigroupDDMC`, `ddmcWaveEnable = true`, `ddmcMinCellOpticalDepth = 15.0`, `ddmcUseMovingInterfaceCorrection = true`, `ddmcAdvection = true`, `ddmcMaxCellAdvectionPeclet = inf`, `ddmcMaxInterfaceVelocityOverC = 0.1`. Note that `withCompton && withDDMC` is a hard configuration error. See [DDMC Leakage and Moving IMC-DDMC Interfaces](../radiation/ddmc_wollaeger_interface.md).
- **Random Walk (PGRW)**: `withRandomWalk = true`, `rwMinCellOpticalDepth = 25.0`, `rwMinParticleOpticalDepth = 5.0`.
- **Static 1D Slab Transport**: `withSlabTransport = true` folds reflecting transverse `y`/`z` box walls analytically on axis-aligned static slabs.

### Linear Polarization

Build with `--montecarlo-polarization` (`-DRICH_MONTECARLO_POLARIZATION=ON`, which defines `MONTECARLO_POLARIZATION`) to include Stokes `Q`/`U` parameters and polarization basis vectors in each packet (`source/monte/radiation/Polarization.hpp`, `source/3D/radiation/IMCPolarization.hpp`, `PolarizationStatistics.hpp`). Enable at runtime with `params.withPolarization = true` (or `--polarization.enabled true` in post-processing).

### VOLT CPU Threading and GPU Offload (`WaveTransport`)

STORM transports resident packet pools in waves via `STORM::wave::WaveTransport` (`source/monte/wave/WaveTransport.hpp`), which runs identically on `serial`, CPU `openmp`, or GPU `gpu` (`Device`) backends selected at runtime via `VOLT_CONFIG` (compile with `./build_rich.sh <CONFIG> --with-gpu` to enable Kokkos GPU execution):

- `storm.transport`: main wave stages (sources, wave advance, census, comb, tallies) — supports `serial`, `openmp`, `gpu`.
- `storm.transport.remap`, `storm.transport.sources`, `storm.transport.comb`, `storm.transport.staging`: host-only subfeatures supporting `serial` and `openmp`.

For Compton, polarization, observer/tracing, and polymorphic-boundary paths, STORM automatically falls back to host transport (while post-process DDMC residents can still execute in the wave kernel). See [STORM GPU Offloading and WaveTransport](../radiation/gpu_offload.md) for the full eligibility matrix and architecture.

## Monte Carlo Post-Processing

`source/3D/radiation/postprocess/` provides a multi-generation IMC/DDMC spectral and polarization post-processor that reads a `Snapshot3D` HDF5 file, constructs a thermalization flux-source surface (CER) plus optional outer volume emission, and tallies escaping spectra and Stokes parameters onto spherical observers. Options are passed as `--<section>.<field> <value>` (run with `--help` or `--print-effective-config`).

Detailed technical documentation for post-processing subsystems:

- [Continuing a Monte Carlo Post-Process Result (Restart)](../radiation/postprocess-restart.md)
- [Per-Group Weight Window and Packet Provenance](../radiation/postprocess-band-weight-window.md)
- [Volume Emission Cooling Limit](../radiation/postprocess-cooling-limit.md)
- [Generation Batches (`transport.generation-batch-packets`)](../radiation/postprocess-generation-batches.md)
- [Sharded Learned-Cell Scores](../radiation/postprocess-sharded-learned-scores.md)

## Examples and Regression Cases

- **Marshak wave (grey diffusion)**: `regression_tests/cases/marshak_wave_1_diffusion/test.cpp` and [Marshak Wave](../examples/marshak-wave.md)
- **Mach 2 radiative shock**: `regression_tests/cases/mach2_diffusion/test.cpp` (grey) and `regression_tests/cases/mach2_multigroup/test.cpp` (multigroup)
- **Compton equilibration**: `regression_tests/cases/till_compton/test.cpp` and `regression_tests/cases/compton_marshak_wave/`
- **Monte Carlo & DDMC**: `source/monte/examples/densmore2012_ddmc/` (`densmore2012_ddmc`) and `regression_tests/cases/ddmc_mpi_zero_cell/`
