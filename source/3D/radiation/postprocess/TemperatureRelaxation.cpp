#include "TemperatureRelaxation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef __linux__
#include <malloc.h>
#endif

#ifdef RICH_MPI
#include <mpi.h>
#include "PostProcessCommunication.hpp"
#include "source/3D/radiation/IMCMeasuredLoadBalance.hpp"
#include "source/3D/radiation/IMCStepCounterCostCalculator.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/mpi/mpi_commands.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#endif

#include "AdaptiveStatistics.hpp"
#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "CoolingLimit.hpp"
#include "FluxSourceCalculation.hpp"
#include "PhotosphereCalculation.hpp"
#include "PostProcessRestart.hpp"
#include "TransportStep.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"

namespace imc_postprocess_tde {
namespace {

constexpr double kMinRelaxedTemperature = 100.0;
constexpr double kMaxRelaxedTemperature = 1.0e11;

// Global log-histogram quantile estimator (O(1) memory, MPI-size-independent).
struct LogHistogram
{
    static constexpr size_t kBins = 256;
    double logMin = 0.0;
    double logMax = 1.0;
    std::array<uint64_t, kBins> counts{};
    uint64_t total = 0;

    LogHistogram(double minValue, double maxValue)
        : logMin(std::log(minValue)), logMax(std::log(maxValue))
    {}

    void add(double value)
    {
        if (!(value > 0.0) || !std::isfinite(value))
            return;
        double const lv = std::log(value);
        double const frac = (lv - logMin) / (logMax - logMin);
        size_t bin = 0;
        if (frac <= 0.0)
            bin = 0;
        else if (frac >= 1.0)
            bin = kBins - 1;
        else
            bin = static_cast<size_t>(frac * static_cast<double>(kBins));
        if (bin >= kBins)
            bin = kBins - 1;
        ++counts[bin];
        ++total;
    }

    void allreduce()
    {
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, counts.data(), static_cast<int>(kBins),
                      MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    }

    double quantile(double q) const
    {
        if (total == 0)
            return 0.0;
        uint64_t const target = static_cast<uint64_t>(
            std::clamp(q, 0.0, 1.0) * static_cast<double>(total - 1));
        uint64_t seen = 0;
        for (size_t b = 0; b < kBins; ++b) {
            seen += counts[b];
            if (seen > target) {
                double const frac = (static_cast<double>(b) + 0.5) / static_cast<double>(kBins);
                return std::exp(logMin + frac * (logMax - logMin));
            }
        }
        return std::exp(logMax);
    }
};

std::vector<std::uint8_t> BuildPhaseBFleckZeroMask(PostprocessRuntime const& runtime)
{
    size_t const nCells = runtime.tess.GetPointNo();
    std::vector<std::uint8_t> mask(nCells, 0);
    if (!runtime.localCellStateInitialized)
        return mask;
    using State = PostprocessRuntime::LocalCellPostProcessState;
    for (size_t i = 0; i < nCells && i < runtime.localCellState.size(); ++i) {
        if ((runtime.localCellState[i].flags & State::kLteEligible) != 0)
            mask[i] = 1;
    }
    return mask;
}

#ifdef RICH_MPI
// Refreshes local ID-keyed opacity scale factors evaluated strictly at the
// frozen snapshot temperature origT after MPI cell migration during Phase B.
void RefreshFrozenSnapshotOpacityScaleFactors(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
#if ENERGY_GROUPS_NUM > 1
    if (cfg.opacityScaleMode == OpacityScaleMode::None || !runtime.opacity ||
        !runtime.greyOpacity || !runtime.applyOpacityScaleFactors)
        return;
    // Clear existing scale factors first so migrated cells do not miss in the
    // old ID map and ComputeOpacityScaleFactor evaluates unscaled MG opacity.
    runtime.applyOpacityScaleFactors(std::unordered_map<size_t, double>());
    size_t const nCells = runtime.tess.GetPointNo();
    std::unordered_map<size_t, double> factors;
    factors.reserve(nCells);
    for (size_t i = 0; i < nCells && i < runtime.cells.size(); ++i) {
        ComputationalCell3D atSnap = runtime.cells[i];
        if (runtime.localCellStateInitialized && i < runtime.localCellState.size() &&
            runtime.localCellState[i].origT > 0.0 &&
            std::isfinite(runtime.localCellState[i].origT)) {
            atSnap.temperature = runtime.localCellState[i].origT;
        }
        double alpha = 1.0;
        if (ComputeOpacityScaleFactor(*runtime.opacity, *runtime.greyOpacity, atSnap,
                                      cfg.opacityScaleMode, alpha)) {
            if (cfg.opacityScaleAlphaMin > 0.0)
                alpha = std::max(alpha, cfg.opacityScaleAlphaMin);
            if (cfg.opacityScaleAlphaMax > 0.0)
                alpha = std::min(alpha, cfg.opacityScaleAlphaMax);
        } else {
            alpha = 1.0;
        }
        factors.emplace(runtime.cells[i].ID, alpha);
    }
    runtime.applyOpacityScaleFactors(std::move(factors));
#else
    (void)cfg;
    (void)runtime;
#endif
}

void RepartitionRuntimeForRelaxation(
    Config const& cfg,
    Config const& relaxCfg,
    PostprocessRuntime& runtime,
    std::vector<double> weights,
    std::string const& label)
{
    size_t const oldN = runtime.tess.GetPointNo();
    if (weights.size() != oldN)
        throw UniversalError("Temperature relaxation repartition: weight count mismatch");

    double const compression = EffectiveMeasuredLBWeightCompression(cfg);
    for (double& w : weights) {
        if (!(w > 0.0) || !std::isfinite(w))
            w = 1.0;
        w = std::pow(w, compression);
    }

    std::vector<Vector3D> points(oldN);
    for (size_t i = 0; i < oldN; ++i)
        points[i] = runtime.tess.GetMeshPoint(i);

    // Release old transport objects before BuildParallel to keep peak RSS low.
    runtime.manager.reset();
    runtime.physics.reset();
    runtime.popControl.reset();
    runtime.boundary.reset();
#ifdef __linux__
    malloc_trim(0);
#endif

    runtime.tess.BuildParallel(points, weights);
    runtime.tess.ShrinkToFit();

    // Unconditionally enter MPI_exchange_data across ALL ranks, including
    // N_owned == 0 empty ranks (never guard on vector empty()).
    MPI_exchange_data(runtime.tess, runtime.cells, false, 1, &runtime.dummyCell);
    MigrateLocalPostProcessState(runtime);

    size_t const newN = runtime.tess.GetPointNo();
    runtime.nCells = newN;
    if (runtime.cells.size() != newN) {
        UniversalError eo("Temperature relaxation repartition: cell count mismatch");
        eo.addEntry("cells.size()", static_cast<double>(runtime.cells.size()));
        eo.addEntry("newN", static_cast<double>(newN));
        throw eo;
    }
    runtime.cells.shrink_to_fit();
    runtime.extensives.resize(newN);
    for (size_t i = 0; i < newN; ++i)
        PrimitiveToConserved(runtime.cells[i], runtime.tess.GetVolume(i), runtime.extensives[i]);
    runtime.extensives.shrink_to_fit();
#ifdef __linux__
    malloc_trim(0);
#endif

    // Keep alpha_i frozen at snapshot temperature origT across Phase-B migration.
    RefreshFrozenSnapshotOpacityScaleFactors(cfg, runtime);

    runtime.boundary = std::make_shared<VacuumBoundaryCondition<Vector3D, Tessellation3D>>(runtime.tess);
    runtime.physics = std::make_shared<RadiationIMC>(
        runtime.tess, runtime.boundary, runtime.cells, runtime.extensives,
        runtime.eos, runtime.opacity, runtime.params);
    runtime.physics->setObserver(runtime.observer);
    std::vector<std::uint8_t> const fleckZeroMask = BuildPhaseBFleckZeroMask(runtime);
    ConfigureFluxSourceForCurrentDecomposition(
        relaxCfg, runtime, *runtime.physics, *runtime.opacity, true, &fleckZeroMask);
    InstallLocalPhysicsOverrides(relaxCfg, runtime, *runtime.physics, true);

    runtime.popControl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(runtime.tess);
    MonteCarloConfig monteCarloConfig;
    monteCarloConfig.maxGeneratedParticlesPerRank = cfg.generationBatchPackets;
    std::unique_ptr<STORM::CommunicationEngine<Vector3D>> engine =
        MakeCommunicationEngine(runtime.tess, monteCarloConfig, cfg.communication, MPI_COMM_WORLD);
    runtime.manager = std::make_shared<MonteCarloManager3D>(
        runtime.tess, runtime.physics, runtime.popControl, runtime.boundary,
        monteCarloConfig, std::move(engine));

    if (runtime.rank == 0)
        std::cout << label << ": repartitioned for temperature relaxation, rank0 local cells="
                  << newN << std::endl;
}
#endif

} // namespace

bool IsCellLteEligible(double gasTemperature, double radiationTemperature, double maxLteRatio)
{
    if (std::isinf(maxLteRatio) && maxLteRatio > 0.0)
        return gasTemperature > 0.0 && std::isfinite(gasTemperature);
    if (!(gasTemperature > 0.0) || !std::isfinite(gasTemperature) ||
        !(radiationTemperature > 0.0) || !std::isfinite(radiationTemperature))
        return false;
    double const ratio = std::max(gasTemperature / radiationTemperature,
                                  radiationTemperature / gasTemperature);
    return ratio <= maxLteRatio;
}

double ComputeLucyEquilibriumTemperature(
    double currentTemperature,
    std::vector<double> const& sigmaAbsByGroup,
    std::vector<double> const& planckFractionsByGroup,
    std::vector<double> const& groupEnergyDensity,
    double totalEnergyDensity)
{
    size_t const nGroups = std::min({sigmaAbsByGroup.size(),
                                     planckFractionsByGroup.size(),
                                     groupEnergyDensity.size()});
    double absorbed = 0.0;
    double planckMean = 0.0;
    for (size_t g = 0; g < nGroups; ++g) {
        double const sigma = sigmaAbsByGroup[g];
        if (!(sigma > 0.0) || !std::isfinite(sigma))
            continue;
        double const eg = groupEnergyDensity[g];
        if (eg > 0.0 && std::isfinite(eg))
            absorbed += sigma * eg;
        double const bg = planckFractionsByGroup[g];
        if (bg > 0.0 && std::isfinite(bg))
            planckMean += sigma * bg;
    }
    if (absorbed > 0.0 && planckMean > 0.0 &&
        std::isfinite(absorbed) && std::isfinite(planckMean)) {
        double const t4 = absorbed / (CG::radiation_constant * planckMean);
        if (t4 > 0.0 && std::isfinite(t4))
            return std::pow(t4, 0.25);
    }
    if (totalEnergyDensity > 0.0 && std::isfinite(totalEnergyDensity))
        return std::pow(totalEnergyDensity / CG::radiation_constant, 0.25);
    return currentTemperature;
}

double ApplyConfidenceDampedTemperatureStep(
    double currentTemperature,
    double equilibriumTemperature,
    double crossings,
    double baseDamping,
    double minCrossings,
    double maxStepFactor,
    double minTemperature,
    double maxTemperature)
{
    if (!(currentTemperature > 0.0) || !std::isfinite(currentTemperature) ||
        !(equilibriumTemperature > 0.0) || !std::isfinite(equilibriumTemperature) ||
        !(crossings > 0.0) || !std::isfinite(crossings))
        return currentTemperature;

    double const weight = (minCrossings > 0.0)
        ? (crossings / (crossings + minCrossings)) : 1.0;
    double const lambda = std::clamp(baseDamping * weight, 0.0, 1.0);
    if (!(lambda > 0.0))
        return currentTemperature;

    double const boundedEq = std::clamp(equilibriumTemperature, minTemperature, maxTemperature);
    double const logT = (1.0 - lambda) * std::log(currentTemperature) +
                        lambda * std::log(boundedEq);
    double const candidate = std::exp(logT);
    double const lowBound = std::max(minTemperature, currentTemperature / maxStepFactor);
    double const highBound = std::min(maxTemperature, currentTemperature * maxStepFactor);
    return std::clamp(candidate, lowBound, highBound);
}

size_t ComputeAutoTemperatureRelaxationPackets(
    uint64_t outsideCells,
    size_t cerFaceCells)
{
    size_t const safeFaceCells = std::max<size_t>(1, cerFaceCells);
    double const cerFloor = 25.0 * static_cast<double>(safeFaceCells);
    double const shellScaled = (outsideCells > 0)
        ? std::ceil(300.0 * std::pow(static_cast<double>(outsideCells), 2.0 / 3.0))
        : 0.0;
    double const target = std::max({1.0, cerFloor, shellScaled});
    if (!std::isfinite(target) ||
        target >= static_cast<double>(std::numeric_limits<size_t>::max()))
        return std::numeric_limits<size_t>::max();
    return static_cast<size_t>(target);
}

void ApplyTemperatureRelaxation(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    if (cfg.temperatureRelaxationIterations == 0)
        return;
    if (cfg.temperatureRelaxationIterations == PostProcessIMC::kAutoTemperatureRelaxationIterations)
        throw UniversalError("temperature-relaxation.iterations must be resolved before ApplyTemperatureRelaxation");
    if (!cfg.fluxSourceCompare)
        throw UniversalError("temperature-relaxation requires flux-source.enabled true");
    if (!(cfg.temperatureRelaxationDamping > 0.0) || !(cfg.temperatureRelaxationDamping <= 1.0) ||
        !std::isfinite(cfg.temperatureRelaxationDamping))
        throw UniversalError("temperature-relaxation.damping must be in (0, 1]");
    if (!(cfg.temperatureRelaxationMinCrossings >= 0.0) ||
        !std::isfinite(cfg.temperatureRelaxationMinCrossings))
        throw UniversalError("temperature-relaxation.min-crossings must be >= 0");
    if (!(cfg.temperatureRelaxationMaxStepFactor >= 1.0) ||
        !std::isfinite(cfg.temperatureRelaxationMaxStepFactor))
        throw UniversalError("temperature-relaxation.max-step-factor must be >= 1");
    if (!(cfg.temperatureRelaxationMaxLteRatio >= 1.0) ||
        std::isnan(cfg.temperatureRelaxationMaxLteRatio))
        throw UniversalError("temperature-relaxation.max-lte-ratio must be >= 1 or inf");
    if (!(cfg.temperatureRelaxationTransportTime >= 0.0) ||
        !std::isfinite(cfg.temperatureRelaxationTransportTime))
        throw UniversalError("temperature-relaxation.transport-time must be >= 0");
    if (!(cfg.temperatureRelaxationMinCumulativeConfidence >= 0.0) ||
        !(cfg.temperatureRelaxationMinCumulativeConfidence <= 1.0) ||
        !std::isfinite(cfg.temperatureRelaxationMinCumulativeConfidence))
        throw UniversalError("temperature-relaxation.min-cumulative-confidence must be in [0, 1]");
    if (!(cfg.temperatureRelaxationShockPacketFraction >= 0.0) ||
        !(cfg.temperatureRelaxationShockPacketFraction <= 1.0) ||
        !std::isfinite(cfg.temperatureRelaxationShockPacketFraction))
        throw UniversalError("temperature-relaxation.shock-packet-fraction must be in [0, 1]");
    if (!runtime.physics || !runtime.manager || !runtime.opacity || !runtime.observer)
        throw UniversalError("Temperature relaxation requires initialized transport runtime");

    int const rank = runtime.rank;
    using State = PostprocessRuntime::LocalCellPostProcessState;

    if (!runtime.localCellStateInitialized)
        InitializeLocalCellPostProcessState(cfg, runtime);

    // Resolve CER flux mode (Auto defaults to Hydro when boundaryMode != LegacyClipped).
    TemperatureRelaxationCerFlux const effectiveCerFlux =
        (cfg.temperatureRelaxationCerFlux == TemperatureRelaxationCerFlux::Auto)
            ? (cfg.fluxSourceBoundaryMode != FluxSourceBoundaryMode::LegacyClipped
                   ? TemperatureRelaxationCerFlux::Hydro
                   : TemperatureRelaxationCerFlux::Fld)
            : cfg.temperatureRelaxationCerFlux;

    // Count global outside and LTE-eligible cells from rank-local state.
    size_t nCells = runtime.tess.GetPointNo();
    if (runtime.cells.size() < nCells || runtime.localCellState.size() < nCells)
        throw UniversalError("Temperature relaxation: cell or localCellState size mismatch");

    uint64_t localOutside = 0;
    uint64_t localEligible = 0;
    for (size_t i = 0; i < nCells; ++i) {
        uint32_t const f = runtime.localCellState[i].flags;
        if ((f & State::kOutside) != 0) {
            ++localOutside;
            if ((f & State::kLteEligible) != 0)
                ++localEligible;
        }
    }
    uint64_t globalCounts[2] = {localOutside, localEligible};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, globalCounts, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    uint64_t const globalOutside = globalCounts[0];
    uint64_t const globalEligible = globalCounts[1];

    if (globalEligible == 0) {
        runtime.fluxSourceLuminosityScale = 1.0;
        return;
    }

    // RAII guard ensures runtime.phaseBActive is cleared on any exit path.
    struct PhaseBGuard
    {
        bool& active;
        explicit PhaseBGuard(bool& flag) : active(flag) { active = true; }
        ~PhaseBGuard() { active = false; }
    } phaseBGuard(runtime.phaseBActive);

    // Step 1: configure stratified CER + non-LTE shock volume sources.
    // LTE cells (fleckZeroMask[i] == 1) have volume emission masked off and
    // run at Fleck = 0; non-LTE shock cells (fleckZeroMask[i] == 0) stay at
    // Fleck = 1 with energy-proportional volume emission (burninExact = false)
    // and their Stage-1 emission caps.
    Config relaxCfg = cfg;
    relaxCfg.volumeEmissionBurninExact = false;
    runtime.fluxSourceLuminosityScale = 1.0;
    {
        std::vector<std::uint8_t> const fleckZeroMask = BuildPhaseBFleckZeroMask(runtime);
        ConfigureFluxSourceForCurrentDecomposition(
            relaxCfg, runtime, *runtime.physics, *runtime.opacity, true, &fleckZeroMask);
    }

    if (effectiveCerFlux == TemperatureRelaxationCerFlux::Fld &&
        runtime.totalFldLuminosity > 0.0 && runtime.fluxSourceRawLuminosity > 0.0) {
        runtime.fluxSourceLuminosityScale =
            runtime.totalFldLuminosity / runtime.fluxSourceRawLuminosity;
        std::vector<std::uint8_t> const fleckZeroMask = BuildPhaseBFleckZeroMask(runtime);
        ConfigureFluxSourceForCurrentDecomposition(
            relaxCfg, runtime, *runtime.physics, *runtime.opacity, true, &fleckZeroMask);
    }

    size_t const faceCells = std::max<size_t>(1, runtime.fluxSourceCellIDs.size());
    size_t const targetPackets = (cfg.temperatureRelaxationPacketsPerIteration > 0)
        ? cfg.temperatureRelaxationPacketsPerIteration
        : ComputeAutoTemperatureRelaxationPackets(globalOutside, faceCells);
    size_t const packetDenom = 10 * faceCells;
    size_t const relaxPhotonsPerCell = std::max<size_t>(
        1, (targetPackets / packetDenom) + ((targetPackets % packetDenom) != 0 ? 1 : 0));

    if (rank == 0) {
        std::cout << "TEMP_RELAX_START iterations=" << cfg.temperatureRelaxationIterations
                  << " cer_flux=" << PostProcessIMC::OptionValueName(effectiveCerFlux)
                  << " cer_scale_init=" << runtime.fluxSourceLuminosityScale
                  << " max_lte_ratio=" << cfg.temperatureRelaxationMaxLteRatio
                  << " damping=" << cfg.temperatureRelaxationDamping
                  << " min_crossings=" << cfg.temperatureRelaxationMinCrossings
                  << " max_step_factor=" << cfg.temperatureRelaxationMaxStepFactor
                  << " min_cum_conf=" << cfg.temperatureRelaxationMinCumulativeConfidence
                  << " shock_frac=" << cfg.temperatureRelaxationShockPacketFraction
                  << " target_packets=" << targetPackets
                  << (cfg.temperatureRelaxationPacketsPerIteration == 0 ? "(auto)" : "")
                  << " cer_cells=" << faceCells
                  << " photons_per_cer_cell=" << relaxPhotonsPerCell
                  << " outside_cells=" << globalOutside
                  << " eligible_cells=" << globalEligible
                  << " decoupled_cells=" << (globalOutside - globalEligible)
                  << std::endl;
    }

#ifdef RICH_MPI
    // Pre-rebalance across MPI ranks BEFORE iter=0 so CER face cells,
    // optically thick envelope cells, and active shock cells are spread evenly.
    if (cfg.measuredLoadBalance && runtime.mpiSize > 1) {
        size_t const preN = runtime.tess.GetPointNo();
        std::vector<double> preWeights(preN, 1.0);
        for (size_t i = 0; i < preN; ++i) {
            if ((runtime.localCellState[i].flags & State::kOutside) == 0)
                continue;
            double const vol = std::max(runtime.tess.GetVolume(i), 0.0);
            double const length = std::cbrt(vol);
            double const sigS = runtime.opacity->CalcScatteringOpacity(runtime.cells[i]);
            double const tauS = (sigS > 0.0 && std::isfinite(sigS)) ? (sigS * length) : 0.0;
            bool const isFace = i < runtime.fluxSourceCellLuminosity.size() &&
                                runtime.fluxSourceCellLuminosity[i] > 0.0;
            bool const isShockEmitter = i < runtime.volumeEmissionCellLuminosity.size() &&
                                        runtime.volumeEmissionCellLuminosity[i] > 0.0;
            if (isFace)
                preWeights[i] = 500.0 + 50.0 * std::min(tauS, 50.0);
            else if (isShockEmitter)
                preWeights[i] = 200.0 + 50.0 * std::min(tauS, 50.0);
            else if (tauS > 0.01)
                preWeights[i] = 20.0 + 100.0 * std::min(tauS, 50.0);
            else
                preWeights[i] = 2.0;
        }
        RepartitionRuntimeForRelaxation(cfg, relaxCfg, runtime, std::move(preWeights),
                                        "TEMP_RELAX_PRE_LB");
        nCells = runtime.tess.GetPointNo();
    }
#endif

    // Step 2: configure per-cell Fleck=0 / shock Fleck=1 transport with a
    // dedicated observer so the production observer's tallies stay untouched.
    double const relaxTransportTime = (cfg.temperatureRelaxationTransportTime > 0.0)
        ? cfg.temperatureRelaxationTransportTime
        : std::max(20.0 * cfg.transportTime, 2.0e7);
    double const relaxDdmcMinTau = std::max(cfg.ddmcMinCellOpticalDepth, 15.0);
    double const relaxDdmcFaceTau = cfg.fluxSourceDDMCFaceOpticalDepth;

    auto relaxObserver = std::make_shared<SphericalObserver>(
        cfg.center, cfg.radius, cfg.nObservers, runtime.observer->getGroupBoundaries());

    auto applyRelaxPhysicsSettings = [&]() {
        auto& phys = *runtime.physics;
        phys.setPostProcessPolarizationEnabled(false);
        phys.setObserver(relaxObserver);
        // Use per-cell fleckZeroMask (installed via InstallLocalPhysicsOverrides)
        // instead of global postProcessForceFleckZero so non-LTE shock cells
        // keep Fleck = 1 while LTE cells run at Fleck = 0.
        phys.setPostProcessForceFleckZero(false);
        InstallLocalPhysicsOverrides(relaxCfg, runtime, phys, true);
        phys.setWithEgTimeAvg(true);
        phys.setPostProcessTransportTime(relaxTransportTime);
        phys.setDDMCMinCellOpticalDepth(relaxDdmcMinTau);
        phys.setDDMCExternalSourceMinFaceOpticalDepth(relaxDdmcFaceTau);
        phys.setNewPhotonsPerCell(relaxPhotonsPerCell);
        phys.setPostProcessWeightSplit(0.0, {}, 1, 0);
        phys.setPostProcessExplorationMaxWeight(0.0);
        phys.setPostProcessLearnedMaxWeight(0.0);
        bool const hasShockVolume = relaxCfg.volumeEmissionEnabled && runtime.volumeEmissionCells > 0;
        double const shockFrac = hasShockVolume
            ? std::clamp(cfg.temperatureRelaxationShockPacketFraction, 0.0, 0.95) : 0.0;
        phys.setPostProcessStratifiedBudget(
            1.0 - shockFrac, targetPackets);
    };
    applyRelaxPhysicsSettings();

    std::vector<double> const& groupBoundaries = runtime.opacity->energy_groups_boundary;
    std::vector<double> const& groupCenters = runtime.opacity->energy_groups_center;
    size_t const nGroups = static_cast<size_t>(ENERGY_GROUPS_NUM);
    bool const multigroupValid = (nGroups > 1) &&
        groupBoundaries.size() == nGroups + 1 &&
        groupCenters.size() == nGroups;

    std::vector<double> sigmaAbsByGroup(nGroups, 0.0);
    std::vector<double> planckFractionsByGroup(nGroups, 0.0);
    std::vector<double> groupEnergyDensity(nGroups, 0.0);

    PostprocessRuntime::TemperatureRelaxationSummary summary;
    summary.applied = true;
    summary.iterations = cfg.temperatureRelaxationIterations;
    summary.targetPacketsPerIteration = static_cast<uint64_t>(targetPackets);
    summary.eligibleCells = globalEligible;

    for (size_t iter = 0; iter < cfg.temperatureRelaxationIterations; ++iter) {
        auto const iterStart = std::chrono::steady_clock::now();
        relaxObserver->resetTallies();
        relaxObserver->resetGenerationSourceCellEscapeStats();
        runtime.manager->getParticles().clear();
        runtime.physics->reseedRNG(ApplySeedOffset(
            static_cast<uint64_t>(rank + 91827364ULL) * 1009ULL + static_cast<uint64_t>(iter),
            cfg.seedOffset));

        StepOrAbort(*runtime.manager, runtime.cells, relaxTransportTime,
                    "temperature relaxation", rank);

        double localShockEscaped = 0.0;
        if (relaxCfg.volumeEmissionEnabled && runtime.volumeEmissionCells > 0) {
            for (auto const& stat : relaxObserver->getGenerationSourceCellEscapeStats()) {
                if (runtime.fluxSourceCellIDs.find(stat.cellID) == runtime.fluxSourceCellIDs.end())
                    localShockEscaped += stat.energy;
            }
        }
        double energySums[5] = {
            relaxObserver->getTotalCrossingEnergy(),
            relaxObserver->getEmittedEnergy(),
            relaxObserver->getTimedOutEnergy(),
            localShockEscaped,
            relaxObserver->getCoreSinkEnergy()};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, energySums, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        double const netInjectedEnergy = std::max(0.0, energySums[1] - energySums[4]);
        double const lumIn = (netInjectedEnergy > 0.0)
            ? (netInjectedEnergy / cfg.sourceDt) : runtime.fluxSourceInjectedLuminosity;
        double const lumOut = energySums[0] / cfg.sourceDt;
        double const lumShockOut = energySums[3] / cfg.sourceDt;
        double const lumCerOut = std::max(0.0, lumOut - lumShockOut);
        double const timedOutFrac = (energySums[1] > 0.0) ? (energySums[2] / energySums[1]) : 0.0;

        // In Fld mode, subtract escaping non-LTE shock power from L_FLD(R_obs)
        // and rescale CER faces uniformly so L_CER_out + L_shock_out tracks L_FLD.
        double energyScaleThisIter = 1.0;
        if (effectiveCerFlux == TemperatureRelaxationCerFlux::Fld &&
            iter < 2 &&
            runtime.totalFldLuminosity > 0.0 &&
            lumCerOut > 0.0 &&
            timedOutFrac < 0.25) {
            double const targetCerOut = std::max(0.0, runtime.totalFldLuminosity - lumShockOut);
            if (targetCerOut > 0.0) {
                double const corr = std::clamp(targetCerOut / lumCerOut, 0.2, 5.0);
                if (std::abs(corr - 1.0) > 1.0e-3) {
                    runtime.fluxSourceLuminosityScale *= corr;
                    energyScaleThisIter = (lumOut > 0.0)
                        ? ((lumCerOut * corr + lumShockOut) / lumOut) : corr;
                }
            }
        }

        double const steadyScale = (relaxTransportTime / cfg.sourceDt) * energyScaleThisIter;
        auto const& egAvg = runtime.physics->getEgTimeAvg();
        auto const& eradAvg = runtime.physics->getEradTimeAvg();
        auto const& stepCounters = runtime.manager->GetCellsStepsCounters();

        nCells = runtime.tess.GetPointNo();
        LogHistogram relDeltaHist(1.0e-5, 10.0);
        LogHistogram tempRatioHist(1.0e-2, 1.0e2);
        uint64_t localUpdated = 0;

        for (size_t i = 0; i < nCells; ++i) {
            State& st = runtime.localCellState[i];
            if ((st.flags & State::kLteEligible) == 0)
                continue;
            double const crossings = (i < stepCounters.size())
                ? static_cast<double>(stepCounters[i]) : 0.0;
            double const eradSS = (i < eradAvg.size()) ? (eradAvg[i] * steadyScale) : 0.0;
            if (!(crossings > 0.0) || !(eradSS > 0.0) || !std::isfinite(eradSS))
                continue;

            ComputationalCell3D& cell = runtime.cells[i];
            double const oldT = cell.temperature;
            double teq = oldT;
            if (multigroupValid && i < egAvg.size()) {
                double const kT = CG::boltzmann_constant * oldT;
                for (size_t g = 0; g < nGroups; ++g) {
                    double const sigma = runtime.opacity->CalcAbsorptionOpacity(cell, groupCenters[g]);
                    sigmaAbsByGroup[g] = (sigma > 0.0 && std::isfinite(sigma)) ? sigma : 0.0;
                    double bg = 0.0;
                    if (kT > 0.0 && std::isfinite(kT)) {
                        double const a = groupBoundaries[g] / kT;
                        double const b = std::min(groupBoundaries[g + 1] / kT, 500.0);
                        if (b > a && a < 500.0) {
                            double const w = planck_integral::planck_integral(a, b);
                            if (w > 0.0 && std::isfinite(w))
                                bg = w;
                        }
                    }
                    planckFractionsByGroup[g] = bg;
                    double const eg = egAvg[i][g] * steadyScale;
                    groupEnergyDensity[g] = (eg > 0.0 && std::isfinite(eg)) ? eg : 0.0;
                }
                teq = ComputeLucyEquilibriumTemperature(
                    oldT, sigmaAbsByGroup, planckFractionsByGroup, groupEnergyDensity, eradSS);
            } else {
                teq = std::pow(eradSS / CG::radiation_constant, 0.25);
            }

            double const confWeight = (cfg.temperatureRelaxationMinCrossings > 0.0)
                ? (crossings / (crossings + cfg.temperatureRelaxationMinCrossings)) : 1.0;
            double const lambdaK = std::clamp(cfg.temperatureRelaxationDamping * confWeight, 0.0, 1.0);
            double const nextT = ApplyConfidenceDampedTemperatureStep(
                oldT, teq, crossings,
                cfg.temperatureRelaxationDamping,
                cfg.temperatureRelaxationMinCrossings,
                cfg.temperatureRelaxationMaxStepFactor,
                kMinRelaxedTemperature,
                kMaxRelaxedTemperature);

            double const relDelta = std::abs(nextT - oldT) / std::max(oldT, kMinRelaxedTemperature);
            relDeltaHist.add(std::max(relDelta, 1.0e-5));
            tempRatioHist.add(nextT / std::max(st.origT, kMinRelaxedTemperature));

            st.cumulativeLambda = 1.0 - (1.0 - st.cumulativeLambda) * (1.0 - lambdaK);
            cell.temperature = nextT;
            if (cell.density > 0.0 && std::isfinite(cell.density)) {
                double const nextT2 = nextT * nextT;
                cell.Erad = CG::radiation_constant * (nextT2 * nextT2) / cell.density;
            }
            st.effectiveElectronT = nextT;
            st.flags |= State::kPhaseBUpdated;
            if (runtime.localComptonEgActive && i < runtime.localComptonEg.size()) {
                if (multigroupValid && i < egAvg.size()) {
                    for (size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g) {
                        double const eg = egAvg[i][g] * steadyScale;
                        runtime.localComptonEg[i][g] = (eg > 0.0 && std::isfinite(eg)) ? eg : 0.0;
                    }
                } else {
                    InitializeCellComptonEgFromSnapshot(
                        cfg, runtime.opacity.get(), cell, cell.Erad, runtime.localComptonEg[i]);
                }
            }
            ++localUpdated;
        }

        relDeltaHist.allreduce();
        tempRatioHist.allreduce();
        uint64_t globalUpdated = localUpdated;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &globalUpdated, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif

        double iterSeconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - iterStart).count();
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &iterSeconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        // Capture per-iteration subset-RW step count before any repartition resets runtime.physics.
        uint64_t globalRwSteps = static_cast<uint64_t>(runtime.physics->getRandomWalkStepCount());
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &globalRwSteps, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
        summary.totalSubsetRandomWalkSteps += globalRwSteps;

        // Rebalance on the exact measured Phase-B step counters whenever rank
        // imbalance is significant.
        bool repartitionedThisIter = false;
#ifdef RICH_MPI
        if (iter + 1 < cfg.temperatureRelaxationIterations &&
            cfg.measuredLoadBalance && runtime.mpiSize > 1) {
            uint64_t localRankSteps = 0;
            for (size_t i = 0; i < nCells && i < stepCounters.size(); ++i)
                localRankSteps += static_cast<uint64_t>(stepCounters[i]);
            uint64_t sumSteps = 0;
            uint64_t maxSteps = 0;
            MPI_Allreduce(&localRankSteps, &sumSteps, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(&localRankSteps, &maxSteps, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
            double const avgSteps = static_cast<double>(sumSteps) / static_cast<double>(runtime.mpiSize);
            double const imbalance = (avgSteps > 0.0) ? (static_cast<double>(maxSteps) / avgSteps) : 1.0;
            if (rank == 0) {
                std::cout << "TEMP_RELAX_STEP_IMBALANCE iter=" << (iter + 1)
                          << " max/avg=" << std::setprecision(4)
                          << imbalance << " total_steps=" << sumSteps << std::endl;
            }
            double const rebalanceThreshold = (iter == 0) ? 2.5 : 4.0;
            if (imbalance > rebalanceThreshold && sumSteps > 0) {
                std::vector<size_t> cellIDs(nCells);
                for (size_t i = 0; i < nCells; ++i)
                    cellIDs[i] = runtime.cells[i].ID;
                std::vector<size_t> const& localParticles = runtime.physics->getLastSourcePhotonsPerCell();
                auto localMeasurements = imc_measured_lb::BuildLocalMeasurements(
                    cellIDs, stepCounters, localParticles);
                imc_measured_lb::Parameters lbParams;
                lbParams.floorCost = 1.0;
                lbParams.stepWeight = 1.0;
                lbParams.particleWeight = 1.0;
                lbParams.particleCostAfterClamp = true;
                lbParams.medianClampFactor = std::max(
                    (cfg.measuredLBClampFactor > 0.0) ? cfg.measuredLBClampFactor : 200.0,
                    1000.0);
                lbParams.missingCellCost = 5.0;
                lbParams.multigroupZeroStepInflation = 5.0;
                lbParams.maxCellImbalance = MEASURED_LB_MAX_CELL_IMBALANCE;
                lbParams.useMedianClamp = true;
                lbParams.clampToActiveMean = cfg.measuredLBClampToActiveMean;
                auto localCosts = imc_measured_lb::BuildMeasuredCosts(
                    localMeasurements, lbParams, true, MPI_COMM_WORLD);
                IMCStepCounterCostCalculator::Parameters calcParams;
                calcParams.floorCost = lbParams.floorCost;
                calcParams.missingCellCost = lbParams.missingCellCost;
                IMCStepCounterCostCalculator costCalc(std::move(localCosts), calcParams);
                auto measuredWeights = costCalc.CalculateCost(runtime.tess, runtime.cells);
                RepartitionRuntimeForRelaxation(
                    cfg, relaxCfg, runtime, std::move(measuredWeights),
                    "TEMP_RELAX_MEASURED_LB");
                nCells = runtime.tess.GetPointNo();
                applyRelaxPhysicsSettings();
                repartitionedThisIter = true;
            }
        }
#endif

        // Note: alpha_i(T_snap) stays FROZEN throughout all Phase-B iterations
        // (recomputed once after Stage-2 / before Phase C).
        if (!repartitionedThisIter && iter + 1 < cfg.temperatureRelaxationIterations) {
            std::vector<std::uint8_t> const fleckZeroMask = BuildPhaseBFleckZeroMask(runtime);
            ConfigureFluxSourceForCurrentDecomposition(
                relaxCfg, runtime, *runtime.physics, *runtime.opacity, true, &fleckZeroMask);
            applyRelaxPhysicsSettings();
        }

        summary.updatedCells = globalUpdated;
        summary.cerLuminosityScale = runtime.fluxSourceLuminosityScale;
        summary.finalLuminosityIn = lumIn;
        summary.finalLuminosityOut = lumOut;
        summary.finalTimedOutFraction = timedOutFrac;
        summary.finalMedianRelDeltaT = relDeltaHist.quantile(0.5);
        summary.finalP90RelDeltaT = relDeltaHist.quantile(0.9);
        summary.finalMedianTempRatio = tempRatioHist.quantile(0.5);

        if (rank == 0) {
            double const fldRatio = (runtime.totalFldLuminosity > 0.0)
                ? (lumOut / runtime.totalFldLuminosity) : 0.0;
            std::cout << "TEMP_RELAX iter=" << (iter + 1) << "/" << cfg.temperatureRelaxationIterations
                      << " iter_s=" << std::setprecision(4) << iterSeconds
                      << " rw_steps=" << globalRwSteps
                      << " L_in=" << lumIn
                      << " L_out=" << lumOut
                      << " L_shock_out=" << lumShockOut
                      << " L_out/L_FLD=" << fldRatio
                      << " timed_out=" << timedOutFrac
                      << " cer_scale=" << runtime.fluxSourceLuminosityScale
                      << " updated=" << globalUpdated << "/" << globalEligible
                      << " rel_dT_med=" << summary.finalMedianRelDeltaT
                      << " rel_dT_p90=" << summary.finalP90RelDeltaT
                      << " T/T_snap_med=" << summary.finalMedianTempRatio
                      << " (p10=" << tempRatioHist.quantile(0.1)
                      << " p90=" << tempRatioHist.quantile(0.9) << ")"
                      << std::endl;
        }
    }

    // Step 3: restore transport state for Phase C (Fleck=1) and reset step counters.
    runtime.phaseBActive = false;
    runtime.manager->getParticles().clear();
    {
        auto& counters = runtime.manager->GetCellsStepsCounters();
        std::fill(counters.begin(), counters.end(), size_t(0));
    }
    nCells = runtime.tess.GetPointNo();
    runtime.nCells = nCells;
    runtime.extensives.resize(nCells);
    for (size_t i = 0; i < nCells; ++i)
        PrimitiveToConserved(runtime.cells[i], runtime.tess.GetVolume(i), runtime.extensives[i]);

    runtime.physics->setPostProcessPolarizationEnabled(cfg.polarization);
    runtime.physics->setObserver(runtime.observer);
    runtime.physics->setPostProcessForceFleckZero(false);
    runtime.physics->setPostProcessFleckZeroMask({});
    runtime.physics->setPostProcessStratifiedBudget(0.0, 0);
    runtime.physics->setWithEgTimeAvg(runtime.params.withEgTimeAvg);
    runtime.physics->setPostProcessTransportTime(cfg.transportTime);
    runtime.physics->setDDMCMinCellOpticalDepth(cfg.ddmcMinCellOpticalDepth);
    runtime.physics->setDDMCExternalSourceMinFaceOpticalDepth(cfg.fluxSourceDDMCFaceOpticalDepth);
    runtime.physics->setNewPhotonsPerCell(runtime.params.newPhotonsPerCell);
    runtime.physics->setPostProcessVolumeEmissionExactBase(cfg.volumeEmissionBurninExact);

    runtime.temperatureRelaxation = summary;
    ReportVolumeSourceGroups(cfg, runtime, *runtime.opacity, "relaxed");
}

void RestoreSnapshotAfterTemperatureRelaxation(PostprocessRuntime& runtime)
{
    runtime.fluxSourceLuminosityScale = 1.0;
    if (!runtime.localCellStateInitialized || runtime.greySnapshotRestored)
        return;
    if (!runtime.temperatureRelaxation.applied)
        return;

    size_t const nCells = runtime.tess.GetPointNo();
    if (runtime.cells.size() < nCells || runtime.localCellState.size() < nCells)
        throw UniversalError("Temperature relaxation restore: cell or localCellState size mismatch");

    using State = PostprocessRuntime::LocalCellPostProcessState;
    for (size_t i = 0; i < nCells; ++i) {
        State& st = runtime.localCellState[i];
        runtime.cells[i].temperature = st.origT;
        runtime.cells[i].Erad = st.origErad;
        st.effectiveElectronT = st.origT;
        st.emissionCap = 0.0;
        st.cumulativeLambda = 0.0;
        st.flags &= ~(State::kStage1Cooled | State::kPhaseBUpdated | State::kStage2Cooled);
    }
    runtime.coolingLimitHasEmissionCaps = false;
    runtime.greySnapshotRestored = true;
}

void MigrateLocalPostProcessState(PostprocessRuntime& runtime)
{
#ifdef RICH_MPI
    if (runtime.localCellStateInitialized) {
        PostprocessRuntime::LocalCellPostProcessState dummyState{};
        MPI_exchange_data(runtime.tess, runtime.localCellState, false, 1, &dummyState);
        runtime.localCellState.shrink_to_fit();
        if (runtime.localCellState.size() != runtime.tess.GetPointNo()) {
            UniversalError eo("MigrateLocalPostProcessState: localCellState size mismatch after migration");
            eo.addEntry("localCellState.size()", static_cast<double>(runtime.localCellState.size()));
            eo.addEntry("tess.GetPointNo()", static_cast<double>(runtime.tess.GetPointNo()));
            throw eo;
        }
    }
    if (runtime.localComptonEgActive) {
        std::array<double, ENERGY_GROUPS_NUM> dummyEg{};
        dummyEg.fill(0.0);
        MPI_exchange_data(runtime.tess, runtime.localComptonEg, false, 1, &dummyEg);
        runtime.localComptonEg.shrink_to_fit();
        if (runtime.localComptonEg.size() != runtime.tess.GetPointNo()) {
            UniversalError eo("MigrateLocalPostProcessState: localComptonEg size mismatch after migration");
            eo.addEntry("localComptonEg.size()", static_cast<double>(runtime.localComptonEg.size()));
            eo.addEntry("tess.GetPointNo()", static_cast<double>(runtime.tess.GetPointNo()));
            throw eo;
        }
    }
#else
    (void)runtime;
#endif
}

void InstallLocalPhysicsOverrides(
    Config const& cfg,
    PostprocessRuntime& runtime,
    RadiationIMC& physics,
    bool multigroupPass)
{
    physics.setPostProcessExternalSourceAbsorbInward(
        cfg.fluxSourceCompare && cfg.fluxSourceBoundaryMode == FluxSourceBoundaryMode::Marshak);

    size_t const nCells = runtime.tess.GetPointNo();
    if (runtime.localCellStateInitialized) {
        std::vector<double> effT(nCells, 0.0);
        for (size_t i = 0; i < nCells && i < runtime.localCellState.size(); ++i) {
            double const t = runtime.localCellState[i].effectiveElectronT;
            effT[i] = (t > 0.0 && std::isfinite(t)) ? t : runtime.cells[i].temperature;
        }
        physics.setPostProcessEffectiveElectronTemperatures(std::move(effT));
    } else {
        physics.setPostProcessEffectiveElectronTemperatures({});
    }

    if (multigroupPass && cfg.compton && runtime.localComptonEgActive) {
        physics.setPostProcessComptonGroupEnergies(runtime.localComptonEg);
    } else {
        physics.setPostProcessComptonGroupEnergies({});
    }

    if (multigroupPass && runtime.phaseBActive && runtime.localCellStateInitialized) {
        physics.setPostProcessFleckZeroMask(BuildPhaseBFleckZeroMask(runtime));
    } else {
        physics.setPostProcessFleckZeroMask({});
    }
}

} // namespace imc_postprocess_tde
