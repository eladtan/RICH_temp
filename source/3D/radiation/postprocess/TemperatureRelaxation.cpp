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

std::vector<PostprocessRuntime::RelaxedCellSnapshot> GatherSortedSnapshots(
    std::vector<PostprocessRuntime::RelaxedCellSnapshot> const& local)
{
    std::vector<uint64_t> localIDs(local.size());
    std::vector<double> localTemps(local.size());
    std::vector<double> localErads(local.size());
    for (size_t k = 0; k < local.size(); ++k) {
        localIDs[k] = static_cast<uint64_t>(local[k].id);
        localTemps[k] = local[k].temperature;
        localErads[k] = local[k].erad;
    }

    std::vector<uint64_t> allIDs = localIDs;
    std::vector<double> allTemps = localTemps;
    std::vector<double> allErads = localErads;
#ifdef RICH_MPI
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int const localCount = static_cast<int>(local.size());
    std::vector<int> counts(static_cast<size_t>(size), 0);
    std::vector<int> displs(static_cast<size_t>(size), 0);
    MPI_Allgather(&localCount, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    long long total = 0;
    for (size_t r = 0; r < counts.size(); ++r) {
        displs[r] = static_cast<int>(total);
        total += counts[r];
    }
    if (total > static_cast<long long>(std::numeric_limits<int>::max()))
        throw UniversalError("Temperature relaxation: too many relaxed cells to gather");
    allIDs.assign(static_cast<size_t>(total), 0);
    allTemps.assign(static_cast<size_t>(total), 0.0);
    allErads.assign(static_cast<size_t>(total), 0.0);
    MPI_Allgatherv(localIDs.data(), localCount, MPI_UINT64_T,
                   allIDs.data(), counts.data(), displs.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    MPI_Allgatherv(localTemps.data(), localCount, MPI_DOUBLE,
                   allTemps.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(localErads.data(), localCount, MPI_DOUBLE,
                   allErads.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
#endif

    std::vector<PostprocessRuntime::RelaxedCellSnapshot> sorted;
    sorted.reserve(allIDs.size());
    for (size_t k = 0; k < allIDs.size(); ++k) {
        sorted.push_back(PostprocessRuntime::RelaxedCellSnapshot{
            static_cast<size_t>(allIDs[k]), allTemps[k], allErads[k]});
    }
    std::sort(sorted.begin(), sorted.end(),
              [](auto const& a, auto const& b) { return a.id < b.id; });
    return sorted;
}

#ifdef RICH_MPI
void RepartitionRuntimeForRelaxation(
    Config const& cfg,
    Config const& relaxCfg,
    PostprocessRuntime& runtime,
    std::vector<double> weights,
    std::string const& label,
    std::vector<std::vector<double>*> const& cellFieldsToMigrate)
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

    MPI_exchange_data(runtime.tess, runtime.cells, false, 1, &runtime.dummyCell);
    for (std::vector<double>* field : cellFieldsToMigrate) {
        if (field == nullptr || field->empty())
            continue;
        double dummy = 0.0;
        MPI_exchange_data(runtime.tess, *field, false, 1, &dummy);
    }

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

#if ENERGY_GROUPS_NUM > 1
    if (cfg.opacityScaleMode != OpacityScaleMode::None) {
        RecomputeOpacityScaleFactors(
            *runtime.opacity, *runtime.greyOpacity, runtime.cells, newN, runtime.rank,
            cfg.opacityScaleMode,
            cfg.opacityScaleAlphaMin, cfg.opacityScaleAlphaMax,
            runtime.applyOpacityScaleFactors,
            label);
    }
#endif

    runtime.boundary = std::make_shared<VacuumBoundaryCondition<Vector3D, Tessellation3D>>(runtime.tess);
    runtime.physics = std::make_shared<RadiationIMC>(
        runtime.tess, runtime.boundary, runtime.cells, runtime.extensives,
        runtime.eos, runtime.opacity, runtime.params);
    runtime.physics->setObserver(runtime.observer);
    ConfigureFluxSourceForCurrentDecomposition(
        relaxCfg, runtime, *runtime.physics, *runtime.opacity, true);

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

void ApplyTemperatureRelaxation(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    if (cfg.temperatureRelaxationIterations == 0)
        return;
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
    if (cfg.temperatureRelaxationPacketsPerIteration == 0)
        throw UniversalError("temperature-relaxation.packets-per-iteration must be > 0");
    if (!(cfg.temperatureRelaxationTransportTime >= 0.0) ||
        !std::isfinite(cfg.temperatureRelaxationTransportTime))
        throw UniversalError("temperature-relaxation.transport-time must be >= 0");
    if (!runtime.physics || !runtime.manager || !runtime.opacity || !runtime.observer)
        throw UniversalError("Temperature relaxation requires initialized transport runtime");

    int const rank = runtime.rank;

    // Step 1: build the frozen hydro CER face-flux table on the original
    // snapshot temperatures, with volume emission off.
    Config relaxCfg = cfg;
    relaxCfg.volumeEmissionEnabled = false;
    runtime.fluxSourceLuminosityScale = 1.0;
    ConfigureFluxSourceForCurrentDecomposition(
        relaxCfg, runtime, *runtime.physics, *runtime.opacity, true);

    if (cfg.temperatureRelaxationCerFlux == TemperatureRelaxationCerFlux::Fld &&
        runtime.totalFldLuminosity > 0.0 && runtime.fluxSourceRawLuminosity > 0.0) {
        runtime.fluxSourceLuminosityScale =
            runtime.totalFldLuminosity / runtime.fluxSourceRawLuminosity;
        ConfigureFluxSourceForCurrentDecomposition(
            relaxCfg, runtime, *runtime.physics, *runtime.opacity, true);
    }

#ifdef RICH_MPI
    // Pre-rebalance across MPI ranks BEFORE iter=0 so CER face cells and
    // optically thick envelope cells are spread evenly across all ranks
    // instead of sitting on a handful of ranks in the raw snapshot layout.
    if (cfg.measuredLoadBalance && runtime.mpiSize > 1) {
        size_t const preN = runtime.tess.GetPointNo();
        std::vector<unsigned char> const preOutside = BuildOutsideFluxSourceMask(cfg, runtime);
        std::vector<double> preWeights(preN, 1.0);
        for (size_t i = 0; i < preN; ++i) {
            if (i >= preOutside.size() || preOutside[i] == 0)
                continue;
            double const vol = std::max(runtime.tess.GetVolume(i), 0.0);
            double const length = std::cbrt(vol);
            double const sigS = runtime.opacity->CalcScatteringOpacity(runtime.cells[i]);
            double const tauS = (sigS > 0.0 && std::isfinite(sigS)) ? (sigS * length) : 0.0;
            bool const isFace = i < runtime.fluxSourceCellLuminosity.size() &&
                                runtime.fluxSourceCellLuminosity[i] > 0.0;
            if (isFace)
                preWeights[i] = 500.0 + 50.0 * std::min(tauS, 50.0);
            else if (tauS > 0.01)
                preWeights[i] = 20.0 + 100.0 * std::min(tauS, 50.0);
            else
                preWeights[i] = 2.0;
        }
        RepartitionRuntimeForRelaxation(cfg, relaxCfg, runtime, std::move(preWeights),
                                        "TEMP_RELAX_PRE_LB", {});
    }
#endif

    // Step 2: classify outside cells eligible for LTE envelope relaxation and
    // record original snapshot (T, Erad) on the current decomposition.
    size_t nCells = runtime.tess.GetPointNo();
    if (runtime.cells.size() < nCells)
        throw UniversalError("Temperature relaxation: fewer cells than tessellation points");

    std::vector<unsigned char> const outside = BuildOutsideFluxSourceMask(cfg, runtime);
    std::vector<double> eligibleFlag(nCells, 0.0);
    std::vector<double> origT(nCells, 0.0);
    std::vector<double> origErad(nCells, 0.0);
    std::vector<double> updatedFlag(nCells, 0.0);
    uint64_t localOutside = 0;
    uint64_t localEligible = 0;
    for (size_t i = 0; i < nCells; ++i) {
        origT[i] = runtime.cells[i].temperature;
        origErad[i] = runtime.cells[i].Erad;
        if (i >= outside.size() || outside[i] == 0)
            continue;
        ++localOutside;
        double const eradVol = runtime.cells[i].density * runtime.cells[i].Erad;
        double const tRad = (eradVol > 0.0 && std::isfinite(eradVol))
            ? std::pow(eradVol / CG::radiation_constant, 0.25) : 0.0;
        if (IsCellLteEligible(runtime.cells[i].temperature, tRad, cfg.temperatureRelaxationMaxLteRatio)) {
            eligibleFlag[i] = 1.0;
            ++localEligible;
        }
    }
    uint64_t globalCounts[2] = {localOutside, localEligible};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, globalCounts, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    uint64_t const globalOutside = globalCounts[0];
    uint64_t const globalEligible = globalCounts[1];

    if (rank == 0) {
        std::cout << "TEMP_RELAX_START iterations=" << cfg.temperatureRelaxationIterations
                  << " cer_flux=" << PostProcessIMC::OptionValueName(cfg.temperatureRelaxationCerFlux)
                  << " cer_scale_init=" << runtime.fluxSourceLuminosityScale
                  << " max_lte_ratio=" << cfg.temperatureRelaxationMaxLteRatio
                  << " damping=" << cfg.temperatureRelaxationDamping
                  << " min_crossings=" << cfg.temperatureRelaxationMinCrossings
                  << " max_step_factor=" << cfg.temperatureRelaxationMaxStepFactor
                  << " outside_cells=" << globalOutside
                  << " eligible_cells=" << globalEligible
                  << " decoupled_cells=" << (globalOutside - globalEligible)
                  << std::endl;
    }

    if (globalEligible == 0) {
        runtime.fluxSourceLuminosityScale = 1.0;
        return;
    }

    // Step 3: configure Fleck=0 CER-only transport with a dedicated observer so
    // the production observer's tallies and photosphere data stay untouched.
    double const relaxTransportTime = (cfg.temperatureRelaxationTransportTime > 0.0)
        ? cfg.temperatureRelaxationTransportTime
        : std::max(20.0 * cfg.transportTime, 2.0e7);
    double const relaxDdmcMinTau = std::min(cfg.ddmcMinCellOpticalDepth, 2.0);
    double const relaxDdmcFaceTau = std::min(cfg.fluxSourceDDMCFaceOpticalDepth, 2.0);
    size_t const faceCells = std::max<size_t>(1, runtime.fluxSourceCellIDs.size());
    size_t const relaxPhotonsPerCell = std::max<size_t>(
        1, (cfg.temperatureRelaxationPacketsPerIteration + 10 * faceCells - 1) / (10 * faceCells));

    auto relaxObserver = std::make_shared<SphericalObserver>(
        cfg.center, cfg.radius, cfg.nObservers, runtime.observer->getGroupBoundaries());

    auto applyRelaxPhysicsSettings = [&]() {
        auto& phys = *runtime.physics;
        phys.setObserver(relaxObserver);
        phys.setPostProcessForceFleckZero(true);
        phys.setWithEgTimeAvg(true);
        phys.setPostProcessTransportTime(relaxTransportTime);
        phys.setPostProcessPolarizationEnabled(false);
        phys.setDDMCMinCellOpticalDepth(relaxDdmcMinTau);
        phys.setDDMCExternalSourceMinFaceOpticalDepth(relaxDdmcFaceTau);
        phys.setNewPhotonsPerCell(relaxPhotonsPerCell);
        phys.setPostProcessWeightSplit(0.0, {}, 1, 0);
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
    summary.eligibleCells = globalEligible;

    for (size_t iter = 0; iter < cfg.temperatureRelaxationIterations; ++iter) {
        auto const iterStart = std::chrono::steady_clock::now();
        relaxObserver->resetTallies();
        runtime.manager->getParticles().clear();
        runtime.physics->reseedRNG(ApplySeedOffset(
            static_cast<uint64_t>(rank + 91827364ULL) * 1009ULL + static_cast<uint64_t>(iter),
            cfg.seedOffset));

        StepOrAbort(*runtime.manager, runtime.cells, relaxTransportTime,
                    "temperature relaxation", rank);

        double energySums[3] = {
            relaxObserver->getTotalCrossingEnergy(),
            relaxObserver->getEmittedEnergy(),
            relaxObserver->getTimedOutEnergy()};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, energySums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        double const lumIn = runtime.fluxSourceInjectedLuminosity;
        double const lumOut = energySums[0] / cfg.sourceDt;
        double const timedOutFrac = (energySums[1] > 0.0) ? (energySums[2] / energySums[1]) : 0.0;

        // In Fld mode, compensate once after iter 0 (and refine after iter 1)
        // for any real Doppler/pdV work so L_out tracks outer L_FLD(R_obs).
        double energyScaleThisIter = 1.0;
        if (cfg.temperatureRelaxationCerFlux == TemperatureRelaxationCerFlux::Fld &&
            iter < 2 &&
            runtime.totalFldLuminosity > 0.0 &&
            lumOut > 0.0 &&
            timedOutFrac < 0.25) {
            double const corr = std::clamp(runtime.totalFldLuminosity / lumOut, 0.2, 5.0);
            if (std::abs(corr - 1.0) > 1.0e-3) {
                runtime.fluxSourceLuminosityScale *= corr;
                energyScaleThisIter = corr;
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
            if (!(eligibleFlag[i] > 0.5))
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

            double const nextT = ApplyConfidenceDampedTemperatureStep(
                oldT, teq, crossings,
                cfg.temperatureRelaxationDamping,
                cfg.temperatureRelaxationMinCrossings,
                cfg.temperatureRelaxationMaxStepFactor,
                kMinRelaxedTemperature,
                kMaxRelaxedTemperature);

            double const relDelta = std::abs(nextT - oldT) / std::max(oldT, kMinRelaxedTemperature);
            relDeltaHist.add(std::max(relDelta, 1.0e-5));
            tempRatioHist.add(nextT / std::max(origT[i], kMinRelaxedTemperature));

            cell.temperature = nextT;
            if (cell.density > 0.0 && std::isfinite(cell.density)) {
                // Set Erad = a T_next^4 / rho so CoolingLimit sees relaxed
                // radiative-equilibrium cells as balanced (a T^4 = E) and CER
                // spectrum temperatures match the relaxed temperature, while
                // untouched decoupled hot cells retain their snapshot (T, Erad).
                double const nextT2 = nextT * nextT;
                cell.Erad = CG::radiation_constant * (nextT2 * nextT2) / cell.density;
            }
            updatedFlag[i] = 1.0;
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

        // Rebalance on the exact measured Fleck=0 step counters whenever rank
        // imbalance is significant (tighter after iter 0, looser later as T cools).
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
                    "TEMP_RELAX_MEASURED_LB",
                    {&origT, &origErad, &eligibleFlag, &updatedFlag});
                nCells = runtime.tess.GetPointNo();
                applyRelaxPhysicsSettings();
                repartitionedThisIter = true;
            }
        }
#endif

        if (!repartitionedThisIter) {
#if ENERGY_GROUPS_NUM > 1
            if (cfg.opacityScaleMode != OpacityScaleMode::None && globalUpdated > 0) {
                RecomputeOpacityScaleFactors(
                    *runtime.opacity, *runtime.greyOpacity, runtime.cells, nCells, rank,
                    cfg.opacityScaleMode,
                    cfg.opacityScaleAlphaMin, cfg.opacityScaleAlphaMax,
                    runtime.applyOpacityScaleFactors,
                    "temperature relaxation");
            }
#endif
            // Refresh CER spectrum temperatures (and updated scale if adjusted).
            ConfigureFluxSourceForCurrentDecomposition(
                relaxCfg, runtime, *runtime.physics, *runtime.opacity, true);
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
                      << " L_in=" << lumIn
                      << " L_out=" << lumOut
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

    // Step 5: restore transport state for Phase C (Fleck=1).
    runtime.manager->getParticles().clear();
    runtime.physics->setObserver(runtime.observer);
    runtime.physics->setPostProcessForceFleckZero(false);
    runtime.physics->setWithEgTimeAvg(runtime.params.withEgTimeAvg);
    runtime.physics->setPostProcessTransportTime(cfg.transportTime);
    runtime.physics->setPostProcessPolarizationEnabled(cfg.polarization);
    runtime.physics->setDDMCMinCellOpticalDepth(cfg.ddmcMinCellOpticalDepth);
    runtime.physics->setDDMCExternalSourceMinFaceOpticalDepth(cfg.fluxSourceDDMCFaceOpticalDepth);
    runtime.physics->setNewPhotonsPerCell(runtime.params.newPhotonsPerCell);

    // Gather original (ID, T, Erad) globally so the grey pass restores the exact
    // original snapshot state even after MPI load-balance migrations in Phase C.
    nCells = runtime.tess.GetPointNo();
    std::vector<PostprocessRuntime::RelaxedCellSnapshot> localSnapshots;
    for (size_t i = 0; i < nCells; ++i) {
        if (updatedFlag[i] > 0.5) {
            localSnapshots.push_back(PostprocessRuntime::RelaxedCellSnapshot{
                runtime.cells[i].ID, origT[i], origErad[i]});
        }
    }
    runtime.temperatureRelaxationSnapshotState = GatherSortedSnapshots(localSnapshots);
    runtime.temperatureRelaxation = summary;

    // Refresh MG observer photospheres on the relaxed temperature field while
    // preserving the original-snapshot grey photospheres.
    if (cfg.photosphere) {
        SphericalObserver::PhotosphereData preservedGrey;
        bool const hadGrey = runtime.observer->hasPhotosphereData() &&
                             runtime.observer->getPhotosphereData().hasGrey();
        if (hadGrey)
            preservedGrey = runtime.observer->getPhotosphereData();
        SphericalObserver::PhotosphereData updated = ComputeObserverPhotospheres(cfg, runtime);
        if (hadGrey) {
            updated.greyRadiusTauTotal = std::move(preservedGrey.greyRadiusTauTotal);
            updated.greyRadiusThermalization = std::move(preservedGrey.greyRadiusThermalization);
            updated.greyValidTauTotal = std::move(preservedGrey.greyValidTauTotal);
            updated.greyValidThermalization = std::move(preservedGrey.greyValidThermalization);
        }
        runtime.observer->setPhotosphereData(std::move(updated));
        AttachEmissionSurfaceToObserver(cfg, runtime);
    }

    ReportVolumeSourceGroups(cfg, runtime, *runtime.opacity, "relaxed");
}

void RestoreSnapshotAfterTemperatureRelaxation(PostprocessRuntime& runtime)
{
    runtime.fluxSourceLuminosityScale = 1.0;
    auto const& saved = runtime.temperatureRelaxationSnapshotState;
    if (saved.empty())
        return;

    size_t const nCells = runtime.tess.GetPointNo();
    if (runtime.cells.size() < nCells)
        throw UniversalError("Temperature relaxation restore: fewer cells than tessellation points");

    uint64_t restored = 0;
    for (size_t i = 0; i < nCells; ++i) {
        size_t const id = runtime.cells[i].ID;
        auto const it = std::lower_bound(
            saved.begin(), saved.end(), id,
            [](PostprocessRuntime::RelaxedCellSnapshot const& entry, size_t targetID) {
                return entry.id < targetID;
            });
        if (it == saved.end() || it->id != id)
            continue;
        runtime.cells[i].temperature = it->temperature;
        runtime.cells[i].Erad = it->erad;
        ++restored;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &restored, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (restored != saved.size()) {
        UniversalError eo("Temperature relaxation restore: cell count mismatch after migration");
        eo.addEntry("Saved cells", static_cast<double>(saved.size()));
        eo.addEntry("Restored cells", static_cast<double>(restored));
        throw eo;
    }
    runtime.temperatureRelaxationSnapshotState.clear();
    runtime.temperatureRelaxationSnapshotState.shrink_to_fit();
}

void MigrateLocalPostProcessState(PostprocessRuntime& /*runtime*/)
{
}

void InstallLocalPhysicsOverrides(
    Config const& /*cfg*/,
    PostprocessRuntime& /*runtime*/,
    RadiationIMC& /*physics*/,
    bool /*multigroupPass*/)
{
}

} // namespace imc_postprocess_tde
