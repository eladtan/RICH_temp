#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <H5Cpp.h>

#include "source/3D/output/read3D.hpp"
#include "source/3D/output/Snapshot3D.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/3D/monte/MonteCarloManager3D.hpp"
#include "PostProcessCommunication.hpp"
#include "NearestCellOwner.hpp"
#ifdef RICH_MPI
#include "source/monte/manager/communication/RDMACommunicationEngine.hpp"
#endif // RICH_MPI
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/SphericalObserver.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/newtonian/three_dimensional/OndrejEOS.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/Radiation/STAgreyOpacity.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "CMMC/src/units/units.hpp"
#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "source/misc/universal_error.hpp"
#include "source/misc/simple_io.hpp"
#include "source/misc/utils.hpp"
#include "source/misc/mesh_generator3D.hpp"

#include <fstream>
#include <iomanip>
#include <limits>
#include <unordered_map>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

#include "IMCPostProcess.hpp"
#include "PostProcessCommandLine.hpp"
#include "PostProcessConfig.hpp"
#include "PostProcessResultWriter.hpp"
#include "PostProcessRestart.hpp"
#include "PostProcessRuntime.hpp"
#include "AdaptiveStatistics.hpp"
#include "PhotosphereCalculation.hpp"
#include "ForwardCalculation.hpp"
#include "GreyCalculation.hpp"
#include "FluxSourceCalculation.hpp"
#include "CoolingLimit.hpp"
#include "CoolingLimitTimeStep.hpp"
#include "SnapshotRadiation.hpp"
#include "TemperatureRelaxation.hpp"

using namespace imc_postprocess_tde;

namespace {

PostProcessIMC::PostProcessResult* embeddedResultSink = nullptr;

PostProcessIMC::PostProcessPassResult ToPublicResult(
    ForwardPostprocessResult const& value)
{
    PostProcessIMC::PostProcessPassResult result;
    result.ran = value.ran;
    result.usesVelocity = value.usesVelocity;
    result.usesDDMC = value.usesDDMC;
    result.usesPolarization = value.usesPolarization;
    result.usesCompton = value.usesCompton;
    result.sourceLuminosity = value.sourceLuminosity;
    result.emittedLuminosity = value.emittedLuminosity;
    result.crossingLuminosity = value.crossingLuminosity;
    result.crossingLuminosityStderr = value.crossingLuminosityStderr;
    result.emittedEnergy = value.emittedEnergy;
    result.coreSinkEnergy = value.coreSinkEnergy;
    result.comptonWork = value.comptonWork;
    result.dopplerWork = value.dopplerWork;
    result.timedOutFraction = value.timedOutFraction;
    result.luminosityWeightedPolarizationDegree =
        value.luminosityWeightedPolarizationDegree;
    result.polarizedObserverCount = value.polarizedObserverCount;
    result.splitCopies = value.splitCopies;
    result.splitRefusals = value.splitRefusals;
    result.groupSplitCopies = value.groupSplitCopies;
    result.weightCapExtraPhotons = value.weightCapExtraPhotons;
    result.weightCappedCells = value.weightCappedCells;
    result.allocatedCells = value.allocatedCells;
    result.probePredictedPackets = value.probePredictedPackets;
    result.probePackets = value.probePackets;
    return result;
}

void BroadcastPassResult(ForwardPostprocessResult& result)
{
#ifdef RICH_MPI
    int flags[5] = {
        result.ran ? 1 : 0,
        result.usesVelocity ? 1 : 0,
        result.usesDDMC ? 1 : 0,
        result.usesPolarization ? 1 : 0,
        result.usesCompton ? 1 : 0};
    double values[10] = {
        result.sourceLuminosity,
        result.emittedLuminosity,
        result.crossingLuminosity,
        result.crossingLuminosityStderr,
        result.emittedEnergy,
        result.coreSinkEnergy,
        result.comptonWork,
        result.dopplerWork,
        result.timedOutFraction,
        result.luminosityWeightedPolarizationDegree};
    unsigned long long polarizedObservers =
        static_cast<unsigned long long>(result.polarizedObserverCount);
    MPI_Bcast(flags, 5, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(values, 10, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(
        &polarizedObservers, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    result.ran = flags[0] != 0;
    result.usesVelocity = flags[1] != 0;
    result.usesDDMC = flags[2] != 0;
    result.usesPolarization = flags[3] != 0;
    result.usesCompton = flags[4] != 0;
    result.sourceLuminosity = values[0];
    result.emittedLuminosity = values[1];
    result.crossingLuminosity = values[2];
    result.crossingLuminosityStderr = values[3];
    result.emittedEnergy = values[4];
    result.coreSinkEnergy = values[5];
    result.comptonWork = values[6];
    result.dopplerWork = values[7];
    result.timedOutFraction = values[8];
    result.luminosityWeightedPolarizationDegree = values[9];
    result.polarizedObserverCount =
        static_cast<uint64_t>(polarizedObservers);
#else
    (void)result;
#endif
}

Config ToInternalConfig(PostProcessIMC::PostProcessConfig const& publicConfig)
{
    Config cfg;
    cfg.inputPath = publicConfig.input.snapshot;
    cfg.outputPath = ReplaceExtension(publicConfig.output.stem, ".h5");
    cfg.vtkOutput = ReplaceExtension(publicConfig.output.stem, ".vtk");
    cfg.writeVtk = publicConfig.output.writeVtk;
    cfg.opacityDir = publicConfig.input.multigroupOpacityDirectory;
    cfg.greyOpacityDir = publicConfig.input.greyOpacityDirectory;
    cfg.eosDir = publicConfig.input.eosDirectory;
    cfg.inputMissingRadiation = publicConfig.input.missingRadiation;
    cfg.restartFrom = publicConfig.restart.from;
    cfg.restartInPlace = publicConfig.restart.inPlace;
    cfg.radius = publicConfig.observer.radius;
    cfg.nObservers = publicConfig.observer.count;
    cfg.sourceDt = publicConfig.transport.sourceDt;
    cfg.transportTime = publicConfig.transport.duration;
    cfg.center = publicConfig.observer.center;
    cfg.photonsPerCell = publicConfig.transport.photonsPerCell;
    cfg.compton = publicConfig.transport.compton.enabled;
    cfg.comptonSamples = publicConfig.transport.compton.matrixSamples;
    cfg.comptonAngleDependent = publicConfig.transport.compton.angleDependent;
    cfg.nGenerations = publicConfig.transport.generations;
    cfg.ddmc = publicConfig.transport.ddmc;
    cfg.randomWalk = publicConfig.transport.randomWalk;
    cfg.ddmcMinCellOpticalDepth = publicConfig.transport.ddmcMinCellOpticalDepth;
    cfg.weightCutoffFraction = publicConfig.transport.weightCutoffFraction;
    cfg.ddmcMovingInterfaceCorrection = publicConfig.transport.ddmcMovingInterfaceCorrection;
    cfg.ddmcAdvection = publicConfig.transport.ddmcAdvection;
    cfg.ddmcMaxCellAdvectionPeclet = publicConfig.transport.ddmcMaxCellAdvectionPeclet;
    cfg.ddmcCompressionMaxDynamicalTimes = publicConfig.transport.ddmcCompressionMaxDynamicalTimes;
    cfg.splitObserverFraction = publicConfig.transport.splitObserverFraction;
    cfg.splitEscapeReference = publicConfig.transport.splitEscapeReference;
    cfg.splitMaxCopies = publicConfig.transport.splitMaxCopies;
    cfg.splitCopyBudget = publicConfig.transport.splitCopyBudget;
    cfg.generationBatchPackets = publicConfig.transport.generationBatchPackets;
    cfg.splitPerGroup = publicConfig.transport.splitPerGroup;
    cfg.splitGroupScale = publicConfig.transport.splitGroupScale;
    cfg.splitGroupFloor = publicConfig.transport.splitGroupFloor;
    cfg.splitImportanceFloor = publicConfig.transport.splitImportanceFloor;
    cfg.seedOffset = static_cast<uint64_t>(publicConfig.transport.seedOffset);
    cfg.packetProvenance = publicConfig.diagnostics.packetProvenance;
    cfg.generationStokes = publicConfig.diagnostics.generationStokes;
    cfg.bandReports = publicConfig.diagnostics.bandReports;
    cfg.useCellVelocities = publicConfig.transport.useCellVelocities;
    switch (publicConfig.transport.communication) {
    case PostProcessIMC::MonteCarloCommunication::Rdma:
        cfg.communication = CommunicationMode::Rdma; break;
    case PostProcessIMC::MonteCarloCommunication::TwoSided:
        cfg.communication = CommunicationMode::TwoSided; break;
    default:
        cfg.communication = CommunicationMode::Auto; break;
    }
    cfg.polarization = publicConfig.polarization.enabled;
    cfg.photosphere = publicConfig.photosphere.enabled;
    cfg.greyEnabled = publicConfig.grey.enabled;
    cfg.fluxSourceCompare = publicConfig.fluxSource.enabled;
    cfg.fluxSourceThermalizationTau = publicConfig.fluxSource.thermalizationTau;
    cfg.fluxSourceRays = publicConfig.fluxSource.constructionRays;
    cfg.fluxSourceDDMCFaceOpticalDepth = publicConfig.fluxSource.ddmcFaceOpticalDepth;
    cfg.fluxSourceSurfaceMode = publicConfig.fluxSource.surfaceMode;
    cfg.fluxSourceRemoveEnclosedOutside = publicConfig.fluxSource.removeEnclosedOutside;
    cfg.fluxSourceSmoothingFloor = publicConfig.fluxSource.smoothingFloor;
    cfg.fluxSourceSmoothingPhotosphereCap = publicConfig.fluxSource.smoothingPhotosphereCap;
    cfg.fluxSourceMappingNeighbours = publicConfig.fluxSource.mappingNeighbours;
    cfg.fluxSourceMappingMaxDepthFactor = publicConfig.fluxSource.mappingMaxDepthFactor;
    cfg.fluxSourceMinGroupPlanckFraction = publicConfig.fluxSource.mgMinGroupPlanckFraction;
    if (!(cfg.fluxSourceMinGroupPlanckFraction >= 0.0) || !(cfg.fluxSourceMinGroupPlanckFraction <= 1.0) ||
        !std::isfinite(cfg.fluxSourceMinGroupPlanckFraction))
        throw UniversalError("flux-source.mg-min-group-planck-fraction must be in [0, 1]");
    cfg.fluxSourceSpectrumTemperature = publicConfig.fluxSource.spectrumTemperature;
    cfg.fluxSourceFaceFlux = publicConfig.fluxSource.faceFlux;
    cfg.fluxSourceBoundaryMode = publicConfig.fluxSource.boundaryMode;
    cfg.fluxSourcePruneInterior = publicConfig.fluxSource.pruneInterior;
    cfg.fluxSourcePruneInteriorCoarseTarget = publicConfig.fluxSource.pruneInteriorCoarseTarget;
    // Volume emission is the flux-source mode's outside emission: without
    // the flux source it has no surface to be outside of.
    cfg.volumeEmissionEnabled = publicConfig.volumeEmission.enabled && publicConfig.fluxSource.enabled;
    cfg.volumeEmissionCutoffFraction = publicConfig.volumeEmission.cutoffFraction;
    cfg.volumeEmissionBurninPacketsTarget = publicConfig.volumeEmission.burninPacketsTarget;
    cfg.volumeEmissionGateGroups = publicConfig.volumeEmission.gateGroups;
    cfg.volumeEmissionBurninExact = publicConfig.volumeEmission.burninExact;
    cfg.volumeEmissionExplorationWeightFraction = publicConfig.volumeEmission.explorationWeightFraction;
    if (!(cfg.volumeEmissionExplorationWeightFraction >= 0.0))
        throw UniversalError("volume-emission.exploration-weight-fraction must be >= 0");
    if (std::isnan(publicConfig.volumeEmission.explorationWeightFractionGrey))
        throw UniversalError("volume-emission.exploration-weight-fraction-grey must be a number (negative = same as MG)");
    cfg.volumeEmissionExplorationWeightFractionGrey = publicConfig.volumeEmission.explorationWeightFractionGrey < 0.0
        ? cfg.volumeEmissionExplorationWeightFraction
        : publicConfig.volumeEmission.explorationWeightFractionGrey;
    cfg.volumeEmissionCapLearnedWeight = publicConfig.volumeEmission.capLearnedWeight;
    cfg.volumeEmissionLearnedPhotonsPerCellBudget = publicConfig.volumeEmission.learnedPhotonsPerCellBudget;
    cfg.volumeEmissionLearnedPhotonsPerCellBudgetGrey = publicConfig.volumeEmission.learnedPhotonsPerCellBudgetGrey;
    cfg.volumeEmissionLearnedMinPhotons = publicConfig.volumeEmission.learnedMinPhotons;
    cfg.volumeEmissionLearnedMaxPhotons = publicConfig.volumeEmission.learnedMaxPhotons;
    cfg.volumeEmissionTargetPacketsPerGen = publicConfig.volumeEmission.targetPacketsPerGen;
    cfg.volumeEmissionCoolingLimit = publicConfig.volumeEmission.coolingLimit;
    cfg.volumeEmissionCoolingLimitCfl = publicConfig.volumeEmission.coolingLimitCfl;
    cfg.volumeEmissionCoolingLimitDt = publicConfig.volumeEmission.coolingLimitDt;
    cfg.volumeEmissionCoolingLimitMode = publicConfig.volumeEmission.coolingLimitMode;
    cfg.volumeEmissionCoolingLimitTimeMode = publicConfig.volumeEmission.coolingLimitTimeMode;
    cfg.volumeEmissionCoolingLimitBhMass = publicConfig.volumeEmission.coolingLimitBhMass;
    cfg.volumeEmissionCoolingLimitSourceCfl = publicConfig.volumeEmission.coolingLimitSourceCfl;
    cfg.volumeEmissionCoolingLimitPerPass = publicConfig.volumeEmission.coolingLimitPerPass;
    cfg.polarizationManualScatterings =
        publicConfig.polarization.manualScatteringsAfterAcceleration;
    cfg.polarizationDepolarizationScatterings =
        publicConfig.polarization.depolarizationScatterings;
    cfg.polarizationClosure = publicConfig.polarization.acceleratedClosure;
    cfg.measuredLoadBalance = publicConfig.loadBalance.measured;
    switch (publicConfig.opacityScaling.mode) {
    case PostProcessIMC::OpacityScaleMode::None:
        cfg.opacityScaleMode = OpacityScaleMode::None;
        break;
    case PostProcessIMC::OpacityScaleMode::Rosseland:
        cfg.opacityScaleMode = OpacityScaleMode::Rosseland;
        break;
    case PostProcessIMC::OpacityScaleMode::Planck:
        cfg.opacityScaleMode = OpacityScaleMode::Planck;
        break;
    case PostProcessIMC::OpacityScaleMode::Auto:
        cfg.opacityScaleMode = OpacityScaleMode::Auto;
        break;
    }
    cfg.opacityScaleAlphaMin = publicConfig.opacityScaling.alphaMin;
    cfg.opacityScaleAlphaMax = publicConfig.opacityScaling.alphaMax;
    if (cfg.opacityScaleAlphaMin < 0.0 || cfg.opacityScaleAlphaMax < 0.0 ||
        (cfg.opacityScaleAlphaMax > 0.0 && cfg.opacityScaleAlphaMin > cfg.opacityScaleAlphaMax))
        throw UniversalError("opacity-scaling.alpha-min/alpha-max must be >= 0 with min <= max");
    cfg.temperatureRelaxationIterations = publicConfig.temperatureRelaxation.iterations;
    cfg.temperatureRelaxationPacketsPerIteration =
        publicConfig.temperatureRelaxation.packetsPerIteration;
    cfg.temperatureRelaxationDamping = publicConfig.temperatureRelaxation.damping;
    cfg.temperatureRelaxationMinCrossings = publicConfig.temperatureRelaxation.minCrossings;
    cfg.temperatureRelaxationMaxStepFactor = publicConfig.temperatureRelaxation.maxStepFactor;
    cfg.temperatureRelaxationMaxLteRatio = publicConfig.temperatureRelaxation.maxLteRatio;
    cfg.temperatureRelaxationTransportTime = publicConfig.temperatureRelaxation.transportTime;
    cfg.temperatureRelaxationCerFlux = publicConfig.temperatureRelaxation.cerFlux;
    cfg.temperatureRelaxationMinCumulativeConfidence = publicConfig.temperatureRelaxation.minCumulativeConfidence;
    cfg.temperatureRelaxationShockPacketFraction = publicConfig.temperatureRelaxation.shockPacketFraction;
    cfg.adaptiveSourceCells = publicConfig.adaptive.source.enabled;
    cfg.adaptiveSourceBurnin = publicConfig.adaptive.source.burninGenerations;
    cfg.adaptiveSourceStrength = publicConfig.adaptive.source.strength;
    cfg.adaptiveSourceEma = publicConfig.adaptive.source.ema;
    cfg.adaptiveSourceMinEscapedFrac = publicConfig.adaptive.source.minEscapedFraction;
    cfg.adaptiveSourceMaxFactor = publicConfig.adaptive.source.maxFactor;
    cfg.adaptiveSourceBurninPhotonMultiplier =
        publicConfig.adaptive.source.burninPhotonMultiplier;
    cfg.adaptiveSourceLearnedReserveFrac =
        publicConfig.adaptive.source.learnedReserveFraction;
    cfg.adaptiveSourceLearnedMinFactor = publicConfig.adaptive.source.learnedMinFactor;
    cfg.adaptiveSourceLearnedMinPhotons = publicConfig.adaptive.source.learnedMinPhotons;
    cfg.adaptiveSourceLearnedMaxPhotons = publicConfig.adaptive.source.learnedMaxPhotons;
    cfg.adaptiveSourceLearnedPhotonsPerCellBudget =
        publicConfig.adaptive.source.learnedPhotonsPerCellBudget;
    cfg.adaptiveSourceScorePower = publicConfig.adaptive.source.scorePower;
    cfg.adaptiveSourceWeightScoreFrac = publicConfig.adaptive.source.weightScoreFraction;
    cfg.adaptiveSourceRampStartPhotons = publicConfig.adaptive.source.rampStartPhotons;
    cfg.adaptiveSourceRampFactor = publicConfig.adaptive.source.rampFactor;
    cfg.adaptiveObserverEquity = publicConfig.adaptive.observer.equity;
    cfg.adaptiveObserverExtraBudgetFrac =
        publicConfig.adaptive.observer.extraBudgetFraction;
    cfg.adaptiveObserverTargetNeff =
        publicConfig.adaptive.observer.targetEffectivePackets;
    cfg.adaptiveObserverTargetPolSnr =
        publicConfig.adaptive.observer.targetPolarizationSnr;
    cfg.adaptiveObserverTargetPolSigma =
        publicConfig.adaptive.observer.targetPolarizationSigma;
    cfg.adaptiveObserverNormalizeDeficits =
        publicConfig.adaptive.observer.normalizeDeficits;
    cfg.adaptiveObserverDeficitMax = publicConfig.adaptive.observer.maxDeficit;
    cfg.adaptiveObserverDeficitEma = publicConfig.adaptive.observer.deficitEma;
    cfg.measuredLBWeightCompression = publicConfig.loadBalance.weightCompression;
    cfg.adaptiveLBImbalanceThreshold = publicConfig.loadBalance.imbalanceThreshold;
    cfg.adaptiveLBCooldownGenerations = publicConfig.loadBalance.cooldownGenerations;
    cfg.adaptiveLBMaxRebalances = publicConfig.loadBalance.maxRebalances;
    cfg.measuredLBFinalPeriod = publicConfig.loadBalance.finalPeriod;
    cfg.measuredLBClampToActiveMean = publicConfig.loadBalance.clampToActiveMean;
    cfg.measuredLBClampFactor = publicConfig.loadBalance.clampFactor;
    cfg.adaptiveGroupQuality = publicConfig.adaptive.group.quality;
    cfg.adaptiveGroupSourceCells = publicConfig.adaptive.group.sourceCells;
    cfg.adaptiveGroupFrequencySampling = publicConfig.adaptive.group.frequencySampling;
    cfg.adaptiveGroupHistory = publicConfig.adaptive.group.history;
    cfg.adaptiveGroupTargetNeff = publicConfig.adaptive.group.targetEffectivePackets;
    cfg.adaptiveGroupTargetPolSnr = publicConfig.adaptive.group.targetPolarizationSnr;
    cfg.adaptiveGroupDeficitMax = publicConfig.adaptive.group.maxDeficit;
    cfg.adaptiveGroupMinCrossings = publicConfig.adaptive.group.minCrossings;
    cfg.adaptiveGroupMinLuminosity = publicConfig.adaptive.group.minLuminosity;
    cfg.adaptiveGroupMinLuminosityFracOfGroupMax =
        publicConfig.adaptive.group.minLuminosityFractionOfGroupMax;
    cfg.adaptiveGroupIneligiblePriorityCap =
        publicConfig.adaptive.group.ineligiblePriorityCap;
    cfg.adaptiveGroupRetainPriorityFloor = publicConfig.adaptive.group.retainPriorityFloor;
    cfg.adaptiveGroupLuminosityNormalization =
        publicConfig.adaptive.group.luminosityNormalization;
    cfg.adaptiveGroupLuminosityGlobalWeight =
        publicConfig.adaptive.group.luminosityGlobalWeight;
    cfg.adaptiveGroupLuminosityPower = publicConfig.adaptive.group.luminosityPower;
    cfg.adaptiveGroupPolarizationPower = publicConfig.adaptive.group.polarizationPower;
    cfg.adaptiveGroupLuminosityWeight = publicConfig.adaptive.group.luminosityWeight;
    cfg.adaptiveGroupPolarizationWeight = publicConfig.adaptive.group.polarizationWeight;
    cfg.adaptiveGroupPolarizationFloor = publicConfig.adaptive.group.polarizationFloor;
    cfg.adaptiveGroupHistoryEma = publicConfig.adaptive.group.historyEma;
    cfg.adaptiveGroupScoreEma = publicConfig.adaptive.group.scoreEma;
    cfg.adaptiveGroupStrength = publicConfig.adaptive.group.strength;
    cfg.adaptiveGroupPdfFloor = publicConfig.adaptive.group.pdfFloor;
    cfg.adaptiveGroupMaxBias = publicConfig.adaptive.group.maxBias;
    cfg.adaptiveGroupMaxWeightCorrection = publicConfig.adaptive.group.maxWeightCorrection;
    cfg.adaptiveGroupMaxLocalStats = publicConfig.adaptive.group.maxLocalStats;
    cfg.adaptiveGroupStatMinCount = publicConfig.adaptive.group.statMinCount;
    cfg.adaptiveGroupStatPriorityKeep = publicConfig.adaptive.group.statPriorityKeep;
    cfg.adaptiveGroupFallbackToIntegratedOnOverflow =
        publicConfig.adaptive.group.fallbackToIntegratedOnOverflow;
    cfg.adaptiveDiagnosticsVerbose = publicConfig.diagnostics.verboseAdaptive;
    return cfg;
}

std::vector<double> IntegrateFldFluxOverObserverPatches(
    Voronoi3D const& tess,
    std::vector<Vector3D> const& fldFlux,
    SphericalObserver const& observer,
    int rank)
{
    size_t const nCells = tess.GetPointNo();
    size_t const nObservers = observer.getNumObservers();
    constexpr size_t samplesPerObserver = 32;

    if (fldFlux.size() < nCells)
        throw UniversalError("FLD surface integration received too few cell fluxes");
    if (nObservers == 0)
        throw UniversalError("FLD surface integration requires observers");
#ifndef RICH_MPI
    if (nCells == 0)
        throw UniversalError("FLD surface integration requires cells");
#endif

    size_t const sampleCount = samplesPerObserver * nObservers;
    std::vector<Vector3D> const sampleDirections =
        fibonacci_sphere_directions(sampleCount);
    std::vector<Vector3D> const& observerDirections = observer.getDirections();
    std::vector<double> luminosity(nObservers, 0.0);
    unsigned long long localEvaluated = 0;

    double const radius = observer.getRadius();
    double const sampleArea = 4.0 * std::acos(-1.0) * radius * radius
                            / static_cast<double>(sampleCount);

    // Integrate the finite-volume FLD field as it is represented: a
    // piecewise-constant value in each Voronoi cell. Sub-sampling each angular
    // bin removes nearest-generator aliasing without smoothing across shocks,
    // opacity jumps, or resolution transitions.
    //
    // A sample belongs to the cell of its nearest generator, which can live on
    // a rank other than the one whose domain holds the point; NearestLocalCells
    // hands each sample to the rank owning that cell, so the integral does not
    // depend on the domain decomposition or the MPI size. Every sample is
    // evaluated, including any outside the box.
    std::vector<Vector3D> samplePoints(sampleCount);
    for (size_t s = 0; s < sampleCount; ++s)
        samplePoints[s] = observer.getCenter() + sampleDirections[s] * radius;
    std::vector<size_t> const localCell =
        NearestLocalCells(tess, samplePoints, rank, true);

    for (size_t s = 0; s < sampleCount; ++s) {
        if (localCell[s] >= nCells)
            continue;
        Vector3D const& direction = sampleDirections[s];
        size_t observerIndex = 0;
        double bestAlignment = -std::numeric_limits<double>::infinity();
        for (size_t p = 0; p < nObservers; ++p) {
            double const alignment = ScalarProd(direction, observerDirections[p]);
            if (alignment > bestAlignment) {
                bestAlignment = alignment;
                observerIndex = p;
            }
        }

        double const radialFlux = ScalarProd(fldFlux[localCell[s]], direction);
        luminosity[observerIndex] += std::max(0.0, radialFlux) * sampleArea;
        ++localEvaluated;
    }

#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, luminosity.data(),
                  static_cast<int>(nObservers), MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    unsigned long long globalEvaluated = 0;
    MPI_Allreduce(&localEvaluated, &globalEvaluated, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
    unsigned long long const globalEvaluated = localEvaluated;
#endif

    if (globalEvaluated != static_cast<unsigned long long>(sampleCount)) {
        UniversalError eo("FLD surface quadrature did not evaluate every sample exactly once");
        eo.addEntry("Expected samples", sampleCount);
        eo.addEntry("Evaluated samples", globalEvaluated);
        throw eo;
    }

    return luminosity;
}

} // namespace

PostProcessIMC::PostProcessScenario PostProcessIMC::MakeStaSnapshotScenario(
    std::string name)
{
    PostProcessScenario scenario;
    scenario.name = std::move(name);

    scenario.factories.loadSnapshot = [](
        PostProcessConfig::Input const& input,
        ParallelContext const& parallel) {
#ifdef RICH_MPI
        Snapshot3D snapshot = ReadSnapshot3DParallel(input.snapshot);
        int const fileRanks = GetNumberOfRanksInHDF(input.snapshot);
        if (parallel.size < fileRanks && parallel.rank == 0) {
            for (int fileRank = parallel.size; fileRank < fileRanks; ++fileRank) {
                Snapshot3D extra = ReadSnapshot3DParallel(input.snapshot, fileRank);
                snapshot.cells.insert(snapshot.cells.end(),
                                      extra.cells.begin(), extra.cells.end());
                snapshot.mesh_points.insert(snapshot.mesh_points.end(),
                                            extra.mesh_points.begin(),
                                            extra.mesh_points.end());
            }
        }
        return snapshot;
#else
        (void)parallel;
        return ReadSnapshot3D(input.snapshot);
#endif
    };

    scenario.factories.transformSnapshot = [](
        Snapshot3D& snapshot, ParallelContext const&) {
        double const lengthScale = 7e10;
        double const massScale = 2e33;
        double const timeScale = 1603;
        double const densityScale =
            massScale / (lengthScale * lengthScale * lengthScale);
        double const velocityScale = lengthScale / timeScale;
        double const specificEnergyScale =
            lengthScale * lengthScale / (timeScale * timeScale);

        snapshot.ll = snapshot.ll * lengthScale;
        snapshot.ur = snapshot.ur * lengthScale;
        snapshot.time *= timeScale;
        for (Vector3D& point : snapshot.mesh_points)
            point = point * lengthScale;
        for (ComputationalCell3D& cell : snapshot.cells) {
            cell.density *= densityScale;
            cell.pressure *= massScale /
                (timeScale * timeScale * lengthScale);
            cell.internal_energy *= specificEnergyScale;
            cell.velocity = cell.velocity * velocityScale;
            cell.dt *= timeScale;
            cell.Erad *= specificEnergyScale;
            for (size_t group = 0; group < ENERGY_GROUPS_NUM; ++group)
                cell.Eg[group] *= specificEnergyScale;
        }
    };

    scenario.factories.createEquationOfState = [](
        PostProcessConfig::Input const& input) {
        return std::make_shared<OndrejEOS>(
            input.eosDirectory + "density.txt",
            input.eosDirectory + "Pfile.txt",
            input.eosDirectory + "csfile.txt",
            input.eosDirectory + "Sfile.txt",
            input.eosDirectory + "Ufile.txt",
            input.eosDirectory + "Tfile.txt",
            input.eosDirectory + "CVfile.txt",
            1.0, 1.0, 1.0);
    };
    scenario.factories.createMultigroupOpacity = [](
        PostProcessConfig::Input const& input) {
        return std::static_pointer_cast<OpacityCalculator>(
            std::make_shared<STAMGopacityMC>(
                input.multigroupOpacityDirectory));
    };
    scenario.factories.createGreyOpacity = [](
        PostProcessConfig::Input const& input) {
        return std::static_pointer_cast<OpacityCalculator>(
            std::make_shared<STAgreyOpacity>(input.greyOpacityDirectory));
    };
    scenario.factories.applyOpacityScaleFactors = [](
        OpacityCalculator& opacity,
        std::unordered_map<size_t, double> factors) {
        STAMGopacityMC* sta = dynamic_cast<STAMGopacityMC*>(&opacity);
        if (sta == nullptr)
            throw UniversalError(
                "STA scenario opacity scaling requires STAMGopacityMC");
        sta->SetRosselandScaleFactors(std::move(factors));
    };
    scenario.factories.createObserver = [](
        PostProcessConfig::Observer const& observer,
        std::vector<double> const& groupBoundaries) {
        return std::make_shared<SphericalObserver>(
            observer.center, observer.radius, observer.count,
            groupBoundaries);
    };
    scenario.factories.configureSource = [](
        SourceContext&, PostProcessConfig const&) {};
    return scenario;
}

int PostProcessIMC::RunPostProcessMain(
    int argc, char* argv[], PostProcessScenario scenario)
{
#ifdef RICH_MPI
    int mpiInitialized = 0;
    MPI_Initialized(&mpiInitialized);
    bool ownsMpi = (mpiInitialized == 0);
    if (ownsMpi)
        MPI_Init(&argc, &argv);
    int rank = 0, mpiSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
#else
    int rank = 0, mpiSize = 1;
#endif

    std::exception_ptr embeddedFailure;
    try {
        CommandLineAction const action =
            ParseCommandLine(argc, argv, scenario.defaults, rank);
        if (action == CommandLineAction::Help) {
            PrintCommandLineHelp(scenario.defaults, rank);
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 0;
        }
        if (action == CommandLineAction::Error) {
            if (rank == 0)
                std::cerr << "Use --help to list supported options.\n";
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 1;
        }

        Config cfg = ToInternalConfig(scenario.defaults);
        if (!ValidateConfig(cfg, rank)) {
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 1;
        }
#ifndef RICH_IMC_DDMC_ENABLED
        if (cfg.ddmc) {
            if (rank == 0)
                std::cerr << "Error: DDMC is enabled, but this executable was built without RadiationIMC_DDMC.cpp. "
                          << "Rebuild with forward DDMC support or pass --transport.ddmc false.\n";
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 1;
        }
#endif
#ifndef MONTECARLO_POLARIZATION
        if (cfg.polarization) {
            if (rank == 0)
                std::cerr
                    << "Error: polarization is enabled for imc_postprocess_tde, but this executable "
                    << "was built without MONTECARLO_POLARIZATION. Rebuild with "
                    << "--montecarlo-polarization or pass --polarization.enabled false.\n";
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 1;
        }
#endif
        scenario.defaults.input.greyOpacityDirectory = cfg.greyOpacityDir;
        scenario.defaults.transport.duration = cfg.transportTime;
        if (action == CommandLineAction::PrintEffectiveConfig) {
            PrintEffectiveConfig(scenario.defaults, rank);
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 0;
        }

        if (rank == 0) {
            std::cout << "=== TDE IMC Post-Processing ===\n"
                      << "Input:           " << cfg.inputPath << "\n"
                      << "Output:          " << cfg.outputPath << "\n"
                      << "Opacity dir:     " << cfg.opacityDir << "\n"
                      << "Grey opacity:    " << cfg.greyOpacityDir << "\n"
                      << "EOS dir:         " << cfg.eosDir << "\n"
                      << "Radius:          " << cfg.radius << " cm\n"
                      << "Observers:       " << cfg.nObservers << "\n"
                      << "Source dt:       " << cfg.sourceDt << " s\n"
                      << "Transport time:  " << cfg.transportTime << " s\n"
                      << "Photons/cell:    " << cfg.photonsPerCell << "\n"
                      << "Center:          (" << cfg.center.x << ", " << cfg.center.y << ", " << cfg.center.z << ")\n"
                      << "Compton:         " << (cfg.compton ? "yes" : "no") << "\n"
                      << "DDMC min cell tau: " << cfg.ddmcMinCellOpticalDepth << "\n"
                      << "Weight cutoff:   " << cfg.weightCutoffFraction << " of the emission weight\n"
                      << "DDMC moving-interface correction: " << (cfg.ddmcMovingInterfaceCorrection ? "yes" : "no") << "\n"
                      << "DDMC advection:  " << (cfg.ddmcAdvection ? "yes" : "no") << "\n"
                      << "DDMC:            "
                      << (cfg.ddmc ? "yes" : "no")
                      << (cfg.fluxSourceCompare && cfg.ddmc
                          ? " (native thermalizing CER boundary)" : "") << "\n"
                      << "Communication:   "
                      << CommunicationModeName(cfg.communication) << "\n"
                      << "Cell velocities: " << (cfg.useCellVelocities ? "yes" : "no") << "\n"
                      << "DDMC compression: at most " << cfg.ddmcCompressionMaxDynamicalTimes
                      << " local dynamical times per packet\n"
                      << "Polarization:    " << (cfg.polarization ? "yes" : "no") << "\n"
                      << "Photosphere:     " << (cfg.photosphere ? "yes" : "no") << "\n"
                      << "Grey pass:       " << (cfg.greyEnabled ? "yes" : "no") << "\n"
                      << "Flux source test:" << (cfg.fluxSourceCompare ? " yes" : " no") << "\n"
                      << "Flux source prune interior: "
                      << (cfg.fluxSourcePruneInterior
                          ? "yes (coarse target " + std::to_string(cfg.fluxSourcePruneInteriorCoarseTarget) + ")"
                          : std::string("no")) << "\n"
                      << "Flux source tau: " << cfg.fluxSourceThermalizationTau << "\n"
                      << "Volume emission:  " << (cfg.volumeEmissionEnabled
                          ? "yes (fixed-T, Fleck 1, cutoff " + std::to_string(cfg.volumeEmissionCutoffFraction) +
                            " of total, burn-in target " + std::to_string(cfg.volumeEmissionBurninPacketsTarget) +
                            " packets, learned budget " + std::to_string(cfg.volumeEmissionLearnedPhotonsPerCellBudget) +
                            "/cell, exploration weight fraction MG " + std::to_string(cfg.volumeEmissionExplorationWeightFraction) +
                            " grey " + std::to_string(cfg.volumeEmissionExplorationWeightFractionGrey) +
                            (cfg.volumeEmissionCapLearnedWeight ? ", also for learned cells" : "") + ")"
                          : std::string("no")) << "\n"
                      << "Weight window:    " << (cfg.splitObserverFraction > 0.0
                          ? "yes (" + std::to_string(cfg.splitObserverFraction) + " of the average observer energy, escape reference "
                            + std::to_string(cfg.splitEscapeReference) + ", at most " + std::to_string(cfg.splitMaxCopies) + " copies)"
                          : std::string("no")) << "\n"
                      << "Group window:     " << (cfg.splitPerGroup
                          ? "yes (multigroup pass; scale " + std::to_string(cfg.splitGroupScale) + ", share floor "
                            + std::to_string(cfg.splitGroupFloor) + ", importance floor " + std::to_string(cfg.splitImportanceFloor) + ")"
                          : std::string("no")) << "\n"
                      << "Provenance:       " << (cfg.packetProvenance ? "yes" : "no")
                      << ", generation Stokes records: " << (cfg.generationStokes ? "yes" : "no")
                      << ", band reports: " << (cfg.bandReports ? "yes" : "no") << "\n"
                      << "Generation batches: " << (cfg.generationBatchPackets > 0
                          ? "about " + std::to_string(cfg.generationBatchPackets) + " packets per rank per batch"
                          : std::string("off (whole generation at once)")) << "\n"
                      << "Seed offset:      " << cfg.seedOffset << "\n"
                      << "Cooling limit:    " << (!cfg.volumeEmissionEnabled || !cfg.volumeEmissionCoolingLimit
                          ? std::string("no")
                          : cfg.volumeEmissionCoolingLimitDt > 0.0
                              ? "yes (hydro dt " + std::to_string(cfg.volumeEmissionCoolingLimitDt) + " s)"
                              : "yes (Courant hydro dt, CFL " + std::to_string(cfg.volumeEmissionCoolingLimitCfl) + ")")
                      << (cfg.volumeEmissionEnabled && cfg.volumeEmissionCoolingLimit
                          ? (cfg.volumeEmissionCoolingLimitMode == CoolingLimitMode::Emission
                             ? ", hot cells keep their temperature, emission scaled"
                             : ", hot cells cooled")
                            + std::string(cfg.volumeEmissionCoolingLimitPerPass
                             ? ", each pass with its own Planck mean"
                             : ", grey pass inherits the multigroup limit")
                          : std::string()) << "\n"
                      << "Flux source surface: "
                      << (cfg.fluxSourceSurfaceMode == FluxSourceSurfaceMode::MultigroupInnermost
                          ? "innermost per-group thermalization radius (mg-innermost)"
                          : "grey thermalization radius") << "\n"
                      << "Flux source shape: smoothing floor " << cfg.fluxSourceSmoothingFloor
                      << (cfg.fluxSourceSmoothingPhotosphereCap ? " (never above the ray's photosphere)" : "")
                      << ", cells below their nearest ray"
                      << (cfg.fluxSourceMappingNeighbours > 0
                          ? " and its " + std::to_string(cfg.fluxSourceMappingNeighbours) + " nearest neighbours" +
                            (cfg.fluxSourceMappingMaxDepthFactor > 0.0
                                ? ", never deeper than tau_eff = " +
                                  std::to_string(cfg.fluxSourceMappingMaxDepthFactor * cfg.fluxSourceThermalizationTau)
                                : std::string(", no depth floor"))
                          : std::string(" only")) << "\n"
                      << "Flux source faces: "
                      << (cfg.fluxSourceFaceFlux == FluxSourceFaceFlux::Auto
                          ? std::string("auto (from the snapshot, SNAPSHOT_RADIATION below); Planck spectrum at the outer cell's ")
                          : cfg.fluxSourceFaceFlux == FluxSourceFaceFlux::HydroMultigroup
                          ? std::string("hydro multigroup FLD face flux per group (luminosity and spectrum; "
                                        "log-uniform within a group), re-emission Planck at the outer cell's ")
                          : std::string(cfg.fluxSourceFaceFlux == FluxSourceFaceFlux::Hydro
                                        ? "hydro FLD face flux" : "mean of cell FLD fluxes") +
                            ", spectrum at the outer cell's ")
                      << (cfg.fluxSourceSpectrumTemperature == FluxSourceSpectrumTemperature::Radiation
                          ? "radiation temperature" : "gas temperature") << "\n"
                      << "Flux source DDMC face tau: "
                      << cfg.fluxSourceDDMCFaceOpticalDepth << "\n"
                      << "Flux source transport: "
                      << (cfg.fluxSourceCompare
                          ? (cfg.ddmc
                              ? "CER-aware DDMC with face-local explicit fallback"
                              : "explicit IMC (--no-ddmc)")
                          : "not applicable") << "\n"
                      << "Measured LB:     " << (cfg.measuredLoadBalance ? "requested" : "disabled") << "\n"
                      << "  weight compression: " << EffectiveMeasuredLBWeightCompression(cfg) << "\n"
                      << "  max cell imbalance: " << MEASURED_LB_MAX_CELL_IMBALANCE << "\n"
                      << "  adaptive cadence: on predicted probe packets before the probe, after the probe and every ramp generation"
                      << " (on the next generation's planned packets when ramping), then after final steps 1 and 2 and every "
                      << (cfg.measuredLBFinalPeriod > 0 ? cfg.measuredLBFinalPeriod : 10) << " final steps before the last\n"
                      << "Opacity scale:   " << (cfg.opacityScaleMode == imc_postprocess_tde::OpacityScaleMode::Planck ? "planck" :
                                                  cfg.opacityScaleMode == imc_postprocess_tde::OpacityScaleMode::Rosseland ? "rosseland" :
                                                  cfg.opacityScaleMode == imc_postprocess_tde::OpacityScaleMode::Auto
                                                      ? "auto (from the snapshot, SNAPSHOT_RADIATION below)" : "disabled")
                      << " alpha bounds [" << cfg.opacityScaleAlphaMin << ", "
                      << (cfg.opacityScaleAlphaMax > 0.0 ? std::to_string(cfg.opacityScaleAlphaMax) : std::string("inf")) << "]\n"
                      << "Temp relaxation: "
                      << (cfg.temperatureRelaxationIterations == PostProcessIMC::kAutoTemperatureRelaxationIterations
                          ? std::string("auto (from the snapshot, SNAPSHOT_RADIATION below; cer_flux=") +
                            PostProcessIMC::OptionValueName(cfg.temperatureRelaxationCerFlux) +
                            ", damping=" + std::to_string(cfg.temperatureRelaxationDamping) +
                            ", min_crossings=" + std::to_string(cfg.temperatureRelaxationMinCrossings) +
                            ", max_step=" + std::to_string(cfg.temperatureRelaxationMaxStepFactor) +
                            ", max_lte_ratio=" +
                            (std::isinf(cfg.temperatureRelaxationMaxLteRatio)
                                ? std::string("inf")
                                : std::to_string(cfg.temperatureRelaxationMaxLteRatio)) +
                            ", packets/iter=" +
                            (cfg.temperatureRelaxationPacketsPerIteration == 0
                                ? std::string("auto")
                                : std::to_string(cfg.temperatureRelaxationPacketsPerIteration)) + ")"
                          : cfg.temperatureRelaxationIterations > 0
                          ? std::to_string(cfg.temperatureRelaxationIterations) + " Fleck=0 Lucy iterations (cer_flux=" +
                            PostProcessIMC::OptionValueName(cfg.temperatureRelaxationCerFlux) +
                            ", damping=" + std::to_string(cfg.temperatureRelaxationDamping) +
                            ", min_crossings=" + std::to_string(cfg.temperatureRelaxationMinCrossings) +
                            ", max_step=" + std::to_string(cfg.temperatureRelaxationMaxStepFactor) +
                            ", max_lte_ratio=" +
                            (std::isinf(cfg.temperatureRelaxationMaxLteRatio)
                                ? std::string("inf")
                                : std::to_string(cfg.temperatureRelaxationMaxLteRatio)) +
                            ", packets/iter=" +
                            (cfg.temperatureRelaxationPacketsPerIteration == 0
                                ? std::string("auto")
                                : std::to_string(cfg.temperatureRelaxationPacketsPerIteration)) + ")"
                          : std::string("disabled")) << "\n"
                      << "Adaptive source: " << (cfg.adaptiveSourceCells ? "enabled" : "disabled") << "\n"
                      << "  MG schedule:   1 exact-1 burn-in, 19 exact-3 burn-in, learned-only exact-"
                      << (cfg.volumeEmissionEnabled ? 10 : 75) << " probe, "
                      << (cfg.adaptiveSourceRampStartPhotons > 0.0
                          ? "final-budget ramp from " + std::to_string(cfg.adaptiveSourceRampStartPhotons) +
                            " packets per learned cell x" + std::to_string(cfg.adaptiveSourceRampFactor) +
                            " per generation (not in the result), "
                          : std::string())
                      << cfg.nGenerations << " Neyman-allocated final steps\n"
                      << "  min esc frac:  " << cfg.adaptiveSourceMinEscapedFrac << "\n"
                      << "  strength:      " << cfg.adaptiveSourceStrength << "\n"
                      << "  EMA:           " << cfg.adaptiveSourceEma << "\n"
                      << "  max factor:    " << cfg.adaptiveSourceMaxFactor << "\n"
                      << "  learned reserve frac:      " << cfg.adaptiveSourceLearnedReserveFrac << "\n"
                      << "  learned min factor:        " << cfg.adaptiveSourceLearnedMinFactor << "\n"
                      << "  learned photons/cell min:  " << cfg.adaptiveSourceLearnedMinPhotons << "\n"
                      << "  learned photons/cell max:  " << cfg.adaptiveSourceLearnedMaxPhotons << "\n"
                      << "  learned photons/cell budget: " << cfg.adaptiveSourceLearnedPhotonsPerCellBudget << "\n"
                      << "  learned score power:       " << cfg.adaptiveSourceScorePower
                      << (cfg.adaptiveSourceScorePower == 0.5 ? " (Neyman)" : "") << "\n"
                      << "  weight score fraction:     " << cfg.adaptiveSourceWeightScoreFrac << "\n"
                      << "  observer equity:           " << ((cfg.adaptiveSourceCells && cfg.adaptiveObserverEquity) ? "enabled" : "disabled") << "\n"
                      << "  observer target neff:      " << cfg.adaptiveObserverTargetNeff << "\n"
                      << "  observer target pol SNR:   " << cfg.adaptiveObserverTargetPolSnr
                      << (cfg.adaptiveObserverTargetPolSigma > 0.0 ? " (overridden by sigma target)" : "") << "\n"
                      << "  observer target pol sigma: " << cfg.adaptiveObserverTargetPolSigma
                      << (cfg.adaptiveObserverTargetPolSigma > 0.0 ? "" : " (disabled)") << "\n"
                      << "  observer deficit normalize: " << (cfg.adaptiveObserverNormalizeDeficits ? "median" : "off") << "\n"
                      << "  polarization SNR scoring:  "
                      << ((cfg.adaptiveSourceCells && cfg.adaptiveObserverEquity && cfg.polarization)
                              ? "enabled" : "disabled") << "\n"
                      << "  observer deficit max/EMA:  " << cfg.adaptiveObserverDeficitMax << "/" << cfg.adaptiveObserverDeficitEma << "\n"
                      << "  observer extra budget max: " << cfg.adaptiveObserverExtraBudgetFrac << "\n"
                      << "  burnin/adapt LB: " << ((cfg.adaptiveSourceCells && cfg.measuredLoadBalance) ? "requested" : "disabled") << "\n"
                      << "Requested generations: " << cfg.nGenerations << "\n"
                      << "Restart from:    "
                      << (cfg.restartFrom.empty() ? std::string("no (fresh run)")
                          : cfg.restartFrom + " (adds the requested generations; burn-in skipped)")
                      << "\n"
                      << "MPI ranks:       " << mpiSize << "\n"
                      << std::endl;
        }

        PostProcessConfig::Input effectiveInput;
        effectiveInput.snapshot = cfg.inputPath;
        effectiveInput.multigroupOpacityDirectory = cfg.opacityDir;
        effectiveInput.greyOpacityDirectory = cfg.greyOpacityDir;
        effectiveInput.eosDirectory = cfg.eosDir;
        ParallelContext const parallel{rank, mpiSize};

        if (!scenario.factories.createEquationOfState ||
            !scenario.factories.createMultigroupOpacity ||
            !scenario.factories.createGreyOpacity ||
            !scenario.factories.loadSnapshot ||
            !scenario.factories.transformSnapshot ||
            !scenario.factories.createObserver ||
            !scenario.factories.applyOpacityScaleFactors)
            throw UniversalError(
                "Post-process scenario has an incomplete factory set");

        std::shared_ptr<EquationOfState> eos =
            scenario.factories.createEquationOfState(effectiveInput);
        if (!eos)
            throw UniversalError("Post-process EOS factory returned null");

        if (rank == 0)
            std::cout << "EOS loaded for scenario " << scenario.name
                      << "." << std::endl;

        // ============================================================
        // Load STA multigroup opacity
        // ============================================================
        std::shared_ptr<OpacityCalculator> opacity =
            scenario.factories.createMultigroupOpacity(effectiveInput);
        if (!opacity)
            throw UniversalError(
                "Post-process multigroup opacity factory returned null");

#if ENERGY_GROUPS_NUM > 1
        if (opacity->energy_groups_boundary.size() != ENERGY_GROUPS_NUM + 1)
        {
            UniversalError eo("STA opacity table group count does not match ENERGY_GROUPS_NUM");
            eo.addEntry("Table boundaries", opacity->energy_groups_boundary.size());
            eo.addEntry("Expected boundaries", ENERGY_GROUPS_NUM + 1);
            throw eo;
        }
        for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
            ComputationalCell3D::energyBoundaries[g] = opacity->energy_groups_boundary[g];
#endif

        if (rank == 0)
        {
            std::cout << "Opacity loaded: " << opacity->energy_groups_center.size() << " groups." << std::endl;
            std::cout << "ENERGY_GROUPS_NUM=" << ENERGY_GROUPS_NUM << "  energyBoundaries:";
            for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
                std::cout << " " << ComputationalCell3D::energyBoundaries[g];
            std::cout << std::endl;
        }

        // ============================================================
        // Read snapshot (MPI-written)
        // ============================================================
        if (rank == 0)
            std::cout << "Reading snapshot..." << std::endl;

        Snapshot3D snapshot =
            scenario.factories.loadSnapshot(effectiveInput, parallel);

        // Ranks beyond the count that wrote the snapshot legitimately hold no
        // points, so only a globally empty snapshot is an error. Deciding this
        // per rank would make those ranks return while the rest went on to the
        // collectives in the tessellation build.
        unsigned long long localMeshPoints = snapshot.mesh_points.size();
        unsigned long long globalMeshPoints = localMeshPoints;
#ifdef RICH_MPI
        MPI_Allreduce(&localMeshPoints, &globalMeshPoints, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
        if (globalMeshPoints == 0) {
            if (rank == 0) std::cerr << "Empty snapshot\n";
#ifdef RICH_MPI
            if (ownsMpi) MPI_Finalize();
#endif
            return 1;
        }

        if (rank == 0)
            std::cout << "Snapshot read: " << snapshot.mesh_points.size() << " points, time=" << snapshot.time << std::endl;

        scenario.factories.transformSnapshot(snapshot, parallel);

        if (rank == 0)
            std::cout << "Converted snapshot to CGS." << std::endl;

        // The snapshot's radiation decides the opacity treatment and the
        // face flux (auto settings), and a snapshot without any gets LTE
        // radiation, before anything reads E_rad. The resolved values go into
        // the effective configuration, so restarts and the result file see
        // them rather than "auto".
        {
            if (!cfg.restartFrom.empty() &&
                cfg.temperatureRelaxationIterations == PostProcessIMC::kAutoTemperatureRelaxationIterations &&
                !RestartFileHasConfigOption(cfg.restartFrom, "temperature-relaxation.iterations", rank)) {
                cfg.temperatureRelaxationIterations = 0;
                scenario.defaults.temperatureRelaxation.iterations = 0;
            }
            size_t const tableGroups = opacity->energy_groups_boundary.size() - 1;
            SnapshotRadiationInfo const radiationInfo = ClassifySnapshotRadiation(
                snapshot.cells, CountSnapshotGroupDatasets(cfg.inputPath, rank), tableGroups);
            SnapshotRadiationRequest request;
            request.scaling = cfg.opacityScaleMode;
            request.faceFlux = cfg.fluxSourceFaceFlux;
            request.missingRadiation = cfg.inputMissingRadiation;
            request.fluxSource = cfg.fluxSourceCompare;
            request.temperatureRelaxationIterations = cfg.temperatureRelaxationIterations;
            SnapshotRadiationResolution const resolved = ResolveSnapshotRadiation(radiationInfo, request);
            std::ostringstream line;
            line << "SNAPSHOT_RADIATION type=" << SnapshotRadiationTypeName(radiationInfo.type)
                 << " snapshot_groups=" << radiationInfo.snapshotGroups
                 << " table_groups=" << radiationInfo.tableGroups
                 << " from_file=" << (radiationInfo.fromFile ? 1 : 0)
                 << " max_erad_vs_sum_eg=" << radiationInfo.groupSumMismatch;
            if (resolved.lteRadiation != MissingRadiation::Auto) {
                LteRadiationSummary local = BuildLteRadiation(
                    snapshot.cells, *eos, resolved.lteRadiation,
                    tableGroups > 1 ? opacity->energy_groups_boundary : std::vector<double>());
                double sums[2] = {static_cast<double>(local.cells), local.sumRelativeChange};
                double extremes[3] = {-local.minRelativeChange, local.maxRelativeChange, local.maxEnergyError};
                if (local.cells == 0)
                    extremes[0] = extremes[1] = -std::numeric_limits<double>::max();
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, extremes, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
                line << " lte=" << PostProcessIMC::OptionValueName(resolved.lteRadiation)
                     << " lte_cells=" << sums[0]
                     << " dT_over_T_min/mean/max=" << -extremes[0] << "/"
                     << (sums[0] > 0.0 ? sums[1] / sums[0] : 0.0) << "/" << extremes[1]
                     << " max_energy_error=" << extremes[2];
            }
            line << " opacity_scaling=" << PostProcessIMC::OptionValueName(resolved.scaling)
                 << (cfg.opacityScaleMode == OpacityScaleMode::Auto ? "(auto)" : "")
                 << " face_flux=" << PostProcessIMC::OptionValueName(resolved.faceFlux)
                 << (cfg.fluxSourceFaceFlux == FluxSourceFaceFlux::Auto ? "(auto)" : "")
                 << " temp_relaxation=" << resolved.temperatureRelaxationIterations
                 << (cfg.temperatureRelaxationIterations == PostProcessIMC::kAutoTemperatureRelaxationIterations
                         ? "(auto)" : "")
                 << " group_energy_usable=" << (resolved.groupEnergyUsable ? 1 : 0);
            cfg.opacityScaleMode = resolved.scaling;
            cfg.fluxSourceFaceFlux = resolved.faceFlux;
            cfg.snapshotGroupEnergyUsable = resolved.groupEnergyUsable;
            cfg.temperatureRelaxationIterations = resolved.temperatureRelaxationIterations;
            scenario.defaults.opacityScaling.mode = resolved.scaling;
            scenario.defaults.fluxSource.faceFlux = resolved.faceFlux;
            scenario.defaults.temperatureRelaxation.iterations = resolved.temperatureRelaxationIterations;
            if (resolved.lteRadiation != MissingRadiation::Auto)
                scenario.defaults.input.missingRadiation = resolved.lteRadiation;
            if (rank == 0) {
                std::cout << line.str() << std::endl;
                if (radiationInfo.type == SnapshotRadiationType::Grey &&
                    resolved.scaling == OpacityScaleMode::None &&
                    resolved.temperatureRelaxationIterations == 0) {
                    std::cout << "SNAPSHOT_RADIATION WARNING: grey snapshot with "
                                 "opacity-scaling.mode=none and temperature-relaxation.iterations=0; "
                                 "multigroup opacities are not normalized to the snapshot's grey opacity "
                                 "and envelope temperatures are not relaxed."
                              << std::endl;
                }
            }
        }

        // Resolve Auto cooling-limit-time-mode and Auto temperature-relaxation.cer-flux
        // before CheckRestartCompatibility so both legacy Schema-2/3 restarts and
        // Schema-4 self-restarts with Auto match the recorded effective config.
        bool legacyRestartGlobalCourant = false;
        if (!cfg.restartFrom.empty()) {
            if (cfg.volumeEmissionCoolingLimitTimeMode == CoolingLimitTimeMode::Auto &&
                !RestartFileHasConfigOption(cfg.restartFrom, "volume-emission.cooling-limit-time-mode", rank)) {
                legacyRestartGlobalCourant = true;
            }
            if (cfg.temperatureRelaxationCerFlux == TemperatureRelaxationCerFlux::Auto &&
                !RestartFileHasConfigOption(cfg.restartFrom, "temperature-relaxation.cer-flux", rank)) {
                cfg.temperatureRelaxationCerFlux = TemperatureRelaxationCerFlux::Fld;
                scenario.defaults.temperatureRelaxation.cerFlux = TemperatureRelaxationCerFlux::Fld;
            }
        }
        if (cfg.volumeEmissionCoolingLimitTimeMode == CoolingLimitTimeMode::Auto) {
            CoolingLimitTimeMode const resolvedTimeMode = ResolveCoolingLimitTimeMode(
                cfg.volumeEmissionCoolingLimitTimeMode,
                snapshot.cells, snapshot.cells.size(),
                legacyRestartGlobalCourant);
            cfg.volumeEmissionCoolingLimitTimeMode = resolvedTimeMode;
            scenario.defaults.volumeEmission.coolingLimitTimeMode = resolvedTimeMode;
        }
        if (cfg.temperatureRelaxationCerFlux == TemperatureRelaxationCerFlux::Auto) {
            TemperatureRelaxationCerFlux const resolvedCerFlux =
                (cfg.fluxSourceBoundaryMode != FluxSourceBoundaryMode::LegacyClipped)
                    ? TemperatureRelaxationCerFlux::Hydro
                    : TemperatureRelaxationCerFlux::Fld;
            cfg.temperatureRelaxationCerFlux = resolvedCerFlux;
            scenario.defaults.temperatureRelaxation.cerFlux = resolvedCerFlux;
        }

        if (!cfg.restartFrom.empty()) {
            CheckRestartCompatibility(
                cfg.restartFrom, scenario.defaults, snapshot.time, snapshot.cycle, rank);
            if (rank == 0)
                std::cout << "Restart: settings match " << cfg.restartFrom << std::endl;
        }

        // ============================================================
        // Rebuild tessellation (two-pass for weighted load balancing)
        // ============================================================
        ComputationalCell3D dummyCell;
#ifdef RICH_MPI
        std::vector<double> lbWeights;
        std::vector<Vector3D> localPoints;
        {
            Voronoi3D tempTess(snapshot.ll, snapshot.ur);
            tempTess.BuildParallel(snapshot.mesh_points);
            MPI_exchange_data(tempTess, snapshot.cells, false, 1, &dummyCell);

            size_t N = tempTess.GetPointNo();

            std::vector<double> tauScatVec(N, 0.0);
            std::vector<double> tauPlanckLocal(N, 0.0);
            for (size_t i = 0; i < N; ++i)
            {
                double charLen = std::cbrt(tempTess.GetVolume(i));
                tauPlanckLocal[i] = opacity->CalcPlanckOpacity(snapshot.cells[i]) * charLen;
                tauScatVec[i] = opacity->CalcScatteringOpacity(snapshot.cells[i]) * charLen;
            }

            MPI_exchange_data(tempTess, tauScatVec, true);

            // Floor every weight at 1: the branch below only assigns cells above
            // the scattering threshold, and a default of 0 tells the rebalancer a
            // thin cell is free, letting one rank absorb unbounded points.
            lbWeights.assign(N, 1.0);
            localPoints.resize(N);
            for (size_t i = 0; i < N; ++i)
            {
                localPoints[i] = tempTess.GetMeshPoint(i);

                std::vector<size_t> neighbors = tempTess.GetNeighbors(i);
                double avgTauScat = 0.0;
                size_t count = 0;
                avgTauScat += tauScatVec[i];
                ++count;

                for (size_t nb : neighbors)
                {
                    if (nb < N || !tempTess.IsPointOutsideBox(nb))
                    {
                        avgTauScat += 0.5 * (tauScatVec[nb] + tauScatVec[i]);
                        ++count;
                    }
                }
                avgTauScat /= static_cast<double>(count);

                double const tauPlanck = tauPlanckLocal[i];
                double maxweight = 3;
                if (avgTauScat > 5.0)
                {
                    maxweight = std::max(maxweight, 0.05 * avgTauScat);
                    lbWeights[i] = 1.0 + (tauPlanck < tauScatVec[i] * 0.1 ? std::min(maxweight, avgTauScat) : 0.0);
                }
            }
        }
        snapshot.mesh_points.clear();
        snapshot.mesh_points.shrink_to_fit();

        Voronoi3D tess(snapshot.ll, snapshot.ur);
        tess.BuildParallel(localPoints, lbWeights);
        // Containers keep the capacity of the largest mesh ever built on this
        // rank (the weighted build above can put 3x the average here); shrink.
        tess.ShrinkToFit();

        localPoints.clear();
        localPoints.shrink_to_fit();
        lbWeights.clear();
        lbWeights.shrink_to_fit();

        MPI_exchange_data(tess, snapshot.cells, false, 1, &dummyCell);
        snapshot.cells.shrink_to_fit();
#else
        Voronoi3D tess(snapshot.ll, snapshot.ur);
        tess.Build(snapshot.mesh_points);
#endif

        size_t Ncells = tess.GetPointNo();
        std::vector<ComputationalCell3D> &cells = snapshot.cells;
        if (cells.size() < Ncells)
            throw UniversalError("Snapshot cell count is smaller than tessellation cell count");

        if (rank == 0)
            std::cout << "Tessellation built: " << Ncells << " local cells." << std::endl;

        // Validate cells
        size_t badCells = 0;
        for (size_t i = 0; i < Ncells; ++i) {
            if (cells[i].density <= 0.0 || !std::isfinite(cells[i].density) ||
                cells[i].temperature <= 0.0 || !std::isfinite(cells[i].temperature)) {
                ++badCells;
            }
        }
        if (badCells > 0) {
            UniversalError eo("Invalid density or temperature in post-process snapshot");
            eo.addEntry("Invalid local cells", badCells);
            throw eo;
        }

        // ============================================================
        // Compute grey FLD luminosity per observer patch
        // ============================================================
        std::shared_ptr<OpacityCalculator> greyOpacity =
            scenario.factories.createGreyOpacity(effectiveInput);
        if (!greyOpacity)
            throw UniversalError(
                "Post-process grey opacity factory returned null");
        if (rank == 0)
            std::cout << "Grey opacity loaded for FLD luminosity." << std::endl;

        // ============================================================
        // Scale MG absorption to match grey mean
        // ============================================================
#if ENERGY_GROUPS_NUM > 1
        if (cfg.opacityScaleMode !=
            imc_postprocess_tde::OpacityScaleMode::None) {
            RecomputeOpacityScaleFactors(
                *opacity, *greyOpacity, cells, Ncells, rank,
                cfg.opacityScaleMode,
                cfg.opacityScaleAlphaMin, cfg.opacityScaleAlphaMax,
                [&](std::unordered_map<size_t, double> factors) {
                    scenario.factories.applyOpacityScaleFactors(
                        *opacity, std::move(factors));
                },
                "initial");
        }
#endif

        // Per-cell radiation energy density, diffusion coefficient, and FLD flux vector
        std::vector<double> Er_vol(Ncells);
        std::vector<double> D_cell(Ncells);
        std::vector<Vector3D> fldFlux(Ncells);

        for (size_t i = 0; i < Ncells; ++i) {
            Er_vol[i] = cells[i].density * cells[i].Erad;
            D_cell[i] = greyOpacity->CalcDiffusionCoefficient(cells[i]);
        }

#ifdef RICH_MPI
        MPI_exchange_data(tess, Er_vol, true);
#endif

        // Green-Gauss gradient of E_r
        std::vector<Vector3D> gradEr(Ncells);
        {
            std::vector<size_t> neighbors;
            for (size_t i = 0; i < Ncells; ++i) {
                auto const& faces = tess.GetCellFaces(i);
                tess.GetNeighbors(i, neighbors);
                Vector3D grad(0, 0, 0);
                for (size_t j = 0; j < neighbors.size(); ++j) {
                    size_t nb = neighbors[j];
                    if (tess.IsPointOutsideBox(nb))
                        continue;
                    double Er_face = 0.5 * (Er_vol[i] + Er_vol[nb]);
                    Vector3D r_ij = tess.GetMeshPoint(nb) - tess.GetMeshPoint(i);
                    double dist = fastabs(r_ij);
                    if (dist < 1e-200)
                        continue;
                    Vector3D nhat = r_ij * (1.0 / dist);
                    grad += nhat * (tess.GetArea(faces[j]) * Er_face);
                }
                double vol = tess.GetVolume(i);
                if (vol > 0.0)
                    grad *= 1.0 / vol;
                gradEr[i] = grad;
            }
        }

        // Apply flux limiter and compute FLD flux vector F = -lambda * D * grad(Er)
        for (size_t i = 0; i < Ncells; ++i) {
            double lambda = CG::CalcSingleFluxLimiter(gradEr[i], D_cell[i], Er_vol[i]);
            fldFlux[i] = gradEr[i] * (-lambda * D_cell[i]);
        }

#ifdef RICH_MPI
        MPI_exchange_data(tess, fldFlux, true);
#endif

        if (rank == 0)
            std::cout << "FLD flux computed for " << Ncells << " cells." << std::endl;

        // ============================================================
        // Build extensives
        // ============================================================
        std::vector<Conserved3D> extensives(Ncells);
        for (size_t i = 0; i < Ncells; ++i)
            PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);

        // ============================================================
        // Energy group boundaries
        // ============================================================
        std::vector<double> groupBoundaries;
#if ENERGY_GROUPS_NUM > 1
        groupBoundaries.resize(ENERGY_GROUPS_NUM + 1);
        for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
            groupBoundaries[g] = ComputationalCell3D::energyBoundaries[g];
#endif

        // ============================================================
        // Construct observer
        // ============================================================
        PostProcessConfig::Observer observerConfig;
        observerConfig.center = cfg.center;
        observerConfig.radius = cfg.radius;
        observerConfig.count = cfg.nObservers;
        std::shared_ptr<SphericalObserver> observer =
            scenario.factories.createObserver(observerConfig, groupBoundaries);
        if (!observer)
            throw UniversalError("Post-process observer factory returned null");

        // ============================================================
        // Map FLD flux to observer patches
        // ============================================================
        size_t const nObs = observer->getNumObservers();
        std::vector<double> fldLuminosity =
            IntegrateFldFluxOverObserverPatches(tess, fldFlux, *observer, rank);

        // Compute one-shot per-cell hydro time steps stored directly into
        // cells[i].dt before releasing temporary startup FLD arrays.
        StartupDtResult const startupDt = ComputeStartupPerCellDt(
            cfg, tess, cells, *eos, rank, Er_vol, D_cell, gradEr,
            legacyRestartGlobalCourant);
        cfg.volumeEmissionCoolingLimitTimeMode = startupDt.resolvedMode;
        scenario.defaults.volumeEmission.coolingLimitTimeMode = startupDt.resolvedMode;

        // Free FLD intermediates no longer needed
        Er_vol.clear(); Er_vol.shrink_to_fit();
        D_cell.clear(); D_cell.shrink_to_fit();
        gradEr.clear(); gradEr.shrink_to_fit();
        fldFlux.clear(); fldFlux.shrink_to_fit();

        double totalFldLum = 0.0;
        for (size_t p = 0; p < nObs; ++p)
            totalFldLum += fldLuminosity[p];

        if (rank == 0)
            std::cout << "FLD luminosity mapped to " << nObs << " patches, total = "
                      << totalFldLum << " erg/s" << std::endl;

        // ============================================================
        // Construct boundary condition
        // ============================================================
        auto boundary = std::make_shared<VacuumBoundaryCondition<Vector3D, Tessellation3D>>(tess);

        // ============================================================
        // Construct RadiationIMC
        // ============================================================
        RadiationIMCParameters params;
        size_t genPhotonsPerCell = std::max<size_t>(
            1, cfg.photonsPerCell / std::max<size_t>(1, cfg.nGenerations));
        params.newPhotonsPerCell = genPhotonsPerCell;
        params.withHydro = false;
        params.noHydroFeedback = true;
        params.withRandomWalk = cfg.randomWalk && !cfg.fluxSourceCompare;
        params.rwMinCellOpticalDepth = 15;
        params.withDDMC = cfg.ddmc;
        params.ddmcMinCellOpticalDepth = cfg.ddmcMinCellOpticalDepth;
        params.weightCutoffFraction = cfg.weightCutoffFraction;
        params.ddmcUseMovingInterfaceCorrection = cfg.ddmcMovingInterfaceCorrection;
        params.ddmcAdvection = cfg.ddmcAdvection;
        params.ddmcMaxCellAdvectionPeclet = cfg.ddmcMaxCellAdvectionPeclet;
        params.ddmcExternalSourceMinFaceOpticalDepth =
            cfg.fluxSourceDDMCFaceOpticalDepth;
        params.withMultigroupDDMC = true;
        params.MMC = false;
        params.diffusionPressureGradient = false;
#if ENERGY_GROUPS_NUM > 1
        params.withMultigroupOpacity = true;
#else
        params.withMultigroupOpacity = false;
#endif
        params.withCompton = cfg.compton;
        params.comptonEventMode = cfg.compton
            ? STORM::ComptonEventMode::Exact
            : STORM::ComptonEventMode::Mean;
        params.comptonMatrixSamples = cfg.comptonSamples;
        params.comptonAngleDependent = cfg.comptonAngleDependent;

        params.postProcess.enabled = true;
        params.postProcess.sourceDt = cfg.sourceDt;
        params.postProcess.compressionMaxDynamicalTimes = cfg.ddmcCompressionMaxDynamicalTimes;
        params.postProcess.compressionCenter = {cfg.center.x, cfg.center.y, cfg.center.z};
        params.postProcess.transportTime = cfg.transportTime;
        params.postProcess.useCellVelocities = cfg.useCellVelocities;
        params.postProcess.polarization.enabled = cfg.polarization;
        params.postProcess.polarization.manualScatteringsAfterAcceleration = cfg.polarizationManualScatterings;
        params.postProcess.polarization.depolarizationScatterings = cfg.polarizationDepolarizationScatterings;
        params.postProcess.polarization.acceleratedClosure = cfg.polarizationClosure;

        auto physics = std::make_shared<RadiationIMC>(
            tess, boundary, cells, extensives, eos, opacity, params);
        physics->setObserver(observer);
        if (cfg.polarization &&
            !observer->getObserverQualitySnapshot().polarizationEnabled)
            throw UniversalError(
                "Polarization was requested but observer polarization tracking is disabled");

        auto popControl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);

        // ============================================================
        // Construct manager
        // ============================================================
        std::shared_ptr<MonteCarloManager3D> manager;
#ifdef RICH_MPI
        MonteCarloConfig monteCarloConfig;
        monteCarloConfig.maxGeneratedParticlesPerRank = cfg.generationBatchPackets;
        std::unique_ptr<STORM::CommunicationEngine<Vector3D>> engine =
            MakeCommunicationEngine(
                tess, monteCarloConfig, cfg.communication, MPI_COMM_WORLD);
        manager = std::make_shared<MonteCarloManager3D>(
            tess, physics, popControl, boundary, monteCarloConfig, std::move(engine));
#else
        MonteCarloConfig monteCarloConfig;
        monteCarloConfig.maxGeneratedParticlesPerRank = cfg.generationBatchPackets;
        manager = std::make_shared<MonteCarloManager3D>(
            tess, physics, popControl, boundary, monteCarloConfig);
#endif

        if (rank == 0)
        {
            std::cout << "Starting transport..." << std::endl;
            size_t diagCells = std::min<size_t>(5, cells.size());
            for (size_t ci = 0; ci < diagCells; ++ci)
            {
                auto const& cc = cells[ci];
                double vol = tess.GetVolume(ci);
                double charLen = std::cbrt(vol);
                double sigAbs = opacity->CalcAbsorptionOpacity(cc, opacity->energy_groups_center[0]);
                double sigScat = opacity->CalcScatteringOpacity(cc, opacity->energy_groups_center[0]);
                double sigScatGrey = opacity->CalcScatteringOpacity(cc);
                double tauAbs = sigAbs * charLen;
                double tauScat = sigScat * charLen;
                std::cerr << "[DIAG] cell " << ci
                          << ": rho=" << cc.density
                          << " T=" << cc.temperature
                          << " vol=" << vol
                          << " L=" << charLen
                          << " sig_abs(g0)=" << sigAbs
                          << " sig_scat(g0)=" << sigScat
                          << " sig_scat_grey=" << sigScatGrey
                          << " tau_abs=" << tauAbs
                          << " tau_scat=" << tauScat
                          << "\n";
            }
            std::cerr << std::flush;
        }

        // Move transport handles into the session so no local shared_ptr keeps
        // old MonteCarloManager3D / RadiationIMC / boundary / MG observer /
        // MG opacity instances alive across measured-LB repartitions or grey
        // pass resource release (#4 Trap #9). Capture a weak_ptr to MG opacity
        // so refcount stays 1 and stale post-reset calls fail safely.
        std::weak_ptr<OpacityCalculator> mgOpacityWeak = opacity;
        PostProcessSession runtime{
            rank, mpiSize, tess, cells, extensives, eos, std::move(opacity),
            greyOpacity, std::move(observer), std::move(boundary),
            std::move(popControl), std::move(physics), std::move(manager),
            params, Ncells, snapshot.time, snapshot.cycle, dummyCell,
            fldLuminosity, totalFldLum,
            [&, mgOpacityWeak](std::unordered_map<size_t, double> factors) {
                auto locked = mgOpacityWeak.lock();
                if (!locked)
                    throw UniversalError("applyOpacityScaleFactors called after multigroup opacity was released");
                scenario.factories.applyOpacityScaleFactors(
                    *locked, std::move(factors));
            }};
        runtime.startupPerCellDtComputed = true;
        runtime.resolvedCoolingLimitTimeMode = startupDt.resolvedMode;
        runtime.startupMinDt = startupDt.globalMinDt;
        runtime.startupMaxDt = startupDt.globalMaxDt;
        runtime.startupGlobalCourantDt = startupDt.globalCourantDt;
        runtime.startupMinDtCellID = startupDt.minDtCellID;
        runtime.startupMinDtCellRadius = startupDt.minDtCellRadius;
        runtime.startupMinDtCellDensity = startupDt.minDtCellDensity;
        runtime.startupMinDtCellTemperature = startupDt.minDtCellTemperature;

        if (scenario.factories.configureSource) {
            SourceContext sourceContext{
                tess, cells, *runtime.opacity, *greyOpacity, *runtime.observer,
                *runtime.physics, parallel};
            scenario.factories.configureSource(sourceContext, scenario.defaults);
        }

        if (cfg.photosphere) {
            runtime.observer->setPhotosphereData(ComputeObserverPhotospheres(cfg, runtime));
        }

        if (cfg.fluxSourceCompare) {
            InitializeFluxSourceSurface(cfg, runtime);
            AttachEmissionSurfaceToObserver(cfg, runtime);
            ReportVolumeSourceGroups(cfg, runtime, *runtime.opacity, "snapshot");

            // First setup on the exact original snapshot temperatures builds
            // the frozen CER face table, removes enclosed pockets, and sets
            // unscaled runtime.fluxSourceRawLuminosity.
            size_t const setupN = runtime.tess.GetPointNo();
            runtime.fluxSourceSnapshotTemperature.resize(setupN);
            for (size_t i = 0; i < setupN; ++i)
                runtime.fluxSourceSnapshotTemperature[i] = cells[i].temperature;
            {
                Config firstCfg = cfg;
                firstCfg.volumeEmissionEnabled = false;
                runtime.fluxSourceLuminosityScale = 1.0;
                ConfigureFluxSourceForCurrentDecomposition(
                    firstCfg, runtime, *runtime.physics, *runtime.opacity, true);
            }

            if (!cfg.restartFrom.empty())
                CheckRestartSourceSurface(cfg.restartFrom, runtime, rank);

            // Initialize rank-local per-cell state (and localComptonEg when
            // Compton is enabled) on the true outside mask.
            InitializeLocalCellPostProcessState(cfg, runtime);

            bool restoredRelaxState = false;
            if (!cfg.restartFrom.empty()) {
                bool const loadComptonEg = cfg.compton &&
                    cfg.temperatureRelaxationIterations > 0 &&
                    runtime.localComptonEgActive;
                restoredRelaxState = LoadRestartTemperatureRelaxationState(
                    cfg.restartFrom, runtime, loadComptonEg, rank);
            }

            if (!restoredRelaxState) {
                // Stage-1 CoolingLimit on non-LTE shock cells (!kLteEligible
                // when Phase B is enabled; all outside cells otherwise).
                ApplyStage1CoolingLimit(cfg, runtime);
                // Phase B: stratified per-cell Fleck=0 Lucy relaxation on LTE
                // cells with frozen alpha_i(T_snap) and shock cells at Fleck=1.
                ApplyTemperatureRelaxation(cfg, runtime);
                // Stage-2 CoolingLimit fallback on under-sampled LTE cells
                // (cumulativeLambda < minCumulativeConfidence), restoring
                // (origT, origErad) first and merging into localCellState.
                ApplyStage2CoolingLimitFallback(cfg, runtime);
            }
            // Rebuild conserved extensives unconditionally after both fresh
            // Stage-1 / Phase-B / Stage-2 and Schema-4 restart restoration.
            {
                size_t const curN = runtime.tess.GetPointNo();
                runtime.extensives.resize(curN);
                for (size_t i = 0; i < curN; ++i)
                    PrimitiveToConserved(cells[i], runtime.tess.GetVolume(i), runtime.extensives[i]);
            }

#if ENERGY_GROUPS_NUM > 1
            // Recompute opacity scale factors alpha(T) ONCE on final Phase-C
            // temperatures before Phase-C source installation and transport.
            {
                size_t const curN = runtime.tess.GetPointNo();
                bool const needAlphaRefresh =
                    cfg.opacityScaleMode != imc_postprocess_tde::OpacityScaleMode::None &&
                    (restoredRelaxState ||
                     runtime.temperatureRelaxation.applied ||
                     runtime.coolingLimit.hotLimitedCells + runtime.coolingLimit.coldLimitedCells > 0 ||
                     (cfg.opacityScaleMode == imc_postprocess_tde::OpacityScaleMode::Rosseland &&
                      runtime.coolingLimit.applied));
                if (needAlphaRefresh) {
                    RecomputeOpacityScaleFactors(
                        *runtime.opacity, *greyOpacity, cells, curN, rank,
                        cfg.opacityScaleMode,
                        cfg.opacityScaleAlphaMin, cfg.opacityScaleAlphaMax,
                        runtime.applyOpacityScaleFactors,
                        "before phase-C");
                }
            }
#endif

            // Refresh MG observer photospheres on final Phase-C temperatures
            // while preserving original-snapshot grey photospheres.
            if (cfg.photosphere && runtime.temperatureRelaxation.applied) {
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

            if (cfg.fluxSourcePruneInterior) {
                PruneInteriorCellsAfterPhotosphere(cfg, runtime);
            }

            // Reset measured-LB step counters after Phase B / Stage-2 before
            // installing Phase-C sources.
            if (runtime.manager) {
                auto& stepCounters = runtime.manager->GetCellsStepsCounters();
                std::fill(stepCounters.begin(), stepCounters.end(), size_t(0));
            }

            if (runtime.coolingLimit.applied && !restoredRelaxState)
                ReportVolumeSourceGroups(cfg, runtime, *runtime.opacity, "cooling_limited");

            ConfigureFluxSourceForCurrentDecomposition(cfg, runtime, *runtime.physics, *runtime.opacity, true);
            InstallLocalPhysicsOverrides(cfg, runtime, *runtime.physics, true);
            if (cfg.volumeEmissionEnabled) {
                // After source setup (fills fluxSourceCellIDs).
                BuildEscapeOriginHotCells(cfg, runtime);
                runtime.observer->setEscapeOriginClassification(
                    &runtime.fluxSourceCellIDs, &runtime.escapeOriginHotCells);
            }
        } else {
            if (!cfg.restartFrom.empty())
                CheckRestartSourceSurface(cfg.restartFrom, runtime, rank);
            if (cfg.compton)
                InitializeLocalCellPostProcessState(cfg, runtime);
            InstallLocalPhysicsOverrides(cfg, runtime, *runtime.physics, true);
        }

        Config const passConfig = MakePassOutputConfig(cfg);
#ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        auto const MultigroupStart = std::chrono::steady_clock::now();
        ForwardPostprocessResult forwardResult =
            RunForwardPostprocess(passConfig, runtime);
        double MultigroupSeconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - MultigroupStart).count();
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &MultigroupSeconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        if (rank == 0) {
            std::cout << "MG_BENCHMARK seconds=" << std::setprecision(12) << MultigroupSeconds
                      << " ranks=" << mpiSize << " rank_hours=" << MultigroupSeconds * mpiSize / 3600.0
                      << std::endl;
            if (runtime.temperatureRelaxation.applied) {
                double const lPhaseB = runtime.temperatureRelaxation.finalLuminosityOut;
                double const lPhaseC = forwardResult.crossingLuminosity;
                double const lFld = runtime.totalFldLuminosity;
                std::cout << "TEMP_RELAX_CONSISTENCY L_MG_Fleck1=" << std::setprecision(6) << lPhaseC
                          << " L_PhaseB_Fleck0=" << lPhaseB
                          << " L_MG/L_PhaseB=" << (lPhaseB > 0.0 ? lPhaseC / lPhaseB : 0.0)
                          << " L_FLD=" << lFld
                          << " L_MG/L_FLD=" << (lFld > 0.0 ? lPhaseC / lFld : 0.0)
                          << " cer_scale=" << runtime.temperatureRelaxation.cerLuminosityScale
                          << std::endl;
            }
        }
        ForwardPostprocessResult greyResult;
        if (cfg.greyEnabled) {
            greyResult = RunGreyPostprocess(passConfig, runtime, forwardResult);
        } else if (rank == 0) {
            std::cout << "Grey pass disabled (--grey.enabled false); skipping grey transport." << std::endl;
        }
        BroadcastPassResult(forwardResult);
        BroadcastPassResult(greyResult);
        FinalizeResultBundle(
            cfg, passConfig, scenario.defaults, scenario.name, runtime,
            forwardResult, greyResult);
        if (embeddedResultSink != nullptr) {
            embeddedResultSink->forward = ToPublicResult(forwardResult);
            embeddedResultSink->grey = ToPublicResult(greyResult);
            auto toPublic = [](PostprocessRuntime::CoolingLimitSummary const& limit) {
                PostProcessIMC::PostProcessCoolingLimitResult out;
                out.applied = limit.applied;
                out.hydroTime = limit.hydroTime;
                out.hydroTimeFromCourant = limit.hydroTimeFromCourant;
                out.outsideCells = limit.outsideCells;
                out.hotLimitedCells = limit.hotLimitedCells;
                out.coldLimitedCells = limit.coldLimitedCells;
                out.netEmissionBefore = limit.netEmissionBefore;
                out.netEmissionAfter = limit.netEmissionAfter;
                return out;
            };
            embeddedResultSink->coolingLimit = toPublic(runtime.coolingLimit);
            embeddedResultSink->greyCoolingLimit = toPublic(runtime.greyCoolingLimit);
            {
                auto const& tr = runtime.temperatureRelaxation;
                PostProcessIMC::PostProcessTemperatureRelaxationResult out;
                out.applied = tr.applied;
                out.iterations = tr.iterations;
                out.targetPacketsPerIteration = tr.targetPacketsPerIteration;
                out.eligibleCells = tr.eligibleCells;
                out.updatedCells = tr.updatedCells;
                out.totalSubsetRandomWalkSteps = tr.totalSubsetRandomWalkSteps;
                out.cerLuminosityScale = tr.cerLuminosityScale;
                out.finalLuminosityIn = tr.finalLuminosityIn;
                out.finalLuminosityOut = tr.finalLuminosityOut;
                out.finalTimedOutFraction = tr.finalTimedOutFraction;
                out.finalMedianRelDeltaT = tr.finalMedianRelDeltaT;
                out.finalP90RelDeltaT = tr.finalP90RelDeltaT;
                out.finalMedianTempRatio = tr.finalMedianTempRatio;
                embeddedResultSink->temperatureRelaxation = out;
            }
            embeddedResultSink->hdf5Path = cfg.outputPath;
            embeddedResultSink->vtkPath = BaseVtkOutputPath(cfg);
        }
    } catch (UniversalError const& eo) {
        if (embeddedResultSink != nullptr) {
            embeddedFailure = std::current_exception();
        } else {
            std::cerr << "UniversalError on rank " << rank << ":\n";
            reportError(eo, std::cerr);
#ifdef RICH_MPI
            MPI_Abort(MPI_COMM_WORLD, 1);
#endif
            return 1;
        }
    } catch (H5::Exception const& e) {
        // HDF5's C++ exceptions do not derive from std::exception; report
        // them like any other failure instead of letting them terminate.
        std::string const message =
            "HDF5 error in " + e.getFuncName() + ": " + e.getDetailMsg();
        if (embeddedResultSink != nullptr) {
            embeddedFailure = std::make_exception_ptr(UniversalError(message));
        } else {
            std::cerr << "Exception on rank " << rank << ": " << message << "\n";
#ifdef RICH_MPI
            MPI_Abort(MPI_COMM_WORLD, 1);
#endif
            return 1;
        }
    } catch (std::exception const& e) {
        if (embeddedResultSink != nullptr) {
            embeddedFailure = std::current_exception();
        } else {
            std::cerr << "Exception on rank " << rank << ": " << e.what() << "\n";
#ifdef RICH_MPI
            MPI_Abort(MPI_COMM_WORLD, 1);
#endif
            return 1;
        }
    }

    if (embeddedResultSink != nullptr) {
        int localFailure = embeddedFailure ? 1 : 0;
        int globalFailure = localFailure;
#ifdef RICH_MPI
        MPI_Allreduce(
            &localFailure, &globalFailure, 1, MPI_INT, MPI_MAX,
            MPI_COMM_WORLD);
#endif
        if (globalFailure != 0) {
            if (embeddedFailure)
                std::rethrow_exception(embeddedFailure);
            throw UniversalError("RunPostProcess failed on another MPI rank");
        }
    }

#ifdef RICH_MPI
    if (ownsMpi) MPI_Finalize();
#endif
    return 0;
}

PostProcessIMC::PostProcessResult PostProcessIMC::RunPostProcess(
    PostProcessConfig config,
    PostProcessScenario const& scenario,
    ParallelContext parallel)
{
    if (embeddedResultSink != nullptr)
        throw UniversalError("RunPostProcess does not support nested invocations");
#ifdef RICH_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized)
        throw UniversalError(
            "RunPostProcess requires an initialized MPI context; use RunPostProcessMain when MPI ownership is desired");
    int actualRank = 0, actualSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &actualRank);
    MPI_Comm_size(MPI_COMM_WORLD, &actualSize);
    if (parallel.rank != actualRank || parallel.size != actualSize)
        throw UniversalError("RunPostProcess ParallelContext does not match MPI_COMM_WORLD");
#else
    if (parallel.rank != 0 || parallel.size != 1)
        throw UniversalError("Serial RunPostProcess requires ParallelContext{0, 1}");
#endif

    PostProcessScenario configured = scenario;
    configured.defaults = std::move(config);
    PostProcessResult result;
    embeddedResultSink = &result;
    char programName[] = "postprocess";
    char* argv[] = {programName, nullptr};
    try {
        int const status = RunPostProcessMain(1, argv, std::move(configured));
        embeddedResultSink = nullptr;
        if (status != 0)
            throw UniversalError("RunPostProcess failed");
    } catch (...) {
        embeddedResultSink = nullptr;
        throw;
    }
    return result;
}
