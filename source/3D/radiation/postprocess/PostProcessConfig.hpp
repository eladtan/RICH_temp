#ifndef IMC_POSTPROCESS_TDE_CONFIG_HPP
#define IMC_POSTPROCESS_TDE_CONFIG_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "IMCPostProcess.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"

namespace imc_postprocess_tde {

using OpacityScaleMode = PostProcessIMC::OpacityScaleMode;
using CoolingLimitMode = PostProcessIMC::CoolingLimitMode;
using CoolingLimitTimeMode = PostProcessIMC::CoolingLimitTimeMode;
using TemperatureRelaxationCerFlux = PostProcessIMC::TemperatureRelaxationCerFlux;
using FluxSourceSurfaceMode = PostProcessIMC::FluxSourceSurfaceMode;
using FluxSourceSpectrumTemperature = PostProcessIMC::FluxSourceSpectrumTemperature;
using FluxSourceFaceFlux = PostProcessIMC::FluxSourceFaceFlux;
using FluxSourceBoundaryMode = PostProcessIMC::FluxSourceBoundaryMode;
using MissingRadiation = PostProcessIMC::MissingRadiation;

//! \brief Monte Carlo particle-exchange engine selection
enum class CommunicationMode
{
    Auto,      //!< try RDMA, fall back to two-sided MPI
    Rdma,      //!< force RDMA
    TwoSided   //!< force two-sided MPI point-to-point
};

struct Config
{
    std::string inputPath;
    std::string outputPath = "tde_postprocess_output.h5";
    std::string vtkOutput;
    bool writeVtk = true;
    std::string opacityDir;
    std::string greyOpacityDir;
    std::string eosDir;
    MissingRadiation inputMissingRadiation = MissingRadiation::Auto;
    // Set by ResolveSnapshotRadiation after the snapshot is read: the cells'
    // group energies E_g are the hydro's own (multigroup snapshot) or were
    // built as LTE radiation, so per-group uses of them are valid.
    bool snapshotGroupEnergyUsable = false;
    // Result file to continue (empty: fresh run) and whether the output may
    // replace it.
    std::string restartFrom;
    bool restartInPlace = false;
    double radius = 5e14;
    size_t nObservers = 256;
    double sourceDt = 1.0;
    double transportTime = 0.0;
    Vector3D center = Vector3D(0, 0, 0);
    size_t photonsPerCell = 100;
    bool compton = false;
    size_t comptonSamples = 200000;
    bool comptonAngleDependent = true;
    size_t nGenerations = 1;
    bool ddmc = true;
    bool randomWalk = true;
    double ddmcMinCellOpticalDepth = 15.0;
    double weightCutoffFraction = 1e-3;
    bool ddmcMovingInterfaceCorrection = true;
    bool ddmcAdvection = true;
    double ddmcMaxCellAdvectionPeclet = std::numeric_limits<double>::infinity();
    double ddmcCompressionMaxDynamicalTimes = 1.0;  // inf = unlimited, 0 = off
    double splitObserverFraction = 0.0;   // 0 = no weight window
    double splitEscapeReference = 0.1;
    size_t splitMaxCopies = 1000;
    size_t splitCopyBudget = 1000000;
    size_t generationBatchPackets = 4000000;  // 0 = generate a generation at once
    bool splitPerGroup = false;
    double splitGroupScale = 1.0;
    double splitGroupFloor = 1e-3;
    double splitImportanceFloor = 0.0;
    uint64_t seedOffset = 0;
    bool packetProvenance = false;
    bool generationStokes = false;
    bool bandReports = false;
    bool useCellVelocities = true;
    CommunicationMode communication = CommunicationMode::Auto;
    bool polarization = true;
    bool photosphere = true;
    bool greyEnabled = true;
    bool fluxSourceCompare = false;
    double fluxSourceThermalizationTau = 10.0;
    size_t fluxSourceRays = 0; // 0 means use nObservers (backward compatible)
    double fluxSourceDDMCFaceOpticalDepth = 5.0;
    FluxSourceSurfaceMode fluxSourceSurfaceMode = FluxSourceSurfaceMode::Grey;
    bool fluxSourceRemoveEnclosedOutside = true;
    double fluxSourceSmoothingFloor = 0.5;
    bool fluxSourceSmoothingPhotosphereCap = true;
    size_t fluxSourceMappingNeighbours = 6;
    double fluxSourceMappingMaxDepthFactor = 3.0;
    double fluxSourceMinGroupPlanckFraction = 0.0;
    FluxSourceSpectrumTemperature fluxSourceSpectrumTemperature = FluxSourceSpectrumTemperature::Radiation;
    FluxSourceFaceFlux fluxSourceFaceFlux = FluxSourceFaceFlux::Auto;  // resolved from the snapshot
    FluxSourceBoundaryMode fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
    bool fluxSourcePruneInterior = true;
    size_t fluxSourcePruneInteriorCoarseTarget = 100000;
    bool volumeEmissionEnabled = false;  // set from the public config (only with the flux source)
    double volumeEmissionCutoffFraction = 1e-10;
    size_t volumeEmissionBurninPacketsTarget = 2000000;
    bool volumeEmissionGateGroups = false;
    bool volumeEmissionBurninExact = true;
    double volumeEmissionExplorationWeightFraction = 0.005;
    double volumeEmissionExplorationWeightFractionGrey = 0.005;  // resolved: never negative
    bool volumeEmissionCapLearnedWeight = true;
    size_t volumeEmissionLearnedPhotonsPerCellBudget = 1600;
    size_t volumeEmissionLearnedPhotonsPerCellBudgetGrey = 500;  // 0 = same as MG
    size_t volumeEmissionLearnedMinPhotons = 1;
    size_t volumeEmissionLearnedMaxPhotons = 50000;
    size_t volumeEmissionTargetPacketsPerGen = 0;  // 0 = off
    bool volumeEmissionCoolingLimit = true;
    double volumeEmissionCoolingLimitCfl = 0.25;
    double volumeEmissionCoolingLimitDt = 0.0;  // 0 = Courant step
    CoolingLimitMode volumeEmissionCoolingLimitMode = CoolingLimitMode::Emission;
    CoolingLimitTimeMode volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Auto;
    double volumeEmissionCoolingLimitBhMass = 0.0;
    double volumeEmissionCoolingLimitSourceCfl = 0.3;
    bool volumeEmissionCoolingLimitPerPass = true;
    int polarizationManualScatterings = 128;
    double polarizationDepolarizationScatterings = 0.5;
    std::string polarizationClosure = "damped_last_scatterings";
    bool measuredLoadBalance = true;
    OpacityScaleMode opacityScaleMode = OpacityScaleMode::Auto;  // resolved from the snapshot
    double opacityScaleAlphaMin = 0.0;  // 0 = unbounded
    double opacityScaleAlphaMax = 0.0;  // 0 = unbounded
    size_t temperatureRelaxationIterations = PostProcessIMC::kAutoTemperatureRelaxationIterations;
    size_t temperatureRelaxationPacketsPerIteration = 0;  // 0 = auto-scaled
    double temperatureRelaxationDamping = 0.5;
    double temperatureRelaxationMinCrossings = 10.0;
    double temperatureRelaxationMaxStepFactor = 2.0;
    double temperatureRelaxationMaxLteRatio = 3.0;
    double temperatureRelaxationTransportTime = 0.0;
    TemperatureRelaxationCerFlux temperatureRelaxationCerFlux = TemperatureRelaxationCerFlux::Auto;
    double temperatureRelaxationMinCumulativeConfidence = 0.5;
    double temperatureRelaxationShockPacketFraction = 0.25;
    bool adaptiveSourceCells = false;
    size_t adaptiveSourceBurnin = 3;
    double adaptiveSourceStrength = 0.95;
    double adaptiveSourceEma = 0.5;
    double adaptiveSourceMinEscapedFrac = 1e-12;
    double adaptiveSourceMaxFactor = 1000.0;
    size_t adaptiveSourceBurninPhotonMultiplier = 2;
    double adaptiveSourceLearnedReserveFrac = 0.25;
    double adaptiveSourceLearnedMinFactor = 20.0;
    size_t adaptiveSourceLearnedMinPhotons = 10;
    size_t adaptiveSourceLearnedMaxPhotons = 5000;
    size_t adaptiveSourceLearnedPhotonsPerCellBudget = 100;
    double adaptiveSourceScorePower = 0.5;
    double adaptiveSourceWeightScoreFrac = 0.85;
    double adaptiveSourceRampStartPhotons = 1.0;
    double adaptiveSourceRampFactor = 2.0;
    bool adaptiveObserverEquity = true;
    double adaptiveObserverExtraBudgetFrac = 2;
    double adaptiveObserverTargetNeff = 1000000;
    double adaptiveObserverTargetPolSnr = 10.0;
    double adaptiveObserverTargetPolSigma = 0.0;
    bool adaptiveObserverNormalizeDeficits = true;
    double adaptiveObserverDeficitMax = 100.0;
    double adaptiveObserverDeficitEma = 0.8;
    double measuredLBWeightCompression = -1.0;
    double adaptiveLBImbalanceThreshold = 0.0;
    size_t adaptiveLBCooldownGenerations = 2;
    size_t adaptiveLBMaxRebalances = 6;
    size_t measuredLBFinalPeriod = 0;  // 0 = built-in (10; grey without flux source 50)
    bool measuredLBClampToActiveMean = true;
    double measuredLBClampFactor = 0.0;   // 0 = built-in

    bool adaptiveGroupQuality = false;
    bool adaptiveGroupSourceCells = false;
    bool adaptiveGroupFrequencySampling = false;
    bool adaptiveGroupHistory = true;
    double adaptiveGroupTargetNeff = 1e4;
    double adaptiveGroupTargetPolSnr = 10.0;
    double adaptiveGroupDeficitMax = 100.0;
    size_t adaptiveGroupMinCrossings = 3;
    double adaptiveGroupMinLuminosity = 0.0;
    double adaptiveGroupMinLuminosityFracOfGroupMax = 0.01;
    double adaptiveGroupIneligiblePriorityCap = 2.0;
    double adaptiveGroupRetainPriorityFloor = 3.0;
    std::string adaptiveGroupLuminosityNormalization = "mixed";
    double adaptiveGroupLuminosityGlobalWeight = 0.5;
    double adaptiveGroupLuminosityPower = 1.0;
    double adaptiveGroupPolarizationPower = 1.0;
    double adaptiveGroupLuminosityWeight = 0.5;
    double adaptiveGroupPolarizationWeight = 0.5;
    double adaptiveGroupPolarizationFloor = 0.02;
    double adaptiveGroupHistoryEma = 0.35;
    double adaptiveGroupScoreEma = 0.35;
    double adaptiveGroupStrength = 0.75;
    double adaptiveGroupPdfFloor = 0.02;
    double adaptiveGroupMaxBias = 100.0;
    double adaptiveGroupMaxWeightCorrection = 100.0;
    size_t adaptiveGroupMaxLocalStats = 200000;
    size_t adaptiveGroupStatMinCount = 1;
    double adaptiveGroupStatPriorityKeep = 2.0;
    bool adaptiveGroupFallbackToIntegratedOnOverflow = false;
    bool adaptiveDiagnosticsVerbose = false;

};


std::string ReplaceExtension(std::string const& path, std::string const& newExt);
std::string InsertSuffixBeforeExtension(std::string const& path, std::string const& suffix);
std::string BaseVtkOutputPath(Config const& cfg);
// Empty when VTK output is off.
std::string GreyVtkOutputPath(Config const& cfg);
bool ValidateConfig(Config& cfg, int rank);

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TDE_CONFIG_HPP
