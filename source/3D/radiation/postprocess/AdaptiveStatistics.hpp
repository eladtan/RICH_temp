#ifndef IMC_POSTPROCESS_TDE_ADAPTIVE_STATISTICS_HPP
#define IMC_POSTPROCESS_TDE_ADAPTIVE_STATISTICS_HPP

#include <array>
#include <cstddef>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "IMCPostProcessControl.hpp"
#include "PostProcessConfig.hpp"
#include "PostProcessRuntime.hpp"

namespace imc_postprocess_tde {

struct AdaptiveGroupSourceState;

struct AdaptiveSourceState
{
    // Learned score of each cell this rank owns (AdaptiveCellOwner), not of
    // every learned cell: the map is sharded across ranks by cell-ID hash,
    // so its memory does not grow with the ranks per node. Code that needs
    // the scores of its local cells fetches them (LocalizeShardedCellValues).
    std::unordered_map<size_t, double> scoreByCellID;
    // Learned cells over all ranks (refreshed by every update and restart
    // load; rank-0 prints and control flow read it, never .size() above).
    size_t globalLearnedCells = 0;
    std::vector<double> observerDeficitByIndex;
    std::vector<double> cumulativeObserverEnergy;
    std::vector<double> cumulativeObserverEnergyWeightSq;
    std::vector<double> cumulativeObserverPolarizationWeightSq;
    std::vector<double> cumulativeObserverStokesQ;
    std::vector<double> cumulativeObserverStokesU;
    std::vector<double> cumulativeObserverSumKW2Q;
    std::vector<double> cumulativeObserverSumKW2QQ;
    std::vector<double> cumulativeObserverSumKW2U;
    std::vector<double> cumulativeObserverSumKW2UU;
    std::vector<unsigned long long> cumulativeObserverCrossings;
    double observerBudgetMultiplier = 1.0;
    bool burninCompletePrinted = false;
    bool postAdaptiveMeasuredLBDone = false;
    size_t adaptiveMeasuredLBCount = 0;
    size_t lastAdaptiveMeasuredLBGeneration = std::numeric_limits<size_t>::max();
};

struct ObserverQualityDiagnostics
{
    bool enabled = false;
    bool polarizationMode = false;
    size_t observerCount = 0;
    size_t weakObservers = 0;
    size_t zeroStatObservers = 0;
    double budgetMultiplier = 1.0;
    double deficitMin = 1.0;
    double deficitAvg = 1.0;
    double deficitMax = 1.0;
    double neffP05 = 0.0;
    double neffMedian = 0.0;
    double neffP95 = 0.0;
    double snrP05 = 0.0;
    double snrMedian = 0.0;
    double snrP95 = 0.0;
    // Absolute polarization-degree uncertainty per observer (0 when unknown).
    double sigmaP05 = 0.0;
    double sigmaPMedian = 0.0;
    double sigmaP95 = 0.0;
    // Median of the raw deficits before normalization; 1 when not normalizing.
    double deficitNormalization = 1.0;
    // Observers whose uncertainty could not be estimated yet (deficit = cap).
    size_t sentinelObservers = 0;
    std::vector<double> deficitByObserver;
    std::vector<double> neffByObserver;
    std::vector<double> snrByObserver;
    std::vector<double> sigmaPByObserver;
    std::vector<unsigned long long> crossingsByObserver;
};

// Packets emitted by one local source cell in the generation just finished.
// The adaptive score needs this to remove the 1/n dependence of the measured
// weight-squared contributions, so the learned quantity does not change when
// the allocation changes.
struct SourceCellEmission
{
    size_t cellID = 0;
    size_t photons = 0;
};

// Rank that holds the adaptive statistics of a cell ID (a hash, independent
// of the decomposition).
int AdaptiveCellOwner(size_t cellID, int ranks);

// ---- Sharded learned-cell maps (collective on MPI_COMM_WORLD) ----
// Recount the cells of the sharded maps over all ranks.
void RefreshGlobalLearnedCells(AdaptiveSourceState& state);
void RefreshGlobalGroupScoreCells(AdaptiveGroupSourceState& groupState);
// The entries of a map sharded by AdaptiveCellOwner for this rank's first
// nCells cells: each rank asks the owners for its cells' values. On one rank
// the map is returned unchanged (same contents and iteration order).
std::unordered_map<size_t, double> LocalizeShardedCellValues(
    std::unordered_map<size_t, double> shard,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells);
// Turns control.adaptiveCells.scores from a sharded map into the scores of
// the local cells, and stores the global sum of score^scorePower that STORM
// normalizes the learned allocation with (it would otherwise sum only the
// local map). Call on every rank right before configurePostProcessControl.
void LocalizeAdaptiveCellsControl(
    IMCPostProcessControl& control,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells);
// Full maps on rank 0 for the restart file (other ranks get their own
// state back unchanged).
AdaptiveSourceState GatherAdaptiveSourceStateToRoot(AdaptiveSourceState const& state);
AdaptiveGroupSourceState GatherGroupSourceStateToRoot(AdaptiveGroupSourceState const& groupState);

// Explicit per-cell packet counts for one final generation.
struct SourceAllocationPlan
{
    std::unordered_map<size_t, double> photonsByCell;
    unsigned long long totalPhotons = 0;
    size_t cells = 0;
    size_t flooredCells = 0;
    size_t cappedCells = 0;
    double budgetPhotons = 0.0;
    double minPhotons = 0.0;
    double medianPhotons = 0.0;
    double maxPhotons = 0.0;
    // (sum n_i)^2 / (N sum n_i^2): 1 for a flat allocation, smaller the more
    // the budget is concentrated.
    double concentration = 1.0;
    size_t faceCells = 0;
    size_t volumeCells = 0;
    unsigned long long facePhotons = 0;
    unsigned long long volumePhotons = 0;
};

constexpr double MEASURED_LB_MAX_CELL_IMBALANCE = 2.5;

struct RankStepImbalance
{
    unsigned long long localSteps = 0;
    unsigned long long globalSteps = 0;
    double meanRankSteps = 0.0;
    double maxRankSteps = 0.0;
    double maxOverMean = 0.0;
};

struct AdaptiveGroupHistory
{
    bool initialized = false;
    size_t observerCount = 0;
    size_t groupCount = 0;
    size_t updateCount = 0;
    size_t integratedUpdateCount = 0;

    std::vector<std::vector<double>> emaPriority;
    std::vector<std::vector<double>> emaDeficit;

    std::vector<std::vector<double>> cumulativeEnergy;
    std::vector<std::vector<double>> cumulativeWeightSq;
    std::vector<std::vector<double>> cumulativeStokesQ;
    std::vector<std::vector<double>> cumulativeStokesU;
    std::vector<std::vector<double>> cumulativeSumKW2Q;
    std::vector<std::vector<double>> cumulativeSumKW2QQ;
    std::vector<std::vector<double>> cumulativeSumKW2U;
    std::vector<std::vector<double>> cumulativeSumKW2UU;
    std::vector<std::vector<size_t>> cumulativeCrossings;
};

struct ObserverGroupQualityDiagnostics
{
    bool enabled = false;
    bool polarizationMode = false;
    size_t observerCount = 0;
    size_t groupCount = 0;

    std::vector<std::vector<double>> luminosity;
    std::vector<std::vector<double>> neff;
    std::vector<std::vector<double>> polarizationDegree;
    std::vector<std::vector<double>> polarizationSnr;
    std::vector<std::vector<int>> polarizationSnrValid;
    std::vector<std::vector<double>> latestPriority;
    std::vector<std::vector<double>> cumulativePriority;
    std::vector<std::vector<double>> predictedPriority;
    std::vector<std::vector<double>> deficit;
    std::vector<std::vector<size_t>> crossings;
    size_t activeBins = 0;
    size_t highPriorityBins = 0;
    double neffP05 = 0.0;
    double neffMedian = 0.0;
    double neffP95 = 0.0;
    double polSnrP05 = 0.0;
    double polSnrMedian = 0.0;
    double polSnrP95 = 0.0;
};

struct AdaptiveGroupSourceState
{
    // Sharded like AdaptiveSourceState::scoreByCellID (same owner hash).
    std::unordered_map<size_t, std::vector<double>> scoreByCellGroup;
    std::unordered_map<size_t, double> cellScoreFromGroups;
    // Cells with group scores over all ranks.
    size_t globalCellsWithGroupScores = 0;
};

struct AdaptiveSourceUpdateSummary
{
    double totalEscapedEnergy = 0.0;
    unsigned long long totalCrossings = 0;
    size_t sourceCellObserverPairs = 0;
    size_t observersWithCrossings = 0;
    size_t passedCells = 0;
    size_t newCells = 0;
    size_t retainedCells = 0;
    size_t decayedCells = 0;
    unsigned long long maxLocalSourcePairs = 0;
    unsigned long long maxReceivedShardPairs = 0;
    unsigned long long maxPackedBytes = 0;
    size_t scoreDeltaCells = 0;
    size_t scoreMapCells = 0;
    std::vector<SphericalObserver::SourceCellEscapeStat> topStats;
    // Learned score of each topStats cell after the update (rank 0, like
    // topStats; 0 for a cell without one).
    std::vector<double> topStatScores;
    // Escaped energy of this generation summed over observers, for the
    // source cells this rank owns (filled only with the weight window on).
    std::unordered_map<size_t, double> ownedEscapedEnergyByCellID;
};

struct AdaptiveGroupSourceUpdateSummary
{
    bool fallbackToIntegratedPath = false;
    std::string fallbackReason = "none";
    unsigned long long localStatsInput = 0;
    unsigned long long localStatsAfterPrune = 0;
    unsigned long long localStatsDropped = 0;
    unsigned long long maxLocalSourceGroupStats = 0;
    unsigned long long maxReceivedShardStats = 0;
    unsigned long long mpiStatsExchanged = 0;
    unsigned long long maxPackedBytes = 0;
    size_t passedStats = 0;
    size_t scoreDeltaCells = 0;
    size_t scoreMapCells = 0;
    // Per generation, the same on every rank (not in the restart file): the
    // largest local stat count before pruning, whether any rank exceeded
    // adaptive.group.max-local-stats, the stats dropped over all ranks, and
    // the share of this generation's escaping energy the kept stats carry.
    unsigned long long maxLocalStatsInput = 0;
    bool capExceeded = false;
    unsigned long long totalStatsDropped = 0;
    double keptEnergyFraction = 1.0;
};



double EffectiveMeasuredLBWeightCompression(Config const& cfg);
RankStepImbalance ComputeRankStepImbalance(
    std::string const& label,
    size_t gen,
    std::vector<size_t> const& localSteps,
    int rank);
bool AdaptiveLBCooldownSatisfied(AdaptiveSourceState const& state, Config const& cfg, size_t gen);
void AppendZeroVtkScalar(std::ofstream& file, std::string const& name, size_t n);
void AccumulateAdaptiveGroupSourceSummary(
    AdaptiveGroupSourceUpdateSummary& total,
    AdaptiveGroupSourceUpdateSummary const& gen);
SphericalObserver::ObserverQualitySnapshot CollectGlobalObserverQuality(
    SphericalObserver::ObserverQualitySnapshot local);
ObserverQualityDiagnostics BuildObserverQualityDiagnostics(
    SphericalObserver::ObserverQualitySnapshot const& snap,
    Config const& cfg,
    AdaptiveSourceState& state,
    bool includeInIntegratedStats);
RadiationIMC::SourceAllocationSummary ReduceSourceAllocationSummary(
    RadiationIMC::SourceAllocationSummary local);
struct SourcePhotonDistribution
{
    struct Bin
    {
        size_t lowerInclusive = 0;
        size_t upperInclusive = 0;
        unsigned long long cellCount = 0;
        unsigned long long photonCount = 0;
    };

    std::vector<Bin> bins;
    unsigned long long emittingCells = 0;
    unsigned long long totalPhotons = 0;
    double p05 = 0.0;
    double p25 = 0.0;
    double p50 = 0.0;
    double p75 = 0.0;
    double p95 = 0.0;
};
SourcePhotonDistribution ReduceSourcePhotonDistribution(
    std::vector<size_t> const& localPhotonsPerCell,
    size_t binMinPhotons,
    size_t binMaxPhotons,
    int rank,
    int mpiSize);
void PrintSourcePhotonDistribution(
    std::string const& label,
    SourcePhotonDistribution const& dist,
    int rank);
// birthWeights: also reduce the birth-weight histograms and maxima (filled
// only with packet provenance on; must be the same on every rank).
RadiationIMC::GroupSamplingDiagnostics ReduceGroupSamplingDiagnostics(
    RadiationIMC::GroupSamplingDiagnostics local, bool birthWeights);
void AccumulateGroupSamplingDiagnostics(
    RadiationIMC::GroupSamplingDiagnostics& total,
    RadiationIMC::GroupSamplingDiagnostics const& gen);
std::vector<SourceCellEmission> BuildLocalSourceCellEmission(
    std::vector<ComputationalCell3D> const& cells,
    std::vector<size_t> const& photonsPerCell);
// faceCellIDs: cells owning emitting faces; every other learned cell is a
// volume emitter and uses the volume-emission budget and bounds. nullptr or
// empty treats all cells as face cells.
// Collective: `scores` is a sharded map; the plan's photonsByCell holds the
// same shard, every count and statistic of the plan is global.
SourceAllocationPlan BuildNeymanSourceAllocation(
    std::unordered_map<size_t, double> const& scores,
    Config const& cfg,
    std::unordered_set<size_t> const* faceCellIDs = nullptr);
// Collective. control.adaptiveCells.scores is left sharded like the plan
// (LocalizeAdaptiveCellsControl turns it into local scores).
void ApplyNeymanAllocationToControl(
    IMCPostProcessControl& control,
    SourceAllocationPlan const& plan,
    Config const& cfg);
// Final-budget ramp (adaptive.source.ramp-*): the per-cell packet budget of
// every ramp stage, rampStartPhotons * rampFactor^k for each stage below
// `fullBudget`, the largest per-cell budget of the pass. Empty when the ramp
// is off or already starts at the full budget.
std::vector<double> FinalRampStageBudgets(Config const& cfg, double fullBudget);
// The allocation settings of a ramp stage with per-cell budget stageBudget:
// each cell type's budget and floor at most the stage budget, and at least 1
// packet per learned cell (no learned cell stops emitting).
Config RampStageAllocationConfig(Config const& allocationCfg, double stageBudget);
void PrintSourceAllocationPlan(
    std::string const& label,
    SourceAllocationPlan const& plan,
    size_t gen,
    int rank);
// Convergence of the observer map toward the polarization target: one
// key=value ADAPTIVE_REPORT line every final generation and, when
// printBlock is set, a human-readable block with percentiles, a histogram of
// sigma_P relative to the target and the projected generations still needed.
void PrintAdaptiveConvergenceReport(
    std::string const& label,
    Config const& cfg,
    ObserverQualityDiagnostics const& observerQuality,
    size_t finalGenerationIndex,
    size_t finalGenerations,
    bool printBlock,
    int rank);
AdaptiveSourceUpdateSummary UpdateAdaptiveSourceScoresDistributed(
    std::vector<SphericalObserver::SourceCellEscapeStat> const& localStats,
    std::vector<SourceCellEmission> const& localEmission,
    Config const& cfg,
    AdaptiveSourceState& state,
    ObserverQualityDiagnostics const& observerQuality,
    bool adaptiveActive,
    int rank,
    int mpiSize);
void PrintAdaptiveGenerationStart(
    std::string const& label,
    Config const& cfg,
    AdaptiveSourceState const& state,
    size_t gen,
    size_t totalGenerations,
    size_t burninGenerations,
    bool adaptiveActive,
    int rank);
void PrintAdaptiveGenerationStats(
    std::string const& label,
    Config const& cfg,
    AdaptiveSourceState const& state,
    AdaptiveSourceUpdateSummary const& update,
    RadiationIMC::SourceAllocationSummary allocation,
    SourcePhotonDistribution const& photonDistribution,
    ObserverQualityDiagnostics const& observerQuality,
    size_t gen,
    size_t totalGenerations,
    size_t burninGenerations,
    bool adaptiveActive,
    int rank);
void CollectGlobalObserverGroupQuality(SphericalObserver::ObserverGroupQualitySnapshot& snap);
// Reduces only snap.energy (the same all-reduce as above); every other field
// of snap stays rank-local.
void CollectGlobalObserverGroupEnergy(SphericalObserver::ObserverGroupQualitySnapshot& snap);
ObserverGroupQualityDiagnostics BuildObserverGroupQualityDiagnosticsFromSnapshot(
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    Config const& cfg,
    AdaptiveGroupHistory& history,
    double sourceDt,
    bool includeInIntegratedStats);
AdaptiveGroupSourceUpdateSummary UpdateAdaptiveSourceGroupScores(
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> const& localGroupStats,
    ObserverGroupQualityDiagnostics const& groupQuality,
    Config const& cfg,
    AdaptiveGroupSourceState& groupState,
    int rank,
    int mpiSize,
    std::vector<SourceCellEmission> const& localEmission = {});
void PrintAdaptiveIterationSummary(
    std::string const& label,
    AdaptiveSourceState const& state,
    AdaptiveSourceUpdateSummary const& update,
    RadiationIMC::SourceAllocationSummary const& allocation,
    ObserverQualityDiagnostics const& observerQuality,
    size_t gen,
    size_t totalGenerations,
    std::string const& phase,
    size_t photonsThisGen,
    bool finalThisGen,
    size_t finalGenerationIndex,
    size_t finalGenerations,
    bool adaptiveActive,
    bool includeInFinal,
    int rank);
// Per-band diagnostics of one generation (multigroup, rank 0 prints). snap is
// the global observer/group snapshot and gsd the reduced group-sampling
// diagnostics: BAND_BIRTH (completed births per birth group and kind) and
// BAND_ESCAPE (escaping energy and crossings per group, and medians of
// split-adjusted n_eff and n_eff / crossings over observer bins with
// crossings).
void PrintBandGenerationDiagnostics(
    std::string const& label,
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    RadiationIMC::GroupSamplingDiagnostics const& gsd,
    size_t gen,
    int rank);
// BAND_SCORE: the band-blind integrated cell scores and the group-layer cell
// scores that BuildCombinedSourceScoresForIMC adds, with each band's share of
// the combined sum (collective; rank 0 prints the sums over all shards).
void PrintBandScoreShares(
    std::string const& label,
    AdaptiveSourceState const& integratedState,
    AdaptiveGroupSourceState const& groupState,
    size_t gen,
    int rank);
// groupSource is this generation's group-score update, or nullptr when none
// ran (burn-in, or the group source layer off).
void PrintAdaptiveGroupGenerationStats(
    ObserverGroupQualityDiagnostics const& gq,
    RadiationIMC::GroupSamplingDiagnostics const& gsd,
    AdaptiveGroupSourceUpdateSummary const* groupSource,
    size_t gen,
    int rank);
void PrintPolarizationSummary(
    std::string const& label,
    SphericalObserver::ObserverQualitySnapshot const& snap,
    int rank);
// One line per energy group (multigroup only): sigma_P, debiased degree and
// SNR medians and the fraction of observers with SNR > 3.
void PrintGroupPolarizationSummary(
    std::string const& label,
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    int rank);
// The group scores of this rank's first nCells cells, fetched from their
// owners (collective).
std::unordered_map<size_t, std::array<double, ENERGY_GROUPS_NUM>> BuildGroupScoresForIMC(
    AdaptiveGroupSourceState const& groupState,
    std::vector<ComputationalCell3D> const& localCells,
    size_t nCells);
// Integrated plus group-layer score of every cell in this rank's shard.
// Collective on MPI_COMM_WORLD: when both maps have positive global totals,
// the group-layer scores are rescaled globally so their total equals
// groupToIntegratedWeight * (global integrated total), keeping the multi-band
// group layer balanced with the integrated observer-equity layer.
std::unordered_map<size_t, double> BuildCombinedSourceScoresForIMC(
    AdaptiveSourceState const& integratedState,
    AdaptiveGroupSourceState const& groupState,
    double groupToIntegratedWeight = 1.0);
// The opacity scale factor alpha of one cell at its temperature, before the
// alpha bounds: the factor on its group absorption that reproduces the grey
// Planck (mode Planck) or Rosseland (mode Rosseland) mean. `opacity` must be
// unscaled. False when it cannot be formed (no temperature, no grey mean).
bool ComputeOpacityScaleFactor(
    OpacityCalculator const& opacity,
    OpacityCalculator const& greyOpacity,
    ComputationalCell3D const& cell,
    OpacityScaleMode mode,
    double& alpha);
void RecomputeOpacityScaleFactors(
    OpacityCalculator& opacity,
    OpacityCalculator const& greyOpacity,
    std::vector<ComputationalCell3D> const& cells,
    size_t const nCells,
    int const rank,
    OpacityScaleMode const mode,
    double const alphaMin,  // 0 = unbounded
    double const alphaMax,  // 0 = unbounded
    std::function<void(std::unordered_map<size_t, double>)> const&
        applyScaleFactors,
    std::string const& phaseLabel);
// Source packets each local cell will create in the learned-only probe, for a
// load balance just before it. The burn-in (1-3 packets per cell) makes thick
// cells look free, but the probe splits every emitting cell outside the
// learned set into ceil(L/cap) exploration packets, cap = fraction x escaping
// luminosity, so on the burn-in decomposition it can put most packets of the
// generation on one rank. Mirrors the STORM probe allocation, with L the
// cell's volume plus face-source luminosity: learned cells get probePhotons
// (at least ceil(L/cap) with capLearned), other emitting cells ceil(L/cap)
// (at most WeightBoundedPacketLimit), other cells keep their burn-in count. It only has to be
// close: the load balance after the probe measures the real counts. Prints
// "<label> cap_luminosity=... predicted_packets=..." on rank 0 (collective).
struct PredictedProbePackets
{
    std::vector<size_t> perCell;   // local cells
    unsigned long long total = 0;  // global
};
// Most packets the weight bounds may split one emitting cell into, as STORM's
// source process sets it (IMCSourceProcess.hpp): max(1e7 / N, 1e4) with N the
// global number of emitting cells.
double WeightBoundedPacketLimit(unsigned long long emittingCells);
PredictedProbePackets PredictProbeSourcePackets(
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    PostprocessRuntime const& runtime,
    std::unordered_map<size_t, double> const& learnedScores,
    std::vector<size_t> const& burninPhotons,
    size_t probePhotons,
    double explorationWeightFraction,
    bool capLearned,
    std::string const& label,
    int rank,
    int mpiSize);
// Source packets each local cell will create in a generation that runs the
// Neyman plan `plan`, for a load balance just before it (final-budget ramp).
// Mirrors the STORM allocation: a learned cell gets the count
// ApplyNeymanAllocationToControl makes it emit (at least ceil(L/cap) with
// capLearned), another emitting cell ceil(L/cap) (at least 1, at most WeightBoundedPacketLimit),
// with L the cell's volume plus face-source luminosity and capLuminosity the
// weight bound per unit source time (0: no bound, one packet each). Prints
// "<label> predicted_packets=..." on rank 0 (collective).
PredictedProbePackets PredictPlannedSourcePackets(
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    PostprocessRuntime const& runtime,
    SourceAllocationPlan const& plan,
    double capLuminosity,
    bool capLearned,
    std::string const& label,
    int rank,
    int mpiSize);
void PrintVmRSS(std::string const& label, int rank);
// Resident set size of this process in kB (0 when unavailable).
size_t CurrentVmRSSkB();
// Memory breakdown of this process, all in kB (0 when unavailable): RSS split
// into anonymous, file-backed and shared-memory pages, plus glibc heap in use
// and heap free-but-retained (the latter is what malloc_trim can return).
struct ProcessMemoryKB
{
    size_t rss = 0, anon = 0, file = 0, shmem = 0, heapInUse = 0, heapFree = 0, heapMmap = 0, peak = 0;
};
ProcessMemoryKB CurrentProcessMemoryKB();
// Resets this process's peak resident set size (VmHWM) to the current RSS, so
// the next CurrentProcessMemoryKB().peak is the peak since this call. Cheap (no
// page walk). Returns false when the kernel refuses.
bool ResetPeakRSS();
// Prints MEMORY_GEN (rank 0: means, worst node sums via a shared-memory
// communicator) and MEMORY_GEN_MAXRANK (heaviest rank: what it holds) to
// stderr. The peak_* fields cover the time since the previous report (it
// resets the peak after reading it), so with a ResetPeakRSS() before the
// generation loop each report covers one whole generation: transport,
// end-of-generation reductions, load balance and the next allocation plan.
// worst_node_rank_peaks_sum_GB adds each rank's own peak, an upper bound on
// the node's peak because ranks may peak at different moments. Collective on
// MPI_COMM_WORLD.
void ReportGenerationMemory(char const* pass, size_t generation, int rank, int mpiSize,
                            Tessellation3D const& tess, size_t censusParticles);

// Rank 0: BIRTH_WEIGHT_FINAL lines (completed-birth weight histogram and
// maximum per birth class over the final generations).
void PrintBirthWeightSummary(std::string const& label,
                             RadiationIMC::GroupSamplingDiagnostics const& finalTotals,
                             int rank);

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TDE_ADAPTIVE_STATISTICS_HPP
