#include "PostProcessRestart.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <unordered_map>

#ifdef RICH_MPI
#include <mpi.h>
#endif

#include <H5Cpp.h>
#include <mpi_utils/serialize/Serializer.hpp>

#include "PostProcessCommandLine.hpp"
#include "source/3D/radiation/StateHdf5IO.hpp"
#include "utils/hdf5/HDF5Reader.hpp"
#include "utils/hdf5/HDF5Writer.hpp"

namespace imc_postprocess_tde {
namespace {

// ------------------------------------------------------------------------
// Rank-0 work with errors reported on every rank
// ------------------------------------------------------------------------

// Runs `work` on rank 0 and makes every rank throw if it failed, so a bad
// restart file stops all ranks instead of leaving the others in a collective.
void RunOnRankZero(int rank, std::function<void()> const& work)
{
    std::string message;
    if (rank == 0) {
        try {
            work();
        } catch (UniversalError const& eo) {
            // The entries are printed here; the message travels to every rank.
            reportError(eo, std::cerr);
            message = eo.getErrorMessage();
            if (message.empty())
                message = "restart error";
        } catch (H5::Exception const& e) {
            // HDF5's C++ exceptions do not derive from std::exception.
            message = "HDF5 error in " + e.getFuncName() + ": " + e.getDetailMsg();
        } catch (std::exception const& e) {
            message = e.what();
            if (message.empty())
                message = "restart error";
        } catch (...) {
            message = "unknown exception while reading the restart file";
        }
    }
#ifdef RICH_MPI
    unsigned long long length = message.size();
    MPI_Bcast(&length, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    message.resize(static_cast<size_t>(length));
    if (length > 0)
        MPI_Bcast(&message[0], static_cast<int>(length), MPI_CHAR, 0, MPI_COMM_WORLD);
#endif
    if (!message.empty())
        throw UniversalError(message);
}

#ifdef RICH_MPI
// Point-to-point copy of a serialized buffer from rank 0 to rank `to`.
constexpr int kRestartShardTag = 7301;

void SendSerializer(Serializer const& buffer, int to)
{
    unsigned long long size = buffer.size();
    MPI_Send(&size, 1, MPI_UNSIGNED_LONG_LONG, to, kRestartShardTag, MPI_COMM_WORLD);
    size_t offset = 0;
    while (offset < static_cast<size_t>(size)) {
        size_t const chunk = std::min<size_t>(static_cast<size_t>(size) - offset, INT_MAX / 2);
        MPI_Send(buffer.getData() + offset, static_cast<int>(chunk), MPI_CHAR, to,
                 kRestartShardTag, MPI_COMM_WORLD);
        offset += chunk;
    }
}

void ReceiveSerializer(Serializer& buffer)
{
    unsigned long long size = 0;
    MPI_Recv(&size, 1, MPI_UNSIGNED_LONG_LONG, 0, kRestartShardTag, MPI_COMM_WORLD,
             MPI_STATUS_IGNORE);
    // Serializer::resize appends, so start from an empty buffer.
    buffer.reset();
    buffer.resize(static_cast<size_t>(size));
    size_t offset = 0;
    while (offset < static_cast<size_t>(size)) {
        size_t const chunk = std::min<size_t>(static_cast<size_t>(size) - offset, INT_MAX / 2);
        MPI_Recv(buffer.getData() + offset, static_cast<int>(chunk), MPI_CHAR, 0, kRestartShardTag,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        offset += chunk;
    }
}
#endif

// Sorted keys so files and the maps rebuilt from them do not depend on the
// insertion history of the run that wrote them.
template <typename Map>
std::vector<size_t> SortedKeys(Map const& map)
{
    std::vector<size_t> keys;
    keys.reserve(map.size());
    for (auto const& kv : map)
        keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    return keys;
}

// The sorted keys of the three learned-cell maps, all of them or one rank's
// shard (AdaptiveCellOwner).
struct LearnedKeys
{
    std::vector<size_t> score;
    std::vector<size_t> group;
    std::vector<size_t> cell;
};

LearnedKeys AllLearnedKeys(PassRestartState const& s)
{
    LearnedKeys keys;
    keys.score = SortedKeys(s.adaptive.scoreByCellID);
    keys.group = SortedKeys(s.groupSourceState.scoreByCellGroup);
    keys.cell = SortedKeys(s.groupSourceState.cellScoreFromGroups);
    return keys;
}

#ifdef RICH_MPI
// One pass over each map: the sorted keys of every rank's shard.
std::vector<LearnedKeys> ShardLearnedKeys(PassRestartState const& s, int ranks)
{
    std::vector<LearnedKeys> shards(static_cast<size_t>(ranks));
    LearnedKeys const all = AllLearnedKeys(s);
    for (size_t const key : all.score)
        shards[static_cast<size_t>(AdaptiveCellOwner(key, ranks))].score.push_back(key);
    for (size_t const key : all.group)
        shards[static_cast<size_t>(AdaptiveCellOwner(key, ranks))].group.push_back(key);
    for (size_t const key : all.cell)
        shards[static_cast<size_t>(AdaptiveCellOwner(key, ranks))].cell.push_back(key);
    return shards;  // sorted: filtered from sorted lists
}
#endif

// Learned state (everything but the load-balance measurements), in a fixed
// field order shared by the two functions below. `keys` picks the entries of
// the learned-cell maps (all of them, or one rank's shard).
void SerializeLearnedState(PassRestartState const& s, LearnedKeys const& keys, Serializer& out)
{
    std::vector<size_t> const& scoreKeys = keys.score;
    std::vector<double> scoreValues;
    scoreValues.reserve(scoreKeys.size());
    for (size_t key : scoreKeys)
        scoreValues.push_back(s.adaptive.scoreByCellID.at(key));
    out.insert(scoreKeys);
    out.insert(scoreValues);
    out.insert(s.adaptive.observerDeficitByIndex);
    out.insert(s.adaptive.cumulativeObserverEnergy);
    out.insert(s.adaptive.cumulativeObserverEnergyWeightSq);
    out.insert(s.adaptive.cumulativeObserverPolarizationWeightSq);
    out.insert(s.adaptive.cumulativeObserverStokesQ);
    out.insert(s.adaptive.cumulativeObserverStokesU);
    out.insert(s.adaptive.cumulativeObserverSumKW2Q);
    out.insert(s.adaptive.cumulativeObserverSumKW2QQ);
    out.insert(s.adaptive.cumulativeObserverSumKW2U);
    out.insert(s.adaptive.cumulativeObserverSumKW2UU);
    out.insert(s.adaptive.cumulativeObserverCrossings);
    out.insert(s.adaptive.observerBudgetMultiplier);
    out.insert(s.adaptive.adaptiveMeasuredLBCount);

    AdaptiveGroupHistory const& h = s.groupHistory;
    out.insert(static_cast<int>(h.initialized ? 1 : 0));
    out.insert(h.observerCount);
    out.insert(h.groupCount);
    out.insert(h.updateCount);
    out.insert(h.integratedUpdateCount);
    out.insert(h.emaPriority);
    out.insert(h.emaDeficit);
    out.insert(h.cumulativeEnergy);
    out.insert(h.cumulativeWeightSq);
    out.insert(h.cumulativeStokesQ);
    out.insert(h.cumulativeStokesU);
    out.insert(h.cumulativeSumKW2Q);
    out.insert(h.cumulativeSumKW2QQ);
    out.insert(h.cumulativeSumKW2U);
    out.insert(h.cumulativeSumKW2UU);
    out.insert(h.cumulativeCrossings);

    std::vector<size_t> const& groupKeys = keys.group;
    std::vector<std::vector<double>> groupRows;
    groupRows.reserve(groupKeys.size());
    for (size_t key : groupKeys)
        groupRows.push_back(s.groupSourceState.scoreByCellGroup.at(key));
    out.insert(groupKeys);
    out.insert(groupRows);
    std::vector<size_t> const& cellKeys = keys.cell;
    std::vector<double> cellValues;
    cellValues.reserve(cellKeys.size());
    for (size_t key : cellKeys)
        cellValues.push_back(s.groupSourceState.cellScoreFromGroups.at(key));
    out.insert(cellKeys);
    out.insert(cellValues);

    IMCGroupSamplingDiagnostics d = s.finalGroupSamplingDiag;
    int const biased = d.estimatorPotentiallyBiased ? 1 : 0;
    out.insert(d.totalSampled);
    out.insert(d.cellsWithGroupScores);
    out.insert(d.weightCorrectionMin);
    out.insert(d.weightCorrectionMax);
    out.insert(d.weightCorrectionSum);
    out.insert(d.weightCorrectionCount);
    out.insert(d.weightCorrectionCapped);
    out.insert(d.weightCorrectionFallback);
    out.insert(d.invalidPdfFallback);
    out.insert(d.invalidPdfFallbackPackets);
    out.insert(d.sampledEnergy);
    out.insert(d.cappedEnergy);
    out.insert(d.cappedEnergyFraction);
    out.insert(biased);

    AdaptiveGroupSourceUpdateSummary const& g = s.finalGroupSourceSummary;
    out.insert(static_cast<int>(g.fallbackToIntegratedPath ? 1 : 0));
    out.insert(g.fallbackReason);
    out.insert(g.localStatsInput);
    out.insert(g.localStatsAfterPrune);
    out.insert(g.localStatsDropped);
    out.insert(g.maxLocalSourceGroupStats);
    out.insert(g.maxReceivedShardStats);
    out.insert(g.mpiStatsExchanged);
    out.insert(g.maxPackedBytes);
    out.insert(g.passedStats);
    out.insert(g.scoreDeltaCells);
    out.insert(g.scoreMapCells);

    out.insert(static_cast<int>(s.groupFallbackToIntegrated ? 1 : 0));
    out.insert(s.groupFallbackReason);
    out.insert(s.lastEscapingLuminosity);
    out.insert(s.completedFinalGenerations);
}

template <typename T>
struct IsStdVector : std::false_type {};
template <typename U, typename A>
struct IsStdVector<std::vector<U, A>> : std::true_type {};

void DeserializeLearnedState(Serializer const& in, PassRestartState& s)
{
    size_t at = 0;
    // Serializer stops a vector at the end of the buffer instead of failing,
    // so compare the bytes read with the byte count stored in front of it.
    auto get = [&](auto& value) {
        using T = std::decay_t<decltype(value)>;
        size_t const before = at;
        if constexpr (IsStdVector<T>::value) {
            size_t declared = 0;
            in.extract(declared, at);
            at += in.extract(value, at);
            if (at - before != sizeof(size_t) + declared)
                throw UniversalError("Restart-state broadcast is truncated");
        } else {
            at += in.extract(value, at);
        }
    };
    auto getFlag = [&]() { int flag = 0; get(flag); return flag != 0; };

    std::vector<size_t> scoreKeys;
    std::vector<double> scoreValues;
    get(scoreKeys);
    get(scoreValues);
    if (scoreValues.size() != scoreKeys.size())
        throw UniversalError("Restart-state broadcast has mismatched learned score ids and values");
    s.adaptive.scoreByCellID.clear();
    s.adaptive.scoreByCellID.reserve(scoreKeys.size());
    for (size_t i = 0; i < scoreKeys.size(); ++i)
        s.adaptive.scoreByCellID.emplace(scoreKeys[i], scoreValues[i]);
    get(s.adaptive.observerDeficitByIndex);
    get(s.adaptive.cumulativeObserverEnergy);
    get(s.adaptive.cumulativeObserverEnergyWeightSq);
    get(s.adaptive.cumulativeObserverPolarizationWeightSq);
    get(s.adaptive.cumulativeObserverStokesQ);
    get(s.adaptive.cumulativeObserverStokesU);
    get(s.adaptive.cumulativeObserverSumKW2Q);
    get(s.adaptive.cumulativeObserverSumKW2QQ);
    get(s.adaptive.cumulativeObserverSumKW2U);
    get(s.adaptive.cumulativeObserverSumKW2UU);
    get(s.adaptive.cumulativeObserverCrossings);
    get(s.adaptive.observerBudgetMultiplier);
    get(s.adaptive.adaptiveMeasuredLBCount);

    AdaptiveGroupHistory& h = s.groupHistory;
    h.initialized = getFlag();
    get(h.observerCount);
    get(h.groupCount);
    get(h.updateCount);
    get(h.integratedUpdateCount);
    get(h.emaPriority);
    get(h.emaDeficit);
    get(h.cumulativeEnergy);
    get(h.cumulativeWeightSq);
    get(h.cumulativeStokesQ);
    get(h.cumulativeStokesU);
    get(h.cumulativeSumKW2Q);
    get(h.cumulativeSumKW2QQ);
    get(h.cumulativeSumKW2U);
    get(h.cumulativeSumKW2UU);
    get(h.cumulativeCrossings);

    std::vector<size_t> groupKeys;
    std::vector<std::vector<double>> groupRows;
    get(groupKeys);
    get(groupRows);
    if (groupRows.size() != groupKeys.size())
        throw UniversalError("Restart-state broadcast has mismatched group score ids and rows");
    s.groupSourceState.scoreByCellGroup.clear();
    s.groupSourceState.scoreByCellGroup.reserve(groupKeys.size());
    for (size_t i = 0; i < groupKeys.size(); ++i)
        s.groupSourceState.scoreByCellGroup.emplace(groupKeys[i], std::move(groupRows[i]));
    std::vector<size_t> cellKeys;
    std::vector<double> cellValues;
    get(cellKeys);
    get(cellValues);
    if (cellValues.size() != cellKeys.size())
        throw UniversalError("Restart-state broadcast has mismatched group cell ids and scores");
    s.groupSourceState.cellScoreFromGroups.clear();
    s.groupSourceState.cellScoreFromGroups.reserve(cellKeys.size());
    for (size_t i = 0; i < cellKeys.size(); ++i)
        s.groupSourceState.cellScoreFromGroups.emplace(cellKeys[i], cellValues[i]);

    IMCGroupSamplingDiagnostics& d = s.finalGroupSamplingDiag;
    get(d.totalSampled);
    get(d.cellsWithGroupScores);
    get(d.weightCorrectionMin);
    get(d.weightCorrectionMax);
    get(d.weightCorrectionSum);
    get(d.weightCorrectionCount);
    get(d.weightCorrectionCapped);
    get(d.weightCorrectionFallback);
    get(d.invalidPdfFallback);
    get(d.invalidPdfFallbackPackets);
    get(d.sampledEnergy);
    get(d.cappedEnergy);
    get(d.cappedEnergyFraction);
    d.estimatorPotentiallyBiased = getFlag();

    AdaptiveGroupSourceUpdateSummary& g = s.finalGroupSourceSummary;
    g.fallbackToIntegratedPath = getFlag();
    get(g.fallbackReason);
    get(g.localStatsInput);
    get(g.localStatsAfterPrune);
    get(g.localStatsDropped);
    get(g.maxLocalSourceGroupStats);
    get(g.maxReceivedShardStats);
    get(g.mpiStatsExchanged);
    get(g.maxPackedBytes);
    get(g.passedStats);
    get(g.scoreDeltaCells);
    get(g.scoreMapCells);

    s.groupFallbackToIntegrated = getFlag();
    get(s.groupFallbackReason);
    get(s.lastEscapingLuminosity);
    get(s.completedFinalGenerations);
    if (at != in.size())
        throw UniversalError("Restart-state broadcast has trailing bytes");
}

// ------------------------------------------------------------------------
// HDF5 layout of the learned state
// ------------------------------------------------------------------------

void WriteLearnedState(HDF5Writer& w, std::string const& p, PassRestartState const& s)
{
    using state_hdf5::WriteMatrix;
    using state_hdf5::WriteVector;

    std::vector<size_t> const scoreKeys = SortedKeys(s.adaptive.scoreByCellID);
    std::vector<double> scoreValues;
    scoreValues.reserve(scoreKeys.size());
    for (size_t key : scoreKeys)
        scoreValues.push_back(s.adaptive.scoreByCellID.at(key));
    WriteVector(w, p + "/adaptive/score_cell_ids", scoreKeys);
    WriteVector(w, p + "/adaptive/score_values", scoreValues);
    WriteVector(w, p + "/adaptive/observer_deficit", s.adaptive.observerDeficitByIndex);
    WriteVector(w, p + "/adaptive/cumulative_observer_energy", s.adaptive.cumulativeObserverEnergy);
    WriteVector(w, p + "/adaptive/cumulative_observer_energy_weight_sq", s.adaptive.cumulativeObserverEnergyWeightSq);
    WriteVector(w, p + "/adaptive/cumulative_observer_polarization_weight_sq", s.adaptive.cumulativeObserverPolarizationWeightSq);
    WriteVector(w, p + "/adaptive/cumulative_observer_stokes_q", s.adaptive.cumulativeObserverStokesQ);
    WriteVector(w, p + "/adaptive/cumulative_observer_stokes_u", s.adaptive.cumulativeObserverStokesU);
    WriteVector(w, p + "/adaptive/cumulative_observer_sum_kw2q", s.adaptive.cumulativeObserverSumKW2Q);
    WriteVector(w, p + "/adaptive/cumulative_observer_sum_kw2qq", s.adaptive.cumulativeObserverSumKW2QQ);
    WriteVector(w, p + "/adaptive/cumulative_observer_sum_kw2u", s.adaptive.cumulativeObserverSumKW2U);
    WriteVector(w, p + "/adaptive/cumulative_observer_sum_kw2uu", s.adaptive.cumulativeObserverSumKW2UU);
    WriteVector(w, p + "/adaptive/cumulative_observer_crossings", s.adaptive.cumulativeObserverCrossings);
    w.WriteElement(p + "/adaptive/observer_budget_multiplier", s.adaptive.observerBudgetMultiplier);
    w.WriteElement(p + "/adaptive/measured_lb_count", s.adaptive.adaptiveMeasuredLBCount);

    AdaptiveGroupHistory const& h = s.groupHistory;
    w.WriteElement(p + "/group_history/initialized", h.initialized ? 1 : 0);
    w.WriteElement(p + "/group_history/observer_count", h.observerCount);
    w.WriteElement(p + "/group_history/group_count", h.groupCount);
    w.WriteElement(p + "/group_history/update_count", h.updateCount);
    w.WriteElement(p + "/group_history/integrated_update_count", h.integratedUpdateCount);
    WriteMatrix(w, p + "/group_history/ema_priority", h.emaPriority);
    WriteMatrix(w, p + "/group_history/ema_deficit", h.emaDeficit);
    WriteMatrix(w, p + "/group_history/cumulative_energy", h.cumulativeEnergy);
    WriteMatrix(w, p + "/group_history/cumulative_weight_sq", h.cumulativeWeightSq);
    WriteMatrix(w, p + "/group_history/cumulative_stokes_q", h.cumulativeStokesQ);
    WriteMatrix(w, p + "/group_history/cumulative_stokes_u", h.cumulativeStokesU);
    WriteMatrix(w, p + "/group_history/cumulative_sum_kw2q", h.cumulativeSumKW2Q);
    WriteMatrix(w, p + "/group_history/cumulative_sum_kw2qq", h.cumulativeSumKW2QQ);
    WriteMatrix(w, p + "/group_history/cumulative_sum_kw2u", h.cumulativeSumKW2U);
    WriteMatrix(w, p + "/group_history/cumulative_sum_kw2uu", h.cumulativeSumKW2UU);
    WriteMatrix(w, p + "/group_history/cumulative_crossings", h.cumulativeCrossings);

    std::vector<size_t> const groupKeys = SortedKeys(s.groupSourceState.scoreByCellGroup);
    std::vector<size_t> groupLengths;
    std::vector<double> groupValues;
    groupLengths.reserve(groupKeys.size());
    for (size_t key : groupKeys) {
        std::vector<double> const& row = s.groupSourceState.scoreByCellGroup.at(key);
        groupLengths.push_back(row.size());
        groupValues.insert(groupValues.end(), row.begin(), row.end());
    }
    WriteVector(w, p + "/group_source/score_cell_ids", groupKeys);
    WriteVector(w, p + "/group_source/score_lengths", groupLengths);
    WriteVector(w, p + "/group_source/score_values", groupValues);
    std::vector<size_t> const cellKeys = SortedKeys(s.groupSourceState.cellScoreFromGroups);
    std::vector<double> cellValues;
    cellValues.reserve(cellKeys.size());
    for (size_t key : cellKeys)
        cellValues.push_back(s.groupSourceState.cellScoreFromGroups.at(key));
    WriteVector(w, p + "/group_source/cell_score_ids", cellKeys);
    WriteVector(w, p + "/group_source/cell_score_values", cellValues);

    IMCGroupSamplingDiagnostics const& d = s.finalGroupSamplingDiag;
    std::string const ds = p + "/group_sampling_diagnostics";
    w.WriteElement(ds + "/total_sampled", d.totalSampled);
    w.WriteElement(ds + "/cells_with_group_scores", d.cellsWithGroupScores);
    w.WriteElement(ds + "/weight_correction_min", d.weightCorrectionMin);
    w.WriteElement(ds + "/weight_correction_max", d.weightCorrectionMax);
    w.WriteElement(ds + "/weight_correction_sum", d.weightCorrectionSum);
    w.WriteElement(ds + "/weight_correction_count", d.weightCorrectionCount);
    w.WriteElement(ds + "/weight_correction_capped", d.weightCorrectionCapped);
    w.WriteElement(ds + "/weight_correction_fallback", d.weightCorrectionFallback);
    w.WriteElement(ds + "/invalid_pdf_fallback", d.invalidPdfFallback);
    w.WriteElement(ds + "/invalid_pdf_fallback_packets", d.invalidPdfFallbackPackets);
    w.WriteElement(ds + "/sampled_energy", d.sampledEnergy);
    w.WriteElement(ds + "/capped_energy", d.cappedEnergy);
    w.WriteElement(ds + "/capped_energy_fraction", d.cappedEnergyFraction);
    w.WriteElement(ds + "/estimator_potentially_biased", d.estimatorPotentiallyBiased ? 1 : 0);

    AdaptiveGroupSourceUpdateSummary const& g = s.finalGroupSourceSummary;
    std::string const gs = p + "/group_source_summary";
    w.WriteElement(gs + "/fallback_to_integrated_path", g.fallbackToIntegratedPath ? 1 : 0);
    w.WriteElement(gs + "/fallback_reason", g.fallbackReason);
    w.WriteElement(gs + "/local_stats_input", g.localStatsInput);
    w.WriteElement(gs + "/local_stats_after_prune", g.localStatsAfterPrune);
    w.WriteElement(gs + "/local_stats_dropped", g.localStatsDropped);
    w.WriteElement(gs + "/max_local_source_group_stats", g.maxLocalSourceGroupStats);
    w.WriteElement(gs + "/max_received_shard_stats", g.maxReceivedShardStats);
    w.WriteElement(gs + "/mpi_stats_exchanged", g.mpiStatsExchanged);
    w.WriteElement(gs + "/max_packed_bytes", g.maxPackedBytes);
    w.WriteElement(gs + "/passed_stats", g.passedStats);
    w.WriteElement(gs + "/score_delta_cells", g.scoreDeltaCells);
    w.WriteElement(gs + "/score_map_cells", g.scoreMapCells);

    w.WriteElement(p + "/group_fallback_to_integrated", s.groupFallbackToIntegrated ? 1 : 0);
    w.WriteElement(p + "/group_fallback_reason", s.groupFallbackReason);
    w.WriteElement(p + "/last_escaping_luminosity", s.lastEscapingLuminosity);
    w.WriteElement(p + "/completed_final_generations", s.completedFinalGenerations);
}

void ReadLearnedState(HDF5Reader const& r, std::string const& p, PassRestartState& s)
{
    using state_hdf5::ReadMatrix;
    using state_hdf5::ReadScalar;
    using state_hdf5::ReadVector;

    std::vector<size_t> const scoreKeys = ReadVector<size_t>(r, p + "/adaptive/score_cell_ids");
    std::vector<double> const scoreValues =
        ReadVector<double>(r, p + "/adaptive/score_values", scoreKeys.size());
    if (scoreValues.size() != scoreKeys.size())
        throw UniversalError("Restart learned scores have mismatched ids and values at " + p);
    s.adaptive.scoreByCellID.clear();
    s.adaptive.scoreByCellID.reserve(scoreKeys.size());
    for (size_t i = 0; i < scoreKeys.size(); ++i)
        s.adaptive.scoreByCellID.emplace(scoreKeys[i], scoreValues[i]);
    s.adaptive.observerDeficitByIndex = ReadVector<double>(r, p + "/adaptive/observer_deficit");
    s.adaptive.cumulativeObserverEnergy = ReadVector<double>(r, p + "/adaptive/cumulative_observer_energy");
    s.adaptive.cumulativeObserverEnergyWeightSq = ReadVector<double>(r, p + "/adaptive/cumulative_observer_energy_weight_sq");
    s.adaptive.cumulativeObserverPolarizationWeightSq = ReadVector<double>(r, p + "/adaptive/cumulative_observer_polarization_weight_sq");
    s.adaptive.cumulativeObserverStokesQ = ReadVector<double>(r, p + "/adaptive/cumulative_observer_stokes_q");
    s.adaptive.cumulativeObserverStokesU = ReadVector<double>(r, p + "/adaptive/cumulative_observer_stokes_u");
    s.adaptive.cumulativeObserverSumKW2Q = ReadVector<double>(r, p + "/adaptive/cumulative_observer_sum_kw2q");
    s.adaptive.cumulativeObserverSumKW2QQ = ReadVector<double>(r, p + "/adaptive/cumulative_observer_sum_kw2qq");
    s.adaptive.cumulativeObserverSumKW2U = ReadVector<double>(r, p + "/adaptive/cumulative_observer_sum_kw2u");
    s.adaptive.cumulativeObserverSumKW2UU = ReadVector<double>(r, p + "/adaptive/cumulative_observer_sum_kw2uu");
    s.adaptive.cumulativeObserverCrossings = ReadVector<unsigned long long>(r, p + "/adaptive/cumulative_observer_crossings");
    s.adaptive.observerBudgetMultiplier = ReadScalar<double>(r, p + "/adaptive/observer_budget_multiplier");
    s.adaptive.adaptiveMeasuredLBCount = ReadScalar<size_t>(r, p + "/adaptive/measured_lb_count");

    AdaptiveGroupHistory& h = s.groupHistory;
    h.initialized = ReadScalar<int>(r, p + "/group_history/initialized") != 0;
    h.observerCount = ReadScalar<size_t>(r, p + "/group_history/observer_count");
    h.groupCount = ReadScalar<size_t>(r, p + "/group_history/group_count");
    h.updateCount = ReadScalar<size_t>(r, p + "/group_history/update_count");
    h.integratedUpdateCount = ReadScalar<size_t>(r, p + "/group_history/integrated_update_count");
    h.emaPriority = ReadMatrix<double>(r, p + "/group_history/ema_priority");
    h.emaDeficit = ReadMatrix<double>(r, p + "/group_history/ema_deficit");
    h.cumulativeEnergy = ReadMatrix<double>(r, p + "/group_history/cumulative_energy");
    h.cumulativeWeightSq = ReadMatrix<double>(r, p + "/group_history/cumulative_weight_sq");
    h.cumulativeStokesQ = ReadMatrix<double>(r, p + "/group_history/cumulative_stokes_q");
    h.cumulativeStokesU = ReadMatrix<double>(r, p + "/group_history/cumulative_stokes_u");
    h.cumulativeSumKW2Q = ReadMatrix<double>(r, p + "/group_history/cumulative_sum_kw2q");
    h.cumulativeSumKW2QQ = ReadMatrix<double>(r, p + "/group_history/cumulative_sum_kw2qq");
    h.cumulativeSumKW2U = ReadMatrix<double>(r, p + "/group_history/cumulative_sum_kw2u");
    h.cumulativeSumKW2UU = ReadMatrix<double>(r, p + "/group_history/cumulative_sum_kw2uu");
    h.cumulativeCrossings = ReadMatrix<size_t>(r, p + "/group_history/cumulative_crossings");

    std::vector<size_t> const groupKeys = ReadVector<size_t>(r, p + "/group_source/score_cell_ids");
    std::vector<size_t> const groupLengths =
        ReadVector<size_t>(r, p + "/group_source/score_lengths", groupKeys.size());
    std::vector<double> const groupValues = ReadVector<double>(r, p + "/group_source/score_values");
    if (groupLengths.size() != groupKeys.size())
        throw UniversalError("Restart group scores have mismatched ids and lengths at " + p);
    s.groupSourceState.scoreByCellGroup.clear();
    s.groupSourceState.scoreByCellGroup.reserve(groupKeys.size());
    size_t offset = 0;
    for (size_t i = 0; i < groupKeys.size(); ++i) {
        if (offset + groupLengths[i] > groupValues.size())
            throw UniversalError("Restart group scores are truncated at " + p);
        s.groupSourceState.scoreByCellGroup.emplace(
            groupKeys[i],
            std::vector<double>(groupValues.begin() + static_cast<std::ptrdiff_t>(offset),
                                groupValues.begin() + static_cast<std::ptrdiff_t>(offset + groupLengths[i])));
        offset += groupLengths[i];
    }
    if (offset != groupValues.size())
        throw UniversalError("Restart group scores have trailing values at " + p);
    std::vector<size_t> const cellKeys = ReadVector<size_t>(r, p + "/group_source/cell_score_ids");
    std::vector<double> const cellValues =
        ReadVector<double>(r, p + "/group_source/cell_score_values", cellKeys.size());
    if (cellValues.size() != cellKeys.size())
        throw UniversalError("Restart group cell scores have mismatched ids and values at " + p);
    s.groupSourceState.cellScoreFromGroups.clear();
    s.groupSourceState.cellScoreFromGroups.reserve(cellKeys.size());
    for (size_t i = 0; i < cellKeys.size(); ++i)
        s.groupSourceState.cellScoreFromGroups.emplace(cellKeys[i], cellValues[i]);

    IMCGroupSamplingDiagnostics& d = s.finalGroupSamplingDiag;
    std::string const ds = p + "/group_sampling_diagnostics";
    d.totalSampled = ReadScalar<size_t>(r, ds + "/total_sampled");
    d.cellsWithGroupScores = ReadScalar<size_t>(r, ds + "/cells_with_group_scores");
    d.weightCorrectionMin = ReadScalar<double>(r, ds + "/weight_correction_min");
    d.weightCorrectionMax = ReadScalar<double>(r, ds + "/weight_correction_max");
    d.weightCorrectionSum = ReadScalar<double>(r, ds + "/weight_correction_sum");
    d.weightCorrectionCount = ReadScalar<size_t>(r, ds + "/weight_correction_count");
    d.weightCorrectionCapped = ReadScalar<size_t>(r, ds + "/weight_correction_capped");
    d.weightCorrectionFallback = ReadScalar<size_t>(r, ds + "/weight_correction_fallback");
    d.invalidPdfFallback = ReadScalar<size_t>(r, ds + "/invalid_pdf_fallback");
    d.invalidPdfFallbackPackets = ReadScalar<size_t>(r, ds + "/invalid_pdf_fallback_packets");
    d.sampledEnergy = ReadScalar<double>(r, ds + "/sampled_energy");
    d.cappedEnergy = ReadScalar<double>(r, ds + "/capped_energy");
    d.cappedEnergyFraction = ReadScalar<double>(r, ds + "/capped_energy_fraction");
    d.estimatorPotentiallyBiased = ReadScalar<int>(r, ds + "/estimator_potentially_biased") != 0;

    AdaptiveGroupSourceUpdateSummary& g = s.finalGroupSourceSummary;
    std::string const gs = p + "/group_source_summary";
    g.fallbackToIntegratedPath = ReadScalar<int>(r, gs + "/fallback_to_integrated_path") != 0;
    g.fallbackReason = ReadScalar<std::string>(r, gs + "/fallback_reason");
    g.localStatsInput = ReadScalar<unsigned long long>(r, gs + "/local_stats_input");
    g.localStatsAfterPrune = ReadScalar<unsigned long long>(r, gs + "/local_stats_after_prune");
    g.localStatsDropped = ReadScalar<unsigned long long>(r, gs + "/local_stats_dropped");
    g.maxLocalSourceGroupStats = ReadScalar<unsigned long long>(r, gs + "/max_local_source_group_stats");
    g.maxReceivedShardStats = ReadScalar<unsigned long long>(r, gs + "/max_received_shard_stats");
    g.mpiStatsExchanged = ReadScalar<unsigned long long>(r, gs + "/mpi_stats_exchanged");
    g.maxPackedBytes = ReadScalar<unsigned long long>(r, gs + "/max_packed_bytes");
    g.passedStats = ReadScalar<size_t>(r, gs + "/passed_stats");
    g.scoreDeltaCells = ReadScalar<size_t>(r, gs + "/score_delta_cells");
    g.scoreMapCells = ReadScalar<size_t>(r, gs + "/score_map_cells");

    s.groupFallbackToIntegrated = ReadScalar<int>(r, p + "/group_fallback_to_integrated") != 0;
    s.groupFallbackReason = ReadScalar<std::string>(r, p + "/group_fallback_reason");
    s.lastEscapingLuminosity = ReadScalar<double>(r, p + "/last_escaping_luminosity");
    s.completedFinalGenerations = ReadScalar<size_t>(r, p + "/completed_final_generations");
}

// Shape checks of the learned state against the run, so a damaged or
// mismatched file fails here instead of indexing past an array later.
void ValidateLearnedState(PassRestartState const& s, size_t observers, size_t groups,
                          std::string const& group)
{
    auto fail = [&](std::string const& what, size_t stored, size_t expected) {
        UniversalError eo("Restart learned state of " + group + " does not match this run: " + what);
        eo.addEntry("stored", static_cast<double>(stored));
        eo.addEntry("expected", static_cast<double>(expected));
        throw eo;
    };
    auto checkObserverVector = [&](auto const& values, char const* name) {
        if (!values.empty() && values.size() != observers)
            fail(std::string(name) + " length", values.size(), observers);
    };
    AdaptiveSourceState const& a = s.adaptive;
    checkObserverVector(a.observerDeficitByIndex, "observer_deficit");
    checkObserverVector(a.cumulativeObserverEnergy, "cumulative_observer_energy");
    checkObserverVector(a.cumulativeObserverEnergyWeightSq, "cumulative_observer_energy_weight_sq");
    checkObserverVector(a.cumulativeObserverPolarizationWeightSq, "cumulative_observer_polarization_weight_sq");
    checkObserverVector(a.cumulativeObserverStokesQ, "cumulative_observer_stokes_q");
    checkObserverVector(a.cumulativeObserverStokesU, "cumulative_observer_stokes_u");
    checkObserverVector(a.cumulativeObserverSumKW2Q, "cumulative_observer_sum_kw2q");
    checkObserverVector(a.cumulativeObserverSumKW2QQ, "cumulative_observer_sum_kw2qq");
    checkObserverVector(a.cumulativeObserverSumKW2U, "cumulative_observer_sum_kw2u");
    checkObserverVector(a.cumulativeObserverSumKW2UU, "cumulative_observer_sum_kw2uu");
    checkObserverVector(a.cumulativeObserverCrossings, "cumulative_observer_crossings");

    AdaptiveGroupHistory const& h = s.groupHistory;
    auto checkHistoryMatrix = [&](auto const& matrix, char const* name) {
        if (!h.initialized) {
            if (!matrix.empty())
                fail(std::string("group_history/") + name + " rows (history not initialized)", matrix.size(), 0);
            return;
        }
        if (matrix.size() != h.observerCount)
            fail(std::string("group_history/") + name + " rows", matrix.size(), h.observerCount);
        for (auto const& row : matrix)
            if (row.size() != h.groupCount)
                fail(std::string("group_history/") + name + " columns", row.size(), h.groupCount);
    };
    if (h.initialized) {
        if (h.observerCount != observers)
            fail("group_history/observer_count", h.observerCount, observers);
        if (h.groupCount != groups)
            fail("group_history/group_count", h.groupCount, groups);
    }
    checkHistoryMatrix(h.emaPriority, "ema_priority");
    checkHistoryMatrix(h.emaDeficit, "ema_deficit");
    checkHistoryMatrix(h.cumulativeEnergy, "cumulative_energy");
    checkHistoryMatrix(h.cumulativeWeightSq, "cumulative_weight_sq");
    checkHistoryMatrix(h.cumulativeStokesQ, "cumulative_stokes_q");
    checkHistoryMatrix(h.cumulativeStokesU, "cumulative_stokes_u");
    checkHistoryMatrix(h.cumulativeSumKW2Q, "cumulative_sum_kw2q");
    checkHistoryMatrix(h.cumulativeSumKW2QQ, "cumulative_sum_kw2qq");
    checkHistoryMatrix(h.cumulativeSumKW2U, "cumulative_sum_kw2u");
    checkHistoryMatrix(h.cumulativeSumKW2UU, "cumulative_sum_kw2uu");
    checkHistoryMatrix(h.cumulativeCrossings, "cumulative_crossings");
    for (auto const& kv : s.groupSourceState.scoreByCellGroup)
        if (kv.second.size() != groups)
            fail("group_source/score_values per cell", kv.second.size(), groups);
}

// Settings that change what a final generation estimates. Everything else
// (generation count, packet budgets, exploration fractions, adaptive targets,
// load balancing, communication, output) only changes how the packets are
// allocated, which leaves every generation's estimate unbiased.
std::vector<std::string> const& MustMatchOptions()
{
    static std::vector<std::string> const names = {
        "input.snapshot",
        "input.multigroup-opacity-directory",
        "input.grey-opacity-directory",
        "input.eos-directory",
        "observer.center-x",
        "observer.center-y",
        "observer.center-z",
        "observer.radius",
        "observer.count",
        "transport.source-dt",
        "transport.duration",
        "transport.ddmc",
        "transport.random-walk",
        "transport.ddmc-min-cell-optical-depth",
        "transport.weight-cutoff-fraction",
        "transport.ddmc-moving-interface-correction",
        "transport.ddmc-advection",
        "transport.ddmc-max-cell-advection-peclet",
        "transport.ddmc-compression-max-dynamical-times",
        "transport.use-cell-velocities",
        // The restored per-group window state and the random streams.
        "transport.split-per-group",
        "transport.split-group-scale",
        "transport.split-group-floor",
        "transport.split-importance-floor",
        "transport.seed-offset",
        "transport.compton.enabled",
        "transport.compton.matrix-samples",
        "transport.compton.angle-dependent",
        "polarization.enabled",
        "polarization.manual-scatterings-after-acceleration",
        "polarization.depolarization-scatterings",
        "polarization.accelerated-closure",
        "flux-source.enabled",
        "flux-source.thermalization-tau",
        "flux-source.construction-rays",
        "flux-source.ddmc-face-optical-depth",
        "flux-source.surface-mode",
        "flux-source.remove-enclosed-outside",
        "flux-source.smoothing-floor",
        "flux-source.smoothing-photosphere-cap",
        "flux-source.mapping-neighbours",
        "flux-source.mg-min-group-planck-fraction",
        "flux-source.spectrum-temperature",
        "flux-source.face-flux",
        "flux-source.boundary-mode",
        "volume-emission.enabled",
        "volume-emission.cutoff-fraction",
        "volume-emission.gate-groups",
        "volume-emission.cooling-limit",
        "volume-emission.cooling-limit-cfl",
        "volume-emission.cooling-limit-dt",
        "volume-emission.cooling-limit-mode",
        "volume-emission.cooling-limit-time-mode",
        "volume-emission.cooling-limit-bh-mass",
        "volume-emission.cooling-limit-source-cfl",
        "volume-emission.cooling-limit-per-pass",
        "opacity-scaling.mode",
        "input.missing-radiation",
        "opacity-scaling.alpha-min",
        "opacity-scaling.alpha-max",
        "temperature-relaxation.iterations",
        "temperature-relaxation.packets-per-iteration",
        "temperature-relaxation.damping",
        "temperature-relaxation.min-crossings",
        "temperature-relaxation.max-step-factor",
        "temperature-relaxation.max-lte-ratio",
        "temperature-relaxation.transport-time",
        "temperature-relaxation.cer-flux",
        "temperature-relaxation.min-cumulative-confidence",
        "temperature-relaxation.shock-packet-fraction",
        // The learned state's structure depends on these.
        "adaptive.source.enabled",
        "adaptive.group.quality",
        "adaptive.group.source-cells",
        "adaptive.group.frequency-sampling",
    };
    return names;
}

// Must-match options added after earlier results were written, with the
// value that reproduces those results. A file without the option can be
// continued only by a run that uses that value.
// Matches PostProcessCommandLine.cpp::FormatDouble (std::setprecision(17)) so
// IEEE-754 decimals such as 0.3 ("0.29999999999999999") compare equal on
// legacy Schema-2/3 restarts.
std::string FormatLegacyDouble(double value)
{
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

std::unordered_map<std::string, std::string> const& LegacyOptionValues()
{
    static std::unordered_map<std::string, std::string> const values = {
        {"flux-source.smoothing-photosphere-cap", "false"},
        {"flux-source.mapping-neighbours", "0"},
        {"flux-source.mg-min-group-planck-fraction", FormatLegacyDouble(0.0)},
        {"flux-source.boundary-mode", "legacy-clipped"},
        {"volume-emission.cooling-limit-mode", "temperature"},
        {"volume-emission.cooling-limit-time-mode", "global-courant"},
        {"volume-emission.cooling-limit-bh-mass", FormatLegacyDouble(0.0)},
        {"volume-emission.cooling-limit-source-cfl", FormatLegacyDouble(0.3)},
        {"volume-emission.cooling-limit-per-pass", "false"},
        {"transport.weight-cutoff-fraction", FormatLegacyDouble(0.001)},
        {"input.missing-radiation", "auto"},
        {"transport.split-per-group", "false"},
        {"transport.split-group-scale", FormatLegacyDouble(1.0)},
        {"transport.split-group-floor", FormatLegacyDouble(0.001)},
        {"transport.split-importance-floor", FormatLegacyDouble(0.0)},
        {"transport.seed-offset", "0"},
        {"temperature-relaxation.iterations", "0"},
        {"temperature-relaxation.packets-per-iteration", "0"},
        {"temperature-relaxation.damping", FormatLegacyDouble(0.5)},
        {"temperature-relaxation.min-crossings", FormatLegacyDouble(10.0)},
        {"temperature-relaxation.max-step-factor", FormatLegacyDouble(2.0)},
        {"temperature-relaxation.max-lte-ratio", FormatLegacyDouble(3.0)},
        {"temperature-relaxation.transport-time", FormatLegacyDouble(0.0)},
        {"temperature-relaxation.cer-flux", "fld"},
        {"temperature-relaxation.min-cumulative-confidence", FormatLegacyDouble(0.5)},
        {"temperature-relaxation.shock-packet-fraction", FormatLegacyDouble(0.25)},
    };
    return values;
}

std::string ConfigDatasetPath(std::string name)
{
    for (char& c : name)
        if (c == '.')
            c = '/';
    return "/config/" + name;
}

bool RelativelyEqual(double a, double b, double tolerance)
{
    double const scale = std::max(std::abs(a), std::abs(b));
    return std::abs(a - b) <= tolerance * scale;
}

uint64_t SplitMix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void OpenRestartReader(HDF5Reader& reader, std::string const& path)
{
    reader.Load(path);
    if (reader.GetFileId() < 0)
        throw UniversalError("Failed to open HDF5 restart file: " + path);
}

} // namespace

std::string RestartPassGroup(RestartPass pass)
{
    return pass == RestartPass::Forward ? "/passes/forward" : "/passes/grey";
}

void CheckRestartCompatibility(
    std::string const& path,
    PostProcessIMC::PostProcessConfig const& effectiveConfig,
    double snapshotTime,
    int snapshotCycle,
    int rank)
{
    RunOnRankZero(rank, [&]() {
        HDF5Reader reader;
        OpenRestartReader(reader, path);
        if (!reader.Exists("/restart/schema_version"))
            throw UniversalError(
                "Restart file " + path + " has no restart state (written before restarts were supported, "
                "or not a post-process result); it cannot be continued");
        int const schema = state_hdf5::ReadScalar<int>(reader, "/restart/schema_version");
        if (schema < kOldestReadableRestartSchema || schema > kRestartSchemaVersion) {
            UniversalError eo("Restart file " + path + " has an unsupported restart schema; "
                              "files written before schema 2 lack the DDMC compression clock and work "
                              "and the split-aware polarization statistics, so they cannot be continued: "
                              "start a fresh run");
            eo.addEntry("schema", schema);
            eo.addEntry("supported", kRestartSchemaVersion);
            throw eo;
        }
        if (schema < 3 && (effectiveConfig.transport.splitPerGroup || effectiveConfig.transport.seedOffset != 0)) {
            // Schema 2 has no weight-split state and only the default seeds.
            UniversalError eo("Restart file " + path + " (schema 2) can only be continued with "
                              "transport.split-per-group false and transport.seed-offset 0");
            eo.addEntry("schema", schema);
            throw eo;
        }

        std::unordered_map<std::string, std::string> current;
        for (auto const& entry : PostProcessIMC::EffectiveConfigEntries(effectiveConfig))
            current.emplace(entry.first, entry.second);

        std::ostringstream differences;
        size_t count = 0;
        for (std::string const& name : MustMatchOptions()) {
            auto const it = current.find(name);
            if (it == current.end())
                throw UniversalError("Restart compatibility list names unknown option " + name);
            std::string const dataset = ConfigDatasetPath(name);
            if (!reader.Exists(dataset)) {
                auto const legacy = LegacyOptionValues().find(name);
                if (legacy != LegacyOptionValues().end() && legacy->second == it->second)
                    continue;
                differences << "\n  " << name << ": missing from the restart file";
                if (legacy != LegacyOptionValues().end())
                    differences << " (written before the option existed; only '"
                                << legacy->second << "' reproduces it)";
                ++count;
                continue;
            }
            std::string stored;
            reader.ReadElement(dataset, stored);
            if (stored != it->second) {
                differences << "\n  " << name << ": file '" << stored
                            << "' vs run '" << it->second << "'";
                ++count;
            }
        }

        double const storedTime = state_hdf5::ReadScalar<double>(reader, "/metadata/snapshot_time");
        int const storedCycle = state_hdf5::ReadScalar<int>(reader, "/metadata/snapshot_cycle");
        if (!RelativelyEqual(storedTime, snapshotTime, 1e-12)) {
            differences << "\n  snapshot time: file " << storedTime << " vs run " << snapshotTime;
            ++count;
        }
        if (storedCycle != snapshotCycle) {
            differences << "\n  snapshot cycle: file " << storedCycle << " vs run " << snapshotCycle;
            ++count;
        }
#ifdef MONTECARLO_POLARIZATION
        int const buildPolarization = 1;
#else
        int const buildPolarization = 0;
#endif
#ifdef RICH_IMC_DDMC_ENABLED
        int const buildDdmc = 1;
#else
        int const buildDdmc = 0;
#endif
        int const storedPolarization = state_hdf5::ReadScalar<int>(reader, "/metadata/build/polarization");
        int const storedDdmc = state_hdf5::ReadScalar<int>(reader, "/metadata/build/ddmc");
        int const storedGroups = state_hdf5::ReadScalar<int>(reader, "/metadata/build/energy_groups");
        if (storedPolarization != buildPolarization) {
            differences << "\n  build MONTECARLO_POLARIZATION: file " << storedPolarization
                        << " vs run " << buildPolarization;
            ++count;
        }
        if (storedDdmc != buildDdmc) {
            differences << "\n  build DDMC: file " << storedDdmc << " vs run " << buildDdmc;
            ++count;
        }
        if (storedGroups != ENERGY_GROUPS_NUM) {
            differences << "\n  build ENERGY_GROUPS_NUM: file " << storedGroups
                        << " vs run " << ENERGY_GROUPS_NUM;
            ++count;
        }

        if (count > 0)
            throw UniversalError(
                "Cannot continue " + path + ": " + std::to_string(count) +
                " setting(s) that change the estimate differ from the file:" + differences.str());
    });
}

void CheckRestartSourceSurface(
    std::string const& path, PostprocessRuntime const& runtime, int rank)
{
    // Recomputed from the snapshot, so they agree up to the summation order
    // of the domain decomposition. A changed snapshot, opacity table or
    // surface setting moves them by far more.
    double const tolerance = 1e-6;
    // Files written before kFldQuadratureVersion 2 sampled the FLD field with
    // a decomposition-dependent cell lookup (~1e-3 between MPI sizes on
    // snap_320), so their FLD luminosity is compared at 1e-2. The FLD
    // luminosity is a comparison only; it does not enter the Monte Carlo.
    double const legacyFldTolerance = 1e-2;
    RunOnRankZero(rank, [&]() {
        HDF5Reader reader;
        OpenRestartReader(reader, path);
        bool const hasRaw = reader.Exists("/comparison/source_surface/raw_luminosity");
        double const storedSource = hasRaw
            ? state_hdf5::ReadScalar<double>(reader, "/comparison/source_surface/raw_luminosity")
            : state_hdf5::ReadScalar<double>(reader, "/comparison/source_surface/injected_luminosity");
        double const storedFld = state_hdf5::ReadScalar<double>(
            reader, "/comparison/fld_total_luminosity");
        int const storedFldQuadrature = reader.Exists("/comparison/fld_quadrature_version")
            ? state_hdf5::ReadScalar<int>(reader, "/comparison/fld_quadrature_version")
            : 1;
        double const fldTolerance =
            storedFldQuadrature >= kFldQuadratureVersion ? tolerance : legacyFldTolerance;
        if (storedFldQuadrature < kFldQuadratureVersion)
            std::cout << "Restart: " << path << " predates the decomposition-independent FLD "
                      << "quadrature; FLD luminosity checked at relative tolerance "
                      << fldTolerance << " (file " << storedFld << ", run "
                      << runtime.totalFldLuminosity << " erg/s)" << std::endl;
        double const currentSource = (runtime.fluxSourceRawLuminosity > 0.0 || !runtime.fluxSourceEnabled)
            ? runtime.fluxSourceRawLuminosity
            : runtime.fluxSourceInjectedLuminosity;
        std::ostringstream differences;
        if (!RelativelyEqual(storedSource, currentSource, tolerance))
            differences << "\n  source-surface raw luminosity: file " << storedSource
                        << " vs run " << currentSource
                        << " erg/s (relative tolerance " << tolerance << ")";
        if (!RelativelyEqual(storedFld, runtime.totalFldLuminosity, fldTolerance))
            differences << "\n  FLD total luminosity: file " << storedFld
                        << " vs run " << runtime.totalFldLuminosity
                        << " erg/s (relative tolerance " << fldTolerance << ")";
        if (!differences.str().empty())
            throw UniversalError(
                "Cannot continue " + path + ": the recomputed source differs from the file:" +
                differences.str());
    });
}

namespace {

// Rank 0: reads and validates learned_state/weight_split.
void ReadWeightSplitRestartState(HDF5Reader const& reader, std::string const& p, size_t groups,
                                 WeightSplitRestartState& split)
{
    split = WeightSplitRestartState{};
    auto flag = [&](std::string const& name) {
        int const value = state_hdf5::ReadScalar<int>(reader, p + "/" + name);
        if (value != 0 && value != 1)
            throw UniversalError("Restart weight-split state at " + p + " has a non-boolean " + name);
        return value == 1;
    };
    if (!flag("present"))
        throw UniversalError("Restart weight-split state at " + p + " is malformed (present != 1)");
    split.present = true;
    split.accumulated = flag("accumulated");
    split.groupBoundaries = state_hdf5::ReadVector<double>(reader, p + "/group_boundaries");
    if (split.groupBoundaries.size() != groups + 1)
        throw UniversalError("Restart weight-split state at " + p + " has the wrong number of group boundaries");
    // NaN would slip through the tolerance comparison with the run's boundaries.
    // Strictly increasing leaves +inf possible only as the last (open) boundary.
    for (size_t k = 0; k < split.groupBoundaries.size(); ++k) {
        double const b = split.groupBoundaries[k];
        if (std::isnan(b) || !(b >= 0.0) || (k > 0 && !(b > split.groupBoundaries[k - 1])))
            throw UniversalError("Restart weight-split state at " + p +
                                 " has NaN, negative or non-increasing group boundaries");
    }
    size_t const count = state_hdf5::ReadScalar<size_t>(reader, p + "/count");
    split.cellIDs = state_hdf5::ReadVector<size_t>(reader, p + "/cell_ids", count);
    split.escaped = state_hdf5::ReadVector<double>(reader, p + "/escaped", count);
    split.emitted = state_hdf5::ReadVector<double>(reader, p + "/emitted", count);
    split.spectrum = state_hdf5::ReadVector<double>(reader, p + "/spectrum");
    split.spectrumValid = flag("spectrum_valid");
    split.spectrumGeneration = state_hdf5::ReadScalar<long>(reader, p + "/spectrum_generation");
    if (split.cellIDs.size() != count || split.escaped.size() != count || split.emitted.size() != count)
        throw UniversalError("Restart weight-split state at " + p + " is truncated");
    for (size_t k = 0; k < count; ++k)
        if (!(split.escaped[k] >= 0.0) || !std::isfinite(split.escaped[k]) ||
            !(split.emitted[k] >= 0.0) || !std::isfinite(split.emitted[k]))
            throw UniversalError("Restart weight-split state at " + p + " has negative or non-finite energies");
    if (!split.accumulated)
        for (size_t k = 0; k < count; ++k)
            if (split.escaped[k] > 0.0 || split.emitted[k] > 0.0)
                throw UniversalError("Restart weight-split state at " + p +
                                     " has accumulated energies but is marked not accumulated");
    std::vector<size_t> sorted = split.cellIDs;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw UniversalError("Restart weight-split state at " + p + " lists a cell twice");
    if (split.spectrumValid) {
        double total = 0.0;
        for (double const e : split.spectrum) {
            if (!(e >= 0.0) || !std::isfinite(e))
                throw UniversalError("Restart weight-split spectrum at " + p + " is negative or non-finite");
            total += e;
        }
        if (split.spectrum.size() != groups || !(total > 0.0) || !std::isfinite(total))
            throw UniversalError("Restart weight-split spectrum at " + p + " is marked valid but is not");
        if (split.spectrumGeneration < 0)
            throw UniversalError("Restart weight-split spectrum at " + p + " has no producing generation");
    } else if (!split.spectrum.empty() || split.spectrumGeneration != -1) {
        throw UniversalError("Restart weight-split spectrum at " + p + " is marked invalid but has contents");
    }
}

PassRestartState LoadPassRestartState(
    std::string const& path, RestartPass pass,
    size_t observerCount, size_t groupCount, int rank)
{
    PassRestartState state;
    Serializer bytes;
    int ranks = 1;
#ifdef RICH_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // Rank 0: the buffer of every other rank (index r - 1).
    std::vector<Serializer> otherShards;
#endif
    std::string const group = RestartPassGroup(pass);
    RunOnRankZero(rank, [&]() {
        HDF5Reader reader;
        OpenRestartReader(reader, path);
        if (!reader.Exists(group + "/learned_state/completed_final_generations"))
            throw UniversalError("Restart file " + path + " has no learned state for " + group);
        if (!reader.Exists(group + "/load_balance/count"))
            throw UniversalError("Restart file " + path + " has no load-balance measurements for " + group);
        ReadLearnedState(reader, group + "/learned_state", state);
        size_t const count = state_hdf5::ReadScalar<size_t>(reader, group + "/load_balance/count");
        state.loadBalance.cellIDs = state_hdf5::ReadVector<size_t>(reader, group + "/load_balance/cell_ids", count);
        state.loadBalance.steps = state_hdf5::ReadVector<size_t>(reader, group + "/load_balance/steps", count);
        state.loadBalance.particles = state_hdf5::ReadVector<size_t>(reader, group + "/load_balance/particles", count);
        if (state.loadBalance.cellIDs.size() != count ||
            state.loadBalance.steps.size() != count ||
            state.loadBalance.particles.size() != count)
            throw UniversalError("Restart load-balance measurements are truncated for " + group);
        ValidateLearnedState(state, observerCount, groupCount, group);
        // Group first: probing a path under a missing group prints an HDF5
        // error stack.
        int const schema = state_hdf5::ReadScalar<int>(reader, "/restart/schema_version");
        if (reader.Exists(group + "/learned_state/next_generation_id")) {
            state.nextGenerationID = state_hdf5::ReadScalar<long>(reader, group + "/learned_state/next_generation_id");
            if (state.nextGenerationID < 0)
                throw UniversalError("Restart file " + path + " has a negative next generation index for " + group);
        } else if (schema >= 3) {
            // Written by every schema-3 file; without it generation indices
            // would follow the continuation's ramp settings.
            throw UniversalError("Restart file " + path + " (schema 3) has no next generation index for " + group);
        }
        if (reader.Exists(group + "/learned_state/weight_split") &&
            reader.Exists(group + "/learned_state/weight_split/present")) {
            ReadWeightSplitRestartState(reader, group + "/learned_state/weight_split", groupCount, state.split);
            if (state.split.spectrumValid && state.nextGenerationID >= 0 &&
                state.split.spectrumGeneration >= state.nextGenerationID)
                throw UniversalError("Restart weight-split spectrum of " + path +
                                     " was produced by a generation at or after the next one");
        }
        // Every rank gets the shared fields and its own shard of the
        // learned-cell maps (AdaptiveCellOwner for the current number of
        // ranks), rebuilt from sorted keys so the map order does not depend
        // on the writing run. Built here so an error reaches every rank.
        if (ranks == 1) {
            SerializeLearnedState(state, AllLearnedKeys(state), bytes);
        }
#ifdef RICH_MPI
        else {
            std::vector<LearnedKeys> const shards = ShardLearnedKeys(state, ranks);
            otherShards.resize(static_cast<size_t>(ranks - 1));
            for (int r = 1; r < ranks; ++r)
                SerializeLearnedState(state, shards[static_cast<size_t>(r)],
                                      otherShards[static_cast<size_t>(r - 1)]);
            SerializeLearnedState(state, shards[0], bytes);
        }
#endif
    });
#ifdef RICH_MPI
    if (ranks > 1) {
        if (rank == 0) {
            for (int r = 1; r < ranks; ++r) {
                SendSerializer(otherShards[static_cast<size_t>(r - 1)], r);
                otherShards[static_cast<size_t>(r - 1)] = Serializer();  // free it
            }
        } else {
            ReceiveSerializer(bytes);
        }
    }
#endif
    LoadBalanceMeasurements loadBalance = std::move(state.loadBalance);
    WeightSplitRestartState split = std::move(state.split);
    long nextGenerationID = state.nextGenerationID;
#ifdef RICH_MPI
    MPI_Bcast(&nextGenerationID, 1, MPI_LONG, 0, MPI_COMM_WORLD);
#endif
    state = PassRestartState{};
    DeserializeLearnedState(bytes, state);
    RefreshGlobalLearnedCells(state.adaptive);
    RefreshGlobalGroupScoreCells(state.groupSourceState);
    state.nextGenerationID = nextGenerationID;
    if (rank == 0) {
        state.loadBalance = std::move(loadBalance);
        state.split = std::move(split);
    }
    state.adaptive.burninCompletePrinted = true;
    state.adaptive.postAdaptiveMeasuredLBDone = true;
    return state;
}

void LoadObserverStatistics(
    std::string const& path, RestartPass pass, SphericalObserver& observer,
    size_t expectedSamples, int rank)
{
    RunOnRankZero(rank, [&]() {
        HDF5Reader reader;
        OpenRestartReader(reader, path);
        observer.readStatisticsState(reader, RestartPassGroup(pass) + "/statistics_state");
        if (observer.getStatisticsSamples() != expectedSamples) {
            UniversalError eo("Restart statistics and learned state of " + RestartPassGroup(pass) +
                              " disagree on the number of final generations");
            eo.addEntry("statistics samples", static_cast<double>(observer.getStatisticsSamples()));
            eo.addEntry("completed final generations", static_cast<double>(expectedSamples));
            throw eo;
        }
    });
}

} // namespace

void WritePassRestartState(
    std::string const& filename,
    PassRestartState const& state,
    SphericalObserver const& observer)
{
    HDF5Writer writer(filename, false);
    observer.writeStatisticsState(writer, "/statistics_state");
    WriteLearnedState(writer, "/learned_state", state);
    writer.WriteElement("/load_balance/count", state.loadBalance.cellIDs.size());
    state_hdf5::WriteVector(writer, "/load_balance/cell_ids", state.loadBalance.cellIDs);
    state_hdf5::WriteVector(writer, "/load_balance/steps", state.loadBalance.steps);
    state_hdf5::WriteVector(writer, "/load_balance/particles", state.loadBalance.particles);
    if (state.nextGenerationID >= 0)
        writer.WriteElement("/learned_state/next_generation_id", state.nextGenerationID);
    if (state.split.present) {
        std::string const p = "/learned_state/weight_split/";
        writer.WriteElement(p + "present", 1);
        writer.WriteElement(p + "accumulated", state.split.accumulated ? 1 : 0);
        writer.WriteElement(p + "count", state.split.cellIDs.size());
        state_hdf5::WriteVector(writer, p + "cell_ids", state.split.cellIDs);
        state_hdf5::WriteVector(writer, p + "escaped", state.split.escaped);
        state_hdf5::WriteVector(writer, p + "emitted", state.split.emitted);
        state_hdf5::WriteVector(writer, p + "spectrum", state.split.spectrum);
        writer.WriteElement(p + "spectrum_valid", state.split.spectrumValid ? 1 : 0);
        writer.WriteElement(p + "spectrum_generation", state.split.spectrumGeneration);
        state_hdf5::WriteVector(writer, p + "group_boundaries", state.split.groupBoundaries);
    }
    writer.Close();
}

LoadBalanceMeasurements CollectLocalLoadBalanceMeasurements(
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    std::vector<size_t> const& steps,
    std::vector<size_t> const& particles)
{
    LoadBalanceMeasurements local;
    for (size_t i = 0; i < nCells; ++i) {
        size_t const s = i < steps.size() ? steps[i] : 0;
        size_t const p = i < particles.size() ? particles[i] : 0;
        if (s == 0 && p == 0)
            continue;
        local.cellIDs.push_back(cells[i].ID);
        local.steps.push_back(s);
        local.particles.push_back(p);
    }
    return local;
}

namespace {

LoadBalanceMeasurements GatherLoadBalanceMeasurements(
    LoadBalanceMeasurements const& local, int rank)
{
#ifdef RICH_MPI
    int mpiSize = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    unsigned long long const localCount = local.cellIDs.size();
    std::vector<unsigned long long> counts(rank == 0 ? static_cast<size_t>(mpiSize) : 0);
    MPI_Gather(&localCount, 1, MPI_UNSIGNED_LONG_LONG,
               counts.data(), 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    std::vector<int> recvCounts, displacements;
    unsigned long long total = 0;
    if (rank == 0) {
        recvCounts.resize(counts.size());
        displacements.resize(counts.size());
        for (size_t r = 0; r < counts.size(); ++r) {
            if (total > static_cast<unsigned long long>(INT_MAX) ||
                counts[r] > static_cast<unsigned long long>(INT_MAX) - total)
                throw UniversalError("Too many load-balance measurements to gather for the restart state");
            displacements[r] = static_cast<int>(total);
            recvCounts[r] = static_cast<int>(counts[r]);
            total += counts[r];
        }
    }
    LoadBalanceMeasurements gathered;
    auto gatherField = [&](std::vector<size_t> const& field, std::vector<size_t>& out) {
        std::vector<unsigned long long> send(field.begin(), field.end());
        std::vector<unsigned long long> receive(rank == 0 ? static_cast<size_t>(total) : 0);
        MPI_Gatherv(send.data(), static_cast<int>(send.size()), MPI_UNSIGNED_LONG_LONG,
                    receive.data(), recvCounts.data(), displacements.data(),
                    MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        out.assign(receive.begin(), receive.end());
    };
    gatherField(local.cellIDs, gathered.cellIDs);
    gatherField(local.steps, gathered.steps);
    gatherField(local.particles, gathered.particles);
    return gathered;
#else
    (void)rank;
    return local;
#endif
}

void DistributeLoadBalanceMeasurements(
    LoadBalanceMeasurements const& stored,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    std::vector<size_t>& steps,
    std::vector<size_t>& particles,
    int rank)
{
    steps.assign(nCells, 0);
    particles.assign(nCells, 0);
    std::unordered_map<size_t, size_t> localIndexByID;
    localIndexByID.reserve(nCells);
    for (size_t i = 0; i < nCells; ++i)
        localIndexByID.emplace(cells[i].ID, i);

    unsigned long long localMatchedActive = 0;
    unsigned long long totalActive = 0;
    auto apply = [&](unsigned long long const* triplets, size_t count) {
        for (size_t k = 0; k < count; ++k) {
            size_t const stepVal = static_cast<size_t>(triplets[3 * k + 1]);
            size_t const partVal = static_cast<size_t>(triplets[3 * k + 2]);
            bool const active = (stepVal > 0 || partVal > 0);
            if (active)
                ++totalActive;
            auto const it = localIndexByID.find(static_cast<size_t>(triplets[3 * k]));
            if (it == localIndexByID.end())
                continue;
            steps[it->second] = stepVal;
            particles[it->second] = partVal;
            if (active)
                ++localMatchedActive;
        }
    };

    unsigned long long total = rank == 0 ? stored.cellIDs.size() : 0;
#ifdef RICH_MPI
    MPI_Bcast(&total, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
#endif
    // Chunks bound the memory every rank holds while scanning the whole set.
    size_t const chunk = size_t(1) << 20;
    std::vector<unsigned long long> buffer;
    for (size_t begin = 0; begin < total; begin += chunk) {
        size_t const count = std::min<size_t>(chunk, static_cast<size_t>(total) - begin);
        buffer.assign(3 * count, 0);
        if (rank == 0) {
            for (size_t k = 0; k < count; ++k) {
                buffer[3 * k] = stored.cellIDs[begin + k];
                buffer[3 * k + 1] = stored.steps[begin + k];
                buffer[3 * k + 2] = stored.particles[begin + k];
            }
        }
#ifdef RICH_MPI
        MPI_Bcast(buffer.data(), static_cast<int>(buffer.size()), MPI_UNSIGNED_LONG_LONG,
                  0, MPI_COMM_WORLD);
#endif
        apply(buffer.data(), count);
    }
    // Every stored active cell (steps > 0 or particles > 0) must be a local
    // cell of exactly one rank on this mesh; zero-work entries (e.g. interior
    // cells dropped by CER interior pruning) are safely ignored if absent.
    unsigned long long matchedActive = localMatchedActive;
#ifdef RICH_MPI
    MPI_Allreduce(&localMatchedActive, &matchedActive, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (matchedActive != totalActive) {
        UniversalError eo("Restart load-balance measurements name cells that are not in this mesh");
        eo.addEntry("stored cells", static_cast<double>(totalActive));
        eo.addEntry("cells found", static_cast<double>(matchedActive));
        throw eo;
    }
}

} // namespace

PassRestartState BeginPassRestart(
    Config const& cfg, RestartPass pass, SphericalObserver& observer,
    size_t generationsToAdd, int rank)
{
    char const* const name = pass == RestartPass::Forward ? "MG" : "Grey";
    PassRestartState state = LoadPassRestartState(
        cfg.restartFrom, pass, observer.getNumObservers(), observer.getNumGroups(), rank);
    if (cfg.adaptiveSourceCells && state.adaptive.globalLearnedCells == 0)
        throw UniversalError(
            std::string("Restart file has no learned ") + name +
            " source cells; the burn-in is not rerun on a restart");
    LoadObserverStatistics(cfg.restartFrom, pass, observer,
                           state.completedFinalGenerations, rank);
    if (rank == 0)
        std::cout << name << " restart: continuing " << state.completedFinalGenerations
                  << " final generations with " << state.adaptive.globalLearnedCells
                  << " learned cells; adding " << generationsToAdd
                  << " (burn-in and probe skipped)" << std::endl;
    return state;
}

void RebalanceFromStoredMeasurements(
    LoadBalanceMeasurements const& stored,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    std::string const& passName,
    std::function<void(std::vector<size_t> const&, std::vector<size_t> const&)> const& rebalance,
    int rank)
{
    std::vector<size_t> steps, particles;
    DistributeLoadBalanceMeasurements(stored, cells, nCells, steps, particles, rank);
    if (rank == 0)
        std::cout << passName << " restart: measured load balance from the stored last generation" << std::endl;
    rebalance(steps, particles);
}

LoadBalanceMeasurements FinishPassLoadBalance(
    LoadBalanceMeasurements const& localLastFinal,
    LoadBalanceMeasurements stored,
    bool ranGenerations,
    int rank)
{
    LoadBalanceMeasurements gathered = GatherLoadBalanceMeasurements(localLastFinal, rank);
    if (ranGenerations)
        return gathered;
    return stored;
}

WeightSplitRestartState GatherWeightSplitRestartState(
    WeightSplitState const& state,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    std::vector<double> const& groupBoundaries,
    int rank)
{
    WeightSplitRestartState split;
    split.present = true;
    split.groupBoundaries = groupBoundaries;
    split.accumulated = state.accumulated;
    split.spectrumValid = state.spectrumValid;
    split.spectrum = state.spectrumValid ? state.groupSpectrum : std::vector<double>();
    split.spectrumGeneration = state.spectrumValid ? static_cast<long>(state.spectrumGeneration) : -1;
    // Local cells with either accumulator, as (ID, escaped, emitted).
    std::vector<unsigned long long> localIDs;
    std::vector<double> localValues;
    for (size_t i = 0; i < nCells && i < state.escapedEnergy.size() && i < state.emittedEnergy.size(); ++i) {
        if (!(state.escapedEnergy[i] > 0.0) && !(state.emittedEnergy[i] > 0.0))
            continue;
        localIDs.push_back(static_cast<unsigned long long>(cells[i].ID));
        localValues.push_back(state.escapedEnergy[i]);
        localValues.push_back(state.emittedEnergy[i]);
    }
#ifdef RICH_MPI
    int mpiSize = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    // Collective size check before any Gatherv (every rank throws together).
    unsigned long long localCells = localIDs.size();
    unsigned long long totalCells = 0;
    MPI_Allreduce(&localCells, &totalCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (2ULL * totalCells > static_cast<unsigned long long>(INT_MAX))
        throw UniversalError("Too many weight-split cells to gather for the restart state");
    int const localCount = static_cast<int>(localIDs.size());
    std::vector<int> counts(rank == 0 ? static_cast<size_t>(mpiSize) : 0);
    MPI_Gather(&localCount, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<int> displacements, valueCounts, valueDisplacements;
    long long total = 0;
    if (rank == 0) {
        displacements.resize(counts.size());
        valueCounts.resize(counts.size());
        valueDisplacements.resize(counts.size());
        for (size_t r = 0; r < counts.size(); ++r) {
            displacements[r] = static_cast<int>(total);
            valueDisplacements[r] = static_cast<int>(2 * total);
            valueCounts[r] = 2 * counts[r];
            total += counts[r];
        }
    }
    std::vector<unsigned long long> ids(rank == 0 ? static_cast<size_t>(total) : 0);
    std::vector<double> values(rank == 0 ? static_cast<size_t>(2 * total) : 0);
    MPI_Gatherv(localIDs.data(), localCount, MPI_UNSIGNED_LONG_LONG, ids.data(), counts.data(),
                displacements.data(), MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Gatherv(localValues.data(), 2 * localCount, MPI_DOUBLE, values.data(), valueCounts.data(),
                valueDisplacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank != 0)
        return split;
#else
    (void)rank;
    std::vector<unsigned long long> const& ids = localIDs;
    std::vector<double> const& values = localValues;
#endif
    // Sorted by cell ID so the file does not depend on the decomposition.
    std::vector<size_t> order(ids.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids[a] < ids[b]; });
    split.cellIDs.reserve(ids.size());
    split.escaped.reserve(ids.size());
    split.emitted.reserve(ids.size());
    for (size_t const k : order) {
        split.cellIDs.push_back(static_cast<size_t>(ids[k]));
        split.escaped.push_back(values[2 * k]);
        split.emitted.push_back(values[2 * k + 1]);
    }
    return split;
}

void RestoreWeightSplitState(
    WeightSplitRestartState const& stored,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    std::vector<double> const& groupBoundaries,
    WeightSplitState& state,
    int rank)
{
    size_t const groups = groupBoundaries.empty() ? 0 : groupBoundaries.size() - 1;
    // The stored spectrum and statistics must refer to the same bands.
    int boundariesMatch = 1;
    if (rank == 0 && stored.present) {
        if (stored.groupBoundaries.size() != groupBoundaries.size())
            boundariesMatch = 0;
        else
            for (size_t k = 0; k < groupBoundaries.size(); ++k) {
                // Equal (also both +inf), or both finite and within tolerance;
                // a NaN or a lone infinity is a mismatch.
                double const a = stored.groupBoundaries[k];
                double const b = groupBoundaries[k];
                bool const same = a == b ||
                    (std::isfinite(a) && std::isfinite(b) &&
                     std::abs(a - b) <= 1e-12 * std::max(std::abs(a), std::abs(b)));
                if (!same)
                    boundariesMatch = 0;
            }
    }
#ifdef RICH_MPI
    MPI_Bcast(&boundariesMatch, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    if (!boundariesMatch)
        throw UniversalError("Restart weight-split state refers to other group boundaries than this run");
    // Scalars and the spectrum first, from rank 0.
    long header[4] = {stored.present ? 1L : 0L, stored.accumulated ? 1L : 0L,
                      stored.spectrumValid ? 1L : 0L, stored.spectrumGeneration};
    unsigned long long count = rank == 0 ? stored.cellIDs.size() : 0;
    std::vector<double> spectrum = stored.spectrum;
#ifdef RICH_MPI
    unsigned long long spectrumSize = rank == 0 ? spectrum.size() : 0;
    MPI_Bcast(header, 4, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&count, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&spectrumSize, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    spectrum.resize(static_cast<size_t>(spectrumSize));
    if (spectrumSize > 0)
        MPI_Bcast(spectrum.data(), static_cast<int>(spectrumSize), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
    if (header[0] != 1)
        throw UniversalError(
            "Restart file has no multigroup weight-split state; transport.split-per-group cannot "
            "continue it (the per-cell importance and the escaping spectrum would restart from zero)");
    if (header[2] != 0 && spectrum.size() != groups)
        throw UniversalError("Restart weight-split spectrum has the wrong number of groups");

    state.escapedEnergy.assign(nCells, 0.0);
    state.emittedEnergy.assign(nCells, 0.0);
    state.accumulated = header[1] != 0;
    state.spectrumValid = header[2] != 0;
    state.groupSpectrum = state.spectrumValid ? spectrum : std::vector<double>();
    state.spectrumGeneration = state.spectrumValid ? header[3] : -1;

    std::unordered_map<size_t, size_t> localIndexByID;
    localIndexByID.reserve(nCells);
    for (size_t i = 0; i < nCells; ++i)
        localIndexByID.emplace(cells[i].ID, i);
    unsigned long long localMatched = 0;
    size_t const chunk = size_t(1) << 18;
    std::vector<unsigned long long> idBuffer;
    std::vector<double> valueBuffer;
    for (size_t begin = 0; begin < count; begin += chunk) {
        size_t const n = std::min<size_t>(chunk, static_cast<size_t>(count) - begin);
        idBuffer.assign(n, 0);
        valueBuffer.assign(2 * n, 0.0);
        if (rank == 0) {
            for (size_t k = 0; k < n; ++k) {
                idBuffer[k] = stored.cellIDs[begin + k];
                valueBuffer[2 * k] = stored.escaped[begin + k];
                valueBuffer[2 * k + 1] = stored.emitted[begin + k];
            }
        }
#ifdef RICH_MPI
        MPI_Bcast(idBuffer.data(), static_cast<int>(n), MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        MPI_Bcast(valueBuffer.data(), static_cast<int>(2 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
        for (size_t k = 0; k < n; ++k) {
            auto const it = localIndexByID.find(static_cast<size_t>(idBuffer[k]));
            if (it == localIndexByID.end())
                continue;
            state.escapedEnergy[it->second] = valueBuffer[2 * k];
            state.emittedEnergy[it->second] = valueBuffer[2 * k + 1];
            ++localMatched;
        }
    }
    unsigned long long matched = localMatched;
#ifdef RICH_MPI
    MPI_Allreduce(&localMatched, &matched, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (matched != count) {
        UniversalError eo("Restart weight-split state names cells that are not in this mesh");
        eo.addEntry("stored cells", static_cast<double>(count));
        eo.addEntry("cells found", static_cast<double>(matched));
        throw eo;
    }
    if (rank == 0)
        std::cout << "MG restart: weight-split state of " << count << " cells restored, spectrum "
                  << (state.spectrumValid ? "valid from generation " + std::to_string(state.spectrumGeneration)
                                          : std::string("not yet valid"))
                  << std::endl;
}

uint64_t ApplySeedOffset(uint64_t legacySeed, uint64_t offset)
{
    if (offset == 0)
        return legacySeed;
    // Domain tag of the replicate streams ("RICHREPL").
    constexpr uint64_t kSeedOffsetDomain = 0x5249434852455050ULL;
    return SplitMix64(legacySeed ^ SplitMix64(offset ^ kSeedOffsetDomain));
}

uint64_t RestartGenerationSeed(RestartPass pass, int rank, size_t absoluteFinalGeneration)
{
    // A tag outside the range of the fresh-run seeds
    // ((rank + 12345678) * total + gen), mixed so neighbouring ranks and
    // generations get unrelated streams.
    uint64_t x = SplitMix64(pass == RestartPass::Forward ? 0x52455354415254ULL : 0x5245535447524559ULL);
    x = SplitMix64(x ^ static_cast<uint64_t>(rank));
    x = SplitMix64(x ^ static_cast<uint64_t>(absoluteFinalGeneration));
    return x;
}

size_t GreyGenerationCount(Config const& cfg)
{
    if (cfg.nGenerations == 0)
        return 0;
    return cfg.fluxSourceCompare
        ? cfg.nGenerations : std::max<size_t>(1, cfg.nGenerations / 2);
}

bool RestartFileHasConfigOption(
    std::string const& path,
    std::string const& optionName,
    int rank)
{
    int present = 0;
    if (rank == 0) {
        try {
            H5::Exception::dontPrint();
            HDF5Reader reader;
            reader.Load(path);
            if (reader.GetFileId() >= 0 && reader.Exists(ConfigDatasetPath(optionName)))
                present = 1;
        } catch (...) {
            present = 0;
        }
    }
#ifdef RICH_MPI
    MPI_Bcast(&present, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    return present != 0;
}

namespace {

constexpr size_t kRelaxRestartChunkCells = 262144; // 256k cells (~10-16 MB/chunk)
constexpr int kRelaxRestartGatherTag = 7319;

struct StoredRelaxCellRecord
{
    uint64_t cellID = 0;
    double phaseCT = 0.0;
    double phaseCErad = 0.0;
    double origT = 0.0;
    double origErad = 0.0;
    double effectiveElectronT = 0.0;
    double emissionCap = 0.0;
    double cumulativeLambda = 0.0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};
static_assert(std::is_trivially_copyable<StoredRelaxCellRecord>::value,
              "StoredRelaxCellRecord must be trivially copyable");

template <typename T>
void ReadDatasetSlice(
    H5::H5File const& file,
    std::string const& path,
    H5::PredType const& memType,
    hsize_t offset,
    hsize_t count,
    T* out)
{
    if (count == 0)
        return;
    H5::DataSet ds = file.openDataSet(path);
    H5::DataSpace fspace = ds.getSpace();
    fspace.selectHyperslab(H5S_SELECT_SET, &count, &offset);
    H5::DataSpace mspace(1, &count);
    ds.read(out, memType, mspace, fspace);
}

void Create1DDataset(
    H5::H5File& file,
    std::string const& path,
    H5::PredType const& fileType,
    hsize_t totalLength)
{
    if (totalLength == 0)
        return;
    H5::DataSpace space(1, &totalLength);
    file.createDataSet(path, fileType, space);
}

template <typename T>
void WriteDatasetSlice(
    H5::H5File& file,
    std::string const& path,
    H5::PredType const& memType,
    hsize_t offset,
    hsize_t count,
    T const* data)
{
    if (count == 0)
        return;
    H5::DataSet ds = file.openDataSet(path);
    H5::DataSpace fspace = ds.getSpace();
    fspace.selectHyperslab(H5S_SELECT_SET, &count, &offset);
    H5::DataSpace mspace(1, &count);
    ds.write(data, memType, mspace, fspace);
}

} // namespace

bool LoadRestartTemperatureRelaxationState(
    std::string const& path,
    PostprocessRuntime& runtime,
    bool loadComptonEg,
    int rank)
{
    std::string const group = "/passes/forward/learned_state/temperature_relaxation";

    // Rank 0 checks whether this is a Schema-4 file with saved temperature-relaxation
    // / cooling-limit state and reads all summary scalars.
    int headerInt[6] = {0, 0, 0, 0, 0, 0}; // present, hasComptonEg, hasCaps, relaxApplied, coolApplied, coolFromCourant
    int headerInt2[2] = {0, 0};            // coolGreyPlanck, schemaVersion
    unsigned long long headerU64[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // count, comptonGroups, relaxIter, relaxElig, relaxUpd, coolOutside, coolHot, coolCold
    double headerDbl[12] = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    RunOnRankZero(rank, [&]() {
        HDF5Reader reader;
        OpenRestartReader(reader, path);
        int const schema = reader.Exists("/restart/schema_version")
            ? state_hdf5::ReadScalar<int>(reader, "/restart/schema_version") : 0;
        headerInt2[1] = schema;
        if (schema < 4)
            return;
        if (!reader.Exists(group) || !reader.Exists(group + "/present"))
            return;
        int const present = state_hdf5::ReadScalar<int>(reader, group + "/present");
        if (present != 1)
            return;
        headerInt[0] = 1;
        headerInt[1] = reader.Exists(group + "/has_compton_eg")
            ? state_hdf5::ReadScalar<int>(reader, group + "/has_compton_eg") : 0;
        headerInt[2] = reader.Exists(group + "/cooling_limit_has_emission_caps")
            ? state_hdf5::ReadScalar<int>(reader, group + "/cooling_limit_has_emission_caps") : 0;
        headerInt[3] = reader.Exists(group + "/relaxation_applied")
            ? state_hdf5::ReadScalar<int>(reader, group + "/relaxation_applied") : 0;
        headerInt[4] = reader.Exists(group + "/cooling_limit_applied")
            ? state_hdf5::ReadScalar<int>(reader, group + "/cooling_limit_applied") : 0;
        headerInt[5] = reader.Exists(group + "/cooling_limit_from_courant")
            ? state_hdf5::ReadScalar<int>(reader, group + "/cooling_limit_from_courant") : 0;
        headerInt2[0] = reader.Exists(group + "/cooling_limit_grey_planck")
            ? state_hdf5::ReadScalar<int>(reader, group + "/cooling_limit_grey_planck") : 1;

        headerU64[0] = state_hdf5::ReadScalar<unsigned long long>(reader, group + "/count");
        headerU64[1] = reader.Exists(group + "/compton_groups")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/compton_groups") : 0ULL;
        headerU64[2] = reader.Exists(group + "/relaxation_iterations")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/relaxation_iterations") : 0ULL;
        headerU64[3] = reader.Exists(group + "/relaxation_eligible_cells")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/relaxation_eligible_cells") : 0ULL;
        headerU64[4] = reader.Exists(group + "/relaxation_updated_cells")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/relaxation_updated_cells") : 0ULL;
        headerU64[5] = reader.Exists(group + "/cooling_limit_outside_cells")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/cooling_limit_outside_cells") : 0ULL;
        headerU64[6] = reader.Exists(group + "/cooling_limit_hot_limited")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/cooling_limit_hot_limited") : 0ULL;
        headerU64[7] = reader.Exists(group + "/cooling_limit_cold_limited")
            ? state_hdf5::ReadScalar<unsigned long long>(reader, group + "/cooling_limit_cold_limited") : 0ULL;

        headerDbl[0] = reader.Exists(group + "/cer_luminosity_scale")
            ? state_hdf5::ReadScalar<double>(reader, group + "/cer_luminosity_scale") : 1.0;
        headerDbl[1] = reader.Exists(group + "/relaxation_final_luminosity_in")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_luminosity_in") : 0.0;
        headerDbl[2] = reader.Exists(group + "/relaxation_final_luminosity_out")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_luminosity_out") : 0.0;
        headerDbl[3] = reader.Exists(group + "/relaxation_final_timed_out_fraction")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_timed_out_fraction") : 0.0;
        headerDbl[4] = reader.Exists(group + "/relaxation_final_median_rel_dt")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_median_rel_dt") : 0.0;
        headerDbl[5] = reader.Exists(group + "/relaxation_final_p90_rel_dt")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_p90_rel_dt") : 0.0;
        headerDbl[6] = reader.Exists(group + "/relaxation_final_median_temp_ratio")
            ? state_hdf5::ReadScalar<double>(reader, group + "/relaxation_final_median_temp_ratio") : 1.0;
        headerDbl[7] = reader.Exists(group + "/cooling_limit_hydro_time")
            ? state_hdf5::ReadScalar<double>(reader, group + "/cooling_limit_hydro_time") : 0.0;
        headerDbl[8] = reader.Exists(group + "/cooling_limit_net_before")
            ? state_hdf5::ReadScalar<double>(reader, group + "/cooling_limit_net_before") : 0.0;
        headerDbl[9] = reader.Exists(group + "/cooling_limit_net_after")
            ? state_hdf5::ReadScalar<double>(reader, group + "/cooling_limit_net_after") : 0.0;
        headerDbl[10] = reader.Exists(group + "/cooling_limit_max_rel_dt")
            ? state_hdf5::ReadScalar<double>(reader, group + "/cooling_limit_max_rel_dt") : 0.0;

        if (headerInt[1] != 0 && headerU64[1] != static_cast<uint64_t>(ENERGY_GROUPS_NUM)) {
            throw UniversalError(
                "Restart temperature_relaxation compton_Eg group count does not match ENERGY_GROUPS_NUM");
        }
    });
#ifdef RICH_MPI
    MPI_Bcast(headerInt, 6, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(headerInt2, 2, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(headerU64, 8, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(headerDbl, 12, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
    if (headerInt[0] == 0)
        return false;

    uint64_t const totalCount = static_cast<uint64_t>(headerU64[0]);
    bool const fileHasComptonEg = headerInt[1] != 0;
    if (loadComptonEg && !fileHasComptonEg) {
        throw UniversalError(
            "Restart temperature_relaxation state does not contain saved compton_Eg; "
            "cannot restore Phase-B Compton radiation field");
    }
    bool const doLoadComptonEg = loadComptonEg && fileHasComptonEg && runtime.localComptonEgActive;

    size_t const nCells = runtime.tess.GetPointNo();
    if (!runtime.localCellStateInitialized || runtime.localCellState.size() < nCells)
        throw UniversalError("LoadRestartTemperatureRelaxationState: localCellState must be initialized first");
    if (doLoadComptonEg && runtime.localComptonEg.size() < nCells)
        throw UniversalError("LoadRestartTemperatureRelaxationState: localComptonEg size mismatch");

    std::unordered_map<unsigned long long, size_t> localIndexByID;
    localIndexByID.reserve(nCells);
    for (size_t i = 0; i < nCells; ++i)
        localIndexByID.emplace(static_cast<unsigned long long>(runtime.cells[i].ID), i);

    std::unique_ptr<H5::H5File> h5File;
    RunOnRankZero(rank, [&]() {
        if (totalCount > 0)
            h5File = std::make_unique<H5::H5File>(path, H5F_ACC_RDONLY);
    });

    using State = PostprocessRuntime::LocalCellPostProcessState;
    unsigned long long localMatched = 0;
    int localHasCap = 0;

    std::vector<unsigned long long> chunkIDs;
    std::vector<double> chunkPhaseCT, chunkPhaseCErad, chunkOrigT, chunkOrigErad;
    std::vector<double> chunkEffT, chunkCap, chunkCumLambda;
    std::vector<int> chunkFlags;
    std::vector<double> chunkEg;

    for (uint64_t begin = 0; begin < totalCount; begin += kRelaxRestartChunkCells) {
        size_t const n = static_cast<size_t>(
            std::min<uint64_t>(kRelaxRestartChunkCells, totalCount - begin));
        chunkIDs.assign(n, 0ULL);
        chunkPhaseCT.assign(n, 0.0);
        chunkPhaseCErad.assign(n, 0.0);
        chunkOrigT.assign(n, 0.0);
        chunkOrigErad.assign(n, 0.0);
        chunkEffT.assign(n, 0.0);
        chunkCap.assign(n, 0.0);
        chunkCumLambda.assign(n, 0.0);
        chunkFlags.assign(n, 0);
        if (doLoadComptonEg)
            chunkEg.assign(n * static_cast<size_t>(ENERGY_GROUPS_NUM), 0.0);

        RunOnRankZero(rank, [&]() {
            hsize_t const off = static_cast<hsize_t>(begin);
            hsize_t const cnt = static_cast<hsize_t>(n);
            ReadDatasetSlice(*h5File, group + "/cell_ids", H5::PredType::NATIVE_ULLONG, off, cnt, chunkIDs.data());
            ReadDatasetSlice(*h5File, group + "/phase_c_T", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkPhaseCT.data());
            ReadDatasetSlice(*h5File, group + "/phase_c_Erad", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkPhaseCErad.data());
            ReadDatasetSlice(*h5File, group + "/orig_T", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkOrigT.data());
            ReadDatasetSlice(*h5File, group + "/orig_Erad", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkOrigErad.data());
            ReadDatasetSlice(*h5File, group + "/effective_electron_T", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkEffT.data());
            ReadDatasetSlice(*h5File, group + "/emission_cap", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkCap.data());
            ReadDatasetSlice(*h5File, group + "/cumulative_lambda", H5::PredType::NATIVE_DOUBLE, off, cnt, chunkCumLambda.data());
            ReadDatasetSlice(*h5File, group + "/flags", H5::PredType::NATIVE_INT, off, cnt, chunkFlags.data());
            if (doLoadComptonEg) {
                hsize_t const egOff = off * static_cast<hsize_t>(ENERGY_GROUPS_NUM);
                hsize_t const egCnt = cnt * static_cast<hsize_t>(ENERGY_GROUPS_NUM);
                ReadDatasetSlice(*h5File, group + "/compton_Eg", H5::PredType::NATIVE_DOUBLE, egOff, egCnt, chunkEg.data());
            }
        });

#ifdef RICH_MPI
        MPI_Bcast(chunkIDs.data(), static_cast<int>(n), MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkPhaseCT.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkPhaseCErad.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkOrigT.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkOrigErad.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkEffT.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkCap.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkCumLambda.data(), static_cast<int>(n), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(chunkFlags.data(), static_cast<int>(n), MPI_INT, 0, MPI_COMM_WORLD);
        if (doLoadComptonEg) {
            MPI_Bcast(chunkEg.data(), static_cast<int>(n * static_cast<size_t>(ENERGY_GROUPS_NUM)),
                      MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
#endif

        uint32_t constexpr kStageMask =
            State::kStage1Cooled | State::kPhaseBUpdated | State::kStage2Cooled;
        for (size_t k = 0; k < n; ++k) {
            auto const it = localIndexByID.find(chunkIDs[k]);
            if (it == localIndexByID.end())
                continue;
            size_t const idx = it->second;
            runtime.cells[idx].temperature = chunkPhaseCT[k];
            runtime.cells[idx].Erad = chunkPhaseCErad[k];
            State& st = runtime.localCellState[idx];
            st.origT = chunkOrigT[k];
            st.origErad = chunkOrigErad[k];
            st.effectiveElectronT = chunkEffT[k];
            st.emissionCap = chunkCap[k];
            st.cumulativeLambda = chunkCumLambda[k];
            uint32_t const storedFlags = static_cast<uint32_t>(chunkFlags[k]);
            st.flags = (st.flags & ~kStageMask) | (storedFlags & kStageMask);
            if (st.emissionCap > 0.0)
                localHasCap = 1;
            if (doLoadComptonEg) {
                for (size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
                    runtime.localComptonEg[idx][g] =
                        chunkEg[k * static_cast<size_t>(ENERGY_GROUPS_NUM) + g];
            }
            ++localMatched;
        }
    }

    h5File.reset();

    unsigned long long globalMatched = localMatched;
    int globalHasCap = localHasCap;
#ifdef RICH_MPI
    MPI_Allreduce(&localMatched, &globalMatched, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &globalHasCap, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (static_cast<uint64_t>(globalMatched) != totalCount) {
        UniversalError eo("Restart temperature_relaxation state names cells not found in this mesh");
        eo.addEntry("stored cells", static_cast<double>(totalCount));
        eo.addEntry("cells found", static_cast<double>(globalMatched));
        throw eo;
    }

    runtime.fluxSourceLuminosityScale = headerDbl[0];
    runtime.coolingLimitHasEmissionCaps = (headerInt[2] != 0) || (globalHasCap != 0);

    runtime.temperatureRelaxation.applied = headerInt[3] != 0;
    runtime.temperatureRelaxation.iterations = static_cast<size_t>(headerU64[2]);
    runtime.temperatureRelaxation.eligibleCells = headerU64[3];
    runtime.temperatureRelaxation.updatedCells = headerU64[4];
    runtime.temperatureRelaxation.cerLuminosityScale = headerDbl[0];
    runtime.temperatureRelaxation.finalLuminosityIn = headerDbl[1];
    runtime.temperatureRelaxation.finalLuminosityOut = headerDbl[2];
    runtime.temperatureRelaxation.finalTimedOutFraction = headerDbl[3];
    runtime.temperatureRelaxation.finalMedianRelDeltaT = headerDbl[4];
    runtime.temperatureRelaxation.finalP90RelDeltaT = headerDbl[5];
    runtime.temperatureRelaxation.finalMedianTempRatio = headerDbl[6];

    runtime.coolingLimit.applied = headerInt[4] != 0;
    runtime.coolingLimit.hydroTime = headerDbl[7];
    runtime.coolingLimit.hydroTimeFromCourant = headerInt[5] != 0;
    runtime.coolingLimit.greyPlanckOpacity = headerInt2[0] != 0;
    runtime.coolingLimit.outsideCells = headerU64[5];
    runtime.coolingLimit.hotLimitedCells = headerU64[6];
    runtime.coolingLimit.coldLimitedCells = headerU64[7];
    runtime.coolingLimit.netEmissionBefore = headerDbl[8];
    runtime.coolingLimit.netEmissionAfter = headerDbl[9];
    runtime.coolingLimit.maxRelativeTemperatureChange = headerDbl[10];
    runtime.coolingLimit.courantCellID = runtime.startupMinDtCellID;
    runtime.coolingLimit.courantCellRadius = runtime.startupMinDtCellRadius;
    runtime.coolingLimit.courantCellDensity = runtime.startupMinDtCellDensity;
    runtime.coolingLimit.courantCellTemperature = runtime.startupMinDtCellTemperature;

    runtime.temperatureRelaxationRestoredFromRestart = true;
    if (rank == 0) {
        std::cout << "Schema-4 restart: restored " << totalCount
                  << " relaxed/cooled cells from " << path
                  << " (cer_scale=" << runtime.fluxSourceLuminosityScale
                  << ", compton_Eg=" << (doLoadComptonEg ? "yes" : "no")
                  << "); skipping Stage-1, Phase B, and Stage-2." << std::endl;
    }
    return true;
}

void WriteTemperatureRelaxationRestartState(
    std::string const& filename,
    PostprocessRuntime const& runtime,
    bool writeComptonEg,
    int rank)
{
    if (!runtime.localCellStateInitialized)
        return;

    using State = PostprocessRuntime::LocalCellPostProcessState;
    uint32_t constexpr kPersistMask =
        State::kStage1Cooled | State::kPhaseBUpdated | State::kStage2Cooled;

    size_t const nCells = runtime.tess.GetPointNo();
    bool const includeEg = writeComptonEg && runtime.localComptonEgActive;

    std::vector<StoredRelaxCellRecord> localRecords;
    std::vector<std::array<double, ENERGY_GROUPS_NUM>> localEg;
    for (size_t i = 0; i < nCells && i < runtime.localCellState.size(); ++i) {
        State const& st = runtime.localCellState[i];
        if ((st.flags & kPersistMask) == 0)
            continue;
        StoredRelaxCellRecord rec;
        rec.cellID = static_cast<uint64_t>(runtime.cells[i].ID);
        rec.phaseCT = runtime.cells[i].temperature;
        rec.phaseCErad = runtime.cells[i].Erad;
        rec.origT = st.origT;
        rec.origErad = st.origErad;
        rec.effectiveElectronT = st.effectiveElectronT;
        rec.emissionCap = st.emissionCap;
        rec.cumulativeLambda = st.cumulativeLambda;
        rec.flags = st.flags & kPersistMask;
        localRecords.push_back(rec);
        if (includeEg) {
            if (i < runtime.localComptonEg.size())
                localEg.push_back(runtime.localComptonEg[i]);
            else {
                std::array<double, ENERGY_GROUPS_NUM> zero{};
                zero.fill(0.0);
                localEg.push_back(zero);
            }
        }
    }

    // Sort local records (and parallel localEg) deterministically by cell ID so
    // global ID-slab chunking writes cell_id-sorted HDF5 datasets in bounded
    // <= 256k-cell rank-0 memory (~50 MB peak even at 70M cells / 1,536 ranks).
    size_t const localCount = localRecords.size();
    {
        std::vector<size_t> localOrder(localCount);
        std::iota(localOrder.begin(), localOrder.end(), size_t(0));
        std::sort(localOrder.begin(), localOrder.end(), [&](size_t a, size_t b) {
            return localRecords[a].cellID < localRecords[b].cellID;
        });
        std::vector<StoredRelaxCellRecord> sortedRecords(localCount);
        std::vector<std::array<double, ENERGY_GROUPS_NUM>> sortedEg(includeEg ? localCount : 0);
        for (size_t k = 0; k < localCount; ++k) {
            sortedRecords[k] = localRecords[localOrder[k]];
            if (includeEg)
                sortedEg[k] = localEg[localOrder[k]];
        }
        localRecords.swap(sortedRecords);
        if (includeEg)
            localEg.swap(sortedEg);
    }

    uint64_t totalCount = static_cast<uint64_t>(localCount);
#ifdef RICH_MPI
    int mpiSize = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    MPI_Allreduce(MPI_IN_PLACE, &totalCount, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif

    std::string const p = "/learned_state/temperature_relaxation/";
    std::unique_ptr<H5::H5File> h5File;
    RunOnRankZero(rank, [&]() {
        HDF5Writer writer(filename, false);
        writer.WriteElement(p + "present", 1);
        writer.WriteElement(p + "count", static_cast<unsigned long long>(totalCount));
        writer.WriteElement(p + "has_compton_eg", includeEg ? 1 : 0);
        writer.WriteElement(p + "compton_groups", includeEg ? static_cast<unsigned long long>(ENERGY_GROUPS_NUM) : 0ULL);
        writer.WriteElement(p + "cer_luminosity_scale", runtime.fluxSourceLuminosityScale);
        writer.WriteElement(p + "cooling_limit_has_emission_caps", runtime.coolingLimitHasEmissionCaps ? 1 : 0);

        writer.WriteElement(p + "relaxation_applied", runtime.temperatureRelaxation.applied ? 1 : 0);
        writer.WriteElement(p + "relaxation_iterations", static_cast<unsigned long long>(runtime.temperatureRelaxation.iterations));
        writer.WriteElement(p + "relaxation_eligible_cells", static_cast<unsigned long long>(runtime.temperatureRelaxation.eligibleCells));
        writer.WriteElement(p + "relaxation_updated_cells", static_cast<unsigned long long>(runtime.temperatureRelaxation.updatedCells));
        writer.WriteElement(p + "relaxation_final_luminosity_in", runtime.temperatureRelaxation.finalLuminosityIn);
        writer.WriteElement(p + "relaxation_final_luminosity_out", runtime.temperatureRelaxation.finalLuminosityOut);
        writer.WriteElement(p + "relaxation_final_timed_out_fraction", runtime.temperatureRelaxation.finalTimedOutFraction);
        writer.WriteElement(p + "relaxation_final_median_rel_dt", runtime.temperatureRelaxation.finalMedianRelDeltaT);
        writer.WriteElement(p + "relaxation_final_p90_rel_dt", runtime.temperatureRelaxation.finalP90RelDeltaT);
        writer.WriteElement(p + "relaxation_final_median_temp_ratio", runtime.temperatureRelaxation.finalMedianTempRatio);

        writer.WriteElement(p + "cooling_limit_applied", runtime.coolingLimit.applied ? 1 : 0);
        writer.WriteElement(p + "cooling_limit_hydro_time", runtime.coolingLimit.hydroTime);
        writer.WriteElement(p + "cooling_limit_from_courant", runtime.coolingLimit.hydroTimeFromCourant ? 1 : 0);
        writer.WriteElement(p + "cooling_limit_grey_planck", runtime.coolingLimit.greyPlanckOpacity ? 1 : 0);
        writer.WriteElement(p + "cooling_limit_outside_cells", static_cast<unsigned long long>(runtime.coolingLimit.outsideCells));
        writer.WriteElement(p + "cooling_limit_hot_limited", static_cast<unsigned long long>(runtime.coolingLimit.hotLimitedCells));
        writer.WriteElement(p + "cooling_limit_cold_limited", static_cast<unsigned long long>(runtime.coolingLimit.coldLimitedCells));
        writer.WriteElement(p + "cooling_limit_net_before", runtime.coolingLimit.netEmissionBefore);
        writer.WriteElement(p + "cooling_limit_net_after", runtime.coolingLimit.netEmissionAfter);
        writer.WriteElement(p + "cooling_limit_max_rel_dt", runtime.coolingLimit.maxRelativeTemperatureChange);

        std::vector<size_t> const cellShape{static_cast<size_t>(totalCount)};
        writer.WriteElement(p + "cell_ids_shape", cellShape);
        writer.WriteElement(p + "phase_c_T_shape", cellShape);
        writer.WriteElement(p + "phase_c_Erad_shape", cellShape);
        writer.WriteElement(p + "orig_T_shape", cellShape);
        writer.WriteElement(p + "orig_Erad_shape", cellShape);
        writer.WriteElement(p + "effective_electron_T_shape", cellShape);
        writer.WriteElement(p + "emission_cap_shape", cellShape);
        writer.WriteElement(p + "cumulative_lambda_shape", cellShape);
        writer.WriteElement(p + "flags_shape", cellShape);
        if (includeEg) {
            std::vector<size_t> const egShape{
                static_cast<size_t>(totalCount) * static_cast<size_t>(ENERGY_GROUPS_NUM)};
            writer.WriteElement(p + "compton_Eg_shape", egShape);
        }
        writer.Close();

        if (totalCount > 0) {
            h5File = std::make_unique<H5::H5File>(filename, H5F_ACC_RDWR);
            hsize_t const totalLen = static_cast<hsize_t>(totalCount);
            Create1DDataset(*h5File, p + "cell_ids", H5::PredType::NATIVE_ULLONG, totalLen);
            Create1DDataset(*h5File, p + "phase_c_T", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "phase_c_Erad", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "orig_T", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "orig_Erad", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "effective_electron_T", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "emission_cap", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "cumulative_lambda", H5::PredType::NATIVE_DOUBLE, totalLen);
            Create1DDataset(*h5File, p + "flags", H5::PredType::NATIVE_INT, totalLen);
            if (includeEg) {
                Create1DDataset(
                    *h5File, p + "compton_Eg", H5::PredType::NATIVE_DOUBLE,
                    totalLen * static_cast<hsize_t>(ENERGY_GROUPS_NUM));
            }
        }
    });

    if (totalCount == 0)
        return;

    // Reusable bounded slab buffers (at most one <= 256k-cell slab on rank 0).
    std::vector<StoredRelaxCellRecord> slabRecords;
    std::vector<std::array<double, ENERGY_GROUPS_NUM>> slabEg;
    std::vector<unsigned long long> slabIDs;
    std::vector<double> slabPhaseCT, slabPhaseCErad, slabOrigT, slabOrigErad;
    std::vector<double> slabEffT, slabCaps, slabCumLambda, slabFlatEg;
    std::vector<int> slabFlags;
#ifdef RICH_MPI
    std::vector<uint64_t> slabCounts(rank == 0 ? static_cast<size_t>(mpiSize) : 0, 0);
    std::vector<StoredRelaxCellRecord> recvRec;
    std::vector<double> xferEg;
#endif

    size_t localCursor = 0;
    uint64_t fileOffset = 0;

    auto findLocalEnd = [&](uint64_t pivot) -> size_t {
        auto const it = std::upper_bound(
            localRecords.begin() + static_cast<std::ptrdiff_t>(localCursor),
            localRecords.end(),
            pivot,
            [](uint64_t id, StoredRelaxCellRecord const& rec) { return id < rec.cellID; });
        return static_cast<size_t>(it - localRecords.begin());
    };

    auto countGlobalUpTo = [&](uint64_t pivot) -> uint64_t {
        uint64_t cnt = static_cast<uint64_t>(findLocalEnd(pivot) - localCursor);
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &cnt, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
        return cnt;
    };

    while (fileOffset < totalCount) {
        uint64_t const remainingGlobal = totalCount - fileOffset;
        size_t localEnd = localCursor;

#ifdef RICH_MPI
        if (remainingGlobal <= kRelaxRestartChunkCells) {
            localEnd = localCount;
        } else {
            uint64_t localMin = (localCursor < localCount)
                ? localRecords[localCursor].cellID
                : std::numeric_limits<uint64_t>::max();
            uint64_t localMax = (localCursor < localCount)
                ? localRecords.back().cellID
                : 0ULL;
            uint64_t globalMin = localMin;
            uint64_t globalMax = localMax;
            MPI_Allreduce(&localMin, &globalMin, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(&localMax, &globalMax, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

            // Fast 1-shot dense ID stride (O(1) Allreduce for dense 0..N-1 IDs),
            // with overflow-safe binary-search fallback for sparse/gapped IDs.
            uint64_t const span = globalMax - globalMin;
            uint64_t const densePivot = (span < kRelaxRestartChunkCells)
                ? globalMax
                : (globalMin + static_cast<uint64_t>(kRelaxRestartChunkCells) - 1ULL);
            uint64_t const denseCount = countGlobalUpTo(densePivot);

            uint64_t pivot = densePivot;
            if ((denseCount >= kRelaxRestartChunkCells / 2 && denseCount <= kRelaxRestartChunkCells) ||
                (densePivot == globalMax && denseCount <= kRelaxRestartChunkCells)) {
                pivot = densePivot;
            } else {
                uint64_t lo = globalMin;
                uint64_t hi = globalMax;
                bool done = false;
                if (denseCount > kRelaxRestartChunkCells) {
                    if (countGlobalUpTo(globalMin) > kRelaxRestartChunkCells) {
                        pivot = globalMin;
                        done = true;
                    } else {
                        lo = globalMin;
                        hi = densePivot - 1ULL;
                    }
                } else {
                    lo = densePivot;
                    hi = globalMax - 1ULL;
                }
                while (!done && lo < hi) {
                    uint64_t const diff = hi - lo;
                    uint64_t const mid = lo + (diff / 2ULL) + (diff & 1ULL);
                    if (countGlobalUpTo(mid) <= kRelaxRestartChunkCells)
                        lo = mid;
                    else
                        hi = mid - 1ULL;
                }
                if (!done)
                    pivot = lo;
            }
            localEnd = findLocalEnd(pivot);
        }

        uint64_t const localSlabCount = static_cast<uint64_t>(localEnd - localCursor);
        MPI_Gather(&localSlabCount, 1, MPI_UINT64_T, slabCounts.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);

        uint64_t slabTotal = 0;
        if (rank == 0) {
            for (uint64_t c : slabCounts)
                slabTotal += c;
            slabRecords.clear();
            slabRecords.reserve(static_cast<size_t>(slabTotal));
            slabRecords.insert(
                slabRecords.end(),
                localRecords.begin() + static_cast<std::ptrdiff_t>(localCursor),
                localRecords.begin() + static_cast<std::ptrdiff_t>(localEnd));
            if (includeEg) {
                slabEg.clear();
                slabEg.reserve(static_cast<size_t>(slabTotal));
                slabEg.insert(
                    slabEg.end(),
                    localEg.begin() + static_cast<std::ptrdiff_t>(localCursor),
                    localEg.begin() + static_cast<std::ptrdiff_t>(localEnd));
            }
            for (int r = 1; r < mpiSize; ++r) {
                uint64_t const rem = slabCounts[static_cast<size_t>(r)];
                if (rem == 0)
                    continue;
                for (uint64_t off = 0; off < rem; off += kRelaxRestartChunkCells) {
                    size_t const n = static_cast<size_t>(
                        std::min<uint64_t>(kRelaxRestartChunkCells, rem - off));
                    recvRec.resize(n);
                    MPI_Recv(recvRec.data(), static_cast<int>(n * sizeof(StoredRelaxCellRecord)),
                             MPI_BYTE, r, kRelaxRestartGatherTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    slabRecords.insert(slabRecords.end(), recvRec.begin(), recvRec.end());
                    if (includeEg) {
                        xferEg.resize(n * static_cast<size_t>(ENERGY_GROUPS_NUM));
                        MPI_Recv(xferEg.data(), static_cast<int>(xferEg.size()),
                                 MPI_DOUBLE, r, kRelaxRestartGatherTag + 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                        for (size_t k = 0; k < n; ++k) {
                            std::array<double, ENERGY_GROUPS_NUM> arr{};
                            for (size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
                                arr[g] = xferEg[k * static_cast<size_t>(ENERGY_GROUPS_NUM) + g];
                            slabEg.push_back(arr);
                        }
                    }
                }
            }
        } else if (localSlabCount > 0) {
            for (uint64_t off = 0; off < localSlabCount; off += kRelaxRestartChunkCells) {
                size_t const n = static_cast<size_t>(
                    std::min<uint64_t>(kRelaxRestartChunkCells, localSlabCount - off));
                MPI_Send(localRecords.data() + localCursor + off,
                         static_cast<int>(n * sizeof(StoredRelaxCellRecord)),
                         MPI_BYTE, 0, kRelaxRestartGatherTag, MPI_COMM_WORLD);
                if (includeEg) {
                    xferEg.resize(n * static_cast<size_t>(ENERGY_GROUPS_NUM));
                    for (size_t k = 0; k < n; ++k) {
                        for (size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
                            xferEg[k * static_cast<size_t>(ENERGY_GROUPS_NUM) + g] =
                                localEg[localCursor + static_cast<size_t>(off) + k][g];
                    }
                    MPI_Send(xferEg.data(), static_cast<int>(xferEg.size()),
                             MPI_DOUBLE, 0, kRelaxRestartGatherTag + 1, MPI_COMM_WORLD);
                }
            }
        }
        MPI_Bcast(&slabTotal, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
#else
        (void)rank;
        (void)countGlobalUpTo;
        (void)findLocalEnd;
        size_t const serialChunk = static_cast<size_t>(
            std::min<uint64_t>(kRelaxRestartChunkCells, remainingGlobal));
        localEnd = localCursor + serialChunk;
        uint64_t const slabTotal = static_cast<uint64_t>(serialChunk);
        slabRecords.assign(
            localRecords.begin() + static_cast<std::ptrdiff_t>(localCursor),
            localRecords.begin() + static_cast<std::ptrdiff_t>(localEnd));
        if (includeEg) {
            slabEg.assign(
                localEg.begin() + static_cast<std::ptrdiff_t>(localCursor),
                localEg.begin() + static_cast<std::ptrdiff_t>(localEnd));
        }
#endif

        if (slabTotal == 0)
            throw UniversalError("WriteTemperatureRelaxationRestartState: empty slab during chunked write");

        RunOnRankZero(rank, [&]() {
            size_t const n = slabRecords.size();
            std::vector<size_t> order(n);
            std::iota(order.begin(), order.end(), size_t(0));
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return slabRecords[a].cellID < slabRecords[b].cellID;
            });

            slabIDs.resize(n);
            slabPhaseCT.resize(n);
            slabPhaseCErad.resize(n);
            slabOrigT.resize(n);
            slabOrigErad.resize(n);
            slabEffT.resize(n);
            slabCaps.resize(n);
            slabCumLambda.resize(n);
            slabFlags.resize(n);
            if (includeEg)
                slabFlatEg.resize(n * static_cast<size_t>(ENERGY_GROUPS_NUM));

            for (size_t k = 0; k < n; ++k) {
                size_t const src = order[k];
                auto const& rec = slabRecords[src];
                slabIDs[k] = static_cast<unsigned long long>(rec.cellID);
                slabPhaseCT[k] = rec.phaseCT;
                slabPhaseCErad[k] = rec.phaseCErad;
                slabOrigT[k] = rec.origT;
                slabOrigErad[k] = rec.origErad;
                slabEffT[k] = rec.effectiveElectronT;
                slabCaps[k] = rec.emissionCap;
                slabCumLambda[k] = rec.cumulativeLambda;
                slabFlags[k] = static_cast<int>(rec.flags);
                if (includeEg) {
                    for (size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
                        slabFlatEg[k * static_cast<size_t>(ENERGY_GROUPS_NUM) + g] = slabEg[src][g];
                }
            }

            hsize_t const off = static_cast<hsize_t>(fileOffset);
            hsize_t const cnt = static_cast<hsize_t>(n);
            WriteDatasetSlice(*h5File, p + "cell_ids", H5::PredType::NATIVE_ULLONG, off, cnt, slabIDs.data());
            WriteDatasetSlice(*h5File, p + "phase_c_T", H5::PredType::NATIVE_DOUBLE, off, cnt, slabPhaseCT.data());
            WriteDatasetSlice(*h5File, p + "phase_c_Erad", H5::PredType::NATIVE_DOUBLE, off, cnt, slabPhaseCErad.data());
            WriteDatasetSlice(*h5File, p + "orig_T", H5::PredType::NATIVE_DOUBLE, off, cnt, slabOrigT.data());
            WriteDatasetSlice(*h5File, p + "orig_Erad", H5::PredType::NATIVE_DOUBLE, off, cnt, slabOrigErad.data());
            WriteDatasetSlice(*h5File, p + "effective_electron_T", H5::PredType::NATIVE_DOUBLE, off, cnt, slabEffT.data());
            WriteDatasetSlice(*h5File, p + "emission_cap", H5::PredType::NATIVE_DOUBLE, off, cnt, slabCaps.data());
            WriteDatasetSlice(*h5File, p + "cumulative_lambda", H5::PredType::NATIVE_DOUBLE, off, cnt, slabCumLambda.data());
            WriteDatasetSlice(*h5File, p + "flags", H5::PredType::NATIVE_INT, off, cnt, slabFlags.data());
            if (includeEg) {
                WriteDatasetSlice(
                    *h5File, p + "compton_Eg", H5::PredType::NATIVE_DOUBLE,
                    off * static_cast<hsize_t>(ENERGY_GROUPS_NUM),
                    cnt * static_cast<hsize_t>(ENERGY_GROUPS_NUM),
                    slabFlatEg.data());
            }
        });

        localCursor = localEnd;
        fileOffset += slabTotal;
    }

    h5File.reset();
}

} // namespace imc_postprocess_tde
