// Analytic source records exercise production scoring, MPI totals and overflow.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "source/3D/radiation/postprocess/AdaptiveStatistics.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace {
using namespace imc_postprocess_tde;
int Rank = 0;
int Ranks = 1;
int Failures = 0;

void Check(bool Passed, std::string const& Label) {
    if (!Passed)
        ++Failures;
    if (Rank == 0)
        std::cout << (Passed ? "PASS " : "FAIL ") << Label << '\n';
}

// The group scores are sharded across ranks (AdaptiveCellOwner): the value
// checks run on rank 0 against the gathered maps, and every rank checks that
// it holds only cells it owns.
void CheckRoot(bool Passed, std::string const& Label) {
    Check(Rank != 0 || Passed, Label);
}

AdaptiveGroupSourceState Full(AdaptiveGroupSourceState const& State) {
    bool Owned = true;
    for (auto const& Entry : State.scoreByCellGroup)
        Owned = Owned && AdaptiveCellOwner(Entry.first, Ranks) == Rank;
    for (auto const& Entry : State.cellScoreFromGroups)
        Owned = Owned && AdaptiveCellOwner(Entry.first, Ranks) == Rank;
    int AllOwned = Owned ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &AllOwned, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    Check(AllOwned == 1, "each rank holds only the group scores of cells it owns");
    AdaptiveGroupSourceState Gathered = GatherGroupSourceStateToRoot(State);
    CheckRoot(State.globalCellsWithGroupScores == Gathered.scoreByCellGroup.size(),
              "global group-score cell count matches the gathered maps");
    if (Rank != 0)
        return AdaptiveGroupSourceState{};  // only rank 0 checks values
    return Gathered;
}

bool Close(double A, double B) {
    return std::isfinite(A) && std::abs(A - B) <= 1e-12 * std::max(1.0, std::abs(B));
}

SphericalObserver::SourceCellGroupEscapeStat Record(size_t Cell, size_t Group, double Energy, double WeightSq) {
    SphericalObserver::SourceCellGroupEscapeStat Stat;
    Stat.cellID = Cell;
    Stat.observerIndex = 0;
    Stat.groupIndex = Group;
    Stat.energy = Energy;
    Stat.weightSq = WeightSq;
    Stat.count = 8;
    return Stat;
}

void TestSourceScores() {
    Config Settings;
    Settings.adaptiveGroupSourceCells = true;
    Settings.adaptiveGroupMaxLocalStats = 10;
    Settings.adaptiveGroupScoreEma = 1.0;
    ObserverGroupQualityDiagnostics Quality;
    Quality.enabled = true;
    Quality.observerCount = 1;
    Quality.groupCount = 2;
    Quality.predictedPriority = {{1.0, 2.0}};
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> Records;
    if (Rank == 0)
        Records.push_back(Record(10, 0, 2.0, 1.0));
    if (Rank == (Ranks > 1 ? 1 : 0))
        Records.push_back(Record(11, 0, 8.0, 9.0));

    for (bool Polarized : {false, true}) {
        Quality.polarizationMode = Polarized;
        for (double EnergyScale : {1.0, 1e-40, 1e20}) {
            auto Scaled = Records;
            for (auto& Stat : Scaled) {
                Stat.energy *= EnergyScale;
                Stat.weightSq *= EnergyScale * EnergyScale;
            }
            AdaptiveGroupSourceState State;
            UpdateAdaptiveSourceGroupScores(Scaled, Quality, Settings, State, Rank, Ranks);
            AdaptiveGroupSourceState const G = Full(State);
            // E fractions are 2/10,8/10; kw^2 fractions are 1/10,9/10.
            CheckRoot(G.cellScoreFromGroups.size() == 2 &&
                  Close(G.cellScoreFromGroups.at(10), Polarized ? 0.115 : 0.15) &&
                  Close(G.cellScoreFromGroups.at(11), Polarized ? 0.885 : 0.85),
                  "global energy/weight-square fractions and energy-unit invariance");
        }
    }

    Quality.polarizationMode = true;
    auto Invalid = Records;
    if (Rank == 0) {
        Invalid.push_back(Record(20, 0, 0.0, 100.0));
        Invalid.push_back(Record(21, 0, -1.0, 100.0));
        Invalid.push_back(Record(22, 0, std::numeric_limits<double>::quiet_NaN(), 100.0));
        Invalid.push_back(Record(23, 0, std::numeric_limits<double>::infinity(), 100.0));
    }
    AdaptiveGroupSourceState Filtered;
    UpdateAdaptiveSourceGroupScores(Invalid, Quality, Settings, Filtered, Rank, Ranks);
    AdaptiveGroupSourceState const FilteredAll = Full(Filtered);
    CheckRoot(FilteredAll.cellScoreFromGroups.size() == 2 && Close(FilteredAll.cellScoreFromGroups.at(10), 0.115) &&
          Close(FilteredAll.cellScoreFromGroups.at(11), 0.885), "invalid energy does not contaminate global totals");

    auto MissingWeightSq = Records;
    for (auto& Stat : MissingWeightSq)
        Stat.weightSq = 0.0;
    AdaptiveGroupSourceState Fallback;
    UpdateAdaptiveSourceGroupScores(MissingWeightSq, Quality, Settings, Fallback, Rank, Ranks);
    AdaptiveGroupSourceState const FallbackAll = Full(Fallback);
    CheckRoot(FallbackAll.cellScoreFromGroups.count(10) == 1 &&
          Close(FallbackAll.cellScoreFromGroups.at(10), 0.03 + 0.85 / 17.0),
          "missing weight-square uses energy-square fallback");

    Settings.adaptiveGroupScoreEma = 0.25;
    Quality.predictedPriority[0][0] = 3.0;
    AdaptiveGroupSourceState Weighted;
    UpdateAdaptiveSourceGroupScores(Records, Quality, Settings, Weighted, Rank, Ranks);
    AdaptiveGroupSourceState const WeightedAll = Full(Weighted);
    CheckRoot(WeightedAll.cellScoreFromGroups.size() == 2 &&
          Close(WeightedAll.cellScoreFromGroups.at(10), 0.25 * 3.0 * 0.115) &&
          Close(WeightedAll.cellScoreFromGroups.at(11), 0.25 * 3.0 * 0.885), "priority and EMA scale source scores");

    Settings.adaptiveGroupScoreEma = 1.0;
    Quality.predictedPriority[0][0] = 1.0;
    Records.clear();
    if (Rank == 0)
        Records = {Record(30, 0, 100.0, 10000.0), Record(31, 1, 1.0, 1.0)};
    AdaptiveGroupSourceState TwoGroups;
    UpdateAdaptiveSourceGroupScores(Records, Quality, Settings, TwoGroups, Rank, Ranks);
    AdaptiveGroupSourceState const TwoGroupsAll = Full(TwoGroups);
    CheckRoot(TwoGroupsAll.cellScoreFromGroups.size() == 2 &&
          Close(TwoGroupsAll.cellScoreFromGroups.at(30), 1.0) &&
          Close(TwoGroupsAll.cellScoreFromGroups.at(31), 2.0), "each group uses its own normalization");

    Records.clear();
    if (Rank == 0)
        Records = {Record(10, 0, 2.0, 1.0), Record(11, 0, 8.0, 9.0)};
    Settings.adaptiveGroupMaxLocalStats = 1;
    AdaptiveGroupSourceState Capped;
    auto Summary = UpdateAdaptiveSourceGroupScores(Records, Quality, Settings, Capped, Rank, Ranks);
    AdaptiveGroupSourceState const CappedAll = Full(Capped);
    CheckRoot(CappedAll.cellScoreFromGroups.size() == 1 && Close(CappedAll.cellScoreFromGroups.at(11), 0.885),
          "legacy retention keeps bright record but scoring totals include pruned records");
    Check(Summary.capExceeded && Summary.totalStatsDropped == 1 && Close(Summary.keptEnergyFraction, 0.8),
          "overflow diagnostics preserve dropped count and retained energy");
    Settings.adaptiveGroupFallbackToIntegratedOnOverflow = true;
    auto IntegratedFallback = Capped;
    Summary = UpdateAdaptiveSourceGroupScores(Records, Quality, Settings, IntegratedFallback, Rank, Ranks);
    Check(Summary.fallbackToIntegratedPath && IntegratedFallback.scoreByCellGroup.empty() &&
          IntegratedFallback.cellScoreFromGroups.empty() &&
          IntegratedFallback.globalCellsWithGroupScores == 0,
          "overflow fallback clears group scores on all ranks");
}

void TestTier3CollapsedAggregationAndAllocationInvariance() {
    // 1. Lossless (cellID, group) pre-aggregation parity (statMinCount=1 vs statMinCount=2)
    //    across multiple observers, groups, and ranks, PLUS truncation elimination.
    ObserverGroupQualityDiagnostics Quality;
    Quality.enabled = true;
    Quality.polarizationMode = true;
    Quality.observerCount = 8;
    Quality.groupCount = 4;
    Quality.predictedPriority.assign(Quality.observerCount, std::vector<double>(Quality.groupCount, 1.0));
    for (size_t o = 0; o < Quality.observerCount; ++o)
        for (size_t g = 0; g < Quality.groupCount; ++g)
            Quality.predictedPriority[o][g] = 0.5 + 0.35 * static_cast<double>(o + 1) * static_cast<double>(g + 1);

    std::vector<SphericalObserver::SourceCellGroupEscapeStat> Records;
    std::vector<SourceCellEmission> LocalEmission;
    std::vector<size_t> const CellIDs = {101, 102, 103, 104};
    for (size_t idx = 0; idx < CellIDs.size(); ++idx) {
        size_t const cid = CellIDs[idx];
        if (static_cast<int>(idx % static_cast<size_t>(Ranks)) == Rank) {
            SourceCellEmission em;
            em.cellID = cid;
            em.photons = 50 * (idx + 1);
            LocalEmission.push_back(em);
        }
        // Emit stats across all 8 observers and 4 groups, sharded across ranks so
        // cross-rank accumulation is exercised for both paths.
        for (size_t o = 0; o < Quality.observerCount; ++o) {
            if (static_cast<int>((o + idx) % static_cast<size_t>(Ranks)) != Rank)
                continue;
            for (size_t g = 0; g < Quality.groupCount; ++g) {
                SphericalObserver::SourceCellGroupEscapeStat Stat;
                Stat.cellID = cid;
                Stat.observerIndex = o;
                Stat.groupIndex = g;
                double const e = 1.0 + 0.7 * static_cast<double>(idx + 1) +
                    0.2 * static_cast<double>(o) + 0.5 * static_cast<double>(g);
                Stat.energy = e;
                Stat.weightSq = (g == 3) ? 0.0 : (0.4 * e * e / static_cast<double>(idx + 1));
                Stat.count = 4; // passes both minCount=1 and minCount=2
                Records.push_back(Stat);
            }
        }
    }

    Config CfgCollapsed;
    CfgCollapsed.adaptiveGroupSourceCells = true;
    CfgCollapsed.adaptiveGroupScoreEma = 1.0;
    CfgCollapsed.adaptiveGroupStatMinCount = 1;
    CfgCollapsed.adaptiveGroupMaxLocalStats = 1000;

    Config CfgFallback = CfgCollapsed;
    CfgFallback.adaptiveGroupStatMinCount = 2;

    AdaptiveGroupSourceState StateCollapsed, StateFallback;
    auto const SumCollapsed = UpdateAdaptiveSourceGroupScores(
        Records, Quality, CfgCollapsed, StateCollapsed, Rank, Ranks, LocalEmission);
    auto const SumFallback = UpdateAdaptiveSourceGroupScores(
        Records, Quality, CfgFallback, StateFallback, Rank, Ranks, LocalEmission);
    AdaptiveGroupSourceState const GCollapsed = Full(StateCollapsed);
    AdaptiveGroupSourceState const GFallback = Full(StateFallback);

    bool ParityOk = (GCollapsed.cellScoreFromGroups.size() == GFallback.cellScoreFromGroups.size()) &&
                    (GCollapsed.scoreByCellGroup.size() == GFallback.scoreByCellGroup.size()) &&
                    !GCollapsed.cellScoreFromGroups.empty();
    if (Rank == 0 && ParityOk) {
        for (auto const& kv : GFallback.cellScoreFromGroups) {
            auto const it = GCollapsed.cellScoreFromGroups.find(kv.first);
            if (it == GCollapsed.cellScoreFromGroups.end() || !Close(it->second, kv.second))
                ParityOk = false;
        }
        for (auto const& kv : GFallback.scoreByCellGroup) {
            auto const it = GCollapsed.scoreByCellGroup.find(kv.first);
            if (it == GCollapsed.scoreByCellGroup.end() || it->second.size() != kv.second.size()) {
                ParityOk = false;
                continue;
            }
            for (size_t g = 0; g < kv.second.size(); ++g)
                if (!Close(it->second[g], kv.second[g]))
                    ParityOk = false;
        }
    }
    CheckRoot(ParityOk, "collapsed (cellID, group) path matches uncollapsed statMinCount=2 bit-for-bit");
    Check(!SumCollapsed.capExceeded && !SumFallback.capExceeded,
          "uncapped parity runs report no overflow");

    // Truncation elimination: 2 cells x 2 groups x 8 observers = 32 local stats on rank 0
    // folds to exactly 4 (cellID, group) records under statMinCount=1 -> fits cap=4 losslessly,
    // whereas statMinCount=2 exceeds cap=4 and drops 28 records.
    {
        std::vector<SphericalObserver::SourceCellGroupEscapeStat> Burst;
        if (Rank == 0) {
            for (size_t cid : {size_t{501}, size_t{502}}) {
                for (size_t o = 0; o < 8; ++o) {
                    for (size_t g = 0; g < 2; ++g) {
                        SphericalObserver::SourceCellGroupEscapeStat Stat;
                        Stat.cellID = cid;
                        Stat.observerIndex = o;
                        Stat.groupIndex = g;
                        Stat.energy = 1.0 + 0.1 * static_cast<double>(o + g);
                        Stat.weightSq = Stat.energy * Stat.energy;
                        Stat.count = 3;
                        Burst.push_back(Stat);
                    }
                }
            }
        }
        Config CfgCap1 = CfgCollapsed;
        CfgCap1.adaptiveGroupMaxLocalStats = 4;
        CfgCap1.adaptiveGroupStatMinCount = 1;
        Config CfgCap2 = CfgCap1;
        CfgCap2.adaptiveGroupStatMinCount = 2;
        AdaptiveGroupSourceState S1, S2;
        auto const Sum1 = UpdateAdaptiveSourceGroupScores(Burst, Quality, CfgCap1, S1, Rank, Ranks);
        auto const Sum2 = UpdateAdaptiveSourceGroupScores(Burst, Quality, CfgCap2, S2, Rank, Ranks);
        Check(!Sum1.capExceeded && Sum1.totalStatsDropped == 0 && Close(Sum1.keptEnergyFraction, 1.0),
              "collapsed (cellID, group) pre-aggregation eliminates observer-fanout cap overflow");
        Check(Sum2.capExceeded && Sum2.totalStatsDropped == 28 && Sum2.keptEnergyFraction < 0.99,
              "uncollapsed statMinCount=2 hits observer-fanout cap as expected");
    }

    // 2. Allocation-invariance via emittedPhotonsFor(cellID):
    //    Boost cell 101's emitted photon count by 10x -> its packet weights drop 10x
    //    so its summed weightSq drops 10x while total escaping energy is unchanged.
    //    Scores MUST stay invariant in BOTH statMinCount=1 and statMinCount=2 paths!
    for (size_t minCount : {size_t{1}, size_t{2}}) {
        Config CfgInv = CfgCollapsed;
        CfgInv.adaptiveGroupStatMinCount = minCount;

        auto ScaledRecords = Records;
        for (auto& s : ScaledRecords) {
            if (s.cellID == 101) {
                if (s.weightSq == 0.0)
                    s.weightSq = s.energy * s.energy;
                s.weightSq *= 0.1;
            }
        }
        // Also normalize baseline so g==3 uses explicit weightSq matching ScaledRecords
        auto BaseRecords = Records;
        for (auto& s : BaseRecords) {
            if (s.cellID == 101 && s.weightSq == 0.0)
                s.weightSq = s.energy * s.energy;
        }
        auto ScaledEmission = LocalEmission;
        for (auto& em : ScaledEmission)
            if (em.cellID == 101)
                em.photons *= 10;

        AdaptiveGroupSourceState BaseState, BoostedState;
        UpdateAdaptiveSourceGroupScores(BaseRecords, Quality, CfgInv, BaseState, Rank, Ranks, LocalEmission);
        UpdateAdaptiveSourceGroupScores(ScaledRecords, Quality, CfgInv, BoostedState, Rank, Ranks, ScaledEmission);
        AdaptiveGroupSourceState const GBase = Full(BaseState);
        AdaptiveGroupSourceState const GBoost = Full(BoostedState);

        bool InvOk = (GBase.cellScoreFromGroups.size() == GBoost.cellScoreFromGroups.size()) &&
                     !GBase.cellScoreFromGroups.empty();
        if (Rank == 0 && InvOk) {
            for (auto const& kv : GBase.cellScoreFromGroups) {
                auto const it = GBoost.cellScoreFromGroups.find(kv.first);
                if (it == GBoost.cellScoreFromGroups.end() || !Close(it->second, kv.second))
                    InvOk = false;
            }
            for (auto const& kv : GBase.scoreByCellGroup) {
                auto const it = GBoost.scoreByCellGroup.find(kv.first);
                if (it == GBoost.scoreByCellGroup.end() || it->second.size() != kv.second.size()) {
                    InvOk = false;
                    continue;
                }
                for (size_t g = 0; g < kv.second.size(); ++g)
                    if (!Close(it->second[g], kv.second[g]))
                        InvOk = false;
            }
        }
        CheckRoot(InvOk, "emittedPhotonsFor preserves allocation-invariance under 10x boost (statMinCount=" +
                             std::to_string(minCount) + ")");
    }
}

void TestTier3CombinedNormalizationAndTargetCap() {
    // 3. Balanced groupState:integratedState normalization in BuildCombinedSourceScoresForIMC
    AdaptiveSourceState IntState;
    AdaptiveGroupSourceState GrpState;
    // Sharded across ranks by AdaptiveCellOwner:
    // Integrated total = 0.4 + 0.6 = 1.0
    // Group total = 20.0 + 30.0 + 50.0 = 100.0 (100x larger!)
    auto putInt = [&](size_t cid, double val) {
        if (AdaptiveCellOwner(cid, Ranks) == Rank)
            IntState.scoreByCellID[cid] = val;
    };
    auto putGrp = [&](size_t cid, double val) {
        if (AdaptiveCellOwner(cid, Ranks) == Rank) {
            GrpState.cellScoreFromGroups[cid] = val;
            GrpState.scoreByCellGroup[cid] = {val, 0.0, 0.0, 0.0};
        }
    };
    putInt(10, 0.4);
    putInt(11, 0.6);
    putGrp(10, 20.0);
    putGrp(11, 30.0);
    putGrp(12, 50.0);
    RefreshGlobalLearnedCells(IntState);
    RefreshGlobalGroupScoreCells(GrpState);

    // Default 1:1 weight: group scale = 1.0 / 100.0 = 0.01
    // Expected: cell 10 -> 0.4 + 0.2 = 0.6, cell 11 -> 0.6 + 0.3 = 0.9, cell 12 -> 0.5; total = 2.0
    auto const Combined1 = BuildCombinedSourceScoresForIMC(IntState, GrpState, 1.0);
    double localSum1 = 0.0;
    bool localVals1Ok = true;
    for (auto const& kv : Combined1) {
        localSum1 += kv.second;
        if (kv.first == 10 && !Close(kv.second, 0.6)) localVals1Ok = false;
        if (kv.first == 11 && !Close(kv.second, 0.9)) localVals1Ok = false;
        if (kv.first == 12 && !Close(kv.second, 0.5)) localVals1Ok = false;
    }
    double globalSum1 = localSum1;
    int allVals1Ok = localVals1Ok ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &globalSum1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &allVals1Ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    Check(allVals1Ok == 1 && Close(globalSum1, 2.0),
          "BuildCombinedSourceScoresForIMC balances 100x groupState to 1:1 with integratedState");

    // Custom 2:1 weight: group scale = 2.0 / 100.0 = 0.02 -> total = 3.0
    auto const Combined2 = BuildCombinedSourceScoresForIMC(IntState, GrpState, 2.0);
    double localSum2 = 0.0;
    for (auto const& kv : Combined2)
        localSum2 += kv.second;
    double globalSum2 = localSum2;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &globalSum2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    Check(Close(globalSum2, 3.0),
          "BuildCombinedSourceScoresForIMC honors custom groupToIntegratedWeight=2.0");

    // Edge cases: empty integrated leaves group unscaled; empty group leaves integrated unscaled.
    AdaptiveSourceState EmptyInt;
    AdaptiveGroupSourceState EmptyGrp;
    auto const OnlyGrp = BuildCombinedSourceScoresForIMC(EmptyInt, GrpState, 1.0);
    double sumOnlyGrp = 0.0;
    for (auto const& kv : OnlyGrp) sumOnlyGrp += kv.second;
    auto const OnlyInt = BuildCombinedSourceScoresForIMC(IntState, EmptyGrp, 1.0);
    double sumOnlyInt = 0.0;
    for (auto const& kv : OnlyInt) sumOnlyInt += kv.second;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &sumOnlyGrp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &sumOnlyInt, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    Check(Close(sumOnlyGrp, 100.0) && Close(sumOnlyInt, 1.0),
          "BuildCombinedSourceScoresForIMC preserves single-map inputs unchanged");

    // 4. Fix #5c: volumeEmissionTargetPacketsPerGen hard cap in BuildNeymanSourceAllocation
    auto buildShardedScores = [](size_t nTotal) {
        std::unordered_map<size_t, double> shard;
        for (size_t i = 0; i < nTotal; ++i) {
            size_t const cid = 1000 + i;
            if (AdaptiveCellOwner(cid, Ranks) == Rank) {
                double const t = static_cast<double>(i + 1) / static_cast<double>(nTotal);
                shard[cid] = 1e-3 + t * t * t;
            }
        }
        return shard;
    };

    Config CfgAlloc;
    CfgAlloc.volumeEmissionEnabled = true;
    CfgAlloc.adaptiveSourceLearnedPhotonsPerCellBudget = 50;
    CfgAlloc.adaptiveSourceLearnedMinPhotons = 2;
    CfgAlloc.adaptiveSourceLearnedMaxPhotons = 500;
    CfgAlloc.volumeEmissionLearnedPhotonsPerCellBudget = 50;
    CfgAlloc.volumeEmissionLearnedMinPhotons = 2;
    CfgAlloc.volumeEmissionLearnedMaxPhotons = 500;
    CfgAlloc.adaptiveSourceScorePower = 0.5;
    CfgAlloc.volumeEmissionTargetPacketsPerGen = 0;

    auto const Scores100 = buildShardedScores(100);
    auto const PlanUncapped = BuildNeymanSourceAllocation(Scores100, CfgAlloc, nullptr);
    Check(PlanUncapped.cells == 100 &&
          PlanUncapped.totalPhotons >= 4800 && PlanUncapped.totalPhotons <= 5200,
          "BuildNeymanSourceAllocation uncapped (target=0) preserves budget*cells");

    CfgAlloc.volumeEmissionTargetPacketsPerGen = 1000;
    auto const PlanCap100 = BuildNeymanSourceAllocation(Scores100, CfgAlloc, nullptr);
    bool Bounds100Ok = true;
    for (auto const& kv : PlanCap100.photonsByCell) {
        if (kv.second < 2.0 - 1e-12 || kv.second > 500.0 + 1e-12)
            Bounds100Ok = false;
    }
    int AllBounds100Ok = Bounds100Ok ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &AllBounds100Ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    Check(PlanCap100.cells == 100 && PlanCap100.totalPhotons <= 1000 &&
          PlanCap100.totalPhotons >= 900 && AllBounds100Ok == 1 &&
          PlanCap100.maxPhotons > PlanCap100.minPhotons,
          "volumeEmissionTargetPacketsPerGen=1000 caps 100 learned cells cleanly within [min, max]");

    auto const Scores200 = buildShardedScores(200);
    auto const PlanCap200 = BuildNeymanSourceAllocation(Scores200, CfgAlloc, nullptr);
    bool Bounds200Ok = true;
    for (auto const& kv : PlanCap200.photonsByCell) {
        if (kv.second < 2.0 - 1e-12 || kv.second > 500.0 + 1e-12)
            Bounds200Ok = false;
    }
    int AllBounds200Ok = Bounds200Ok ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &AllBounds200Ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    Check(PlanCap200.cells == 200 && PlanCap200.totalPhotons <= 1000 &&
          PlanCap200.totalPhotons >= 900 && AllBounds200Ok == 1,
          "volumeEmissionTargetPacketsPerGen=1000 still caps total packets when learned cells double to 200");
}
} // namespace

int main(int Argc, char* Argv[]) {
#ifdef RICH_MPI
    MPI_Init(&Argc, &Argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
    MPI_Comm_size(MPI_COMM_WORLD, &Ranks);
#else
    (void)Argc;
    (void)Argv;
#endif
    TestSourceScores();
    TestTier3CollapsedAggregationAndAllocationInvariance();
    TestTier3CombinedNormalizationAndTargetCap();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &Failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (Rank == 0) {
        std::ofstream Metrics("imc_postprocess_group_adaptation_metrics.txt");
        Metrics << "failures " << Failures << "\npass " << (Failures == 0 ? 1 : 0) << '\n';
    }
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return Failures == 0 ? 0 : 1;
}
