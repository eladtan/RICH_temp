#include "AdaptiveStatistics.hpp"
#include "source/3D/radiation/PolarizationStatistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <unordered_set>

#ifdef RICH_MPI
#include <mpi.h>
#ifdef __linux__
#include <malloc.h>
#endif
#include "source/mpi/mpi_commands.hpp"
#endif

namespace imc_postprocess_tde {

double EffectiveMeasuredLBWeightCompression(Config const& cfg)
{
    if (cfg.measuredLBWeightCompression > 0.0)
        return cfg.measuredLBWeightCompression;
    return cfg.adaptiveSourceCells ? 1.0 : 0.5;
}

RankStepImbalance ComputeRankStepImbalance(
    std::string const& label,
    size_t gen,
    std::vector<size_t> const& localSteps,
    int rank)
{
    RankStepImbalance out;
    for (size_t s : localSteps)
        out.localSteps += static_cast<unsigned long long>(s);

#ifdef RICH_MPI
    unsigned long long globalSteps = out.localSteps;
    MPI_Allreduce(MPI_IN_PLACE, &globalSteps, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    out.globalSteps = globalSteps;

    double localStepsD = static_cast<double>(out.localSteps);
    MPI_Allreduce(&localStepsD, &out.maxRankSteps, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    int mpiSize = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    out.meanRankSteps = static_cast<double>(out.globalSteps) / std::max(mpiSize, 1);
#else
    out.globalSteps = out.localSteps;
    out.maxRankSteps = static_cast<double>(out.localSteps);
    out.meanRankSteps = static_cast<double>(out.localSteps);
#endif

    out.maxOverMean = (out.meanRankSteps > 0.0)
        ? out.maxRankSteps / out.meanRankSteps : 0.0;
    if (rank == 0) {
        std::cout << label << " rank_step_imbalance after generation " << (gen + 1)
                  << ": global_steps=" << out.globalSteps
                  << " mean_rank_steps=" << out.meanRankSteps
                  << " max_rank_steps=" << out.maxRankSteps
                  << " max_over_mean=" << out.maxOverMean
                  << std::endl;
    }

    // Whether the busiest rank is busy because of one indivisible cell or
    // because it holds many costly cells.
    double localMaxCellSteps = 0.0;
    double localActiveCells = 0.0;
    for (size_t s : localSteps) {
        localMaxCellSteps = std::max(localMaxCellSteps, static_cast<double>(s));
        if (s > 0)
            localActiveCells += 1.0;
    }
    double globalMaxCellSteps = localMaxCellSteps;
    double busiestDetail[4] = {0.0, 0.0, 0.0, 0.0};
#ifdef RICH_MPI
    struct { double value; int rank; } localLoad{static_cast<double>(out.localSteps), rank}, busiest{0.0, 0};
    MPI_Allreduce(&localLoad, &busiest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    MPI_Reduce(rank == 0 ? MPI_IN_PLACE : &globalMaxCellSteps, &globalMaxCellSteps, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == busiest.rank) {
        busiestDetail[0] = static_cast<double>(localSteps.size());
        busiestDetail[1] = localActiveCells;
        busiestDetail[2] = localMaxCellSteps;
        busiestDetail[3] = static_cast<double>(busiest.rank);
    }
    MPI_Reduce(rank == 0 ? MPI_IN_PLACE : busiestDetail, busiestDetail, 4,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#else
    busiestDetail[0] = static_cast<double>(localSteps.size());
    busiestDetail[1] = localActiveCells;
    busiestDetail[2] = localMaxCellSteps;
#endif
    if (rank == 0) {
        std::cout << label << " RANK_STEP_DETAIL gen=" << (gen + 1)
                  << " busiest_rank=" << static_cast<long long>(busiestDetail[3])
                  << " busiest_cells=" << busiestDetail[0]
                  << " busiest_active_cells=" << busiestDetail[1]
                  << " busiest_max_cell_steps=" << busiestDetail[2]
                  << " busiest_max_cell_share="
                  << (out.maxRankSteps > 0.0 ? busiestDetail[2] / out.maxRankSteps : 0.0)
                  << " global_max_cell_steps=" << globalMaxCellSteps
                  << " global_max_cell_over_mean_rank="
                  << (out.meanRankSteps > 0.0 ? globalMaxCellSteps / out.meanRankSteps : 0.0)
                  << std::endl;
    }
    return out;
}

bool AdaptiveLBCooldownSatisfied(AdaptiveSourceState const& state,
                                 Config const& cfg,
                                 size_t gen)
{
    if (state.lastAdaptiveMeasuredLBGeneration == std::numeric_limits<size_t>::max())
        return true;
    return gen >= state.lastAdaptiveMeasuredLBGeneration + cfg.adaptiveLBCooldownGenerations;
}

void AppendZeroVtkScalar(std::ofstream& file, std::string const& name, size_t n)
{
    file << "SCALARS " << name << " double 1\n"
         << "LOOKUP_TABLE default\n";
    for (size_t i = 0; i < n; ++i)
        file << 0.0 << "\n";
}

struct PackedSourceEscapeStat
{
    unsigned long long cellID = 0;
    unsigned long long observerIndex = 0;
    double weightSq = 0.0;
    double maxWeight = 0.0;
    double energy = 0.0;
    unsigned long long count = 0;
};

struct PackedAdaptiveScoreDelta
{
    unsigned long long cellID = 0;
    double delta = 0.0;
};

struct PackedSourceGroupEscapeStat
{
    unsigned long long cellID = 0;
    unsigned long long observerIndex = 0;
    unsigned long long groupIndex = 0;
    double weightSq = 0.0;
    double maxWeight = 0.0;
    double energy = 0.0;
    unsigned long long count = 0;
};

struct PackedAdaptiveCellGroupScoreDelta
{
    unsigned long long cellID = 0;
    unsigned long long groupIndex = 0;
    double delta = 0.0;
};

struct PackedCollapsedCellGroupStat
{
    unsigned long long cellID = 0;
    unsigned long long groupIndex = 0;
    double contribE = 0.0;
    double contribW2 = 0.0;
    unsigned long long statCount = 0;
};

static_assert(std::is_trivially_copyable<PackedCollapsedCellGroupStat>::value,
              "PackedCollapsedCellGroupStat must be trivially copyable for MPI_BYTE exchange");

struct LocalCollapsedCellGroupStat
{
    size_t cellID = 0;
    size_t groupIndex = 0;
    double contribE = 0.0;
    double contribW2 = 0.0;
    double rawEnergy = 0.0;
    unsigned long long statCount = 0;
};

void AccumulateAdaptiveGroupSourceSummary(
    AdaptiveGroupSourceUpdateSummary& total,
    AdaptiveGroupSourceUpdateSummary const& gen)
{
    // fallbackToIntegratedPath of the total means some included generation
    // fell back; the current generation's state is reported separately.
    if (gen.fallbackToIntegratedPath) {
        total.fallbackToIntegratedPath = true;
        total.fallbackReason = gen.fallbackReason;
    }
    total.localStatsAfterPrune += gen.localStatsAfterPrune;
    total.localStatsDropped += gen.localStatsDropped;
    total.maxLocalSourceGroupStats =
        std::max(total.maxLocalSourceGroupStats, gen.maxLocalSourceGroupStats);
    total.passedStats += gen.passedStats;
    total.mpiStatsExchanged += gen.mpiStatsExchanged;
    total.maxReceivedShardStats =
        std::max(total.maxReceivedShardStats, gen.maxReceivedShardStats);
    total.maxPackedBytes = std::max(total.maxPackedBytes, gen.maxPackedBytes);
}

uint64_t SplitMix64(uint64_t x);

struct AdaptivePairKey
{
    size_t observerIndex = 0;
    size_t cellID = 0;

    bool operator==(AdaptivePairKey const& other) const
    {
        return observerIndex == other.observerIndex && cellID == other.cellID;
    }
};

struct AdaptivePairKeyHash
{
    size_t operator()(AdaptivePairKey const& key) const
    {
        uint64_t x = static_cast<uint64_t>(key.cellID);
        x ^= static_cast<uint64_t>(key.observerIndex) + 0x9e3779b97f4a7c15ULL +
             (x << 6) + (x >> 2);
        return static_cast<size_t>(SplitMix64(x));
    }
};

struct AdaptiveSourceGroupKey
{
    size_t observerIndex = 0;
    size_t groupIndex = 0;
    size_t cellID = 0;

    bool operator==(AdaptiveSourceGroupKey const& other) const
    {
        return observerIndex == other.observerIndex
            && groupIndex == other.groupIndex
            && cellID == other.cellID;
    }
};

struct AdaptiveSourceGroupKeyHash
{
    size_t operator()(AdaptiveSourceGroupKey const& key) const
    {
        uint64_t x = static_cast<uint64_t>(key.cellID);
        x ^= static_cast<uint64_t>(key.observerIndex) + 0x9e3779b97f4a7c15ULL +
             (x << 6) + (x >> 2);
        x ^= static_cast<uint64_t>(key.groupIndex) + 0x9e3779b97f4a7c15ULL +
             (x << 6) + (x >> 2);
        return static_cast<size_t>(SplitMix64(x));
    }
};

struct AdaptiveCellGroupKey
{
    size_t cellID = 0;
    size_t groupIndex = 0;

    bool operator==(AdaptiveCellGroupKey const& other) const
    {
        return cellID == other.cellID && groupIndex == other.groupIndex;
    }
};

struct AdaptiveCellGroupKeyHash
{
    size_t operator()(AdaptiveCellGroupKey const& key) const
    {
        uint64_t x = static_cast<uint64_t>(key.cellID);
        x ^= static_cast<uint64_t>(key.groupIndex) + 0x9e3779b97f4a7c15ULL +
             (x << 6) + (x >> 2);
        return static_cast<size_t>(SplitMix64(x));
    }
};

uint64_t SplitMix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int AdaptiveCellOwner(size_t cellID, int ranks)
{
    if (ranks <= 1)
        return 0;
    return static_cast<int>(SplitMix64(static_cast<uint64_t>(cellID)) %
                            static_cast<uint64_t>(ranks));
}

int CheckedByteCount(size_t count, size_t elementSize, std::string const& label)
{
    unsigned long long bytes =
        static_cast<unsigned long long>(count) * static_cast<unsigned long long>(elementSize);
    if (bytes > static_cast<unsigned long long>(std::numeric_limits<int>::max()))
        throw UniversalError(label + " too large for MPI byte count");
    return static_cast<int>(bytes);
}

int CheckedByteTotal(unsigned long long bytes, std::string const& label)
{
    if (bytes > static_cast<unsigned long long>(std::numeric_limits<int>::max()))
        throw UniversalError(label + " total too large for MPI byte displacements");
    return static_cast<int>(bytes);
}

PackedSourceEscapeStat PackSourceEscapeStat(SphericalObserver::SourceCellEscapeStat const& s)
{
    PackedSourceEscapeStat p;
    p.cellID = static_cast<unsigned long long>(s.cellID);
    p.observerIndex = static_cast<unsigned long long>(s.observerIndex);
    p.energy = s.energy;
    p.count = static_cast<unsigned long long>(s.count);
    p.weightSq = s.weightSq;
    p.maxWeight = s.maxWeight;
    return p;
}

SphericalObserver::SourceCellEscapeStat UnpackSourceEscapeStat(PackedSourceEscapeStat const& p)
{
    SphericalObserver::SourceCellEscapeStat s;
    s.cellID = static_cast<size_t>(p.cellID);
    s.observerIndex = static_cast<size_t>(p.observerIndex);
    s.energy = p.energy;
    s.count = static_cast<size_t>(p.count);
    s.weightSq = p.weightSq;
    s.maxWeight = p.maxWeight;
    return s;
}

PackedSourceGroupEscapeStat PackSourceGroupEscapeStat(
    SphericalObserver::SourceCellGroupEscapeStat const& s)
{
    PackedSourceGroupEscapeStat p;
    p.cellID = static_cast<unsigned long long>(s.cellID);
    p.observerIndex = static_cast<unsigned long long>(s.observerIndex);
    p.groupIndex = static_cast<unsigned long long>(s.groupIndex);
    p.energy = s.energy;
    p.count = static_cast<unsigned long long>(s.count);
    p.weightSq = s.weightSq;
    p.maxWeight = s.maxWeight;
    return p;
}

std::vector<PackedSourceGroupEscapeStat>
ExchangeSourceGroupStatsByCellOwner(
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> const& localStats,
    AdaptiveGroupSourceUpdateSummary& summary)
{
    summary.maxLocalSourceGroupStats =
        static_cast<unsigned long long>(localStats.size());

#ifdef RICH_MPI
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::vector<size_t> sendElements(static_cast<size_t>(ranks), 0);
    size_t sendTotal = 0;
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        int owner = AdaptiveCellOwner(s.cellID, ranks);
        ++sendElements[static_cast<size_t>(owner)];
        ++sendTotal;
    }

    std::vector<int> sendCounts(static_cast<size_t>(ranks), 0);
    std::vector<int> recvCounts(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r) {
        sendCounts[static_cast<size_t>(r)] =
            CheckedByteCount(sendElements[static_cast<size_t>(r)],
                             sizeof(PackedSourceGroupEscapeStat),
                             "Adaptive source-group shard");
    }
    MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);

    std::vector<int> sendDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> recvDispls(static_cast<size_t>(ranks), 0);
    unsigned long long totalSendBytes64 = 0;
    unsigned long long totalRecvBytes64 = 0;
    for (int r = 0; r < ranks; ++r) {
        sendDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalSendBytes64, "Adaptive source-group shard send");
        recvDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalRecvBytes64, "Adaptive source-group shard receive");
        totalSendBytes64 += static_cast<unsigned long long>(sendCounts[static_cast<size_t>(r)]);
        totalRecvBytes64 += static_cast<unsigned long long>(recvCounts[static_cast<size_t>(r)]);
    }
    int const totalSendBytes = CheckedByteTotal(totalSendBytes64,
                                                "Adaptive source-group shard send");
    int const totalRecvBytes = CheckedByteTotal(totalRecvBytes64,
                                                "Adaptive source-group shard receive");

    std::vector<PackedSourceGroupEscapeStat> sendData(sendTotal);
    std::vector<size_t> nextSendIndex(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r)
        nextSendIndex[static_cast<size_t>(r)] =
            static_cast<size_t>(sendDispls[static_cast<size_t>(r)]) /
            sizeof(PackedSourceGroupEscapeStat);
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        int owner = AdaptiveCellOwner(s.cellID, ranks);
        sendData[nextSendIndex[static_cast<size_t>(owner)]++] =
            PackSourceGroupEscapeStat(s);
    }

    std::vector<PackedSourceGroupEscapeStat> recvData(
        static_cast<size_t>(totalRecvBytes) / sizeof(PackedSourceGroupEscapeStat));
    MPI_Alltoallv(sendData.empty() ? nullptr : sendData.data(), sendCounts.data(),
                  sendDispls.data(), MPI_BYTE,
                  recvData.empty() ? nullptr : recvData.data(), recvCounts.data(),
                  recvDispls.data(), MPI_BYTE, MPI_COMM_WORLD);

    unsigned long long localPairs = static_cast<unsigned long long>(localStats.size());
    unsigned long long recvPairs = static_cast<unsigned long long>(recvData.size());
    unsigned long long packedBytes = totalSendBytes64 + totalRecvBytes64;
    MPI_Allreduce(&localPairs, &summary.maxLocalSourceGroupStats, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&recvPairs, &summary.maxReceivedShardStats, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&recvPairs, &summary.mpiStatsExchanged, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&packedBytes, &summary.maxPackedBytes, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    (void)totalSendBytes;
    return recvData;
#else
    std::vector<PackedSourceGroupEscapeStat> result;
    result.reserve(localStats.size());
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        result.push_back(PackSourceGroupEscapeStat(s));
    }
    summary.maxReceivedShardStats = static_cast<unsigned long long>(result.size());
    summary.mpiStatsExchanged = static_cast<unsigned long long>(result.size());
    summary.maxPackedBytes =
        static_cast<unsigned long long>(result.size()) *
        sizeof(PackedSourceGroupEscapeStat);
    return result;
#endif
}

PackedCollapsedCellGroupStat PackCollapsedCellGroupStat(
    LocalCollapsedCellGroupStat const& s)
{
    PackedCollapsedCellGroupStat p;
    p.cellID = static_cast<unsigned long long>(s.cellID);
    p.groupIndex = static_cast<unsigned long long>(s.groupIndex);
    p.contribE = s.contribE;
    p.contribW2 = s.contribW2;
    p.statCount = s.statCount;
    return p;
}

std::vector<PackedCollapsedCellGroupStat>
ExchangeCollapsedCellGroupStatsByCellOwner(
    std::vector<LocalCollapsedCellGroupStat> const& localStats,
    AdaptiveGroupSourceUpdateSummary& summary)
{
    summary.maxLocalSourceGroupStats =
        static_cast<unsigned long long>(localStats.size());

#ifdef RICH_MPI
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::vector<size_t> sendElements(static_cast<size_t>(ranks), 0);
    size_t sendTotal = 0;
    for (auto const& s : localStats) {
        if (s.statCount == 0 ||
            !(s.contribE > 0.0 || s.contribW2 > 0.0) ||
            !std::isfinite(s.contribE) || !std::isfinite(s.contribW2))
            continue;
        int const owner = AdaptiveCellOwner(s.cellID, ranks);
        ++sendElements[static_cast<size_t>(owner)];
        ++sendTotal;
    }

    std::vector<int> sendCounts(static_cast<size_t>(ranks), 0);
    std::vector<int> recvCounts(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r) {
        sendCounts[static_cast<size_t>(r)] =
            CheckedByteCount(sendElements[static_cast<size_t>(r)],
                             sizeof(PackedCollapsedCellGroupStat),
                             "Adaptive collapsed source-group shard");
    }
    MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);

    std::vector<int> sendDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> recvDispls(static_cast<size_t>(ranks), 0);
    unsigned long long totalSendBytes64 = 0;
    unsigned long long totalRecvBytes64 = 0;
    for (int r = 0; r < ranks; ++r) {
        sendDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalSendBytes64, "Adaptive collapsed source-group shard send");
        recvDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalRecvBytes64, "Adaptive collapsed source-group shard receive");
        totalSendBytes64 += static_cast<unsigned long long>(sendCounts[static_cast<size_t>(r)]);
        totalRecvBytes64 += static_cast<unsigned long long>(recvCounts[static_cast<size_t>(r)]);
    }
    int const totalSendBytes = CheckedByteTotal(totalSendBytes64,
                                                "Adaptive collapsed source-group shard send");
    int const totalRecvBytes = CheckedByteTotal(totalRecvBytes64,
                                                "Adaptive collapsed source-group shard receive");

    std::vector<PackedCollapsedCellGroupStat> sendData(sendTotal);
    std::vector<size_t> nextSendIndex(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r)
        nextSendIndex[static_cast<size_t>(r)] =
            static_cast<size_t>(sendDispls[static_cast<size_t>(r)]) /
            sizeof(PackedCollapsedCellGroupStat);
    for (auto const& s : localStats) {
        if (s.statCount == 0 ||
            !(s.contribE > 0.0 || s.contribW2 > 0.0) ||
            !std::isfinite(s.contribE) || !std::isfinite(s.contribW2))
            continue;
        int const owner = AdaptiveCellOwner(s.cellID, ranks);
        sendData[nextSendIndex[static_cast<size_t>(owner)]++] =
            PackCollapsedCellGroupStat(s);
    }

    std::vector<PackedCollapsedCellGroupStat> recvData(
        static_cast<size_t>(totalRecvBytes) / sizeof(PackedCollapsedCellGroupStat));
    MPI_Alltoallv(sendData.empty() ? nullptr : sendData.data(), sendCounts.data(),
                  sendDispls.data(), MPI_BYTE,
                  recvData.empty() ? nullptr : recvData.data(), recvCounts.data(),
                  recvDispls.data(), MPI_BYTE, MPI_COMM_WORLD);

    unsigned long long localPairs = static_cast<unsigned long long>(localStats.size());
    unsigned long long recvPairs = static_cast<unsigned long long>(recvData.size());
    unsigned long long packedBytes = totalSendBytes64 + totalRecvBytes64;
    MPI_Allreduce(&localPairs, &summary.maxLocalSourceGroupStats, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&recvPairs, &summary.maxReceivedShardStats, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&recvPairs, &summary.mpiStatsExchanged, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&packedBytes, &summary.maxPackedBytes, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    (void)totalSendBytes;
    return recvData;
#else
    std::vector<PackedCollapsedCellGroupStat> result;
    result.reserve(localStats.size());
    for (auto const& s : localStats) {
        if (s.statCount == 0 ||
            !(s.contribE > 0.0 || s.contribW2 > 0.0) ||
            !std::isfinite(s.contribE) || !std::isfinite(s.contribW2))
            continue;
        result.push_back(PackCollapsedCellGroupStat(s));
    }
    summary.maxReceivedShardStats = static_cast<unsigned long long>(result.size());
    summary.mpiStatsExchanged = static_cast<unsigned long long>(result.size());
    summary.maxPackedBytes =
        static_cast<unsigned long long>(result.size()) *
        sizeof(PackedCollapsedCellGroupStat);
    return result;
#endif
}

std::vector<PackedSourceEscapeStat>
ExchangeSourceStatsByCellOwner(std::vector<SphericalObserver::SourceCellEscapeStat> const& localStats,
                               AdaptiveSourceUpdateSummary& summary)
{
    summary.maxLocalSourcePairs = static_cast<unsigned long long>(localStats.size());

#ifdef RICH_MPI
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::vector<size_t> sendElements(static_cast<size_t>(ranks), 0);
    size_t sendTotal = 0;
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        int owner = AdaptiveCellOwner(s.cellID, ranks);
        ++sendElements[static_cast<size_t>(owner)];
        ++sendTotal;
    }

    std::vector<int> sendCounts(static_cast<size_t>(ranks), 0);
    std::vector<int> recvCounts(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r) {
        sendCounts[static_cast<size_t>(r)] =
            CheckedByteCount(sendElements[static_cast<size_t>(r)],
                             sizeof(PackedSourceEscapeStat),
                             "Adaptive source shard");
    }
    MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> sendDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> recvDispls(static_cast<size_t>(ranks), 0);
    unsigned long long totalSendBytes64 = 0;
    unsigned long long totalRecvBytes64 = 0;
    for (int r = 0; r < ranks; ++r) {
        sendDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalSendBytes64, "Adaptive source shard send");
        recvDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(totalRecvBytes64, "Adaptive source shard receive");
        totalSendBytes64 += static_cast<unsigned long long>(sendCounts[static_cast<size_t>(r)]);
        totalRecvBytes64 += static_cast<unsigned long long>(recvCounts[static_cast<size_t>(r)]);
    }
    int const totalSendBytes = CheckedByteTotal(totalSendBytes64, "Adaptive source shard send");
    int const totalRecvBytes = CheckedByteTotal(totalRecvBytes64, "Adaptive source shard receive");

    std::vector<PackedSourceEscapeStat> sendData(sendTotal);
    std::vector<size_t> nextSendIndex(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r)
        nextSendIndex[static_cast<size_t>(r)] =
            static_cast<size_t>(sendDispls[static_cast<size_t>(r)]) / sizeof(PackedSourceEscapeStat);
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        int owner = AdaptiveCellOwner(s.cellID, ranks);
        sendData[nextSendIndex[static_cast<size_t>(owner)]++] = PackSourceEscapeStat(s);
    }
    std::vector<PackedSourceEscapeStat> recvData(static_cast<size_t>(totalRecvBytes) /
                                                 sizeof(PackedSourceEscapeStat));

    MPI_Alltoallv(sendData.empty() ? nullptr : sendData.data(), sendCounts.data(),
                  sendDispls.data(), MPI_BYTE,
                  recvData.empty() ? nullptr : recvData.data(), recvCounts.data(),
                  recvDispls.data(), MPI_BYTE, MPI_COMM_WORLD);

    unsigned long long localPairs = static_cast<unsigned long long>(localStats.size());
    unsigned long long recvPairs = static_cast<unsigned long long>(recvData.size());
    unsigned long long packedBytes = totalSendBytes64 + totalRecvBytes64;
    MPI_Allreduce(&localPairs, &summary.maxLocalSourcePairs, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&recvPairs, &summary.maxReceivedShardPairs, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&packedBytes, &summary.maxPackedBytes, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
    return recvData;
#else
    std::vector<PackedSourceEscapeStat> result;
    result.reserve(localStats.size());
    for (auto const& s : localStats) {
        if (!(s.energy > 0.0) || s.count == 0 || !std::isfinite(s.energy))
            continue;
        result.push_back(PackSourceEscapeStat(s));
    }
    summary.maxReceivedShardPairs = static_cast<unsigned long long>(result.size());
    summary.maxPackedBytes =
        static_cast<unsigned long long>(result.size()) * sizeof(PackedSourceEscapeStat);
    return result;
#endif
}

struct PackedSourceCellEmission
{
    unsigned long long cellID = 0;
    unsigned long long photons = 0;
};

// Send each emitting cell's packet count to the rank that owns that cell's
// adaptive score (same hash as the escape statistics), so the owner can put
// measured weight-squared and emitted count side by side.
std::unordered_map<size_t, unsigned long long>
ExchangeSourceCellEmissionByOwner(std::vector<SourceCellEmission> const& localEmission)
{
    std::unordered_map<size_t, unsigned long long> result;
#ifdef RICH_MPI
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::vector<size_t> sendElements(static_cast<size_t>(ranks), 0);
    for (auto const& e : localEmission) {
        if (e.photons == 0)
            continue;
        ++sendElements[static_cast<size_t>(AdaptiveCellOwner(e.cellID, ranks))];
    }
    std::vector<int> sendCounts(static_cast<size_t>(ranks), 0);
    std::vector<int> recvCounts(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r)
        sendCounts[static_cast<size_t>(r)] = CheckedByteCount(
            sendElements[static_cast<size_t>(r)], sizeof(PackedSourceCellEmission),
            "Adaptive source emission shard");
    MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> sendDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> recvDispls(static_cast<size_t>(ranks), 0);
    unsigned long long totalSend64 = 0;
    unsigned long long totalRecv64 = 0;
    for (int r = 0; r < ranks; ++r) {
        sendDispls[static_cast<size_t>(r)] = CheckedByteTotal(totalSend64, "Adaptive source emission send");
        recvDispls[static_cast<size_t>(r)] = CheckedByteTotal(totalRecv64, "Adaptive source emission receive");
        totalSend64 += static_cast<unsigned long long>(sendCounts[static_cast<size_t>(r)]);
        totalRecv64 += static_cast<unsigned long long>(recvCounts[static_cast<size_t>(r)]);
    }
    int const totalRecvBytes = CheckedByteTotal(totalRecv64, "Adaptive source emission receive");

    std::vector<PackedSourceCellEmission> sendData(
        static_cast<size_t>(totalSend64) / sizeof(PackedSourceCellEmission));
    std::vector<size_t> next(static_cast<size_t>(ranks), 0);
    for (int r = 0; r < ranks; ++r)
        next[static_cast<size_t>(r)] =
            static_cast<size_t>(sendDispls[static_cast<size_t>(r)]) / sizeof(PackedSourceCellEmission);
    for (auto const& e : localEmission) {
        if (e.photons == 0)
            continue;
        int const owner = AdaptiveCellOwner(e.cellID, ranks);
        PackedSourceCellEmission p;
        p.cellID = static_cast<unsigned long long>(e.cellID);
        p.photons = static_cast<unsigned long long>(e.photons);
        sendData[next[static_cast<size_t>(owner)]++] = p;
    }
    std::vector<PackedSourceCellEmission> recvData(
        static_cast<size_t>(totalRecvBytes) / sizeof(PackedSourceCellEmission));
    MPI_Alltoallv(sendData.empty() ? nullptr : sendData.data(), sendCounts.data(),
                  sendDispls.data(), MPI_BYTE,
                  recvData.empty() ? nullptr : recvData.data(), recvCounts.data(),
                  recvDispls.data(), MPI_BYTE, MPI_COMM_WORLD);
    result.reserve(recvData.size());
    for (auto const& p : recvData)
        result[static_cast<size_t>(p.cellID)] += p.photons;
#else
    result.reserve(localEmission.size());
    for (auto const& e : localEmission)
        if (e.photons > 0)
            result[e.cellID] += static_cast<unsigned long long>(e.photons);
#endif
    return result;
}

// ---------------------------------------------------------------------------
// Sharded learned-cell maps
//
// The learned scores (AdaptiveSourceState::scoreByCellID and the group-layer
// maps) live only on the rank AdaptiveCellOwner names for each cell ID, which
// is also where their updates are computed. A rank that needs the value of
// one of its own (decomposition-local) cells asks the owner for it.
// ---------------------------------------------------------------------------

namespace {

// Values of the sharded map `shard` for the cell IDs in `wanted`, fetched
// from their owners; IDs without an entry at their owner are left out.
// Collective. V must be trivially copyable.
template <typename V>
std::unordered_map<size_t, V> FetchShardedValues(
    std::unordered_map<size_t, V> const& shard,
    std::vector<size_t> const& wanted)
{
    static_assert(std::is_trivially_copyable<V>::value,
                  "sharded values travel as raw bytes");
    std::unordered_map<size_t, V> result;
#ifdef RICH_MPI
    int ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    std::vector<int> requestCounts(static_cast<size_t>(ranks), 0);
    for (size_t const id : wanted)
        ++requestCounts[static_cast<size_t>(AdaptiveCellOwner(id, ranks))];
    std::vector<int> servedCounts(static_cast<size_t>(ranks), 0);
    MPI_Alltoall(requestCounts.data(), 1, MPI_INT, servedCounts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
    std::vector<int> requestDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> servedDispls(static_cast<size_t>(ranks), 0);
    unsigned long long requestTotal = 0;
    unsigned long long servedTotal = 0;
    for (int r = 0; r < ranks; ++r) {
        requestDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(requestTotal, "Learned-score request");
        servedDispls[static_cast<size_t>(r)] =
            CheckedByteTotal(servedTotal, "Learned-score request served");
        requestTotal += static_cast<unsigned long long>(requestCounts[static_cast<size_t>(r)]);
        servedTotal += static_cast<unsigned long long>(servedCounts[static_cast<size_t>(r)]);
    }
    std::vector<unsigned long long> requestIDs(static_cast<size_t>(requestTotal));
    {
        std::vector<int> next(requestDispls);
        for (size_t const id : wanted) {
            int const owner = AdaptiveCellOwner(id, ranks);
            requestIDs[static_cast<size_t>(next[static_cast<size_t>(owner)]++)] =
                static_cast<unsigned long long>(id);
        }
    }
    std::vector<unsigned long long> servedIDs(static_cast<size_t>(servedTotal));
    MPI_Alltoallv(requestIDs.empty() ? nullptr : requestIDs.data(), requestCounts.data(),
                  requestDispls.data(), MPI_UNSIGNED_LONG_LONG,
                  servedIDs.empty() ? nullptr : servedIDs.data(), servedCounts.data(),
                  servedDispls.data(), MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);

    // Answers in request order: a found flag and the value for every ID.
    std::vector<unsigned char> servedFound(servedIDs.size(), 0);
    std::vector<V> servedValues(servedIDs.size());
    for (size_t i = 0; i < servedIDs.size(); ++i) {
        auto const it = shard.find(static_cast<size_t>(servedIDs[i]));
        if (it == shard.end())
            continue;
        servedFound[i] = 1;
        servedValues[i] = it->second;
    }
    std::vector<unsigned char> requestFound(requestIDs.size(), 0);
    MPI_Alltoallv(servedFound.empty() ? nullptr : servedFound.data(), servedCounts.data(),
                  servedDispls.data(), MPI_UNSIGNED_CHAR,
                  requestFound.empty() ? nullptr : requestFound.data(), requestCounts.data(),
                  requestDispls.data(), MPI_UNSIGNED_CHAR, MPI_COMM_WORLD);
    std::vector<int> servedBytes(static_cast<size_t>(ranks), 0);
    std::vector<int> servedByteDispls(static_cast<size_t>(ranks), 0);
    std::vector<int> requestBytes(static_cast<size_t>(ranks), 0);
    std::vector<int> requestByteDispls(static_cast<size_t>(ranks), 0);
    unsigned long long servedBytesTotal = 0;
    unsigned long long requestBytesTotal = 0;
    for (int r = 0; r < ranks; ++r) {
        size_t const ur = static_cast<size_t>(r);
        servedBytes[ur] = CheckedByteCount(static_cast<size_t>(servedCounts[ur]), sizeof(V),
                                           "Learned-score answer");
        requestBytes[ur] = CheckedByteCount(static_cast<size_t>(requestCounts[ur]), sizeof(V),
                                            "Learned-score answer received");
        servedByteDispls[ur] = CheckedByteTotal(servedBytesTotal, "Learned-score answer");
        requestByteDispls[ur] = CheckedByteTotal(requestBytesTotal, "Learned-score answer received");
        servedBytesTotal += static_cast<unsigned long long>(servedBytes[ur]);
        requestBytesTotal += static_cast<unsigned long long>(requestBytes[ur]);
    }
    std::vector<V> requestValues(requestIDs.size());
    MPI_Alltoallv(servedValues.empty() ? nullptr : static_cast<void*>(servedValues.data()),
                  servedBytes.data(), servedByteDispls.data(), MPI_BYTE,
                  requestValues.empty() ? nullptr : static_cast<void*>(requestValues.data()),
                  requestBytes.data(), requestByteDispls.data(), MPI_BYTE, MPI_COMM_WORLD);
    // Insert in the order of `wanted`, so the result does not depend on how
    // the requests were grouped by owner.
    std::vector<int> next(requestDispls);
    result.reserve(wanted.size());
    for (size_t const id : wanted) {
        int const owner = AdaptiveCellOwner(id, ranks);
        size_t const slot = static_cast<size_t>(next[static_cast<size_t>(owner)]++);
        if (requestFound[slot])
            result.emplace(id, requestValues[slot]);
    }
#else
    result.reserve(wanted.size());
    for (size_t const id : wanted) {
        auto const it = shard.find(id);
        if (it != shard.end())
            result.emplace(id, it->second);
    }
#endif
    return result;
}

int WorldSize()
{
    int ranks = 1;
#ifdef RICH_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
#endif
    return ranks;
}

std::vector<size_t> LocalCellIDs(std::vector<ComputationalCell3D> const& cells, size_t nCells)
{
    if (cells.size() < nCells) {
        UniversalError eo("Learned-score lookup has fewer cells than the decomposition");
        eo.addEntry("cells.size()", static_cast<double>(cells.size()));
        eo.addEntry("Ncells", static_cast<double>(nCells));
        throw eo;
    }
    std::vector<size_t> ids(nCells);
    for (size_t i = 0; i < nCells; ++i)
        ids[i] = cells[i].ID;
    return ids;
}

unsigned long long GlobalSum(unsigned long long value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    return value;
}

#ifdef RICH_MPI
// Gathers a vector to rank 0 (in rank order); other ranks get an empty one.
template <typename T>
std::vector<T> GatherToRoot(std::vector<T> const& local, MPI_Datatype type, char const* label)
{
    int rank = 0;
    int ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    // The gathered total must fit an int displacement; checked on every
    // rank before the gather, so an overflow stops all of them together.
    unsigned long long total64 = static_cast<unsigned long long>(local.size());
    MPI_Allreduce(MPI_IN_PLACE, &total64, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    CheckedByteTotal(total64, label);
    int const count = CheckedByteCount(local.size(), 1, label);
    std::vector<int> counts(rank == 0 ? static_cast<size_t>(ranks) : 0, 0);
    MPI_Gather(&count, 1, MPI_INT, rank == 0 ? counts.data() : nullptr, 1, MPI_INT, 0,
               MPI_COMM_WORLD);
    std::vector<int> displs(counts.size(), 0);
    unsigned long long total = 0;
    for (size_t r = 0; r < counts.size(); ++r) {
        displs[r] = CheckedByteTotal(total, label);
        total += static_cast<unsigned long long>(counts[r]);
    }
    std::vector<T> all(static_cast<size_t>(total));
    MPI_Gatherv(local.empty() ? nullptr : local.data(), count, type,
                all.empty() ? nullptr : all.data(), rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr, type, 0, MPI_COMM_WORLD);
    return all;
}
#endif

} // namespace

void RefreshGlobalLearnedCells(AdaptiveSourceState& state)
{
    state.globalLearnedCells = static_cast<size_t>(
        GlobalSum(static_cast<unsigned long long>(state.scoreByCellID.size())));
}

void RefreshGlobalGroupScoreCells(AdaptiveGroupSourceState& groupState)
{
    groupState.globalCellsWithGroupScores = static_cast<size_t>(
        GlobalSum(static_cast<unsigned long long>(groupState.scoreByCellGroup.size())));
}

std::unordered_map<size_t, double> LocalizeShardedCellValues(
    std::unordered_map<size_t, double> shard,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells)
{
    std::vector<size_t> const ids = LocalCellIDs(cells, nCells);
    if (WorldSize() == 1)
        return shard;  // every cell is local: keep the map and its order
    std::unordered_map<size_t, double> local = FetchShardedValues(shard, ids);
    // Every learned cell must be some rank's local cell, or the values that
    // reach STORM would no longer add up to the plan's totals.
    unsigned long long counts[2] = {static_cast<unsigned long long>(shard.size()),
                                    static_cast<unsigned long long>(local.size())};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (counts[0] != counts[1]) {
        UniversalError eo("Learned cells missing from the current decomposition");
        eo.addEntry("learned cells (all shards)", static_cast<double>(counts[0]));
        eo.addEntry("learned cells found among local cells", static_cast<double>(counts[1]));
        throw eo;
    }
    return local;
}

void LocalizeAdaptiveCellsControl(
    IMCPostProcessControl& control,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells)
{
    auto& adaptive = control.adaptiveCells;
    if (!adaptive.enabled)
        return;
    adaptive.scores = LocalizeShardedCellValues(std::move(adaptive.scores), cells, nCells);
    // The sum STORM's learned allocation divides by (IMCSourceProcess.hpp),
    // over the learned cells of every rank: same filter, power and map order.
    double const power = (adaptive.scorePower > 0.0 && std::isfinite(adaptive.scorePower))
        ? adaptive.scorePower : 1.0;
    double sum = 0.0;
    for (auto const& kv : adaptive.scores)
        if (std::isfinite(kv.second) && kv.second > 0.0)
            sum += std::pow(kv.second, power);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    adaptive.globalScoreSum = sum;
}

AdaptiveSourceState GatherAdaptiveSourceStateToRoot(AdaptiveSourceState const& state)
{
    AdaptiveSourceState result = state;
#ifdef RICH_MPI
    if (WorldSize() == 1)
        return result;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::vector<unsigned long long> ids;
    std::vector<double> values;
    ids.reserve(state.scoreByCellID.size());
    values.reserve(state.scoreByCellID.size());
    for (auto const& kv : state.scoreByCellID) {
        ids.push_back(static_cast<unsigned long long>(kv.first));
        values.push_back(kv.second);
    }
    std::vector<unsigned long long> const allIDs =
        GatherToRoot(ids, MPI_UNSIGNED_LONG_LONG, "Learned-score gather");
    std::vector<double> const allValues = GatherToRoot(values, MPI_DOUBLE, "Learned-score gather");
    if (rank == 0) {
        result.scoreByCellID.clear();
        result.scoreByCellID.reserve(allIDs.size());
        for (size_t i = 0; i < allIDs.size(); ++i)
            result.scoreByCellID.emplace(static_cast<size_t>(allIDs[i]), allValues[i]);
    }
#endif
    return result;
}

AdaptiveGroupSourceState GatherGroupSourceStateToRoot(AdaptiveGroupSourceState const& groupState)
{
    AdaptiveGroupSourceState result = groupState;
#ifdef RICH_MPI
    if (WorldSize() == 1)
        return result;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::vector<unsigned long long> rowIDs;
    std::vector<unsigned long long> rowLengths;
    std::vector<double> rowValues;
    for (auto const& kv : groupState.scoreByCellGroup) {
        rowIDs.push_back(static_cast<unsigned long long>(kv.first));
        rowLengths.push_back(static_cast<unsigned long long>(kv.second.size()));
        rowValues.insert(rowValues.end(), kv.second.begin(), kv.second.end());
    }
    std::vector<unsigned long long> cellIDs;
    std::vector<double> cellValues;
    for (auto const& kv : groupState.cellScoreFromGroups) {
        cellIDs.push_back(static_cast<unsigned long long>(kv.first));
        cellValues.push_back(kv.second);
    }
    std::vector<unsigned long long> const allRowIDs =
        GatherToRoot(rowIDs, MPI_UNSIGNED_LONG_LONG, "Group-score gather");
    std::vector<unsigned long long> const allRowLengths =
        GatherToRoot(rowLengths, MPI_UNSIGNED_LONG_LONG, "Group-score gather");
    std::vector<double> const allRowValues = GatherToRoot(rowValues, MPI_DOUBLE, "Group-score gather");
    std::vector<unsigned long long> const allCellIDs =
        GatherToRoot(cellIDs, MPI_UNSIGNED_LONG_LONG, "Group-score gather");
    std::vector<double> const allCellValues = GatherToRoot(cellValues, MPI_DOUBLE, "Group-score gather");
    if (rank == 0) {
        result.scoreByCellGroup.clear();
        result.scoreByCellGroup.reserve(allRowIDs.size());
        size_t at = 0;
        for (size_t i = 0; i < allRowIDs.size(); ++i) {
            size_t const length = static_cast<size_t>(allRowLengths[i]);
            if (at + length > allRowValues.size())
                throw UniversalError("Group-score gather: rows longer than the gathered values");
            result.scoreByCellGroup.emplace(
                static_cast<size_t>(allRowIDs[i]),
                std::vector<double>(allRowValues.begin() + static_cast<std::ptrdiff_t>(at),
                                    allRowValues.begin() + static_cast<std::ptrdiff_t>(at + length)));
            at += length;
        }
        if (at != allRowValues.size())
            throw UniversalError("Group-score gather: gathered values left over");
        result.cellScoreFromGroups.clear();
        result.cellScoreFromGroups.reserve(allCellIDs.size());
        for (size_t i = 0; i < allCellIDs.size(); ++i)
            result.cellScoreFromGroups.emplace(static_cast<size_t>(allCellIDs[i]), allCellValues[i]);
    }
#endif
    return result;
}

std::vector<SphericalObserver::SourceCellEscapeStat>
GatherTopSourceStats(std::vector<SphericalObserver::SourceCellEscapeStat> const& localStats)
{
    constexpr size_t TOP_N = 10;

    std::vector<SphericalObserver::SourceCellEscapeStat> localTop;
    localTop.reserve(TOP_N);
    for (auto const& s : localStats) {
        if (localTop.size() < TOP_N) {
            localTop.push_back(s);
            continue;
        }

        auto minIt = std::min_element(localTop.begin(), localTop.end(),
                                      [](auto const& a, auto const& b) {
                                          return a.energy < b.energy;
                                      });
        if (minIt != localTop.end() && s.energy > minIt->energy)
            *minIt = s;
    }
    std::sort(localTop.begin(), localTop.end(),
              [](auto const& a, auto const& b) { return a.energy > b.energy; });

#ifdef RICH_MPI
    int rank = 0;
    int ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    std::vector<PackedSourceEscapeStat> send(TOP_N);
    for (size_t i = 0; i < localTop.size(); ++i)
        send[i] = PackSourceEscapeStat(localTop[i]);

    std::vector<PackedSourceEscapeStat> recv;
    if (rank == 0)
        recv.resize(TOP_N * static_cast<size_t>(ranks));
    MPI_Gather(send.data(), static_cast<int>(TOP_N * sizeof(PackedSourceEscapeStat)), MPI_BYTE,
               rank == 0 ? recv.data() : nullptr,
               static_cast<int>(TOP_N * sizeof(PackedSourceEscapeStat)), MPI_BYTE,
               0, MPI_COMM_WORLD);

    std::vector<SphericalObserver::SourceCellEscapeStat> result;
    if (rank == 0) {
        for (auto const& p : recv) {
            if (p.count == 0 || !(p.energy > 0.0) || !std::isfinite(p.energy))
                continue;
            result.push_back(UnpackSourceEscapeStat(p));
        }
        std::sort(result.begin(), result.end(),
                  [](auto const& a, auto const& b) { return a.energy > b.energy; });
        if (result.size() > TOP_N)
            result.resize(TOP_N);
    }
    return result;
#else
    return localTop;
#endif
}

void ReduceDoubleVector(std::vector<double>& values)
{
#ifdef RICH_MPI
    if (!values.empty())
        MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#else
    (void)values;
#endif
}

void ReduceUnsignedLongLongVector(std::vector<unsigned long long>& values)
{
#ifdef RICH_MPI
    if (!values.empty())
        MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()),
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
    (void)values;
#endif
}

SphericalObserver::ObserverQualitySnapshot
CollectGlobalObserverQuality(SphericalObserver::ObserverQualitySnapshot local)
{
    ReduceDoubleVector(local.energy);
    ReduceDoubleVector(local.energyWeightSq);
    ReduceUnsignedLongLongVector(local.crossingCount);
    ReduceDoubleVector(local.stokesQ);
    ReduceDoubleVector(local.stokesU);
    ReduceDoubleVector(local.polarizationWeightSq);
    ReduceDoubleVector(local.sumKW2Q);
    ReduceDoubleVector(local.sumKW2QQ);
    ReduceDoubleVector(local.sumKW2U);
    ReduceDoubleVector(local.sumKW2UU);
#ifdef RICH_MPI
    int polEnabled = local.polarizationEnabled ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &polEnabled, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    local.polarizationEnabled = (polEnabled != 0);
#endif
    return local;
}

double Percentile(std::vector<double> values, double p)
{
    values.erase(std::remove_if(values.begin(), values.end(),
                 [](double x) { return !std::isfinite(x); }), values.end());
    if (values.empty())
        return 0.0;
    std::sort(values.begin(), values.end());
    double const pos = std::clamp(p, 0.0, 1.0) *
                       static_cast<double>(values.size() - 1);
    size_t const lo = static_cast<size_t>(std::floor(pos));
    size_t const hi = std::min(values.size() - 1, lo + 1);
    double const t = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - t) + values[hi] * t;
}

ObserverQualityDiagnostics BuildObserverQualityDiagnostics(
    SphericalObserver::ObserverQualitySnapshot const& snap,
    Config const& cfg,
    AdaptiveSourceState& state,
    bool includeInIntegratedStats)
{
    ObserverQualityDiagnostics diag;
    diag.enabled = cfg.adaptiveSourceCells && cfg.adaptiveObserverEquity;
    diag.polarizationMode = diag.enabled && cfg.polarization && snap.polarizationEnabled;
    diag.observerCount = snap.energy.size();
    diag.budgetMultiplier = 1.0;

    if (!diag.enabled || diag.observerCount == 0) {
        state.observerBudgetMultiplier = 1.0;
        return diag;
    }

    if (state.cumulativeObserverEnergy.size() != diag.observerCount) {
        state.cumulativeObserverEnergy.assign(diag.observerCount, 0.0);
        state.cumulativeObserverEnergyWeightSq.assign(diag.observerCount, 0.0);
        state.cumulativeObserverPolarizationWeightSq.assign(diag.observerCount, 0.0);
        state.cumulativeObserverStokesQ.assign(diag.observerCount, 0.0);
        state.cumulativeObserverStokesU.assign(diag.observerCount, 0.0);
        state.cumulativeObserverSumKW2Q.assign(diag.observerCount, 0.0);
        state.cumulativeObserverSumKW2QQ.assign(diag.observerCount, 0.0);
        state.cumulativeObserverSumKW2U.assign(diag.observerCount, 0.0);
        state.cumulativeObserverSumKW2UU.assign(diag.observerCount, 0.0);
        state.cumulativeObserverCrossings.assign(diag.observerCount, 0ULL);
    }

    if (includeInIntegratedStats) {
        for (size_t i = 0; i < diag.observerCount; ++i) {
            state.cumulativeObserverEnergy[i] += snap.energy[i];
            if (i < snap.energyWeightSq.size())
                state.cumulativeObserverEnergyWeightSq[i] += snap.energyWeightSq[i];
            if (diag.polarizationMode) {
                if (i < snap.polarizationWeightSq.size())
                    state.cumulativeObserverPolarizationWeightSq[i] += snap.polarizationWeightSq[i];
                if (i < snap.stokesQ.size())
                    state.cumulativeObserverStokesQ[i] += snap.stokesQ[i];
                if (i < snap.stokesU.size())
                    state.cumulativeObserverStokesU[i] += snap.stokesU[i];
                if (i < snap.sumKW2Q.size())
                    state.cumulativeObserverSumKW2Q[i] += snap.sumKW2Q[i];
                if (i < snap.sumKW2QQ.size())
                    state.cumulativeObserverSumKW2QQ[i] += snap.sumKW2QQ[i];
                if (i < snap.sumKW2U.size())
                    state.cumulativeObserverSumKW2U[i] += snap.sumKW2U[i];
                if (i < snap.sumKW2UU.size())
                    state.cumulativeObserverSumKW2UU[i] += snap.sumKW2UU[i];
            }
            if (i < snap.crossingCount.size())
                state.cumulativeObserverCrossings[i] += snap.crossingCount[i];
        }
    }

    double const deficitCap = cfg.adaptiveObserverDeficitMax;
    bool const normalizeDeficits = cfg.adaptiveObserverNormalizeDeficits;
    // Normalized deficits are relative to the median observer, so observers
    // better than the median legitimately fall below 1.
    double const deficitFloor = normalizeDeficits ? 1.0 / deficitCap : 1.0;
    bool const useSigmaTarget =
        diag.polarizationMode && cfg.adaptiveObserverTargetPolSigma > 0.0;

    std::vector<double> rawDeficit(diag.observerCount, 1.0);
    // An observer whose uncertainty cannot be estimated yet gets the cap as a
    // sentinel; sentinels are excluded from the median and not rescaled.
    std::vector<char> sentinel(diag.observerCount, 0);
    diag.neffByObserver.assign(diag.observerCount, 0.0);
    diag.snrByObserver.assign(diag.observerCount, 0.0);
    diag.sigmaPByObserver.assign(diag.observerCount, 0.0);
    diag.crossingsByObserver = state.cumulativeObserverCrossings;

    for (size_t i = 0; i < diag.observerCount; ++i) {
        double const energy = state.cumulativeObserverEnergy[i];
        double const luminosityW2 = state.cumulativeObserverEnergyWeightSq[i];
        double neff = 0.0;
        if (energy > 0.0 && luminosityW2 > 0.0 &&
            std::isfinite(energy) && std::isfinite(luminosityW2))
            neff = energy * energy / luminosityW2;
        diag.neffByObserver[i] = neff;

        double deficit = 1.0;
        bool isSentinel = false;
        if (neff > 0.0) {
            deficit = cfg.adaptiveObserverTargetNeff / neff;
        } else {
            deficit = deficitCap;
            isSentinel = true;
        }

        if (diag.polarizationMode && energy > 0.0) {
            auto const quality = polarization_statistics::ComputeQuality(
                energy,
                state.cumulativeObserverStokesQ[i],
                state.cumulativeObserverStokesU[i],
                state.cumulativeObserverPolarizationWeightSq[i],
                state.cumulativeObserverSumKW2Q[i],
                state.cumulativeObserverSumKW2QQ[i],
                state.cumulativeObserverSumKW2U[i],
                state.cumulativeObserverSumKW2UU[i]);
            diag.snrByObserver[i] = quality.snr;
            diag.sigmaPByObserver[i] =
                quality.uncertaintyValid ? quality.sigmaP : 0.0;
            if (useSigmaTarget) {
                // sigma_P is what extra packets actually shrink; SNR is not,
                // because it also depends on the (possibly ~0) signal.
                if (quality.uncertaintyValid && quality.sigmaP > 0.0) {
                    deficit = quality.sigmaP / cfg.adaptiveObserverTargetPolSigma;
                    isSentinel = false;
                } else {
                    deficit = deficitCap;
                    isSentinel = true;
                }
            } else if (quality.uncertaintyValid && quality.snr > 0.0) {
                deficit = std::max(deficit, cfg.adaptiveObserverTargetPolSnr / quality.snr);
            } else {
                deficit = deficitCap;
                isSentinel = true;
            }
        }

        if (!std::isfinite(deficit) || !(deficit > 0.0)) {
            deficit = deficitCap;
            isSentinel = true;
        }
        rawDeficit[i] = includeInIntegratedStats ? deficit : 1.0;
        sentinel[i] = isSentinel ? 1 : 0;
    }

    diag.deficitNormalization = 1.0;
    if (includeInIntegratedStats && normalizeDeficits) {
        std::vector<double> valid;
        valid.reserve(diag.observerCount);
        for (size_t i = 0; i < diag.observerCount; ++i)
            if (!sentinel[i])
                valid.push_back(rawDeficit[i]);
        double const median = Percentile(valid, 0.5);
        if (median > 0.0 && std::isfinite(median)) {
            diag.deficitNormalization = median;
            for (size_t i = 0; i < diag.observerCount; ++i)
                if (!sentinel[i])
                    rawDeficit[i] /= median;
        }
    }
    diag.sentinelObservers = 0;
    for (size_t i = 0; i < diag.observerCount; ++i) {
        rawDeficit[i] = includeInIntegratedStats
            ? std::clamp(rawDeficit[i], deficitFloor, deficitCap)
            : 1.0;
        if (includeInIntegratedStats && sentinel[i])
            ++diag.sentinelObservers;
    }

    if (state.observerDeficitByIndex.size() != diag.observerCount)
        state.observerDeficitByIndex.assign(diag.observerCount, 1.0);
    diag.deficitByObserver.resize(diag.observerCount, 1.0);

    double deficitSum = 0.0;
    diag.deficitMin = std::numeric_limits<double>::max();
    diag.deficitMax = 1.0;
    for (size_t i = 0; i < diag.observerCount; ++i) {
        double const oldDeficit = state.observerDeficitByIndex[i];
        double const smooth = oldDeficit * (1.0 - cfg.adaptiveObserverDeficitEma)
                            + rawDeficit[i] * cfg.adaptiveObserverDeficitEma;
        double const finalDeficit = includeInIntegratedStats
            ? std::clamp(smooth, deficitFloor, deficitCap)
            : 1.0;
        if (includeInIntegratedStats)
            state.observerDeficitByIndex[i] = finalDeficit;
        diag.deficitByObserver[i] = finalDeficit;
        deficitSum += finalDeficit;
        diag.deficitMin = std::min(diag.deficitMin, finalDeficit);
        diag.deficitMax = std::max(diag.deficitMax, finalDeficit);
        if (finalDeficit > 1.0001)
            ++diag.weakObservers;
        unsigned long long const crossings =
            (i < diag.crossingsByObserver.size()) ? diag.crossingsByObserver[i] : 0ULL;
        if (diag.neffByObserver[i] <= 0.0 || crossings == 0)
            ++diag.zeroStatObservers;
    }
    if (diag.deficitMin == std::numeric_limits<double>::max())
        diag.deficitMin = 1.0;
    diag.deficitAvg = deficitSum / static_cast<double>(diag.observerCount);

    diag.neffP05 = Percentile(diag.neffByObserver, 0.05);
    diag.neffMedian = Percentile(diag.neffByObserver, 0.50);
    diag.neffP95 = Percentile(diag.neffByObserver, 0.95);
    diag.snrP05 = Percentile(diag.snrByObserver, 0.05);
    diag.snrMedian = Percentile(diag.snrByObserver, 0.50);
    diag.snrP95 = Percentile(diag.snrByObserver, 0.95);
    {
        std::vector<double> sigma;
        sigma.reserve(diag.observerCount);
        for (double s : diag.sigmaPByObserver)
            if (s > 0.0 && std::isfinite(s))
                sigma.push_back(s);
        diag.sigmaP05 = Percentile(sigma, 0.05);
        diag.sigmaPMedian = Percentile(sigma, 0.50);
        diag.sigmaP95 = Percentile(sigma, 0.95);
    }

    double const weakFrac = static_cast<double>(diag.weakObservers) /
                        static_cast<double>(diag.observerCount);

    // The old weakFrac-only driver barely responds when only a few observers are
    // terrible.  Use deficit severity as well, so low-SNR / low-Neff tails get
    // meaningful extra budget.
    double const deficitTail95 = Percentile(diag.deficitByObserver, 0.95);

    double deficitDriver = 0.0;
    deficitDriver = std::max(deficitDriver, diag.deficitAvg - 1.0);
    deficitDriver = std::max(deficitDriver, 0.25 * (deficitTail95 - 1.0));
    deficitDriver = std::max(deficitDriver, 0.10 * (diag.deficitMax - 1.0));

    // Keep a small weak-fraction term so many mildly weak observers still increase
    // budget, but do not rely on it for a few pathological observers.
    deficitDriver = std::max(deficitDriver, weakFrac);

    diag.budgetMultiplier =
        1.0 + cfg.adaptiveObserverExtraBudgetFrac * std::max(0.0, deficitDriver);

    // Hard safety cap.  Increase this only if you are prepared for the memory/runtime
    // cost.  With --adaptive-observer-extra-budget-frac 2, this can still get large
    // when deficitMax is 100.
    diag.budgetMultiplier = std::min(diag.budgetMultiplier, 10.0);

    state.observerBudgetMultiplier = diag.budgetMultiplier;
    return diag;
}

RadiationIMC::SourceAllocationSummary
ReduceSourceAllocationSummary(RadiationIMC::SourceAllocationSummary local)
{
#ifdef RICH_MPI
    unsigned long long const localSourceCells = local.sourceCells;
    unsigned long long const localLearnedCells = local.learnedCells;
    unsigned long long sums[9] = {
        local.totalPhotons,
        local.sourceCells,
        local.boostedCells,
        local.learnedCells,
        local.learnedBoostedCells,
        local.learnedPhotons,
        local.learnedExtraPhotons,
        local.weightCappedCells,
        local.weightCapExtraPhotons
    };
    MPI_Allreduce(MPI_IN_PLACE, sums, 9, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    local.totalPhotons = sums[0];
    local.sourceCells = sums[1];
    local.boostedCells = sums[2];
    local.learnedCells = sums[3];
    local.learnedBoostedCells = sums[4];
    local.learnedPhotons = sums[5];
    local.learnedExtraPhotons = sums[6];
    local.weightCappedCells = sums[7];
    local.weightCapExtraPhotons = sums[8];

    unsigned long long minPhotons = localSourceCells > 0
        ? static_cast<unsigned long long>(local.minPhotons)
        : ULLONG_MAX;
    unsigned long long maxPhotons = static_cast<unsigned long long>(local.maxPhotons);
    unsigned long long learnedMinPhotons = localLearnedCells > 0
        ? static_cast<unsigned long long>(local.learnedMinPhotons)
        : ULLONG_MAX;
    unsigned long long learnedMaxPhotons = static_cast<unsigned long long>(local.learnedMaxPhotons);
    MPI_Allreduce(MPI_IN_PLACE, &minPhotons, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maxPhotons, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &learnedMinPhotons, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &learnedMaxPhotons, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    local.minPhotons = (minPhotons == ULLONG_MAX) ? 0 : static_cast<size_t>(minPhotons);
    local.maxPhotons = static_cast<size_t>(maxPhotons);
    local.learnedMinPhotons = (learnedMinPhotons == ULLONG_MAX) ? 0 : static_cast<size_t>(learnedMinPhotons);
    local.learnedMaxPhotons = static_cast<size_t>(learnedMaxPhotons);

    MPI_Allreduce(MPI_IN_PLACE, &local.adaptiveScoreSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local.learnedPhotonsAtLeast1000, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local.learnedPhotonsAtLeast2000, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    double scoreStats[6] = {
        local.adaptiveScoreP05,
        local.adaptiveScoreP50,
        local.adaptiveScoreP95,
        local.adaptiveScoreMax,
        local.adaptiveScoreSpanLow,
        local.adaptiveScoreSpanHigh
    };
    MPI_Allreduce(MPI_IN_PLACE, scoreStats, 6, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    local.adaptiveScoreP05 = scoreStats[0];
    local.adaptiveScoreP50 = scoreStats[1];
    local.adaptiveScoreP95 = scoreStats[2];
    local.adaptiveScoreMax = scoreStats[3];
    local.adaptiveScoreSpanLow = scoreStats[4];
    local.adaptiveScoreSpanHigh = scoreStats[5];

    int adaptive = local.adaptiveEnabled ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &adaptive, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    local.adaptiveEnabled = adaptive != 0;
#endif
    return local;
}

namespace {

std::vector<std::pair<size_t, size_t>> MakePhotonHistogramEdges(
    size_t binMinPhotons,
    size_t binMaxPhotons)
{
    std::vector<std::pair<size_t, size_t>> edges;
    if (binMinPhotons == 0)
        binMinPhotons = 1;
    if (binMaxPhotons < binMinPhotons)
        binMaxPhotons = binMinPhotons;

    edges.emplace_back(0, 0);
    if (binMinPhotons > 1)
        edges.emplace_back(1, binMinPhotons - 1);

    size_t const width = 200;
    for (size_t lo = binMinPhotons; lo <= binMaxPhotons; lo += width) {
        size_t const hi = std::min(lo + width - 1, binMaxPhotons);
        edges.emplace_back(lo, hi);
    }
    if (edges.empty() || edges.back().second < binMaxPhotons)
        edges.emplace_back(binMaxPhotons, binMaxPhotons);
    edges.emplace_back(binMaxPhotons + 1, std::numeric_limits<size_t>::max() / 4);

    std::vector<std::pair<size_t, size_t>> uniqueEdges;
    uniqueEdges.reserve(edges.size());
    for (auto const& edge : edges) {
        if (!uniqueEdges.empty() &&
            uniqueEdges.back().first == edge.first &&
            uniqueEdges.back().second == edge.second)
            continue;
        uniqueEdges.push_back(edge);
    }
    return uniqueEdges;
}

size_t BinIndexForPhotonCount(
    std::vector<std::pair<size_t, size_t>> const& edges,
    size_t photons)
{
    for (size_t i = 0; i < edges.size(); ++i) {
        if (photons >= edges[i].first && photons <= edges[i].second)
            return i;
    }
    return edges.empty() ? 0 : edges.size() - 1;
}

void ComputePhotonPercentiles(
    std::vector<size_t> const& photonCounts,
    SourcePhotonDistribution& dist)
{
    if (photonCounts.empty())
        return;

    std::vector<double> values;
    values.reserve(photonCounts.size());
    for (size_t const n : photonCounts)
        values.push_back(static_cast<double>(n));

    dist.p05 = Percentile(values, 0.05);
    dist.p25 = Percentile(values, 0.25);
    dist.p50 = Percentile(values, 0.50);
    dist.p75 = Percentile(values, 0.75);
    dist.p95 = Percentile(values, 0.95);
}

} // namespace

SourcePhotonDistribution ReduceSourcePhotonDistribution(
    std::vector<size_t> const& localPhotonsPerCell,
    size_t binMinPhotons,
    size_t binMaxPhotons,
    int rank,
    int mpiSize)
{
    auto const edges = MakePhotonHistogramEdges(binMinPhotons, binMaxPhotons);
    SourcePhotonDistribution dist;
    dist.bins.resize(edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        dist.bins[i].lowerInclusive = edges[i].first;
        dist.bins[i].upperInclusive = edges[i].second;
    }

    std::vector<size_t> localEmitting;
    localEmitting.reserve(localPhotonsPerCell.size());
    for (size_t const photons : localPhotonsPerCell) {
        if (photons == 0)
            continue;
        size_t const bin = BinIndexForPhotonCount(edges, photons);
        ++dist.bins[bin].cellCount;
        dist.bins[bin].photonCount += static_cast<unsigned long long>(photons);
        ++dist.emittingCells;
        dist.totalPhotons += static_cast<unsigned long long>(photons);
        localEmitting.push_back(photons);
    }

#ifdef RICH_MPI
    if (!dist.bins.empty()) {
        std::vector<unsigned long long> localCellCounts(dist.bins.size(), 0);
        std::vector<unsigned long long> localPhotonCounts(dist.bins.size(), 0);
        for (size_t i = 0; i < dist.bins.size(); ++i) {
            localCellCounts[i] = dist.bins[i].cellCount;
            localPhotonCounts[i] = dist.bins[i].photonCount;
        }
        MPI_Allreduce(MPI_IN_PLACE, localCellCounts.data(),
                      static_cast<int>(localCellCounts.size()),
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, localPhotonCounts.data(),
                      static_cast<int>(localPhotonCounts.size()),
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        for (size_t i = 0; i < dist.bins.size(); ++i) {
            dist.bins[i].cellCount = localCellCounts[i];
            dist.bins[i].photonCount = localPhotonCounts[i];
        }
    }

    unsigned long long localEmittingCells = dist.emittingCells;
    unsigned long long localTotalPhotons = dist.totalPhotons;
    MPI_Allreduce(MPI_IN_PLACE, &localEmittingCells, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &localTotalPhotons, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
    dist.emittingCells = localEmittingCells;
    dist.totalPhotons = localTotalPhotons;

    int const localCount = static_cast<int>(localEmitting.size());
    std::vector<int> counts(static_cast<size_t>(mpiSize), 0);
    std::vector<int> displs(static_cast<size_t>(mpiSize), 0);
    MPI_Allgather(&localCount, 1, MPI_INT, counts.data(), 1, MPI_INT,
                  MPI_COMM_WORLD);

    int total = 0;
    for (int r = 0; r < mpiSize; ++r) {
        displs[static_cast<size_t>(r)] = total;
        total += counts[static_cast<size_t>(r)];
    }

    std::vector<unsigned long long> gathered;
    if (rank == 0)
        gathered.resize(static_cast<size_t>(total));
    if (total > 0) {
        MPI_Gatherv(
            localEmitting.empty() ? nullptr : localEmitting.data(),
            localCount,
            MPI_UNSIGNED_LONG_LONG,
            rank == 0 ? gathered.data() : nullptr,
            counts.data(),
            displs.data(),
            MPI_UNSIGNED_LONG_LONG,
            0,
            MPI_COMM_WORLD);
    }

    if (rank == 0) {
        std::vector<size_t> globalEmitting;
        globalEmitting.reserve(gathered.size());
        for (unsigned long long const n : gathered)
            globalEmitting.push_back(static_cast<size_t>(n));
        ComputePhotonPercentiles(globalEmitting, dist);
    }

    double percentiles[5] = {
        dist.p05, dist.p25, dist.p50, dist.p75, dist.p95};
    MPI_Bcast(percentiles, 5, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    dist.p05 = percentiles[0];
    dist.p25 = percentiles[1];
    dist.p50 = percentiles[2];
    dist.p75 = percentiles[3];
    dist.p95 = percentiles[4];
#else
    ComputePhotonPercentiles(localEmitting, dist);
#endif

    return dist;
}

void PrintSourcePhotonDistribution(
    std::string const& label,
    SourcePhotonDistribution const& dist,
    int rank)
{
    if (rank != 0 || dist.emittingCells == 0)
        return;

    std::cout << label << " source photons/cell distribution:"
              << " emitting_cells=" << dist.emittingCells
              << " total_photons=" << dist.totalPhotons
              << " p05/p25/p50/p75/p95="
              << dist.p05 << "/" << dist.p25 << "/" << dist.p50
              << "/" << dist.p75 << "/" << dist.p95
              << std::endl;

    std::cout << label << " source photons/cell histogram:" << std::endl;
    for (auto const& bin : dist.bins) {
        if (bin.cellCount == 0)
            continue;
        double const cellFrac = static_cast<double>(bin.cellCount) /
            static_cast<double>(dist.emittingCells);
        double const photonFrac = dist.totalPhotons > 0
            ? static_cast<double>(bin.photonCount) /
                  static_cast<double>(dist.totalPhotons)
            : 0.0;
        std::cout << "  [" << bin.lowerInclusive << "," << bin.upperInclusive
                  << "] cells=" << bin.cellCount
                  << " cell_frac=" << std::fixed << std::setprecision(4)
                  << cellFrac
                  << " photons=" << bin.photonCount
                  << " photon_frac=" << photonFrac
                  << std::endl;
    }
    std::cout << std::defaultfloat;
}

RadiationIMC::GroupSamplingDiagnostics
ReduceGroupSamplingDiagnostics(RadiationIMC::GroupSamplingDiagnostics local, bool birthWeights)
{
    (void)birthWeights;
#ifdef RICH_MPI
    size_t const localWeightCorrectionCount = local.weightCorrectionCount;
    unsigned long long sums[7] = {
        static_cast<unsigned long long>(local.totalSampled),
        static_cast<unsigned long long>(local.weightCorrectionCount),
        static_cast<unsigned long long>(local.weightCorrectionCapped),
        static_cast<unsigned long long>(local.weightCorrectionFallback),
        static_cast<unsigned long long>(local.invalidPdfFallback),
        static_cast<unsigned long long>(local.invalidPdfFallbackPackets),
        local.estimatorPotentiallyBiased ? 1ULL : 0ULL
    };
    MPI_Allreduce(MPI_IN_PLACE, sums, 7, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    local.totalSampled = static_cast<size_t>(sums[0]);
    local.weightCorrectionCount = static_cast<size_t>(sums[1]);
    local.weightCorrectionCapped = static_cast<size_t>(sums[2]);
    local.weightCorrectionFallback = static_cast<size_t>(sums[3]);
    local.invalidPdfFallback = static_cast<size_t>(sums[4]);
    local.invalidPdfFallbackPackets = static_cast<size_t>(sums[5]);
    local.estimatorPotentiallyBiased = sums[6] > 0;

    unsigned long long cellsWithGroupScores =
        static_cast<unsigned long long>(local.cellsWithGroupScores);
    MPI_Allreduce(MPI_IN_PLACE, &cellsWithGroupScores, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    local.cellsWithGroupScores = static_cast<size_t>(cellsWithGroupScores);

    double doubleSums[3] = {
        local.weightCorrectionSum,
        local.sampledEnergy,
        local.cappedEnergy
    };
    MPI_Allreduce(MPI_IN_PLACE, doubleSums, 3, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    local.weightCorrectionSum = doubleSums[0];
    local.sampledEnergy = doubleSums[1];
    local.cappedEnergy = doubleSums[2];

    double minCorr = localWeightCorrectionCount > 0
        ? local.weightCorrectionMin
        : std::numeric_limits<double>::infinity();
    double maxCorr = localWeightCorrectionCount > 0
        ? local.weightCorrectionMax
        : 1.0;
    MPI_Allreduce(MPI_IN_PLACE, &minCorr, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maxCorr, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    local.weightCorrectionMin = std::isfinite(minCorr) ? minCorr : 1.0;
    local.weightCorrectionMax = local.weightCorrectionCount > 0 ? maxCorr : 1.0;

    constexpr size_t kBirthEntries =
        RadiationIMC::GroupSamplingDiagnostics::kBirthKinds * ENERGY_GROUPS_NUM;
    std::vector<unsigned long long> birthCounts(kBirthEntries, 0ULL);
    std::vector<double> birthEnergies(kBirthEntries, 0.0);
    for (size_t k = 0; k < RadiationIMC::GroupSamplingDiagnostics::kBirthKinds; ++k)
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            birthCounts[k * ENERGY_GROUPS_NUM + g] =
                static_cast<unsigned long long>(local.birthCount[k][g]);
            birthEnergies[k * ENERGY_GROUPS_NUM + g] = local.birthEnergy[k][g];
        }
    MPI_Allreduce(MPI_IN_PLACE, birthCounts.data(), static_cast<int>(kBirthEntries),
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, birthEnergies.data(), static_cast<int>(kBirthEntries),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (size_t k = 0; k < RadiationIMC::GroupSamplingDiagnostics::kBirthKinds; ++k)
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            local.birthCount[k][g] =
                static_cast<size_t>(birthCounts[k * ENERGY_GROUPS_NUM + g]);
            local.birthEnergy[k][g] = birthEnergies[k * ENERGY_GROUPS_NUM + g];
        }
    if (birthWeights) {
        using Diag = RadiationIMC::GroupSamplingDiagnostics;
        std::vector<unsigned long long> histogram(Diag::kBirthClasses * Diag::kBirthWeightBins, 0ULL);
        for (size_t c = 0; c < Diag::kBirthClasses; ++c)
            for (size_t b = 0; b < Diag::kBirthWeightBins; ++b)
                histogram[c * Diag::kBirthWeightBins + b] =
                    static_cast<unsigned long long>(local.birthWeightHistogram[c][b]);
        MPI_Allreduce(MPI_IN_PLACE, histogram.data(), static_cast<int>(histogram.size()),
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, local.birthWeightMax.data(), static_cast<int>(Diag::kBirthClasses),
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        for (size_t c = 0; c < Diag::kBirthClasses; ++c)
            for (size_t b = 0; b < Diag::kBirthWeightBins; ++b)
                local.birthWeightHistogram[c][b] =
                    static_cast<size_t>(histogram[c * Diag::kBirthWeightBins + b]);
    }
#endif
    local.cappedEnergyFraction = local.sampledEnergy > 0.0
        ? local.cappedEnergy / local.sampledEnergy
        : 0.0;
    local.estimatorPotentiallyBiased =
        local.estimatorPotentiallyBiased ||
        local.weightCorrectionCapped > 0 ||
        local.cappedEnergy > 0.0;
    return local;
}

void AccumulateGroupSamplingDiagnostics(
    RadiationIMC::GroupSamplingDiagnostics& total,
    RadiationIMC::GroupSamplingDiagnostics const& gen)
{
    if (gen.weightCorrectionCount > 0) {
        if (total.weightCorrectionCount == 0) {
            total.weightCorrectionMin = gen.weightCorrectionMin;
            total.weightCorrectionMax = gen.weightCorrectionMax;
        } else {
            total.weightCorrectionMin =
                std::min(total.weightCorrectionMin, gen.weightCorrectionMin);
            total.weightCorrectionMax =
                std::max(total.weightCorrectionMax, gen.weightCorrectionMax);
        }
    }

    for (size_t c = 0; c < total.birthWeightMax.size(); ++c) {
        total.birthWeightMax[c] = std::max(total.birthWeightMax[c], gen.birthWeightMax[c]);
        for (size_t b = 0; b < total.birthWeightHistogram[c].size(); ++b)
            total.birthWeightHistogram[c][b] += gen.birthWeightHistogram[c][b];
    }
    total.totalSampled += gen.totalSampled;
    total.cellsWithGroupScores =
        std::max(total.cellsWithGroupScores, gen.cellsWithGroupScores);
    total.weightCorrectionSum += gen.weightCorrectionSum;
    total.weightCorrectionCount += gen.weightCorrectionCount;
    total.weightCorrectionCapped += gen.weightCorrectionCapped;
    total.weightCorrectionFallback += gen.weightCorrectionFallback;
    total.invalidPdfFallback += gen.invalidPdfFallback;
    total.invalidPdfFallbackPackets += gen.invalidPdfFallbackPackets;
    total.sampledEnergy += gen.sampledEnergy;
    total.cappedEnergy += gen.cappedEnergy;
    total.estimatorPotentiallyBiased =
        total.estimatorPotentiallyBiased || gen.estimatorPotentiallyBiased;
    total.cappedEnergyFraction = total.sampledEnergy > 0.0
        ? total.cappedEnergy / total.sampledEnergy
        : 0.0;
}

AdaptiveSourceUpdateSummary UpdateAdaptiveSourceScoresDistributed(
    std::vector<SphericalObserver::SourceCellEscapeStat> const& localStats,
    std::vector<SourceCellEmission> const& localEmission,
    Config const& cfg,
    AdaptiveSourceState& state,
    ObserverQualityDiagnostics const& observerQuality,
    bool decayExistingScores,
    int /*rank*/,
    int /*mpiSize*/)
{
    AdaptiveSourceUpdateSummary summary;
    size_t const nObs = cfg.nObservers;
    std::vector<double> energyByObserver(nObs, 0.0);
    std::vector<double> weightSqByObserver(nObs, 0.0);
    std::vector<unsigned long long> crossingsByObserver(nObs, 0ULL);

    for (auto const& s : localStats) {
        if (s.observerIndex >= nObs || !(s.energy > 0.0) || !std::isfinite(s.energy))
            continue;

        energyByObserver[s.observerIndex] += s.energy;
        double const w2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
            ? s.weightSq
            : s.energy * s.energy;
        weightSqByObserver[s.observerIndex] += w2;
        crossingsByObserver[s.observerIndex] += static_cast<unsigned long long>(s.count);
    }

#ifdef RICH_MPI
    if (!energyByObserver.empty()) {
        MPI_Allreduce(MPI_IN_PLACE, energyByObserver.data(), static_cast<int>(energyByObserver.size()),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, weightSqByObserver.data(), static_cast<int>(weightSqByObserver.size()),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, crossingsByObserver.data(), static_cast<int>(crossingsByObserver.size()),
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    }
#endif

    for (size_t obs = 0; obs < nObs; ++obs) {
        summary.totalEscapedEnergy += energyByObserver[obs];
        summary.totalCrossings += crossingsByObserver[obs];
        if (crossingsByObserver[obs] > 0)
            ++summary.observersWithCrossings;
    }

    if (!cfg.adaptiveSourceCells) {
        summary.scoreMapCells = state.globalLearnedCells;
        return summary;
    }

    if (decayExistingScores) {
        double const decay = 1.0 - cfg.adaptiveSourceEma;
        summary.decayedCells = state.globalLearnedCells;
        for (auto& kv : state.scoreByCellID) {
            kv.second *= decay;
        }
    }

    std::vector<PackedSourceEscapeStat> received = ExchangeSourceStatsByCellOwner(localStats, summary);
    std::unordered_map<AdaptivePairKey, SphericalObserver::SourceCellEscapeStat, AdaptivePairKeyHash> byPair;
    byPair.reserve(received.size());
    for (auto const& p : received) {
        if (p.count == 0 || !(p.energy > 0.0) || !std::isfinite(p.energy))
            continue;
        size_t const observerIndex = static_cast<size_t>(p.observerIndex);
        size_t const cellID = static_cast<size_t>(p.cellID);
        AdaptivePairKey const key{observerIndex, cellID};
        auto& s = byPair[key];
        s.cellID = cellID;
        s.observerIndex = observerIndex;
        s.energy += p.energy;
        s.weightSq += p.weightSq;
        s.maxWeight = std::max(s.maxWeight, p.maxWeight);
        s.count += static_cast<size_t>(p.count);
    }
    std::vector<PackedSourceEscapeStat>().swap(received);

    std::vector<SphericalObserver::SourceCellEscapeStat> ownedStats;
    ownedStats.reserve(byPair.size());
    for (auto const& kv : byPair)
        ownedStats.push_back(kv.second);
    if (cfg.splitObserverFraction > 0.0) {
        for (auto const& s : ownedStats)
            summary.ownedEscapedEnergyByCellID[s.cellID] += s.energy;
    }
    std::unordered_map<AdaptivePairKey, SphericalObserver::SourceCellEscapeStat,
                       AdaptivePairKeyHash>().swap(byPair);
    summary.topStats = GatherTopSourceStats(ownedStats);

    // Allocation-invariant variance bookkeeping.  A cell emitting n_i equal
    // packets contributes sum(w^2) = f_io E_i^2 / n_i to observer o, so the
    // measured weight-squared shrinks as soon as a cell is boosted and a
    // score built from it would oscillate.  Multiplying by the emitted count
    // recovers f_io E_i^2, which depends only on the physics.  Normalizing by
    // the per-observer sum of that invariant keeps each observer's total
    // contribution equal to its deficit, whatever the current allocation.
    std::unordered_map<size_t, unsigned long long> const emittedByCell =
        ExchangeSourceCellEmissionByOwner(localEmission);
    double referencePhotonsPerCell = 1.0;
    {
        unsigned long long sums[2] = {0ULL, 0ULL};
        for (auto const& e : localEmission) {
            if (e.photons == 0)
                continue;
            sums[0] += static_cast<unsigned long long>(e.photons);
            ++sums[1];
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
        if (sums[1] > 0)
            referencePhotonsPerCell =
                static_cast<double>(sums[0]) / static_cast<double>(sums[1]);
    }
    auto emittedPhotonsFor = [&](size_t cellID) {
        auto const it = emittedByCell.find(cellID);
        return (it != emittedByCell.end() && it->second > 0)
            ? static_cast<double>(it->second)
            : referencePhotonsPerCell;
    };
    std::vector<double> invariantW2ByObserver(nObs, 0.0);
    for (auto const& s : ownedStats) {
        if (s.observerIndex >= nObs)
            continue;
        double const w2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
            ? s.weightSq
            : s.energy * s.energy;
        invariantW2ByObserver[s.observerIndex] += emittedPhotonsFor(s.cellID) * w2;
    }
#ifdef RICH_MPI
    if (!invariantW2ByObserver.empty())
        MPI_Allreduce(MPI_IN_PLACE, invariantW2ByObserver.data(),
                      static_cast<int>(invariantW2ByObserver.size()),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    unsigned long long localPairCount = static_cast<unsigned long long>(ownedStats.size());
    unsigned long long globalPairCount = localPairCount;
#ifdef RICH_MPI
    MPI_Allreduce(&localPairCount, &globalPairCount, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
#endif
    summary.sourceCellObserverPairs = static_cast<size_t>(globalPairCount);

    std::unordered_map<size_t, double> deltaByCell;
    std::unordered_set<size_t> touchedNewCells;
    for (auto const& s : ownedStats) {
        if (s.observerIndex >= energyByObserver.size() ||
            !(energyByObserver[s.observerIndex] > 0.0) ||
            !std::isfinite(energyByObserver[s.observerIndex]))
            continue;

        double observerBoost = 1.0;
        if (observerQuality.enabled &&
            s.observerIndex < observerQuality.deficitByObserver.size() &&
            observerQuality.deficitByObserver[s.observerIndex] > 0.0 &&
            std::isfinite(observerQuality.deficitByObserver[s.observerIndex]))
        {
            observerBoost = observerQuality.deficitByObserver[s.observerIndex];
        }

        double const eFrac = s.energy / energyByObserver[s.observerIndex];

        double const w2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
            ? s.weightSq
            : s.energy * s.energy;

        double const invariantW2 = emittedPhotonsFor(s.cellID) * w2;
        double const w2Total = invariantW2ByObserver[s.observerIndex];

        double const w2Frac = (w2Total > 0.0 && std::isfinite(w2Total))
            ? invariantW2 / w2Total
            : eFrac;

        // In polarization mode, variance matters much more than energy:
        // a cell emitting a few huge packets can dominate Q/U uncertainty.
        double const varianceMix = observerQuality.polarizationMode
            ? std::clamp(cfg.adaptiveSourceWeightScoreFrac, 0.0, 1.0)
            : 0.35;

        double const sourceQualityScore =
            (1.0 - varianceMix) * eFrac + varianceMix * w2Frac;

        double const minScore =
            cfg.adaptiveSourceMinEscapedFrac / std::max(1.0, observerBoost);

        if (!(sourceQualityScore >= minScore) || !std::isfinite(sourceQualityScore))
            continue;

        ++summary.passedCells;

        auto it = state.scoreByCellID.find(s.cellID);
        bool existed = (it != state.scoreByCellID.end() && it->second > 0.0);
        bool alreadyTouched = touchedNewCells.find(s.cellID) != touchedNewCells.end();
        if (existed || alreadyTouched)
            ++summary.retainedCells;
        else {
            ++summary.newCells;
            touchedNewCells.insert(s.cellID);
        }

        deltaByCell[s.cellID] += cfg.adaptiveSourceEma * observerBoost * sourceQualityScore;
    }

    std::vector<PackedAdaptiveScoreDelta> localDeltas;
    localDeltas.reserve(deltaByCell.size());
    for (auto const& kv : deltaByCell) {
        if (!(kv.second > 0.0) || !std::isfinite(kv.second))
            continue;
        PackedAdaptiveScoreDelta p;
        p.cellID = static_cast<unsigned long long>(kv.first);
        p.delta = kv.second;
        localDeltas.push_back(p);
    }
    std::unordered_map<size_t, double>().swap(deltaByCell);
    std::unordered_set<size_t>().swap(touchedNewCells);
    std::vector<SphericalObserver::SourceCellEscapeStat>().swap(ownedStats);

    // ownedStats held only cells this rank owns, so every delta belongs to
    // this rank's shard of the scores: apply it here, nothing to send.
    size_t localDeltaCells = localDeltas.size();
    for (auto const& p : localDeltas) {
        if (!(p.delta > 0.0) || !std::isfinite(p.delta))
            continue;
        state.scoreByCellID[static_cast<size_t>(p.cellID)] += p.delta;
    }
    size_t const scoreDeltaCells = static_cast<size_t>(
        GlobalSum(static_cast<unsigned long long>(localDeltas.size())));
    std::vector<PackedAdaptiveScoreDelta>().swap(localDeltas);

    for (auto it = state.scoreByCellID.begin(); it != state.scoreByCellID.end(); ) {
        if (!(it->second > 0.0) || !std::isfinite(it->second))
            it = state.scoreByCellID.erase(it);
        else
            ++it;
    }
    RefreshGlobalLearnedCells(state);

    // Scores of the top escaping cells for rank 0's report: their owners
    // hold them.
    {
        int rank = 0;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
        unsigned long long topCount = rank == 0 ? summary.topStats.size() : 0;
#ifdef RICH_MPI
        MPI_Bcast(&topCount, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
#endif
        std::vector<unsigned long long> topIDs(static_cast<size_t>(topCount), 0);
        if (rank == 0)
            for (size_t i = 0; i < topIDs.size(); ++i)
                topIDs[i] = static_cast<unsigned long long>(summary.topStats[i].cellID);
#ifdef RICH_MPI
        if (topCount > 0)
            MPI_Bcast(topIDs.data(), static_cast<int>(topCount), MPI_UNSIGNED_LONG_LONG, 0,
                      MPI_COMM_WORLD);
#endif
        std::vector<double> topScores(topIDs.size(), 0.0);
        for (size_t i = 0; i < topIDs.size(); ++i) {
            auto const it = state.scoreByCellID.find(static_cast<size_t>(topIDs[i]));
            if (it != state.scoreByCellID.end())
                topScores[i] = it->second;
        }
#ifdef RICH_MPI
        // Scores are positive and held by one rank each.
        if (topCount > 0)
            MPI_Allreduce(MPI_IN_PLACE, topScores.data(), static_cast<int>(topCount), MPI_DOUBLE,
                          MPI_MAX, MPI_COMM_WORLD);
#endif
        if (rank == 0)
            summary.topStatScores = std::move(topScores);
    }

    unsigned long long localPassed = static_cast<unsigned long long>(summary.passedCells);
    unsigned long long localNew = static_cast<unsigned long long>(summary.newCells);
    unsigned long long localRetained = static_cast<unsigned long long>(summary.retainedCells);
    unsigned long long globalPassed = localPassed;
    unsigned long long globalNew = localNew;
    unsigned long long globalRetained = localRetained;
#ifdef RICH_MPI
    MPI_Allreduce(&localPassed, &globalPassed, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&localNew, &globalNew, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&localRetained, &globalRetained, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    summary.passedCells = static_cast<size_t>(globalPassed);
    summary.newCells = static_cast<size_t>(globalNew);
    summary.retainedCells = static_cast<size_t>(globalRetained);
    summary.scoreDeltaCells = scoreDeltaCells;
    summary.scoreMapCells = state.globalLearnedCells;

    unsigned long long maxLocalDeltaCells = static_cast<unsigned long long>(localDeltaCells);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &maxLocalDeltaCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
    summary.maxPackedBytes = std::max(
        summary.maxPackedBytes,
        maxLocalDeltaCells * static_cast<unsigned long long>(sizeof(PackedAdaptiveScoreDelta)));

    return summary;
}

void PrintAdaptiveGenerationStart(
    std::string const& label,
    Config const& cfg,
    AdaptiveSourceState const& state,
    size_t gen,
    size_t totalGenerations,
    size_t burninGenerations,
    bool adaptiveActive,
    int rank)
{
    if (rank != 0 || !cfg.adaptiveSourceCells)
        return;
    std::string mode = "burn-in";
    if (adaptiveActive)
        mode = (gen == burninGenerations) ? "first adaptive" : "adaptive";
    std::string postAdaptiveLB = "disabled";
    if (cfg.measuredLoadBalance)
        postAdaptiveLB = state.postAdaptiveMeasuredLBDone ? "done" : "pending";
    size_t burninRemaining = (gen < burninGenerations)
        ? burninGenerations - gen : 0;
    std::cout << label << " adaptive generation state: gen " << (gen + 1)
              << "/" << totalGenerations
              << " mode=" << mode
              << " burnin_remaining=" << burninRemaining
              << " learned_cells=" << state.globalLearnedCells
              << " post_adaptive_LB="
              << postAdaptiveLB
              << std::endl;
    if (gen == burninGenerations && !state.burninCompletePrinted)
        std::cout << label << " adaptive source weights active for first time" << std::endl;
}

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
    int rank)
{
    if (rank != 0)
        return;

    double const avgPhotons = allocation.sourceCells > 0
        ? static_cast<double>(allocation.totalPhotons) /
              static_cast<double>(allocation.sourceCells)
        : 0.0;
    double const learnedAvgPhotons = allocation.learnedCells > 0
        ? static_cast<double>(allocation.learnedPhotons) /
              static_cast<double>(allocation.learnedCells)
        : 0.0;
    double const learnedPhotonFrac = allocation.totalPhotons > 0
        ? static_cast<double>(allocation.learnedPhotons) /
              static_cast<double>(allocation.totalPhotons)
        : 0.0;
    double const boostedFrac = allocation.sourceCells > 0
        ? static_cast<double>(allocation.boostedCells) /
              static_cast<double>(allocation.sourceCells)
        : 0.0;
    bool const observerQualityHasAccumulatedStats =
        observerQuality.enabled &&
        std::any_of(observerQuality.crossingsByObserver.begin(),
                    observerQuality.crossingsByObserver.end(),
                    [](unsigned long long crossings) { return crossings > 0; });

    std::cout << "ITERATION_SUMMARY type=" << label
              << " iteration=" << (gen + 1) << "/" << totalGenerations
              << " phase=" << phase
              << " photons_per_cell=" << photonsThisGen
              << " final=" << (finalThisGen ? 1 : 0);
    if (finalThisGen)
        std::cout << " final_step=" << (finalGenerationIndex + 1)
                  << "/" << finalGenerations;
    std::cout << " include_in_final=" << (includeInFinal ? 1 : 0)
              << " adaptive_active=" << (adaptiveActive ? 1 : 0)
              << " source_cells=" << allocation.sourceCells
              << " total_photons=" << allocation.totalPhotons
              << " photons_per_cell_min/avg/max=" << allocation.minPhotons
              << "/" << avgPhotons << "/" << allocation.maxPhotons
              << " boosted_cells=" << allocation.boostedCells
              << " boosted_cell_frac=" << boostedFrac
              << " learned_score_cells=" << state.globalLearnedCells
              << " learned_cells_allocated=" << allocation.learnedCells
              << " learned_boosted_cells=" << allocation.learnedBoostedCells
              << " learned_photons=" << allocation.learnedPhotons
              << " learned_photon_frac=" << learnedPhotonFrac
              << " learned_avg_photons_per_cell=" << learnedAvgPhotons
              << " learned_extra_photons=" << allocation.learnedExtraPhotons
              << " crossing_energy=" << update.totalEscapedEnergy
              << " crossing_count=" << update.totalCrossings
              << " observers_with_crossings=" << update.observersWithCrossings;
    if (observerQualityHasAccumulatedStats) {
        std::cout << " weak_observers=" << observerQuality.weakObservers
                  << "/" << observerQuality.observerCount
                  << " zero_stat_observers=" << observerQuality.zeroStatObservers
                  << " deficit_min/avg/max=" << observerQuality.deficitMin
                  << "/" << observerQuality.deficitAvg
                  << "/" << observerQuality.deficitMax
                  << " observer_budget_multiplier="
                  << observerQuality.budgetMultiplier;
        if (observerQuality.polarizationMode)
            std::cout << " pol_snr_p05/med/p95=" << observerQuality.snrP05
                      << "/" << observerQuality.snrMedian
                      << "/" << observerQuality.snrP95
                      << " pol_sigma_p05/med/p95=" << observerQuality.sigmaP05
                      << "/" << observerQuality.sigmaPMedian
                      << "/" << observerQuality.sigmaP95;
        std::cout << " deficit_median_raw=" << observerQuality.deficitNormalization;
    }
    std::cout << std::endl;
}

void PrintAdaptiveGenerationStats(
    std::string const& label,
    Config const& cfg,
    AdaptiveSourceState const& state,
    AdaptiveSourceUpdateSummary const& update,
    RadiationIMC::SourceAllocationSummary allocation,
    SourcePhotonDistribution const& photonDistribution,
    ObserverQualityDiagnostics const& observerQuality,
    size_t gen,
    size_t /*totalGenerations*/,
    size_t /*burninGenerations*/,
    bool /*adaptiveActive*/,
    int rank)
{
    if (rank != 0 || !cfg.adaptiveSourceCells)
        return;
    double avgPhotons = allocation.sourceCells > 0
        ? static_cast<double>(allocation.totalPhotons) / static_cast<double>(allocation.sourceCells)
        : 0.0;
    double learnedAvgPhotons = allocation.learnedCells > 0
        ? static_cast<double>(allocation.learnedPhotons) / static_cast<double>(allocation.learnedCells)
        : 0.0;
    double learnedPhotonFrac = allocation.totalPhotons > 0
        ? static_cast<double>(allocation.learnedPhotons) / static_cast<double>(allocation.totalPhotons)
        : 0.0;
    bool const observerQualityHasAccumulatedStats =
        observerQuality.enabled &&
        std::any_of(observerQuality.crossingsByObserver.begin(),
                    observerQuality.crossingsByObserver.end(),
                    [](unsigned long long crossings) { return crossings > 0; });
    std::cout << label << " adaptive stats after generation " << (gen + 1)
              << ": crossing_energy=" << update.totalEscapedEnergy
              << " crossing_count=" << update.totalCrossings
              << " source_cell_observer_pairs=" << update.sourceCellObserverPairs
              << " observers_with_crossings=" << update.observersWithCrossings
              << " cells_passing_filter=" << update.passedCells
              << " learned_cells=" << state.globalLearnedCells
              << " new=" << update.newCells
              << " retained=" << update.retainedCells
              << " decayed=" << update.decayedCells << "\n"
              << label << " source allocation used: adaptive="
              << (allocation.adaptiveEnabled ? "yes" : "no")
              << " total_photons=" << allocation.totalPhotons
              << " boosted_cells=" << allocation.boostedCells
              << " learned_cells_allocated=" << allocation.learnedCells
              << " learned_boosted_cells=" << allocation.learnedBoostedCells
              << " learned_photons=" << allocation.learnedPhotons
              << " learned_photon_frac=" << learnedPhotonFrac
              << " learned_extra_photons=" << allocation.learnedExtraPhotons
              << " photons/cell min/avg/max=" << allocation.minPhotons
              << "/" << avgPhotons
              << "/" << allocation.maxPhotons
              << " learned photons/cell min/avg/max=" << allocation.learnedMinPhotons
              << "/" << learnedAvgPhotons
              << "/" << allocation.learnedMaxPhotons
              << " learned_cells_photons_ge1000=" << allocation.learnedPhotonsAtLeast1000
              << " learned_cells_photons_ge2000=" << allocation.learnedPhotonsAtLeast2000
              << " weight_capped_cells=" << allocation.weightCappedCells
              << " weight_cap_extra_photons=" << allocation.weightCapExtraPhotons
              << " score_p05/p50/p95/max=" << allocation.adaptiveScoreP05
              << "/" << allocation.adaptiveScoreP50
              << "/" << allocation.adaptiveScoreP95
              << "/" << allocation.adaptiveScoreMax
              << " score_log_span_low/high=" << allocation.adaptiveScoreSpanLow
              << "/" << allocation.adaptiveScoreSpanHigh
              << std::endl;

    std::cout << label << " emission learning effect: learned_score_cells="
              << state.globalLearnedCells
              << " learned_cells_allocated=" << allocation.learnedCells
              << " learned_boosted_cells=" << allocation.learnedBoostedCells
              << " boosted_cells=" << allocation.boostedCells
              << " learned_photons=" << allocation.learnedPhotons
              << " learned_photon_frac=" << learnedPhotonFrac
              << " learned_extra_photons=" << allocation.learnedExtraPhotons
              << " learned_avg_photons_per_cell=" << learnedAvgPhotons
              << " all_avg_photons_per_cell=" << avgPhotons
              << std::endl;

    PrintSourcePhotonDistribution(label, photonDistribution, rank);

    std::cout << label << " adaptive tally memory: max_local_pairs="
              << update.maxLocalSourcePairs
              << " max_received_shard_pairs=" << update.maxReceivedShardPairs
              << " score_delta_cells=" << update.scoreDeltaCells
              << " score_map_cells=" << update.scoreMapCells
              << " max_packed_bytes=" << update.maxPackedBytes
              << std::endl;

    if (observerQualityHasAccumulatedStats) {
        std::cout << label << " observer-equity stats: mode="
                  << (observerQuality.polarizationMode ? "polarization" : "luminosity")
                  << " weak_observers=" << observerQuality.weakObservers
                  << "/" << observerQuality.observerCount
                  << " zero_stat_observers=" << observerQuality.zeroStatObservers
                  << " deficit min/avg/max=" << observerQuality.deficitMin
                  << "/" << observerQuality.deficitAvg
                  << "/" << observerQuality.deficitMax
                  << " neff p05/med/p95=" << observerQuality.neffP05
                  << "/" << observerQuality.neffMedian
                  << "/" << observerQuality.neffP95;
        if (observerQuality.polarizationMode)
            std::cout << " pol_snr p05/med/p95=" << observerQuality.snrP05
                      << "/" << observerQuality.snrMedian
                      << "/" << observerQuality.snrP95;
        std::cout << " next_adaptive_budget_multiplier="
                  << observerQuality.budgetMultiplier
                  << std::endl;

        std::vector<size_t> order(observerQuality.deficitByObserver.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) {
                      return observerQuality.deficitByObserver[a] >
                             observerQuality.deficitByObserver[b];
                  });
        size_t const topWeak = std::min<size_t>(10, order.size());
        if (topWeak > 0) {
            std::cout << label << " weakest observers:" << std::endl;
            for (size_t j = 0; j < topWeak; ++j) {
                size_t const obs = order[j];
                double const neff = (obs < observerQuality.neffByObserver.size())
                    ? observerQuality.neffByObserver[obs] : 0.0;
                double const snr = (obs < observerQuality.snrByObserver.size())
                    ? observerQuality.snrByObserver[obs] : 0.0;
                unsigned long long crossings =
                    (obs < observerQuality.crossingsByObserver.size())
                    ? observerQuality.crossingsByObserver[obs] : 0ULL;
                std::cout << "  observer=" << obs
                          << " deficit=" << observerQuality.deficitByObserver[obs]
                          << " crossing_count=" << crossings
                          << " neff=" << neff;
                if (observerQuality.polarizationMode)
                    std::cout << " pol_snr=" << snr;
                std::cout << std::endl;
            }
        }
    }

    auto const& stats = update.topStats;
    size_t const topN = std::min<size_t>(10, stats.size());
    if (topN > 0) {
        std::cout << label << " top escaping source cells:" << std::endl;
        for (size_t i = 0; i < topN; ++i) {
            auto const& s = stats[i];
            double frac = (update.totalEscapedEnergy > 0.0) ? s.energy / update.totalEscapedEnergy : 0.0;
            // The score lives on the cell's owner; the update fetched it.
            double const score = i < update.topStatScores.size() ? update.topStatScores[i] : 0.0;
            double const sourceNeff = (s.weightSq > 0.0)
                ? s.energy * s.energy / s.weightSq
                : 0.0;
            double const avgWeight = (s.count > 0)
                ? s.energy / static_cast<double>(s.count)
                : 0.0;
            std::cout << "  observer=" << s.observerIndex
                << " cellID=" << s.cellID
                << " escaped_energy=" << s.energy
                << " escaped_frac=" << frac
                << " crossings=" << s.count
                << " source_neff=" << sourceNeff
                << " avg_weight=" << avgWeight
                << " max_weight=" << s.maxWeight
                << " weightSq=" << s.weightSq
                << " adaptive_score=" << score
                << std::endl;
        }
    }
}

// --- GROUP-AWARE ADAPTIVE FUNCTIONS ---

void CollectGlobalObserverGroupQuality(
    SphericalObserver::ObserverGroupQualitySnapshot& snap)
{
#ifdef RICH_MPI
    size_t const nObs = snap.observerCount;
    size_t const nGrp = snap.groupCount;
    size_t const flat = nObs * nGrp;
    if (flat == 0) return;

    auto flattenD = [&](std::vector<std::vector<double>>& mat) {
        std::vector<double> buf(flat, 0.0);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g)
                buf[o * nGrp + g] = mat[o][g];
        MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(flat), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g)
                mat[o][g] = buf[o * nGrp + g];
    };

    auto flattenSz = [&](std::vector<std::vector<size_t>>& mat) {
        std::vector<unsigned long long> buf(flat, 0ULL);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g)
                buf[o * nGrp + g] = static_cast<unsigned long long>(mat[o][g]);
        MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(flat), MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g)
                mat[o][g] = static_cast<size_t>(buf[o * nGrp + g]);
    };

    flattenD(snap.energy);
    flattenD(snap.energyWeightSq);
    flattenSz(snap.crossingCount);
    if (snap.polarizationEnabled) {
        flattenD(snap.stokesQ);
        flattenD(snap.stokesU);
        flattenD(snap.sumKW2Q);
        flattenD(snap.sumKW2QQ);
        flattenD(snap.sumKW2U);
        flattenD(snap.sumKW2UU);
    }
#else
    (void)snap;
#endif
}

void CollectGlobalObserverGroupEnergy(
    SphericalObserver::ObserverGroupQualitySnapshot& snap)
{
#ifdef RICH_MPI
    size_t const nObs = snap.observerCount;
    size_t const nGrp = snap.groupCount;
    size_t const flat = nObs * nGrp;
    if (flat == 0) return;
    // Same flattening and reduction as CollectGlobalObserverGroupQuality, so
    // the reduced energies (and the group windows built from them) agree.
    std::vector<double> buf(flat, 0.0);
    for (size_t o = 0; o < nObs; ++o)
        for (size_t g = 0; g < nGrp; ++g)
            buf[o * nGrp + g] = snap.energy[o][g];
    MPI_Allreduce(MPI_IN_PLACE, buf.data(), static_cast<int>(flat), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for (size_t o = 0; o < nObs; ++o)
        for (size_t g = 0; g < nGrp; ++g)
            snap.energy[o][g] = buf[o * nGrp + g];
#else
    (void)snap;
#endif
}

ObserverGroupQualityDiagnostics BuildObserverGroupQualityDiagnosticsFromSnapshot(
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    Config const& cfg,
    AdaptiveGroupHistory& history,
    double sourceDt,
    bool includeInIntegratedStats)
{
    ObserverGroupQualityDiagnostics diag;
    diag.enabled = cfg.adaptiveGroupQuality;
    if (!diag.enabled) return diag;

    size_t const nObs = snap.observerCount;
    size_t const nGrp = snap.groupCount;
    diag.observerCount = nObs;
    diag.groupCount = nGrp;
    diag.polarizationMode = snap.polarizationEnabled;

    auto make2d = [&](double val = 0.0) {
        return std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, val));
    };

    diag.luminosity = make2d();
    diag.neff = make2d();
    diag.polarizationDegree = make2d();
    diag.polarizationSnr = make2d();
    diag.polarizationSnrValid.assign(nObs, std::vector<int>(nGrp, 0));
    diag.latestPriority = make2d();
    diag.cumulativePriority = make2d();
    diag.predictedPriority = make2d(1.0);
    diag.deficit = make2d(1.0);
    diag.crossings.assign(nObs, std::vector<size_t>(nGrp, 0));

    double const eps = 1e-30;
    double invDt = (sourceDt > 0.0) ? 1.0 / sourceDt : 0.0;

    double maxLumGlobal = 0.0;
    std::vector<double> maxLumPerGroup(nGrp, 0.0);
    for (size_t o = 0; o < nObs; ++o) {
        for (size_t g = 0; g < nGrp; ++g) {
            double L = snap.energy[o][g] * invDt;
            diag.luminosity[o][g] = L;
            maxLumGlobal = std::max(maxLumGlobal, L);
            maxLumPerGroup[g] = std::max(maxLumPerGroup[g], L);
            diag.crossings[o][g] = snap.crossingCount[o][g];

            double E = snap.energy[o][g];
            double W2 = snap.energyWeightSq[o][g];
            diag.neff[o][g] = (W2 > eps) ? (E * E) / W2 : 0.0;
        }
    }

    if (snap.polarizationEnabled) {
        for (size_t o = 0; o < nObs; ++o) {
            for (size_t g = 0; g < nGrp; ++g) {
                auto const quality = polarization_statistics::ComputeQuality(
                    snap.energy[o][g],
                    snap.stokesQ[o][g],
                    snap.stokesU[o][g],
                    snap.energyWeightSq[o][g],
                    snap.sumKW2Q[o][g],
                    snap.sumKW2QQ[o][g],
                    snap.sumKW2U[o][g],
                    snap.sumKW2UU[o][g]);
                diag.polarizationDegree[o][g] = quality.degree;
                diag.polarizationSnr[o][g] = quality.snr;
                diag.polarizationSnrValid[o][g] =
                    quality.uncertaintyValid ? 1 : 0;
            }
        }
    }

    double const gw = cfg.adaptiveGroupLuminosityGlobalWeight;
    for (size_t o = 0; o < nObs; ++o) {
        for (size_t g = 0; g < nGrp; ++g) {
            double L = diag.luminosity[o][g];
            double normGlobal = (maxLumGlobal > 0.0) ? L / maxLumGlobal : 0.0;
            double normGroup = (maxLumPerGroup[g] > 0.0) ? L / maxLumPerGroup[g] : 0.0;
            double lumImportance = 0.0;
            if (cfg.adaptiveGroupLuminosityNormalization == "global")
                lumImportance = normGlobal;
            else if (cfg.adaptiveGroupLuminosityNormalization == "per-group")
                lumImportance = normGroup;
            else
                lumImportance = gw * normGlobal + (1.0 - gw) * normGroup;

            double lumComponent = cfg.adaptiveGroupLuminosityWeight
                * std::pow(lumImportance, cfg.adaptiveGroupLuminosityPower);

            double polComponent = 0.0;
            if (snap.polarizationEnabled) {
                double polNorm = std::max(diag.polarizationDegree[o][g], cfg.adaptiveGroupPolarizationFloor);
                polComponent = cfg.adaptiveGroupPolarizationWeight
                    * std::pow(polNorm, cfg.adaptiveGroupPolarizationPower);
            }

            double science = lumComponent + polComponent;

            double defNeff = (diag.neff[o][g] > eps)
                ? cfg.adaptiveGroupTargetNeff / diag.neff[o][g] : cfg.adaptiveGroupDeficitMax;
            double defPol = 1.0;
            if (snap.polarizationEnabled &&
                diag.polarizationDegree[o][g] >= cfg.adaptiveGroupPolarizationFloor &&
                snap.crossingCount[o][g] >= cfg.adaptiveGroupMinCrossings) {
                if (diag.polarizationSnrValid[o][g] != 0 &&
                    diag.polarizationSnr[o][g] > eps)
                    defPol = cfg.adaptiveGroupTargetPolSnr / diag.polarizationSnr[o][g];
                else
                    defPol = cfg.adaptiveGroupDeficitMax;
            }
            double deficitRaw = std::max(defNeff, defPol);
            deficitRaw = std::clamp(deficitRaw, 1.0, cfg.adaptiveGroupDeficitMax);
            diag.deficit[o][g] = deficitRaw;

            double priority = science * deficitRaw;

            bool const luminosityEligible =
                (cfg.adaptiveGroupMinLuminosity > 0.0 &&
                 L >= cfg.adaptiveGroupMinLuminosity) ||
                (cfg.adaptiveGroupMinLuminosityFracOfGroupMax > 0.0 &&
                 maxLumPerGroup[g] > 0.0 &&
                 L >= cfg.adaptiveGroupMinLuminosityFracOfGroupMax * maxLumPerGroup[g]);
            bool const retainedHistoryPriority =
                history.initialized &&
                o < history.emaPriority.size() &&
                g < history.emaPriority[o].size() &&
                history.emaPriority[o][g] >= cfg.adaptiveGroupRetainPriorityFloor;
            bool eligible = (snap.crossingCount[o][g] >= cfg.adaptiveGroupMinCrossings)
                || luminosityEligible
                || retainedHistoryPriority;
            if (!eligible)
                priority = std::min(priority, cfg.adaptiveGroupIneligiblePriorityCap);

            diag.latestPriority[o][g] = priority;
        }
    }

    if (!history.initialized) {
        history.initialized = true;
        history.observerCount = nObs;
        history.groupCount = nGrp;
        history.updateCount = 0;
        history.integratedUpdateCount = 0;
        history.emaPriority = diag.latestPriority;
        history.emaDeficit = diag.deficit;
        history.cumulativeEnergy = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeWeightSq = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeStokesQ = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeStokesU = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeSumKW2Q = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeSumKW2QQ = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeSumKW2U = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeSumKW2UU = std::vector<std::vector<double>>(nObs, std::vector<double>(nGrp, 0.0));
        history.cumulativeCrossings.assign(nObs, std::vector<size_t>(nGrp, 0));
    }

    if (includeInIntegratedStats) {
        for (size_t o = 0; o < nObs; ++o) {
            for (size_t g = 0; g < nGrp; ++g) {
                history.cumulativeEnergy[o][g] += snap.energy[o][g];
                history.cumulativeWeightSq[o][g] += snap.energyWeightSq[o][g];
                if (snap.polarizationEnabled) {
                    history.cumulativeStokesQ[o][g] += snap.stokesQ[o][g];
                    history.cumulativeStokesU[o][g] += snap.stokesU[o][g];
                    history.cumulativeSumKW2Q[o][g] += snap.sumKW2Q[o][g];
                    history.cumulativeSumKW2QQ[o][g] += snap.sumKW2QQ[o][g];
                    history.cumulativeSumKW2U[o][g] += snap.sumKW2U[o][g];
                    history.cumulativeSumKW2UU[o][g] += snap.sumKW2UU[o][g];
                }
                history.cumulativeCrossings[o][g] += snap.crossingCount[o][g];
            }
        }
        ++history.integratedUpdateCount;
    }

    double maxCumLumGlobal = 0.0;
    std::vector<double> maxCumLumPerGroup(nGrp, 0.0);
    for (size_t o = 0; o < nObs; ++o) {
        for (size_t g = 0; g < nGrp; ++g) {
            double const cumL = history.cumulativeEnergy[o][g];
            maxCumLumGlobal = std::max(maxCumLumGlobal, cumL);
            maxCumLumPerGroup[g] = std::max(maxCumLumPerGroup[g], cumL);
        }
    }

    for (size_t o = 0; o < nObs; ++o) {
        for (size_t g = 0; g < nGrp; ++g) {
            double cumE = history.cumulativeEnergy[o][g];
            double cumW2 = history.cumulativeWeightSq[o][g];
            double cumNeff = (cumW2 > eps) ? (cumE * cumE) / cumW2 : 0.0;
            if (history.integratedUpdateCount > 0)
                diag.neff[o][g] = cumNeff;
            double cumDefNeff = (cumNeff > eps) ? cfg.adaptiveGroupTargetNeff / cumNeff : cfg.adaptiveGroupDeficitMax;
            double cumDefPol = 1.0;
            double cumPolDegree = 0.0;
            double cumPolSnr = 0.0;
            if (snap.polarizationEnabled && cumE > eps) {
                auto const quality = polarization_statistics::ComputeQuality(
                    cumE,
                    history.cumulativeStokesQ[o][g],
                    history.cumulativeStokesU[o][g],
                    cumW2,
                    history.cumulativeSumKW2Q[o][g],
                    history.cumulativeSumKW2QQ[o][g],
                    history.cumulativeSumKW2U[o][g],
                    history.cumulativeSumKW2UU[o][g]);
                cumPolDegree = quality.degree;
                cumPolSnr = quality.snr;
                if (history.integratedUpdateCount > 0) {
                    diag.polarizationDegree[o][g] = cumPolDegree;
                    diag.polarizationSnr[o][g] = cumPolSnr;
                    diag.polarizationSnrValid[o][g] =
                        quality.uncertaintyValid ? 1 : 0;
                }
                if (cumPolDegree >= cfg.adaptiveGroupPolarizationFloor &&
                    history.cumulativeCrossings[o][g] >= cfg.adaptiveGroupMinCrossings) {
                    cumDefPol = (quality.uncertaintyValid && cumPolSnr > eps)
                        ? cfg.adaptiveGroupTargetPolSnr / cumPolSnr
                        : cfg.adaptiveGroupDeficitMax;
                }
            }
            double cumDef = std::clamp(std::max(cumDefNeff, cumDefPol), 1.0, cfg.adaptiveGroupDeficitMax);
            if (history.integratedUpdateCount > 0) {
                diag.deficit[o][g] = cumDef;
                diag.crossings[o][g] = history.cumulativeCrossings[o][g];
            }
            double normGlobal = (maxCumLumGlobal > 0.0) ? cumE / maxCumLumGlobal : 0.0;
            double normGroup = (maxCumLumPerGroup[g] > 0.0) ? cumE / maxCumLumPerGroup[g] : 0.0;
            double cumLumImportance = 0.0;
            if (cfg.adaptiveGroupLuminosityNormalization == "global")
                cumLumImportance = normGlobal;
            else if (cfg.adaptiveGroupLuminosityNormalization == "per-group")
                cumLumImportance = normGroup;
            else
                cumLumImportance = gw * normGlobal + (1.0 - gw) * normGroup;
            double const cumLumComponent = cfg.adaptiveGroupLuminosityWeight
                * std::pow(cumLumImportance, cfg.adaptiveGroupLuminosityPower);
            double cumPolComponent = 0.0;
            if (snap.polarizationEnabled) {
                double const polNorm = std::max(cumPolDegree, cfg.adaptiveGroupPolarizationFloor);
                cumPolComponent = cfg.adaptiveGroupPolarizationWeight
                    * std::pow(polNorm, cfg.adaptiveGroupPolarizationPower);
            }
            diag.cumulativePriority[o][g] = (cumLumComponent + cumPolComponent) * cumDef;
        }
    }

    if (cfg.adaptiveGroupHistory && history.updateCount > 0) {
        double alpha = cfg.adaptiveGroupHistoryEma;
        for (size_t o = 0; o < nObs; ++o) {
            for (size_t g = 0; g < nGrp; ++g) {
                double combined = (history.integratedUpdateCount > 0)
                    ? diag.cumulativePriority[o][g]
                    : diag.latestPriority[o][g];
                history.emaPriority[o][g] =
                    (history.integratedUpdateCount > 1)
                    ? (1.0 - alpha) * history.emaPriority[o][g] + alpha * combined
                    : combined;
                history.emaDeficit[o][g] = (1.0 - alpha) * history.emaDeficit[o][g] + alpha * diag.deficit[o][g];
                diag.predictedPriority[o][g] = std::clamp(history.emaPriority[o][g], 1.0, cfg.adaptiveGroupDeficitMax);
            }
        }
    } else {
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g)
                diag.predictedPriority[o][g] = (history.integratedUpdateCount > 0)
                    ? std::clamp(diag.cumulativePriority[o][g], 1.0, cfg.adaptiveGroupDeficitMax)
                    : diag.latestPriority[o][g];
    }
    ++history.updateCount;

    std::vector<double> allNeff, allPolSnr;
    for (size_t o = 0; o < nObs; ++o) {
        for (size_t g = 0; g < nGrp; ++g) {
            size_t const statCrossings = (history.integratedUpdateCount > 0)
                ? history.cumulativeCrossings[o][g]
                : snap.crossingCount[o][g];
            if (statCrossings > 0) {
                allNeff.push_back(diag.neff[o][g]);
                if (snap.polarizationEnabled)
                    allPolSnr.push_back(diag.polarizationSnr[o][g]);
                ++diag.activeBins;
                if (diag.predictedPriority[o][g] > 5.0)
                    ++diag.highPriorityBins;
            }
        }
    }
    auto percentile = [](std::vector<double>& v, double p) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t idx = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
        return v[std::min(idx, v.size() - 1)];
    };
    diag.neffP05 = percentile(allNeff, 0.05);
    diag.neffMedian = percentile(allNeff, 0.50);
    diag.neffP95 = percentile(allNeff, 0.95);
    diag.polSnrP05 = percentile(allPolSnr, 0.05);
    diag.polSnrMedian = percentile(allPolSnr, 0.50);
    diag.polSnrP95 = percentile(allPolSnr, 0.95);

    return diag;
}

double PredictedGroupPriority(
    ObserverGroupQualityDiagnostics const& groupQuality,
    size_t observerIndex,
    size_t groupIndex)
{
    if (observerIndex < groupQuality.predictedPriority.size() &&
        groupIndex < groupQuality.predictedPriority[observerIndex].size() &&
        std::isfinite(groupQuality.predictedPriority[observerIndex][groupIndex]) &&
        groupQuality.predictedPriority[observerIndex][groupIndex] > 0.0)
        return groupQuality.predictedPriority[observerIndex][groupIndex];
    return 1.0;
}

double PreMpiGroupStatScore(
    SphericalObserver::SourceCellGroupEscapeStat const& s,
    ObserverGroupQualityDiagnostics const& groupQuality)
{
    double const priority =
        PredictedGroupPriority(groupQuality, s.observerIndex, s.groupIndex);
    double const energy = (s.energy > 0.0 && std::isfinite(s.energy)) ? s.energy : 0.0;
    double const weightSq = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
        ? s.weightSq
        : energy * energy;
    return priority * (energy + std::sqrt(std::max(weightSq, 0.0)));
}

std::vector<SphericalObserver::SourceCellGroupEscapeStat>
PruneLocalSourceGroupStats(
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> const& localStats,
    ObserverGroupQualityDiagnostics const& groupQuality,
    Config const& cfg,
    AdaptiveGroupSourceUpdateSummary& summary)
{
    summary.localStatsInput = static_cast<unsigned long long>(localStats.size());
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> pruned;
    pruned.reserve(std::min(localStats.size(), cfg.adaptiveGroupMaxLocalStats));

    for (auto const& s : localStats) {
        if (s.observerIndex >= groupQuality.observerCount ||
            s.groupIndex >= groupQuality.groupCount ||
            !(s.energy > 0.0) ||
            !std::isfinite(s.energy))
            continue;
        double const priority =
            PredictedGroupPriority(groupQuality, s.observerIndex, s.groupIndex);
        if (s.count >= cfg.adaptiveGroupStatMinCount ||
            priority >= cfg.adaptiveGroupStatPriorityKeep)
            pruned.push_back(s);
    }

    if (pruned.size() > cfg.adaptiveGroupMaxLocalStats) {
        summary.capExceeded = true;
        if (cfg.adaptiveGroupFallbackToIntegratedOnOverflow) {
            summary.fallbackToIntegratedPath = true;
            summary.fallbackReason = "local_group_stats_overflow";
            summary.localStatsDropped =
                static_cast<unsigned long long>(localStats.size());
            return {};
        }

        // Only the top cap are kept and their order does not matter, so a
        // partition suffices (the full list can run to millions per rank).
        std::nth_element(pruned.begin(),
            pruned.begin() + static_cast<std::ptrdiff_t>(cfg.adaptiveGroupMaxLocalStats),
            pruned.end(),
            [&](auto const& a, auto const& b) {
                return PreMpiGroupStatScore(a, groupQuality) >
                       PreMpiGroupStatScore(b, groupQuality);
            });
        pruned.resize(cfg.adaptiveGroupMaxLocalStats);
    }

    summary.localStatsAfterPrune = static_cast<unsigned long long>(pruned.size());
    summary.localStatsDropped =
        summary.localStatsInput > summary.localStatsAfterPrune
            ? summary.localStatsInput - summary.localStatsAfterPrune
            : 0ULL;
    return pruned;
}

void DecayAndPruneGroupSourceState(
    AdaptiveGroupSourceState& groupState,
    double decay,
    double pruneThreshold)
{
    for (auto it = groupState.scoreByCellGroup.begin();
         it != groupState.scoreByCellGroup.end(); ) {
        double sum = 0.0;
        double maxAbs = 0.0;
        for (auto& v : it->second) {
            v *= decay;
            if (!std::isfinite(v) || v < 0.0)
                v = 0.0;
            sum += v;
            maxAbs = std::max(maxAbs, std::abs(v));
        }
        if (maxAbs < pruneThreshold) {
            groupState.cellScoreFromGroups.erase(it->first);
            it = groupState.scoreByCellGroup.erase(it);
        } else {
            groupState.cellScoreFromGroups[it->first] = sum;
            ++it;
        }
    }

    for (auto it = groupState.cellScoreFromGroups.begin();
         it != groupState.cellScoreFromGroups.end(); ) {
        if (!(it->second > pruneThreshold) || !std::isfinite(it->second))
            it = groupState.cellScoreFromGroups.erase(it);
        else
            ++it;
    }
}

AdaptiveGroupSourceUpdateSummary UpdateAdaptiveSourceGroupScores(
    std::vector<SphericalObserver::SourceCellGroupEscapeStat> const& localGroupStats,
    ObserverGroupQualityDiagnostics const& groupQuality,
    Config const& cfg,
    AdaptiveGroupSourceState& groupState,
    int rank,
    [[maybe_unused]] int mpiSize,
    std::vector<SourceCellEmission> const& localEmission)
{
    AdaptiveGroupSourceUpdateSummary summary;
    if (!cfg.adaptiveGroupSourceCells || !groupQuality.enabled)
        return summary;

    size_t const nObs = groupQuality.observerCount;
    size_t const nGrp = groupQuality.groupCount;

    // Allocation-invariant variance bookkeeping (matching
    // UpdateAdaptiveSourceScoresDistributed): multiplying measured weightSq by
    // the cell's emitted packet count recovers the allocation-independent
    // variance weight f_{c,o,g} E_{c,g}^2 so boosting a cell does not crush its
    // w^2 score and fight Neyman allocation. When localEmission is globally
    // empty (e.g. legacy 6-arg callers), every cell uses weight factor 1.0.
    unsigned long long emissionSums[2] = {0ULL, 0ULL};
    for (auto const& e : localEmission) {
        if (e.photons == 0)
            continue;
        emissionSums[0] += static_cast<unsigned long long>(e.photons);
        ++emissionSums[1];
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, emissionSums, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    bool const hasEmissionCounts = (emissionSums[1] > 0);
    double const referencePhotonsPerCell = hasEmissionCounts
        ? static_cast<double>(emissionSums[0]) / static_cast<double>(emissionSums[1])
        : 1.0;

    std::unordered_map<size_t, unsigned long long> ownedEmittedByCell;
    std::unordered_map<size_t, unsigned long long> localEmittedByCell;
    if (hasEmissionCounts) {
        ownedEmittedByCell = ExchangeSourceCellEmissionByOwner(localEmission);
        std::unordered_set<size_t> seenCells;
        for (auto const& s : localGroupStats) {
            if (s.observerIndex < nObs && s.groupIndex < nGrp &&
                s.energy > 0.0 && std::isfinite(s.energy))
                seenCells.insert(s.cellID);
        }
        std::vector<size_t> wantedCells(seenCells.begin(), seenCells.end());
        std::unordered_set<size_t>().swap(seenCells);
        localEmittedByCell = FetchShardedValues(ownedEmittedByCell, wantedCells);
    }

    auto localEmittedPhotonsFor = [&](size_t cellID) -> double {
        if (!hasEmissionCounts)
            return 1.0;
        auto const it = localEmittedByCell.find(cellID);
        return (it != localEmittedByCell.end() && it->second > 0)
            ? static_cast<double>(it->second)
            : referencePhotonsPerCell;
    };
    auto ownedEmittedPhotonsFor = [&](size_t cellID) -> double {
        if (!hasEmissionCounts)
            return 1.0;
        auto const it = ownedEmittedByCell.find(cellID);
        return (it != ownedEmittedByCell.end() && it->second > 0)
            ? static_cast<double>(it->second)
            : referencePhotonsPerCell;
    };

    std::vector<std::vector<double>> totalEnergyByOG(nObs, std::vector<double>(nGrp, 0.0));
    std::vector<std::vector<double>> totalW2ByOG(nObs, std::vector<double>(nGrp, 0.0));

    for (auto const& s : localGroupStats) {
        if (s.observerIndex < nObs && s.groupIndex < nGrp && s.energy > 0.0 && std::isfinite(s.energy)) {
            totalEnergyByOG[s.observerIndex][s.groupIndex] += s.energy;
            double const statW2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
                ? s.weightSq
                : s.energy * s.energy;
            totalW2ByOG[s.observerIndex][s.groupIndex] +=
                localEmittedPhotonsFor(s.cellID) * statW2;
        }
    }

#ifdef RICH_MPI
    size_t const flat = nObs * nGrp;
    if (flat > 0) {
        std::vector<double> flatE(flat, 0.0), flatW2(flat, 0.0);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g) {
                flatE[o * nGrp + g] = totalEnergyByOG[o][g];
                flatW2[o * nGrp + g] = totalW2ByOG[o][g];
            }
        MPI_Allreduce(MPI_IN_PLACE, flatE.data(), static_cast<int>(flat), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, flatW2.data(), static_cast<int>(flat), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (size_t o = 0; o < nObs; ++o)
            for (size_t g = 0; g < nGrp; ++g) {
                totalEnergyByOG[o][g] = flatE[o * nGrp + g];
                totalW2ByOG[o][g] = flatW2[o * nGrp + g];
            }
    }
#endif

    bool const polMode = groupQuality.polarizationMode;
    double const varianceMix = polMode ? 0.85 : 0.50;
    double const ema = cfg.adaptiveGroupScoreEma;
    double const decay = 1.0 - ema;

    bool const useCollapsedPath = (cfg.adaptiveGroupStatMinCount <= 1);
    std::unordered_map<size_t, std::vector<double>> deltaByCellGroup;

    auto reduceOverflowAndCheckFallback = [&](double keptEnergy) -> bool {
        unsigned long long overflowMax[3] = {
            summary.localStatsInput,
            summary.capExceeded ? 1ULL : 0ULL,
            summary.fallbackToIntegratedPath ? 1ULL : 0ULL};
        double overflowSum[3] = {
            keptEnergy,
            static_cast<double>(summary.localStatsInput),
            static_cast<double>(summary.localStatsAfterPrune)};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, overflowMax, 3, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, overflowSum, 3, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
#endif
        summary.maxLocalStatsInput = overflowMax[0];
        summary.capExceeded = overflowMax[1] != 0;
        if (overflowMax[2] != 0) {
            summary.fallbackToIntegratedPath = true;
            summary.fallbackReason = "local_group_stats_overflow";
        }
        double totalEnergy = 0.0;
        for (auto const& row : totalEnergyByOG)
            for (double e : row)
                totalEnergy += e;
        double const statsIn = overflowSum[1];
        double const statsKept = summary.fallbackToIntegratedPath ? 0.0 : overflowSum[2];
        summary.totalStatsDropped =
            static_cast<unsigned long long>(std::max(0.0, statsIn - statsKept));
        summary.keptEnergyFraction = summary.fallbackToIntegratedPath
            ? 0.0
            : (totalEnergy > 0.0 ? std::min(1.0, overflowSum[0] / totalEnergy) : 1.0);
        if (rank == 0 && summary.capExceeded) {
            std::cout << "GROUP_ADAPT source_group_overflow: action="
                      << (summary.fallbackToIntegratedPath ? "fallback" : "truncate")
                      << " max_local_group_stats=" << summary.maxLocalStatsInput
                      << " cap=" << cfg.adaptiveGroupMaxLocalStats
                      << " dropped=" << summary.totalStatsDropped
                      << " energy_kept_frac=" << summary.keptEnergyFraction
                      << std::endl;
        }
        if (summary.fallbackToIntegratedPath) {
            groupState.scoreByCellGroup.clear();
            groupState.cellScoreFromGroups.clear();
            groupState.globalCellsWithGroupScores = 0;  // every rank falls back
            return true;
        }
        return false;
    };

    if (useCollapsedPath) {
        std::unordered_map<size_t, unsigned long long>().swap(ownedEmittedByCell);

        // Lossless (cellID, group) pre-aggregation across observers: when
        // adaptiveGroupStatMinCount <= 1 there is no cross-rank per-observer
        // count threshold, so fold P(o,g) * E / totE and P(o,g) * n_c * W2 / totW2
        // over all observers locally before cap checks and MPI exchange.
        std::unordered_map<AdaptiveCellGroupKey, LocalCollapsedCellGroupStat,
                           AdaptiveCellGroupKeyHash> byCellGroup;
        for (auto const& s : localGroupStats) {
            if (s.observerIndex >= nObs || s.groupIndex >= nGrp ||
                s.count == 0 || !(s.energy > 0.0) || !std::isfinite(s.energy))
                continue;

            double const totE = totalEnergyByOG[s.observerIndex][s.groupIndex];
            double const totW2 = totalW2ByOG[s.observerIndex][s.groupIndex];
            double const eFrac = (totE > 0.0 && std::isfinite(totE))
                ? s.energy / totE
                : 0.0;
            double const statW2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
                ? s.weightSq
                : s.energy * s.energy;
            double const invariantW2 = localEmittedPhotonsFor(s.cellID) * statW2;
            double const w2Frac = (totW2 > 0.0 && std::isfinite(totW2))
                ? invariantW2 / totW2
                : eFrac;
            double const priority =
                PredictedGroupPriority(groupQuality, s.observerIndex, s.groupIndex);
            double const contribE = priority * eFrac;
            double const contribW2 = priority * w2Frac;
            if (!std::isfinite(contribE) || !std::isfinite(contribW2))
                continue;

            AdaptiveCellGroupKey const key{s.cellID, s.groupIndex};
            auto& agg = byCellGroup[key];
            agg.cellID = s.cellID;
            agg.groupIndex = s.groupIndex;
            agg.contribE += contribE;
            agg.contribW2 += contribW2;
            agg.rawEnergy += s.energy;
            ++agg.statCount;
        }
        std::unordered_map<size_t, unsigned long long>().swap(localEmittedByCell);

        std::vector<LocalCollapsedCellGroupStat> collapsed;
        collapsed.reserve(byCellGroup.size());
        for (auto const& kv : byCellGroup)
            collapsed.push_back(kv.second);
        std::unordered_map<AdaptiveCellGroupKey, LocalCollapsedCellGroupStat,
                           AdaptiveCellGroupKeyHash>().swap(byCellGroup);

        summary.localStatsInput = static_cast<unsigned long long>(collapsed.size());
        if (collapsed.size() > cfg.adaptiveGroupMaxLocalStats) {
            summary.capExceeded = true;
            if (cfg.adaptiveGroupFallbackToIntegratedOnOverflow) {
                summary.fallbackToIntegratedPath = true;
                summary.fallbackReason = "local_group_stats_overflow";
                summary.localStatsAfterPrune = 0ULL;
                summary.localStatsDropped = summary.localStatsInput;
                collapsed.clear();
            } else {
                if (cfg.adaptiveGroupMaxLocalStats > 0) {
                    auto collapsedScore = [varianceMix](LocalCollapsedCellGroupStat const& s) {
                        return (1.0 - varianceMix) * s.contribE + varianceMix * s.contribW2;
                    };
                    std::nth_element(
                        collapsed.begin(),
                        collapsed.begin() + static_cast<std::ptrdiff_t>(cfg.adaptiveGroupMaxLocalStats),
                        collapsed.end(),
                        [&](LocalCollapsedCellGroupStat const& a, LocalCollapsedCellGroupStat const& b) {
                            return collapsedScore(a) > collapsedScore(b);
                        });
                }
                collapsed.resize(cfg.adaptiveGroupMaxLocalStats);
                summary.localStatsAfterPrune = static_cast<unsigned long long>(collapsed.size());
                summary.localStatsDropped =
                    summary.localStatsInput > summary.localStatsAfterPrune
                        ? summary.localStatsInput - summary.localStatsAfterPrune
                        : 0ULL;
            }
        } else {
            summary.localStatsAfterPrune = static_cast<unsigned long long>(collapsed.size());
            summary.localStatsDropped = 0ULL;
        }

        double keptEnergy = 0.0;
        for (auto const& s : collapsed)
            keptEnergy += s.rawEnergy;
        if (reduceOverflowAndCheckFallback(keptEnergy))
            return summary;

        DecayAndPruneGroupSourceState(groupState, decay, 1e-20);

        std::vector<PackedCollapsedCellGroupStat> received =
            ExchangeCollapsedCellGroupStatsByCellOwner(collapsed, summary);
        std::vector<LocalCollapsedCellGroupStat>().swap(collapsed);

        for (auto const& p : received) {
            size_t const groupIndex = static_cast<size_t>(p.groupIndex);
            if (p.statCount == 0 || groupIndex >= nGrp ||
                !std::isfinite(p.contribE) || !std::isfinite(p.contribW2))
                continue;
            double const sourceQuality =
                (1.0 - varianceMix) * p.contribE + varianceMix * p.contribW2;
            double const delta = ema * sourceQuality;
            if (!(delta > 0.0) || !std::isfinite(delta))
                continue;

            size_t const cellID = static_cast<size_t>(p.cellID);
            auto& gvec = deltaByCellGroup[cellID];
            if (gvec.empty())
                gvec.assign(nGrp, 0.0);
            gvec[groupIndex] += delta;
            summary.passedStats += static_cast<size_t>(p.statCount);
        }
        std::vector<PackedCollapsedCellGroupStat>().swap(received);
    } else {
        // Fallback path when adaptiveGroupStatMinCount > 1: cross-rank counts
        // for each (cellID, observer, group) must be summed on the owning rank
        // before applying the min-count filter.
        std::unordered_map<size_t, unsigned long long>().swap(localEmittedByCell);

        auto prunedLocalStats = PruneLocalSourceGroupStats(
            localGroupStats, groupQuality, cfg, summary);

        // Overflow on any rank, and the share of the escaping energy the kept
        // stats carry. The totals above are summed before pruning, so the share
        // is measured against every crossing of this generation.
        double keptEnergy = 0.0;
        for (auto const& s : prunedLocalStats)
            keptEnergy += s.energy;
        if (reduceOverflowAndCheckFallback(keptEnergy))
            return summary;

        DecayAndPruneGroupSourceState(groupState, decay, 1e-20);

        std::vector<PackedSourceGroupEscapeStat> received =
            ExchangeSourceGroupStatsByCellOwner(prunedLocalStats, summary);
        std::vector<SphericalObserver::SourceCellGroupEscapeStat>().swap(prunedLocalStats);

        std::unordered_map<AdaptiveSourceGroupKey,
                           SphericalObserver::SourceCellGroupEscapeStat,
                           AdaptiveSourceGroupKeyHash> byGroupCell;
        byGroupCell.reserve(received.size());
        for (auto const& p : received) {
            if (p.count == 0 || !(p.energy > 0.0) || !std::isfinite(p.energy))
                continue;
            size_t const observerIndex = static_cast<size_t>(p.observerIndex);
            size_t const groupIndex = static_cast<size_t>(p.groupIndex);
            size_t const cellID = static_cast<size_t>(p.cellID);
            AdaptiveSourceGroupKey const key{observerIndex, groupIndex, cellID};
            auto& s = byGroupCell[key];
            s.cellID = cellID;
            s.observerIndex = observerIndex;
            s.groupIndex = groupIndex;
            s.energy += p.energy;
            s.weightSq += p.weightSq;
            s.maxWeight = std::max(s.maxWeight, p.maxWeight);
            s.count += static_cast<size_t>(p.count);
        }
        std::vector<PackedSourceGroupEscapeStat>().swap(received);

        for (auto const& kv : byGroupCell) {
            auto const& s = kv.second;
            if (s.observerIndex >= nObs || s.groupIndex >= nGrp)
                continue;
            if (!(s.energy > 0.0) || s.count < cfg.adaptiveGroupStatMinCount)
                continue;

            double const totE = totalEnergyByOG[s.observerIndex][s.groupIndex];
            double const totW2 = totalW2ByOG[s.observerIndex][s.groupIndex];
            double const eFrac = (totE > 0.0 && std::isfinite(totE)) ? s.energy / totE : 0.0;
            double const statW2 = (s.weightSq > 0.0 && std::isfinite(s.weightSq))
                ? s.weightSq
                : s.energy * s.energy;
            double const invariantW2 = ownedEmittedPhotonsFor(s.cellID) * statW2;
            double const w2Frac = (totW2 > 0.0 && std::isfinite(totW2))
                ? invariantW2 / totW2
                : eFrac;
            double const sourceQuality = (1.0 - varianceMix) * eFrac + varianceMix * w2Frac;

            double const priority =
                PredictedGroupPriority(groupQuality, s.observerIndex, s.groupIndex);

            double const delta = ema * (priority * sourceQuality);
            if (!(delta > 0.0) || !std::isfinite(delta))
                continue;

            auto& gvec = deltaByCellGroup[s.cellID];
            if (gvec.empty()) gvec.assign(nGrp, 0.0);
            gvec[s.groupIndex] += delta;
            ++summary.passedStats;
        }
        std::unordered_map<AdaptiveSourceGroupKey,
                           SphericalObserver::SourceCellGroupEscapeStat,
                           AdaptiveSourceGroupKeyHash>().swap(byGroupCell);
        std::unordered_map<size_t, unsigned long long>().swap(ownedEmittedByCell);
    }

    std::vector<PackedAdaptiveCellGroupScoreDelta> localDeltas;
    for (auto const& kv : deltaByCellGroup) {
        size_t const cellID = kv.first;
        for (size_t g = 0; g < kv.second.size(); ++g) {
            double const delta = kv.second[g];
            if (!(delta > 0.0) || !std::isfinite(delta))
                continue;
            PackedAdaptiveCellGroupScoreDelta p;
            p.cellID = static_cast<unsigned long long>(cellID);
            p.groupIndex = static_cast<unsigned long long>(g);
            p.delta = delta;
            localDeltas.push_back(p);
        }
    }
    std::unordered_map<size_t, std::vector<double>>().swap(deltaByCellGroup);

    // byGroupCell held only cells this rank owns (the stats were sent to
    // their owners), so the deltas belong to this rank's shard.
    size_t const localDeltaCells = localDeltas.size();
    for (auto const& p : localDeltas) {
        if (!(p.delta > 0.0) || !std::isfinite(p.delta))
            continue;
        size_t const cellID = static_cast<size_t>(p.cellID);
        size_t const groupIndex = static_cast<size_t>(p.groupIndex);
        if (groupIndex >= nGrp)
            continue;
        auto& gvec = groupState.scoreByCellGroup[cellID];
        if (gvec.empty()) gvec.assign(nGrp, 0.0);
        gvec[groupIndex] += p.delta;
        groupState.cellScoreFromGroups[cellID] += p.delta;
    }
    summary.scoreDeltaCells = static_cast<size_t>(
        GlobalSum(static_cast<unsigned long long>(localDeltaCells)));
    std::vector<PackedAdaptiveCellGroupScoreDelta>().swap(localDeltas);

    DecayAndPruneGroupSourceState(groupState, 1.0, 1e-20);
    RefreshGlobalGroupScoreCells(groupState);
    summary.scoreMapCells = groupState.globalCellsWithGroupScores;

    unsigned long long maxLocalDeltaCells =
        static_cast<unsigned long long>(localDeltaCells);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &maxLocalDeltaCells, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
#endif
    summary.maxPackedBytes = std::max(
        summary.maxPackedBytes,
        maxLocalDeltaCells *
            static_cast<unsigned long long>(sizeof(PackedAdaptiveCellGroupScoreDelta)));

    unsigned long long const cellsWithCellScore =
        GlobalSum(static_cast<unsigned long long>(groupState.cellScoreFromGroups.size()));
    if (rank == 0 && cfg.adaptiveDiagnosticsVerbose) {
        std::cout << "GROUP_ADAPT source_group_state: cells_with_group_scores="
                  << groupState.globalCellsWithGroupScores
                  << " cells_with_cell_score=" << cellsWithCellScore
                  << " dropped_stats=" << summary.localStatsDropped
                  << " mpi_bytes_max=" << summary.maxPackedBytes
                  << std::endl;
    }
    return summary;
}

namespace {

template <typename T>
std::string BandList(T const& values)
{
    std::ostringstream out;
    out << std::setprecision(4) << "[";
    for (size_t g = 0; g < values.size(); ++g)
        out << (g ? "," : "") << values[g];
    out << "]";
    return out.str();
}

struct CombinedScoreTotals
{
    double integratedSum = 0.0;
    double groupSum = 0.0;
};

CombinedScoreTotals ComputeGlobalCombinedScoreTotals(
    AdaptiveSourceState const& integratedState,
    AdaptiveGroupSourceState const& groupState)
{
    double sums[2] = {0.0, 0.0};
    for (auto const& kv : integratedState.scoreByCellID)
        if (kv.second > 0.0 && std::isfinite(kv.second))
            sums[0] += kv.second;
    for (auto const& kv : groupState.cellScoreFromGroups)
        if (kv.second > 0.0 && std::isfinite(kv.second))
            sums[1] += kv.second;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    return {sums[0], sums[1]};
}

} // namespace

void PrintBandGenerationDiagnostics(
    std::string const& label,
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    RadiationIMC::GroupSamplingDiagnostics const& gsd,
    size_t gen,
    int rank)
{
    if (rank != 0 || snap.groupCount < 2)
        return;
    using Diag = RadiationIMC::GroupSamplingDiagnostics;
    static char const* const kindNames[Diag::kBirthKinds] = {
        "volume_physical", "volume_learned", "face_physical", "face_learned"};
    for (size_t k = 0; k < Diag::kBirthKinds; ++k) {
        size_t total = 0;
        for (size_t const c : gsd.birthCount[k])
            total += c;
        if (total == 0)
            continue;
        std::cout << "BAND_BIRTH " << label << " gen=" << (gen + 1)
                  << " kind=" << kindNames[k]
                  << " count=" << BandList(gsd.birthCount[k])
                  << " energy=" << BandList(gsd.birthEnergy[k]) << std::endl;
    }
    // Filled only with packet provenance on.
    if (std::any_of(gsd.birthWeightMax.begin(), gsd.birthWeightMax.end(), [](double w) { return w > 0.0; }))
        std::cout << "BIRTH_WEIGHT_MAX " << label << " gen=" << (gen + 1)
                  << " class_max=" << BandList(gsd.birthWeightMax)
                  << " (class = kind + 4 x exploration; kinds volume_physical, volume_learned,"
                     " face_physical, face_learned)" << std::endl;

    // Escaping energy and crossings summed over observers; medians over the
    // observer bins with crossings of n_eff = E^2 / sum k w^2 and of
    // n_eff / crossings. k is the split factor, so a bin of equal-weight
    // copies of one split packet has n_eff / crossings = 1 / copies: the
    // ratio is split-adjusted, not the plain Kish efficiency.
    size_t const nGrp = snap.groupCount;
    std::vector<double> energy(nGrp, 0.0), crossings(nGrp, 0.0);
    std::vector<double> neffMedian(nGrp, 0.0), efficiencyMedian(nGrp, 0.0);
    std::vector<size_t> activeBins(nGrp, 0);
    for (size_t g = 0; g < nGrp; ++g) {
        std::vector<double> neff, efficiency;
        for (size_t o = 0; o < snap.observerCount; ++o) {
            double const e = snap.energy[o][g];
            double const w2 = snap.energyWeightSq[o][g];
            double const n = static_cast<double>(snap.crossingCount[o][g]);
            energy[g] += e;
            crossings[g] += n;
            if (!(n > 0.0) || !(w2 > 0.0))
                continue;
            double const binNeff = e * e / w2;
            neff.push_back(binNeff);
            efficiency.push_back(binNeff / n);
        }
        activeBins[g] = neff.size();
        neffMedian[g] = Percentile(neff, 0.5);
        efficiencyMedian[g] = Percentile(efficiency, 0.5);
    }
    std::cout << "BAND_ESCAPE " << label << " gen=" << (gen + 1)
              << " energy=" << BandList(energy)
              << " crossings=" << BandList(crossings)
              << " active_bins=" << BandList(activeBins)
              << " split_adjusted_neff_med=" << BandList(neffMedian)
              << " split_adjusted_neff_per_crossing_med=" << BandList(efficiencyMedian) << std::endl;
}

void PrintBandScoreShares(
    std::string const& label,
    AdaptiveSourceState const& integratedState,
    AdaptiveGroupSourceState const& groupState,
    size_t gen,
    int rank)
{
    // Both maps are sharded by the same owner hash: each rank sums its
    // shard and rank 0 prints the totals (collective). These are the
    // normalized score shares that BuildCombinedSourceScoresForIMC adds:
    // the Neyman allocation takes a power of the combined score, with floors
    // and caps, so they are not packet-budget fractions.
    CombinedScoreTotals const totals =
        ComputeGlobalCombinedScoreTotals(integratedState, groupState);
    double const integratedSum = totals.integratedSum;
    bool const normalizeGroup =
        integratedSum > 0.0 && std::isfinite(integratedSum) &&
        totals.groupSum > 0.0 && std::isfinite(totals.groupSum);

    // Cells whose normalized group-layer score exceeds their integrated score
    // (missing integrated entries count as zero, so group-only cells are included).
    size_t groupDominatedCells = 0;
    for (auto const& kv : groupState.cellScoreFromGroups) {
        if (!(kv.second > 0.0) || !std::isfinite(kv.second))
            continue;
        double const scaledGroup = normalizeGroup
            ? (kv.second / totals.groupSum) * integratedSum
            : kv.second;
        auto const it = integratedState.scoreByCellID.find(kv.first);
        double const integrated = (it != integratedState.scoreByCellID.end() &&
                                   it->second > 0.0 && std::isfinite(it->second))
            ? it->second : 0.0;
        if (scaledGroup > integrated)
            ++groupDominatedCells;
    }
    unsigned long long bands = ENERGY_GROUPS_NUM;
    for (auto const& kv : groupState.scoreByCellGroup)
        bands = std::max<unsigned long long>(bands, kv.second.size());
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &bands, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
    std::vector<double> byBand(static_cast<size_t>(bands), 0.0);
    for (auto const& kv : groupState.scoreByCellGroup) {
        for (size_t g = 0; g < kv.second.size(); ++g)
            if (kv.second[g] > 0.0 && std::isfinite(kv.second[g]))
                byBand[g] += kv.second[g];
    }
    unsigned long long dominated = static_cast<unsigned long long>(groupDominatedCells);
#ifdef RICH_MPI
    if (!byBand.empty())
        MPI_Allreduce(MPI_IN_PLACE, byBand.data(), static_cast<int>(byBand.size()), MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dominated, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (rank != 0)
        return;
    double rawBandSum = 0.0;
    for (double const s : byBand)
        rawBandSum += s;
    double const bandDenom = totals.groupSum > 0.0 ? totals.groupSum : rawBandSum;
    double groupSum = 0.0;
    for (double& s : byBand) {
        if (normalizeGroup && bandDenom > 0.0)
            s = (s / bandDenom) * integratedSum;
        groupSum += s;
    }
    double const combined = integratedSum + groupSum;
    std::vector<double> bandShare(byBand.size(), 0.0);
    for (size_t g = 0; g < byBand.size(); ++g)
        bandShare[g] = combined > 0.0 ? byBand[g] / combined : 0.0;
    std::ostringstream line;
    line << std::setprecision(4) << "BAND_SCORE " << label << " gen=" << (gen + 1)
         << " integrated_sum=" << integratedSum
         << " group_sum=" << groupSum
         << " group_share=" << (combined > 0.0 ? groupSum / combined : 0.0)
         << " integrated_cells=" << integratedState.globalLearnedCells
         << " group_cells=" << groupState.globalCellsWithGroupScores
         << " group_dominated_cells=" << dominated
         << " band_share_of_combined=" << BandList(bandShare);
    std::cout << line.str() << std::endl;
}

void PrintAdaptiveGroupGenerationStats(
    ObserverGroupQualityDiagnostics const& gq,
    RadiationIMC::GroupSamplingDiagnostics const& gsd,
    AdaptiveGroupSourceUpdateSummary const* groupSource,
    size_t gen,
    int rank)
{
    if (rank != 0 || !gq.enabled) return;
    std::cout << "GROUP_ADAPT gen=" << (gen + 1)
              << " groups=" << gq.groupCount
              << " active_bins=" << gq.activeBins
              << " high_priority_bins=" << gq.highPriorityBins
              << " neff_p05/med/p95=" << gq.neffP05 << "/" << gq.neffMedian << "/" << gq.neffP95;
    if (gq.polarizationMode)
        std::cout << " pol_snr_p05/med/p95=" << gq.polSnrP05 << "/" << gq.polSnrMedian << "/" << gq.polSnrP95;
    if (gsd.totalSampled > 0 || gsd.weightCorrectionFallback > 0 || gsd.invalidPdfFallback > 0) {
        double avgCorr = (gsd.weightCorrectionCount > 0) ? gsd.weightCorrectionSum / gsd.weightCorrectionCount : 1.0;
        double cappedFrac = (gsd.weightCorrectionCount > 0)
            ? static_cast<double>(gsd.weightCorrectionCapped) / static_cast<double>(gsd.weightCorrectionCount)
            : 0.0;
        std::cout << " weight_corr_min/avg/max=" << gsd.weightCorrectionMin << "/" << avgCorr << "/" << gsd.weightCorrectionMax
                  << " capped_frac=" << cappedFrac
                  << " capped_energy_frac=" << gsd.cappedEnergyFraction
                  << " fallback=" << gsd.weightCorrectionFallback
                  << " invalid_pdf_cells=" << gsd.invalidPdfFallback
                  << " biased=" << (gsd.estimatorPotentiallyBiased ? 1 : 0);
    }
    if (groupSource != nullptr) {
        std::cout << " group_source="
                  << (groupSource->fallbackToIntegratedPath ? "fallback"
                      : groupSource->capExceeded ? "truncated" : "active")
                  << " max_local_group_stats=" << groupSource->maxLocalStatsInput;
    }
    std::cout << std::endl;

    struct GroupNeedRow
    {
        size_t observer = 0;
        size_t group = 0;
        double predictedPriority = 0.0;
        double latestPriority = 0.0;
        double deficit = 0.0;
        double luminosity = 0.0;
        double neff = 0.0;
        double polSnr = 0.0;
        size_t crossings = 0;
    };

    std::vector<GroupNeedRow> rows;
    rows.reserve(gq.observerCount * gq.groupCount);
    for (size_t o = 0; o < gq.observerCount; ++o) {
        for (size_t g = 0; g < gq.groupCount; ++g) {
            double predicted = 0.0;
            if (o < gq.predictedPriority.size() &&
                g < gq.predictedPriority[o].size())
                predicted = gq.predictedPriority[o][g];
            double latest = 0.0;
            if (o < gq.latestPriority.size() &&
                g < gq.latestPriority[o].size())
                latest = gq.latestPriority[o][g];
            double deficit = 0.0;
            if (o < gq.deficit.size() && g < gq.deficit[o].size())
                deficit = gq.deficit[o][g];
            if (!(predicted > 0.0) && !(latest > 0.0) && !(deficit > 1.0))
                continue;
            GroupNeedRow row;
            row.observer = o;
            row.group = g;
            row.predictedPriority = predicted;
            row.latestPriority = latest;
            row.deficit = deficit;
            if (o < gq.luminosity.size() && g < gq.luminosity[o].size())
                row.luminosity = gq.luminosity[o][g];
            if (o < gq.neff.size() && g < gq.neff[o].size())
                row.neff = gq.neff[o][g];
            if (o < gq.polarizationSnr.size() &&
                g < gq.polarizationSnr[o].size())
                row.polSnr = gq.polarizationSnr[o][g];
            if (o < gq.crossings.size() && g < gq.crossings[o].size())
                row.crossings = gq.crossings[o][g];
            rows.push_back(row);
        }
    }

    std::sort(rows.begin(), rows.end(),
              [](GroupNeedRow const& a, GroupNeedRow const& b) {
                  if (a.predictedPriority != b.predictedPriority)
                      return a.predictedPriority > b.predictedPriority;
                  return a.deficit > b.deficit;
              });
    size_t const topBins = std::min<size_t>(10, rows.size());
    if (topBins > 0) {
        std::cout << "GROUP_ADAPT top observer/group needs:" << std::endl;
        for (size_t i = 0; i < topBins; ++i) {
            GroupNeedRow const& row = rows[i];
            std::cout << "  observer=" << row.observer
                      << " group=" << row.group
                      << " predicted_priority=" << row.predictedPriority
                      << " latest_priority=" << row.latestPriority
                      << " deficit=" << row.deficit
                      << " luminosity=" << row.luminosity
                      << " neff=" << row.neff
                      << " crossings=" << row.crossings;
            if (gq.polarizationMode)
                std::cout << " pol_snr=" << row.polSnr;
            std::cout << std::endl;
        }
    }
}

std::unordered_map<size_t, std::array<double, ENERGY_GROUPS_NUM>>
BuildGroupScoresForIMC(
    AdaptiveGroupSourceState const& groupState,
    std::vector<ComputationalCell3D> const& localCells,
    size_t nCells)
{
    auto const toArray = [](std::vector<double> const& row) {
        std::array<double, ENERGY_GROUPS_NUM> arr{};
        size_t const copyLen = std::min(row.size(), static_cast<size_t>(ENERGY_GROUPS_NUM));
        for (size_t g = 0; g < copyLen; ++g)
            arr[g] = row[g];
        return arr;
    };
    std::vector<size_t> const ids = LocalCellIDs(localCells, nCells);
    std::unordered_map<size_t, std::array<double, ENERGY_GROUPS_NUM>> result;
    if (WorldSize() == 1) {
        // The whole map is local: filter it in its own order, as before
        // the maps were sharded.
        std::unordered_set<size_t> localCellIDs;
        localCellIDs.reserve(localCells.size());
        for (auto const& cell : localCells)
            localCellIDs.insert(cell.ID);
        for (auto const& kv : groupState.scoreByCellGroup)
            if (localCellIDs.count(kv.first) != 0)
                result[kv.first] = toArray(kv.second);
        return result;
    }
    std::unordered_map<size_t, std::array<double, ENERGY_GROUPS_NUM>> shard;
    shard.reserve(groupState.scoreByCellGroup.size());
    for (auto const& kv : groupState.scoreByCellGroup)
        shard.emplace(kv.first, toArray(kv.second));
    return FetchShardedValues(shard, ids);
}

std::unordered_map<size_t, double>
BuildCombinedSourceScoresForIMC(
    AdaptiveSourceState const& integratedState,
    AdaptiveGroupSourceState const& groupState,
    double groupToIntegratedWeight)
{
    std::unordered_map<size_t, double> combined;
    combined.reserve(integratedState.scoreByCellID.size() +
                     groupState.cellScoreFromGroups.size());
    for (auto const& kv : integratedState.scoreByCellID) {
        if (kv.second > 0.0 && std::isfinite(kv.second))
            combined[kv.first] = kv.second;
    }

    CombinedScoreTotals const totals =
        ComputeGlobalCombinedScoreTotals(integratedState, groupState);
    if (!(totals.groupSum > 0.0) || !std::isfinite(totals.groupSum))
        return combined;

    bool const normalizeAgainstIntegrated =
        totals.integratedSum > 0.0 && std::isfinite(totals.integratedSum);
    if (normalizeAgainstIntegrated &&
        (!(groupToIntegratedWeight > 0.0) || !std::isfinite(groupToIntegratedWeight)))
        return combined;

    double const targetGroupSum = normalizeAgainstIntegrated
        ? groupToIntegratedWeight * totals.integratedSum
        : totals.groupSum;

    for (auto const& kv : groupState.cellScoreFromGroups) {
        if (!(kv.second > 0.0) || !std::isfinite(kv.second))
            continue;
        double const scaled = normalizeAgainstIntegrated
            ? (kv.second / totals.groupSum) * targetGroupSum
            : kv.second;
        if (scaled > 0.0 && std::isfinite(scaled))
            combined[kv.first] += scaled;
    }
    return combined;
}

std::vector<SourceCellEmission> BuildLocalSourceCellEmission(
    std::vector<ComputationalCell3D> const& cells,
    std::vector<size_t> const& photonsPerCell)
{
    std::vector<SourceCellEmission> result;
    size_t const n = std::min(cells.size(), photonsPerCell.size());
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (photonsPerCell[i] == 0)
            continue;
        SourceCellEmission e;
        e.cellID = cells[i].ID;
        e.photons = photonsPerCell[i];
        result.push_back(e);
    }
    return result;
}

// Neyman allocation.  The score of cell i estimates
//   V_i = sum_o d_o f_io E_i^2 / W_o,
// its deficit-weighted share of the observers' packet-weight variance under a
// flat allocation.  Minimizing sum_o d_o Var_o subject to a fixed packet total
// gives n_i proportional to sqrt(V_i); scorePower generalizes the exponent
// (0 is flat, 1 is proportional).  Cells pinned at the floor or cap are
// removed from the pool and the remaining budget is redistributed until the
// allocation is self-consistent.
SourceAllocationPlan BuildNeymanSourceAllocation(
    std::unordered_map<size_t, double> const& scores,
    Config const& cfg,
    std::unordered_set<size_t> const* faceCellIDs)
{
    SourceAllocationPlan plan;
    std::vector<size_t> ids;
    std::vector<double> weight;
    std::vector<char> isVolume;
    ids.reserve(scores.size());
    weight.reserve(scores.size());
    isVolume.reserve(scores.size());
    bool const typed = cfg.volumeEmissionEnabled && faceCellIDs != nullptr && !faceCellIDs->empty();
    for (auto const& kv : scores) {
        if (!(kv.second > 0.0) || !std::isfinite(kv.second))
            continue;
        double w = std::pow(kv.second, cfg.adaptiveSourceScorePower);
        if (!std::isfinite(w) || !(w > 0.0))
            w = std::numeric_limits<double>::min();
        ids.push_back(kv.first);
        weight.push_back(w);
        isVolume.push_back(typed && faceCellIDs->count(kv.first) == 0 ? 1 : 0);
    }
    // The scores are sharded: each rank allocates the cells it owns, while
    // the budget, the free weight and the pinned packets are summed over all
    // ranks, so every rank solves the same global problem (on one rank the
    // sums run in the order they always did).
    size_t const n = ids.size();
    plan.cells = static_cast<size_t>(GlobalSum(static_cast<unsigned long long>(n)));
    if (plan.cells == 0)
        return plan;

    double maxWeight = 0.0;
    for (double const w : weight)
        maxWeight = std::max(maxWeight, w);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &maxWeight, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (maxWeight > 0.0 && std::isfinite(maxWeight)) {
        for (double& w : weight)
            w /= maxWeight;
    }

    // Per-cell floor, cap and budget share: face cells follow the adaptive
    // source settings, volume cells the volume-emission settings.
    double const loFace = static_cast<double>(cfg.adaptiveSourceLearnedMinPhotons);
    double const hiFace = static_cast<double>(cfg.adaptiveSourceLearnedMaxPhotons);
    double const loVolume = static_cast<double>(cfg.volumeEmissionLearnedMinPhotons);
    double const hiVolume = static_cast<double>(cfg.volumeEmissionLearnedMaxPhotons);
    std::vector<double> lo(n), hi(n);
    plan.budgetPhotons = 0.0;
    double minTotalPhotons = 0.0;
    double maxTotalPhotons = 0.0;
    double totalWeight = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (isVolume[i]) {
            lo[i] = loVolume;
            hi[i] = hiVolume;
            plan.budgetPhotons += static_cast<double>(cfg.volumeEmissionLearnedPhotonsPerCellBudget);
            ++plan.volumeCells;
        } else {
            lo[i] = loFace;
            hi[i] = hiFace;
            plan.budgetPhotons += static_cast<double>(cfg.adaptiveSourceLearnedPhotonsPerCellBudget);
            ++plan.faceCells;
        }
        minTotalPhotons += lo[i];
        maxTotalPhotons += hi[i];
        totalWeight += weight[i];
    }
#ifdef RICH_MPI
    double budgetTotals[4] = {plan.budgetPhotons, minTotalPhotons, maxTotalPhotons, totalWeight};
    MPI_Allreduce(MPI_IN_PLACE, budgetTotals, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    plan.budgetPhotons = budgetTotals[0];
    minTotalPhotons = budgetTotals[1];
    maxTotalPhotons = budgetTotals[2];
    totalWeight = budgetTotals[3];
#endif
    plan.volumeCells = static_cast<size_t>(GlobalSum(static_cast<unsigned long long>(plan.volumeCells)));
    plan.faceCells = static_cast<size_t>(GlobalSum(static_cast<unsigned long long>(plan.faceCells)));

    bool const targetCapApplied =
        cfg.volumeEmissionTargetPacketsPerGen > 0 &&
        plan.budgetPhotons > static_cast<double>(cfg.volumeEmissionTargetPacketsPerGen);
    if (targetCapApplied)
        plan.budgetPhotons = static_cast<double>(cfg.volumeEmissionTargetPacketsPerGen);

    std::vector<double> photons(lo);
    if (plan.budgetPhotons >= maxTotalPhotons) {
        photons = hi;
    } else if (plan.budgetPhotons > minTotalPhotons && totalWeight > 0.0) {
        // Solve sum_i clamp(lambda * w_i, lo_i, hi_i) = plan.budgetPhotons by
        // safeguarded Newton-bisection on the monotone piecewise-linear map
        // S(lambda). Exact even when floor and cap constraints bind together.
        double lambdaLo = 0.0;
        double lambdaHi = 0.0;
        bool hasUpperBracket = false;
        double lambda = plan.budgetPhotons / totalWeight;
        double const kMaxFiniteLambda = std::numeric_limits<double>::max() * 0.0625;
        for (int iter = 0; iter < 96; ++iter) {
            double clampedSum = 0.0;
            double pinnedSum = 0.0;
            double freeWeight = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double const target = lambda * weight[i];
                if (!(target > lo[i])) {
                    clampedSum += lo[i];
                    pinnedSum += lo[i];
                } else if (target >= hi[i]) {
                    clampedSum += hi[i];
                    pinnedSum += hi[i];
                } else {
                    clampedSum += target;
                    freeWeight += weight[i];
                }
            }
            double sums[3] = {clampedSum, pinnedSum, freeWeight};
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
            double const globalSum = sums[0];
            double const globalPinned = sums[1];
            double const globalFreeWeight = sums[2];
            double const residual = globalSum - plan.budgetPhotons;
            if (std::abs(residual) <= 1e-9 * std::max(1.0, plan.budgetPhotons))
                break;
            if (residual < 0.0) {
                lambdaLo = lambda;
            } else {
                lambdaHi = lambda;
                hasUpperBracket = true;
            }
            if (hasUpperBracket &&
                lambdaHi - lambdaLo <= 1e-13 * std::max(1.0, lambdaHi))
                break;

            double nextLambda = 0.0;
            bool useNewton = false;
            if (globalFreeWeight > 0.0) {
                double const candidate = (plan.budgetPhotons - globalPinned) / globalFreeWeight;
                bool const inBracket = hasUpperBracket
                    ? (candidate > lambdaLo && candidate < lambdaHi)
                    : (candidate > lambdaLo);
                if (std::isfinite(candidate) && inBracket && candidate <= kMaxFiniteLambda) {
                    nextLambda = candidate;
                    useNewton = true;
                }
            }
            if (!useNewton) {
                if (hasUpperBracket) {
                    if (lambdaLo > 0.0 && lambdaHi > 10.0 * lambdaLo)
                        nextLambda = std::sqrt(lambdaLo * lambdaHi);
                    else
                        nextLambda = 0.5 * (lambdaLo + lambdaHi);
                } else {
                    nextLambda = (lambda < kMaxFiniteLambda / 16.0)
                        ? lambda * 16.0
                        : kMaxFiniteLambda;
                }
            }
            if (!std::isfinite(nextLambda) || nextLambda == lambda)
                break;
            lambda = nextLambda;
        }
        for (size_t i = 0; i < n; ++i)
            photons[i] = std::clamp(lambda * weight[i], lo[i], hi[i]);
    }

    double sumN = 0.0;
    double sumN2 = 0.0;
    std::vector<double> rounded(n);
    for (size_t i = 0; i < n; ++i) {
        double const roundedVal = targetCapApplied
            ? std::floor(photons[i] + 1e-12)
            : std::round(photons[i]);
        double const value = std::clamp(roundedVal, lo[i], hi[i]);
        rounded[i] = value;
        plan.photonsByCell[ids[i]] = value;
        plan.totalPhotons += static_cast<unsigned long long>(value);
        if (isVolume[i])
            plan.volumePhotons += static_cast<unsigned long long>(value);
        else
            plan.facePhotons += static_cast<unsigned long long>(value);
        if (value <= lo[i])
            ++plan.flooredCells;
        else if (value >= hi[i])
            ++plan.cappedCells;
        sumN += value;
        sumN2 += value * value;
    }
#ifdef RICH_MPI
    unsigned long long counts[5] = {plan.totalPhotons, plan.volumePhotons, plan.facePhotons,
                                    static_cast<unsigned long long>(plan.flooredCells),
                                    static_cast<unsigned long long>(plan.cappedCells)};
    MPI_Allreduce(MPI_IN_PLACE, counts, 5, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    plan.totalPhotons = counts[0];
    plan.volumePhotons = counts[1];
    plan.facePhotons = counts[2];
    plan.flooredCells = static_cast<size_t>(counts[3]);
    plan.cappedCells = static_cast<size_t>(counts[4]);
    double moments[2] = {sumN, sumN2};
    MPI_Allreduce(MPI_IN_PLACE, moments, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    sumN = moments[0];
    sumN2 = moments[1];
    if (WorldSize() > 1) {
        // Percentiles over all learned cells (rank 0), shared with the others.
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        std::vector<double> const all = GatherToRoot(rounded, MPI_DOUBLE, "Neyman plan gather");
        double percentiles[3] = {0.0, 0.0, 0.0};
        if (rank == 0) {
            percentiles[0] = Percentile(all, 0.0);
            percentiles[1] = Percentile(all, 0.5);
            percentiles[2] = Percentile(all, 1.0);
        }
        MPI_Bcast(percentiles, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        plan.minPhotons = percentiles[0];
        plan.medianPhotons = percentiles[1];
        plan.maxPhotons = percentiles[2];
    } else
#endif
    {
        plan.minPhotons = Percentile(rounded, 0.0);
        plan.medianPhotons = Percentile(rounded, 0.5);
        plan.maxPhotons = Percentile(rounded, 1.0);
    }
    plan.concentration = (sumN2 > 0.0)
        ? sumN * sumN / (static_cast<double>(plan.cells) * sumN2)
        : 1.0;
    return plan;
}

// Drive the STORM learned-cell allocator so that every learned cell receives
// exactly the planned count.  With newPhotonsPerCell = 1, boost 1, strength 1
// and score power 1 the allocator computes
//   1 + ceil(extraBudget * score_i / sum_j score_j),
// so passing score_i = n_i - 1 and extraBudget = sum_j (n_j - 1) yields n_i.
// The floor and cap passed alongside are the same ones the plan honoured.
void ApplyNeymanAllocationToControl(
    IMCPostProcessControl& control,
    SourceAllocationPlan const& plan,
    Config const& cfg)
{
    control.adaptiveCells.enabled = true;
    control.adaptiveCells.scores.clear();
    control.adaptiveCells.scores.reserve(plan.photonsByCell.size());
    double extraBudget = 0.0;
    for (auto const& kv : plan.photonsByCell) {
        double const extra = std::max(1.0, kv.second - 1.0);
        control.adaptiveCells.scores[kv.first] = extra;
        extraBudget += extra;
    }
    // The plan is sharded; the budget STORM divides is that of all ranks.
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &extraBudget, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    control.adaptiveCells.strength = 1.0;
    // The plan already honoured each cell's own floor and cap; the allocator's
    // global bounds must not clip either type.
    size_t const minPhotons = cfg.volumeEmissionEnabled
        ? std::min(cfg.adaptiveSourceLearnedMinPhotons, cfg.volumeEmissionLearnedMinPhotons)
        : cfg.adaptiveSourceLearnedMinPhotons;
    size_t const maxPhotons = cfg.volumeEmissionEnabled
        ? std::max(cfg.adaptiveSourceLearnedMaxPhotons, cfg.volumeEmissionLearnedMaxPhotons)
        : cfg.adaptiveSourceLearnedMaxPhotons;
    control.adaptiveCells.maxFactor =
        static_cast<double>(std::max<size_t>(1, maxPhotons));
    control.adaptiveCells.learnedReserveFraction = cfg.adaptiveSourceLearnedReserveFrac;
    control.adaptiveCells.learnedMinFactor = 1.0;
    control.adaptiveCells.observerBudgetMultiplier = 1.0;
    control.adaptiveCells.learnedMinPhotons = minPhotons;
    control.adaptiveCells.learnedMaxPhotons = maxPhotons;
    control.adaptiveCells.scorePower = 1.0;

    control.emission.enabled = true;
    control.emission.useLearnedScores = true;
    control.emission.includeUniformBase = false;
    control.emission.baseMultiplier = 1;
    control.emission.learnedBoostFactor = 1;
    control.emission.learnedExtraBudget =
        static_cast<size_t>(std::llround(extraBudget));
}

std::vector<double> FinalRampStageBudgets(Config const& cfg, double fullBudget)
{
    std::vector<double> budgets;
    double const start = cfg.adaptiveSourceRampStartPhotons;
    if (!(start > 0.0) || !(fullBudget > start))
        return budgets;
    if (!(cfg.adaptiveSourceRampFactor > 1.0) || !std::isfinite(cfg.adaptiveSourceRampFactor)) {
        UniversalError eo("Final-budget ramp needs a factor above 1");
        eo.addEntry("adaptive.source.ramp-factor", cfg.adaptiveSourceRampFactor);
        throw eo;
    }
    for (double budget = start; budget < fullBudget; budget *= cfg.adaptiveSourceRampFactor)
        budgets.push_back(budget);
    return budgets;
}

Config RampStageAllocationConfig(Config const& allocationCfg, double stageBudget)
{
    Config stage = allocationCfg;
    size_t const perCell = std::max<size_t>(1, static_cast<size_t>(std::floor(stageBudget)));
    stage.adaptiveSourceLearnedPhotonsPerCellBudget =
        std::min(stage.adaptiveSourceLearnedPhotonsPerCellBudget, perCell);
    stage.volumeEmissionLearnedPhotonsPerCellBudget =
        std::min(stage.volumeEmissionLearnedPhotonsPerCellBudget, perCell);
    stage.adaptiveSourceLearnedMinPhotons = std::max<size_t>(1, std::min(
        stage.adaptiveSourceLearnedMinPhotons, stage.adaptiveSourceLearnedPhotonsPerCellBudget));
    stage.volumeEmissionLearnedMinPhotons = std::max<size_t>(1, std::min(
        stage.volumeEmissionLearnedMinPhotons, stage.volumeEmissionLearnedPhotonsPerCellBudget));
    return stage;
}

void PrintAdaptiveConvergenceReport(
    std::string const& label,
    Config const& cfg,
    ObserverQualityDiagnostics const& observerQuality,
    size_t finalGenerationIndex,
    size_t finalGenerations,
    bool printBlock,
    int rank)
{
    if (rank != 0 || !observerQuality.enabled || observerQuality.observerCount == 0)
        return;

    // Generations accumulated so far (this one included).  The independent
    // generation estimator shrinks as 1/sqrt(N), which is what the projection
    // below extrapolates; it ignores any further gain from re-allocation.
    double const gensSoFar = static_cast<double>(finalGenerationIndex + 1);
    double const gensRemaining =
        static_cast<double>(finalGenerations) - gensSoFar;

    bool const sigmaMode =
        observerQuality.polarizationMode && cfg.adaptiveObserverTargetPolSigma > 0.0;
    bool const snrMode = observerQuality.polarizationMode && !sigmaMode;

    // "ratio" is how far each observer still is from its target, > 1 means
    // not yet converged, in units where N must grow by ratio^2.
    std::vector<double> ratio;
    ratio.reserve(observerQuality.observerCount);
    size_t valid = 0;
    size_t belowTarget = 0;
    for (size_t i = 0; i < observerQuality.observerCount; ++i) {
        double r = 0.0;
        if (sigmaMode) {
            double const s = observerQuality.sigmaPByObserver[i];
            if (!(s > 0.0) || !std::isfinite(s))
                continue;
            r = s / cfg.adaptiveObserverTargetPolSigma;
        } else if (snrMode) {
            double const snr = observerQuality.snrByObserver[i];
            if (!(snr > 0.0) || !std::isfinite(snr))
                continue;
            r = cfg.adaptiveObserverTargetPolSnr / snr;
        } else {
            double const neff = observerQuality.neffByObserver[i];
            if (!(neff > 0.0) || !std::isfinite(neff))
                continue;
            r = std::sqrt(cfg.adaptiveObserverTargetNeff / neff);
        }
        ++valid;
        if (r <= 1.0)
            ++belowTarget;
        ratio.push_back(r);
    }

    auto projectedRemaining = [&](double r) {
        if (!(r > 0.0) || !std::isfinite(r))
            return 0.0;
        return std::max(0.0, gensSoFar * r * r - gensSoFar);
    };
    double const rP05 = Percentile(ratio, 0.05);
    double const rP25 = Percentile(ratio, 0.25);
    double const rMed = Percentile(ratio, 0.50);
    double const rP75 = Percentile(ratio, 0.75);
    double const rP95 = Percentile(ratio, 0.95);
    double const rMax = Percentile(ratio, 1.00);
    double const fracBelow = valid > 0
        ? static_cast<double>(belowTarget) / static_cast<double>(valid)
        : 0.0;

    // Fraction of observers expected to be converged when the run ends, if
    // every observer keeps its current 1/sqrt(N) trend.
    size_t convergedAtEnd = 0;
    double const endFactor = std::sqrt(
        (gensSoFar + std::max(0.0, gensRemaining)) / gensSoFar);
    for (double r : ratio)
        if (r <= endFactor)
            ++convergedAtEnd;
    double const fracAtEnd = valid > 0
        ? static_cast<double>(convergedAtEnd) / static_cast<double>(valid)
        : 0.0;

    std::string const metric = sigmaMode ? "sigma_P" : (snrMode ? "pol_SNR" : "neff");
    double const target = sigmaMode ? cfg.adaptiveObserverTargetPolSigma
        : (snrMode ? cfg.adaptiveObserverTargetPolSnr : cfg.adaptiveObserverTargetNeff);

    std::cout << "ADAPTIVE_REPORT type=" << label
              << " final_step=" << (finalGenerationIndex + 1) << "/" << finalGenerations
              << " metric=" << metric
              << " target=" << target
              << " observers_valid=" << valid << "/" << observerQuality.observerCount
              << " observers_unestimated=" << observerQuality.sentinelObservers
              << " frac_at_target=" << fracBelow
              << " frac_at_target_projected_end=" << fracAtEnd
              << " distance_p05/med/p95/max=" << rP05 << "/" << rMed << "/" << rP95 << "/" << rMax
              << " gens_remaining_median=" << projectedRemaining(rMed)
              << " gens_remaining_p95=" << projectedRemaining(rP95)
              << " gens_remaining_worst=" << projectedRemaining(rMax)
              << " gens_left_in_run=" << std::max(0.0, gensRemaining);
    if (observerQuality.polarizationMode)
        std::cout << " sigma_p05/med/p95=" << observerQuality.sigmaP05
                  << "/" << observerQuality.sigmaPMedian
                  << "/" << observerQuality.sigmaP95;
    std::cout << " deficit_min/med_raw/max=" << observerQuality.deficitMin
              << "/" << observerQuality.deficitNormalization
              << "/" << observerQuality.deficitMax
              << std::endl;

    if (!printBlock)
        return;

    // Histogram of distance-to-target in factors of two.
    static constexpr double edges[] = {0.5, 1.0, 2.0, 4.0, 8.0, 16.0};
    constexpr size_t nEdges = sizeof(edges) / sizeof(edges[0]);
    std::vector<size_t> hist(nEdges + 1, 0);
    for (double r : ratio) {
        size_t bin = 0;
        while (bin < nEdges && r > edges[bin])
            ++bin;
        hist[bin] += 1;
    }

    std::ostringstream out;
    out << std::setprecision(3);
    out << "----- " << label << " adaptive convergence after final step "
        << (finalGenerationIndex + 1) << "/" << finalGenerations << " -----\n";
    out << "  metric: " << metric << "   target: " << target
        << "   observers with an estimate: " << valid << "/" << observerQuality.observerCount
        << " (" << observerQuality.sentinelObservers << " not yet estimable)\n";
    out << "  distance to target (" << metric << (sigmaMode ? "/target" : ", target/value")
        << "):  p05 " << rP05 << "  p25 " << rP25 << "  med " << rMed
        << "  p75 " << rP75 << "  p95 " << rP95 << "  max " << rMax << "\n";
    out << "  observers at target now: " << belowTarget << "/" << valid
        << " (" << 100.0 * fracBelow << "%),  projected at end of run: "
        << convergedAtEnd << "/" << valid << " (" << 100.0 * fracAtEnd << "%)\n";
    out << "  generations still needed (1/sqrt(N) trend, " << gensSoFar << " done, "
        << std::max(0.0, gensRemaining) << " left):  median "
        << projectedRemaining(rMed) << "  p95 " << projectedRemaining(rP95)
        << "  worst " << projectedRemaining(rMax) << "\n";
    out << "  distance histogram:";
    double lower = 0.0;
    for (size_t b = 0; b <= nEdges; ++b) {
        if (b < nEdges)
            out << "  (" << lower << "," << edges[b] << "]:" << hist[b];
        else
            out << "  >" << lower << ":" << hist[b];
        if (b < nEdges)
            lower = edges[b];
    }
    out << "\n";
    if (observerQuality.polarizationMode)
        out << "  sigma_P p05/med/p95: " << observerQuality.sigmaP05 << " / "
            << observerQuality.sigmaPMedian << " / " << observerQuality.sigmaP95
            << "   pol SNR p05/med/p95: " << observerQuality.snrP05 << " / "
            << observerQuality.snrMedian << " / " << observerQuality.snrP95 << "\n";
    out << "  neff p05/med/p95: " << observerQuality.neffP05 << " / "
        << observerQuality.neffMedian << " / " << observerQuality.neffP95 << "\n";
    out << "  deficit min/avg/max: " << observerQuality.deficitMin << " / "
        << observerQuality.deficitAvg << " / " << observerQuality.deficitMax
        << "   (raw median before normalization " << observerQuality.deficitNormalization
        << ")\n";
    std::cout << out.str() << std::flush;
}

void PrintSourceAllocationPlan(
    std::string const& label,
    SourceAllocationPlan const& plan,
    size_t gen,
    int rank)
{
    if (rank != 0)
        return;
    std::cout << label << " NEYMAN_ALLOCATION gen=" << (gen + 1)
              << " cells=" << plan.cells
              << " budget_photons=" << plan.budgetPhotons
              << " planned_photons=" << plan.totalPhotons
              << " photons/cell min/med/max=" << plan.minPhotons
              << "/" << plan.medianPhotons
              << "/" << plan.maxPhotons
              << " floored_cells=" << plan.flooredCells
              << " capped_cells=" << plan.cappedCells
              << " concentration=" << plan.concentration
              << " face_cells=" << plan.faceCells << " face_photons=" << plan.facePhotons
              << " volume_cells=" << plan.volumeCells << " volume_photons=" << plan.volumePhotons
              << std::endl;
}

// Rosseland weight fraction for a single group with dimensionless boundaries [a, b].
// Uses: integral_a^b x^4 e^x/(e^x-1)^2 dx = a^4/(e^a-1) - b^4/(e^b-1) + 4*(pi^4/15)*planck_integral(a,b)
// Normalized by the full-spectrum integral 4*pi^4/15.
double RosselandWeightFraction(double a, double b)
{
    double const fullIntegral = 4.0 * std::pow(M_PI, 4) / 15.0;
    double boundaryTerm = 0.0;
    if (a > 0.0 && a < 500.0)
        boundaryTerm += std::pow(a, 4) / std::expm1(a);
    if (b > 0.0 && b < 500.0)
        boundaryTerm -= std::pow(b, 4) / std::expm1(b);
    double planckTerm = 4.0 * (std::pow(M_PI, 4) / 15.0) * planck_integral::planck_integral(a, b);
    return (boundaryTerm + planckTerm) / fullIntegral;
}

// Solve for alpha such that:
//   sum_g [ f_g / (alpha * sigmaA[g] + sigmaS[g]) ] = 1/kappaRGrey
// F(alpha) is monotonically decreasing, so bisection converges.
double SolveRosselandAlpha(
    std::vector<double> const& sigmaA,
    std::vector<double> const& sigmaS,
    std::vector<double> const& fRoss,
    double kappaRGrey)
{
    double const target = 1.0 / kappaRGrey;

    auto evalF = [&](double alpha) {
        double sum = 0.0;
        for (size_t g = 0; g < sigmaA.size(); ++g) {
            double denom = alpha * sigmaA[g] + sigmaS[g];
            if (denom > 0.0)
                sum += fRoss[g] / denom;
        }
        return sum - target;
    };

    // F is decreasing: F(0) = sum(f_g/sigmaS_g) - target (large positive if scattering << grey)
    //                   F(inf) → -target (negative)
    // Find bracket
    double lo = 0.0, hi = 1.0;
    while (evalF(hi) > 0.0 && hi < 1e10)
        hi *= 2.0;

    if (evalF(lo) <= 0.0)
        return lo;
    if (evalF(hi) >= 0.0)
        return hi;

    for (int iter = 0; iter < 100; ++iter) {
        double mid = 0.5 * (lo + hi);
        if (evalF(mid) > 0.0)
            lo = mid;
        else
            hi = mid;
        if ((hi - lo) < 1e-12 * (lo + hi + 1e-300))
            break;
    }
    return 0.5 * (lo + hi);
}

// Planck weight fraction for a single group with dimensionless boundaries [a, b].
// Returns the fraction of the Planck spectrum integral_a^b x^3/(e^x-1) dx
// normalised by the full-spectrum integral pi^4/15.
double PlanckWeightFraction(double a, double b)
{
    return planck_integral::planck_integral(a, b);
}

// Solve for alpha such that the Planck-weighted MG absorption matches the grey Planck:
//   sum_g [ f_planck_g * alpha * sigmaA[g] ] = kappaPGrey
// This is a simple ratio (no iteration needed).
double SolvePlanckAlpha(
    std::vector<double> const& sigmaA,
    std::vector<double> const& fPlanck,
    double kappaPGrey)
{
    double mgPlanck = 0.0;
    for (size_t g = 0; g < sigmaA.size(); ++g)
        mgPlanck += fPlanck[g] * sigmaA[g];
    if (mgPlanck <= 0.0)
        return 1.0;
    return kappaPGrey / mgPlanck;
}

bool ComputeOpacityScaleFactor(
    OpacityCalculator const& opacity,
    OpacityCalculator const& greyOpacity,
    ComputationalCell3D const& cell,
    OpacityScaleMode mode,
    double& alpha)
{
  size_t const Ng = opacity.energy_groups_boundary.size() - 1;
  bool const usePlanck = (mode == OpacityScaleMode::Planck);
  double const kT = CG::boltzmann_constant * cell.temperature;
  if (kT <= 0.0 || !std::isfinite(kT)) return false;

  std::vector<double> fWeight(Ng);
  double fTotal = 0.0;
  for (size_t g = 0; g < Ng; ++g) {
    double a = opacity.energy_groups_boundary[g] / kT;
    double b = opacity.energy_groups_boundary[g + 1] / kT;
    if (a >= b || a > 500.0) {
      fWeight[g] = 0.0;
      continue;
    }
    b = std::min(b, 500.0);
    fWeight[g] = usePlanck ? PlanckWeightFraction(a, b)
                           : RosselandWeightFraction(a, b);
    fTotal += fWeight[g];
  }
  if (fTotal <= 0.0) return false;
  for (double& f : fWeight) f /= fTotal;

  std::vector<double> sigA(Ng);
  for (size_t g = 0; g < Ng; ++g)
    sigA[g] = opacity.CalcAbsorptionOpacity(cell, opacity.energy_groups_center[g]);

  if (usePlanck) {
    double const kappaPGrey = greyOpacity.CalcPlanckOpacity(cell);
    if (kappaPGrey <= 0.0 || !std::isfinite(kappaPGrey)) return false;
    // No ad hoc prefactor: alpha is the plain ratio of the grey Planck mean
    // to the Planck-weighted multigroup absorption, so the scaled MG opacity
    // integrates back to the grey value.
    alpha = SolvePlanckAlpha(sigA, fWeight, kappaPGrey);
  } else {
    std::vector<double> sigS(Ng);
    for (size_t g = 0; g < Ng; ++g)
      sigS[g] = opacity.CalcScatteringOpacity(cell, opacity.energy_groups_center[g]);
    double const D_grey = greyOpacity.CalcDiffusionCoefficient(cell);
    if (D_grey <= 0.0 || !std::isfinite(D_grey)) return false;
    double const kappaRGrey = CG::speed_of_light / (3.0 * D_grey);
    alpha = SolveRosselandAlpha(sigA, sigS, fWeight, kappaRGrey);
  }
  return true;
}

void RecomputeOpacityScaleFactors(
    OpacityCalculator& opacity,
    OpacityCalculator const& greyOpacity,
    std::vector<ComputationalCell3D> const& cells,
    size_t const Ncells,
    int const rank,
    OpacityScaleMode mode,
    double const alphaMin,
    double const alphaMax,
    std::function<void(std::unordered_map<size_t, double>)> const&
        applyScaleFactors,
    std::string const& label)
{
  if (!applyScaleFactors)
    throw UniversalError("Post-process opacity scaling policy is not configured");
  if (mode == OpacityScaleMode::Auto)
    throw UniversalError("Opacity scaling mode auto was not resolved from the snapshot");
  // The scale-factor map is rank-local and keyed by cell.ID.  Clear it first so
  // CalcAbsorptionOpacity below samples the unscaled MG opacity, then rebuild it
  // for the cells currently owned by this rank.
  applyScaleFactors(std::unordered_map<size_t, double>());

  std::unordered_map<size_t, double> scaleFactors;
  scaleFactors.reserve(Ncells);

  double alphaMinSeen = std::numeric_limits<double>::max();
  double alphaMaxSeen = 0.0;
  double alphaSum = 0.0;
  size_t alphaCount = 0;
  size_t alphaOutliers = 0;
  size_t alphaClampedLow = 0;
  size_t alphaClampedHigh = 0;

  for (size_t i = 0; i < Ncells; ++i) {
    double alpha;
    if (!ComputeOpacityScaleFactor(opacity, greyOpacity, cells[i], mode, alpha)) continue;

    if (alphaMin > 0.0 && alpha < alphaMin) {
      alpha = alphaMin;
      ++alphaClampedLow;
    }
    if (alphaMax > 0.0 && alpha > alphaMax) {
      alpha = alphaMax;
      ++alphaClampedHigh;
    }
    scaleFactors[cells[i].ID] = alpha;

    alphaMinSeen = std::min(alphaMinSeen, alpha);
    alphaMaxSeen = std::max(alphaMaxSeen, alpha);
    alphaSum += alpha;
    ++alphaCount;
    if (alpha < 0.5 || alpha > 2.0) ++alphaOutliers;
  }

  applyScaleFactors(std::move(scaleFactors));

  double globalMin = 0.0, globalMax = 0.0, globalSum = 0.0;
  size_t clamped[2] = {alphaClampedLow, alphaClampedHigh};
  size_t globalClamped[2] = {alphaClampedLow, alphaClampedHigh};
  size_t globalCount = 0, globalOutliers = 0;
#ifdef RICH_MPI
  MPI_Reduce(&alphaMinSeen, &globalMin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(&alphaMaxSeen, &globalMax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(clamped, globalClamped, 2, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&alphaSum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&alphaCount, &globalCount, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&alphaOutliers, &globalOutliers, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
#else
  globalMin = alphaMinSeen;
  globalMax = alphaMaxSeen;
  globalSum = alphaSum;
  globalCount = alphaCount;
  globalOutliers = alphaOutliers;
#endif

  if (rank == 0) {
    char const* modeStr = mode == OpacityScaleMode::Planck ? "Planck" : "Rosseland";
    double const alphaMean = (globalCount > 0) ? globalSum / static_cast<double>(globalCount) : 1.0;
    std::cout << modeStr << " scale " << label << ": alpha min=" << globalMin
              << " max=" << globalMax << " mean=" << alphaMean
              << " outliers(>2x)=" << globalOutliers << "/" << globalCount
              << " clamped_low=" << globalClamped[0] << " clamped_high=" << globalClamped[1]
              << " bounds=[" << alphaMin << ","
              << (alphaMax > 0.0 ? alphaMax : std::numeric_limits<double>::infinity()) << "]"
              << std::endl;
  }
}

void PrintPolarizationSummary(
    std::string const& label,
    SphericalObserver::ObserverQualitySnapshot const& snap,
    int rank)
{
    if (rank != 0)
        return;

    if (!snap.polarizationEnabled) {
        std::cout << label
                  << " polarization diagnostics unavailable: observer polarization tracking is disabled"
                  << std::endl;
        return;
    }

    size_t const observerCount = snap.energy.size();
    std::vector<double> degree;
    std::vector<double> snr;
    // Noise-debiased degree sqrt(max(0, P^2 - sigma_P^2)), observers with a
    // packet-level uncertainty only (the raw median sits above the true one
    // by up to ~sigma_P at low SNR).
    std::vector<double> debiasedDegree;
    degree.reserve(observerCount);
    snr.reserve(observerCount);
    debiasedDegree.reserve(observerCount);

    size_t activeObservers = 0;
    for (size_t i = 0; i < observerCount; ++i) {
        if (i >= snap.stokesQ.size() || i >= snap.stokesU.size() ||
            i >= snap.polarizationWeightSq.size() ||
            i >= snap.sumKW2Q.size() || i >= snap.sumKW2QQ.size() ||
            i >= snap.sumKW2U.size() || i >= snap.sumKW2UU.size())
            continue;

        auto const quality = polarization_statistics::ComputeQuality(
            snap.energy[i], snap.stokesQ[i], snap.stokesU[i],
            snap.polarizationWeightSq[i], snap.sumKW2Q[i], snap.sumKW2QQ[i],
            snap.sumKW2U[i], snap.sumKW2UU[i]);
        if (!quality.intensityValid)
            continue;

        ++activeObservers;
        degree.push_back(quality.degree);
        if (quality.uncertaintyValid) {
            snr.push_back(quality.snr);
            debiasedDegree.push_back(std::sqrt(std::max(
                0.0, quality.degree * quality.degree - quality.sigmaP * quality.sigmaP)));
        }
    }

    std::cout << label << " polarization summary: active_observers="
              << activeObservers << "/" << observerCount
              << " valid_snr_observers=" << snr.size()
              << " degree_p05/med/p95=" << Percentile(degree, 0.05)
              << "/" << Percentile(degree, 0.50)
              << "/" << Percentile(degree, 0.95);
    if (snr.empty()) {
        std::cout << " snr_p05/med/p95=n/a";
    } else {
        std::cout << " snr_p05/med/p95=" << Percentile(snr, 0.05)
                  << "/" << Percentile(snr, 0.50)
                  << "/" << Percentile(snr, 0.95)
                  << " debiased_degree_p05/med/p95=" << Percentile(debiasedDegree, 0.05)
                  << "/" << Percentile(debiasedDegree, 0.50)
                  << "/" << Percentile(debiasedDegree, 0.95);
    }
    std::cout << std::endl;
}

void PrintGroupPolarizationSummary(
    std::string const& label,
    SphericalObserver::ObserverGroupQualitySnapshot const& snap,
    int rank)
{
    if (rank != 0 || !snap.polarizationEnabled || snap.groupCount < 2)
        return;

    // Medians over the observers with a packet-level uncertainty, as in
    // PrintPolarizationSummary. Where the true degree is below sigma_P the
    // SNR sits near 0.89 however many packets there are, so sigma_P and the
    // debiased degree are what show convergence there.
    for (size_t g = 0; g < snap.groupCount; ++g) {
        std::vector<double> sigmaP;
        std::vector<double> snr;
        std::vector<double> debiasedDegree;
        size_t activeObservers = 0;
        size_t aboveThree = 0;
        for (size_t i = 0; i < snap.observerCount; ++i) {
            if (i >= snap.energy.size() || g >= snap.energy[i].size() ||
                i >= snap.energyWeightSq.size() || g >= snap.energyWeightSq[i].size() ||
                i >= snap.stokesQ.size() || g >= snap.stokesQ[i].size() ||
                i >= snap.stokesU.size() || g >= snap.stokesU[i].size() ||
                i >= snap.sumKW2Q.size() || g >= snap.sumKW2Q[i].size() ||
                i >= snap.sumKW2QQ.size() || g >= snap.sumKW2QQ[i].size() ||
                i >= snap.sumKW2U.size() || g >= snap.sumKW2U[i].size() ||
                i >= snap.sumKW2UU.size() || g >= snap.sumKW2UU[i].size())
                continue;

            auto const quality = polarization_statistics::ComputeQuality(
                snap.energy[i][g], snap.stokesQ[i][g], snap.stokesU[i][g],
                snap.energyWeightSq[i][g], snap.sumKW2Q[i][g], snap.sumKW2QQ[i][g],
                snap.sumKW2U[i][g], snap.sumKW2UU[i][g]);
            if (!quality.intensityValid)
                continue;
            ++activeObservers;
            if (!quality.uncertaintyValid)
                continue;
            sigmaP.push_back(quality.sigmaP);
            snr.push_back(quality.snr);
            debiasedDegree.push_back(std::sqrt(std::max(
                0.0, quality.degree * quality.degree - quality.sigmaP * quality.sigmaP)));
            if (quality.snr > 3.0)
                ++aboveThree;
        }

        double const aboveThreeFraction = snap.observerCount > 0
            ? static_cast<double>(aboveThree) / static_cast<double>(snap.observerCount)
            : 0.0;
        std::cout << label << " group polarization summary: group=" << g
                  << " active_observers=" << activeObservers << "/" << snap.observerCount
                  << " valid_snr_observers=" << snr.size();
        if (snr.empty()) {
            std::cout << " sigma_P_med=n/a debiased_degree_med=n/a snr_med=n/a";
        } else {
            std::cout << " sigma_P_med=" << Percentile(sigmaP, 0.50)
                      << " debiased_degree_med=" << Percentile(debiasedDegree, 0.50)
                      << " snr_med=" << Percentile(snr, 0.50);
        }
        std::cout << " snr_gt3_frac=" << aboveThreeFraction << std::endl;
    }
}

size_t CurrentVmRSSkB()
{
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream fields(line.substr(6));
            size_t kB = 0;
            fields >> kB;
            return kB;
        }
    }
#endif
    return 0;
}

ProcessMemoryKB CurrentProcessMemoryKB()
{
    ProcessMemoryKB m;
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    auto grab = [&](char const* key, size_t& out) {
        std::string const k(key);
        if (line.rfind(k, 0) == 0) {
            std::istringstream fields(line.substr(k.size()));
            fields >> out;
        }
    };
    while (std::getline(f, line)) {
        grab("VmRSS:", m.rss);
        grab("RssAnon:", m.anon);
        grab("RssFile:", m.file);
        grab("RssShmem:", m.shmem);
        grab("VmHWM:", m.peak);
    }
    struct mallinfo2 const mi = mallinfo2();
    m.heapInUse = mi.uordblks / 1024;
    m.heapFree = mi.fordblks / 1024;
    m.heapMmap = mi.hblkhd / 1024;
#endif
    return m;
}

bool ResetPeakRSS()
{
#ifdef __linux__
    std::ofstream f("/proc/self/clear_refs");
    f << "5";
    f.close();
    return !f.fail();
#else
    return false;
#endif
}

void ReportGenerationMemory(char const* pass, size_t generation, int rank, int mpiSize,
                            Tessellation3D const& tess, size_t censusParticles)
{
#ifdef RICH_MPI
    static MPI_Comm nodeComm = MPI_COMM_NULL;
    if (nodeComm == MPI_COMM_NULL)
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &nodeComm);
    ProcessMemoryKB const mem = CurrentProcessMemoryKB();
    double const rssMB = static_cast<double>(mem.rss) / 1024.0;
    double const peakMB = static_cast<double>(mem.peak) / 1024.0;
    // rss, anon, shmem, heap in use, heap free, peak rss (MB)
    double local[6] = {rssMB, mem.anon / 1024.0, mem.shmem / 1024.0, mem.heapInUse / 1024.0, mem.heapFree / 1024.0, peakMB};
    double nodeSum[6] = {0, 0, 0, 0, 0, 0}, worstNode[6] = {0, 0, 0, 0, 0, 0}, globalSum[6] = {0, 0, 0, 0, 0, 0};
    MPI_Allreduce(local, nodeSum, 6, MPI_DOUBLE, MPI_SUM, nodeComm);
    MPI_Reduce(nodeSum, worstNode, 6, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(local, globalSum, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double globalMaxMB = 0.0;
    MPI_Allreduce(&rssMB, &globalMaxMB, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    int const maxCandidate = (rssMB == globalMaxMB) ? rank : std::numeric_limits<int>::max();
    int maxRank = 0;
    MPI_Allreduce(&maxCandidate, &maxRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    // Heaviest rank peak with its rank, and the node with the largest sum of
    // rank peaks with its first world rank (MAXLOC keeps the lowest rank on ties).
    int nodeLeader = rank;
    MPI_Allreduce(MPI_IN_PLACE, &nodeLeader, 1, MPI_INT, MPI_MIN, nodeComm);
    struct { double value; int rank; } peakLoc[2] = {{peakMB, rank}, {nodeSum[5], nodeLeader}}, peakMax[2];
    MPI_Allreduce(peakLoc, peakMax, 2, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    double const n = static_cast<double>(std::max(1, mpiSize));
    if (rank == 0)
        std::cerr << "MEMORY_GEN pass=" << pass << " gen=" << generation
                  << " rss_mean_MB=" << globalSum[0] / n
                  << " rss_max_MB=" << globalMaxMB << " max_rank=" << maxRank
                  << " worst_node_sum_GB=" << worstNode[0] / 1024.0
                  << " worst_node_anon_GB=" << worstNode[1] / 1024.0
                  << " worst_node_shmem_GB=" << worstNode[2] / 1024.0
                  << " worst_node_heap_in_use_GB=" << worstNode[3] / 1024.0
                  << " worst_node_heap_free_GB=" << worstNode[4] / 1024.0
                  << " mean_anon_MB=" << globalSum[1] / n
                  << " mean_shmem_MB=" << globalSum[2] / n
                  << " mean_heap_in_use_MB=" << globalSum[3] / n
                  << " mean_heap_free_MB=" << globalSum[4] / n
                  << " worst_node_rank_peaks_sum_GB=" << peakMax[1].value / 1024.0
                  << " worst_rank_peaks_node_first_rank=" << peakMax[1].rank
                  << " peak_max_MB=" << peakMax[0].value << " peak_max_rank=" << peakMax[0].rank
                  << " mean_peak_MB=" << globalSum[5] / n << std::endl;
    if (rank == maxRank)
        std::cerr << "MEMORY_GEN_MAXRANK pass=" << pass << " gen=" << generation << " rank=" << rank
                  << " rss_MB=" << rssMB
                  << " anon_MB=" << mem.anon / 1024.0 << " shmem_MB=" << mem.shmem / 1024.0
                  << " heap_in_use_MB=" << mem.heapInUse / 1024.0 << " heap_free_MB=" << mem.heapFree / 1024.0
                  << " heap_mmap_MB=" << mem.heapMmap / 1024.0
                  << " peak_MB=" << peakMB
                  << " local_cells=" << tess.GetPointNo()
                  << " points_with_ghosts=" << tess.GetTotalPointNumber()
                  << " faces=" << tess.GetTotalFacesNumber()
                  << " face_vertices=" << tess.GetFacePoints().size()
                  << " census_particles=" << censusParticles << std::endl;
    ResetPeakRSS();
#else
    (void)pass; (void)generation; (void)rank; (void)mpiSize; (void)tess; (void)censusParticles;
#endif
}

double WeightBoundedPacketLimit(unsigned long long emittingCells)
{
    return std::max(1.0e7 / static_cast<double>(std::max<unsigned long long>(1, emittingCells)), 1.0e4);
}

namespace {

// Global number of cells with face-source or volume emission in the current
// decomposition, the N of WeightBoundedPacketLimit (collective).
unsigned long long GlobalEmittingCells(PostprocessRuntime const& runtime, size_t nCells)
{
    bool const haveVolume = runtime.volumeEmissionCellLuminosity.size() == nCells;
    bool const haveFace = runtime.fluxSourceCellLuminosity.size() == nCells;
    unsigned long long count = 0;
    for (size_t i = 0; i < nCells; ++i) {
        double const luminosity = (haveVolume ? runtime.volumeEmissionCellLuminosity[i] : 0.0) +
                                  (haveFace ? runtime.fluxSourceCellLuminosity[i] : 0.0);
        if (luminosity > 0.0)
            ++count;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    return count;
}

} // namespace

PredictedProbePackets PredictProbeSourcePackets(
    std::vector<ComputationalCell3D> const& cells,
    size_t const nCells,
    PostprocessRuntime const& runtime,
    std::unordered_map<size_t, double> const& learnedScores,
    std::vector<size_t> const& burninPhotons,
    size_t const probePhotons,
    double const explorationWeightFraction,
    bool const capLearned,
    std::string const& label,
    int const rank,
    int const mpiSize)
{
    if (runtime.volumeEmissionCellLuminosity.size() != nCells || cells.size() < nCells) {
        UniversalError eo(label + ": predicted probe load balance needs the per-cell volume emission of the current decomposition");
        eo.addEntry("volumeEmissionCellLuminosity.size()",
                    static_cast<double>(runtime.volumeEmissionCellLuminosity.size()));
        eo.addEntry("cells.size()", static_cast<double>(cells.size()));
        eo.addEntry("Ncells", static_cast<double>(nCells));
        throw eo;
    }
    double const escapingReference = runtime.lastEscapingLuminosity > 0.0
        ? runtime.lastEscapingLuminosity : runtime.fluxSourceInjectedLuminosity;
    double const capLuminosity = explorationWeightFraction * escapingReference;
    if (!(capLuminosity > 0.0) || !std::isfinite(capLuminosity)) {
        UniversalError eo(label + ": predicted probe load balance has no valid exploration cap");
        eo.addEntry("escapingReference", escapingReference);
        eo.addEntry("explorationWeightFraction", explorationWeightFraction);
        throw eo;
    }
    double const packetLimit = WeightBoundedPacketLimit(GlobalEmittingCells(runtime, nCells));
    // The learned scores are sharded; fetch those of the local cells.
    std::unordered_map<size_t, double> const localScores =
        LocalizeShardedCellValues(learnedScores, cells, nCells);
    std::vector<size_t> predicted(nCells, 0);
    uint64_t localPredicted = 0;
    for (size_t i = 0; i < nCells; ++i) {
        // STORM's per-cell emission is the face-source plus the volume energy.
        double const luminosity = runtime.volumeEmissionCellLuminosity[i] +
            (i < runtime.fluxSourceCellLuminosity.size() ? runtime.fluxSourceCellLuminosity[i] : 0.0);
        size_t photons = i < burninPhotons.size() ? burninPhotons[i] : 0;
        if (luminosity > 0.0) {
            auto const it = localScores.find(cells[i].ID);
            bool const learned = it != localScores.end() &&
                std::isfinite(it->second) && it->second > 0.0;
            size_t const capped = static_cast<size_t>(std::clamp(
                std::ceil(luminosity / capLuminosity), 1.0, packetLimit));
            photons = !learned ? capped
                : (capLearned ? std::max(probePhotons, capped) : probePhotons);
        }
        predicted[i] = photons;
        localPredicted += photons;
    }
    uint64_t predictedSum = localPredicted;
    uint64_t predictedMax = localPredicted;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &predictedSum, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &predictedMax, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (rank == 0)
        std::cout << label << " cap_luminosity=" << capLuminosity
                  << " erg/s predicted_packets=" << predictedSum
                  << " max_rank_predicted_packets_before_lb=" << predictedMax
                  << " mean_rank=" << static_cast<double>(predictedSum) / std::max(1, mpiSize)
                  << std::endl;
    PredictedProbePackets result;
    result.perCell = std::move(predicted);
    result.total = predictedSum;
    return result;
}

PredictedProbePackets PredictPlannedSourcePackets(
    std::vector<ComputationalCell3D> const& cells,
    size_t const nCells,
    PostprocessRuntime const& runtime,
    SourceAllocationPlan const& plan,
    double const capLuminosity,
    bool const capLearned,
    std::string const& label,
    int const rank,
    int const mpiSize)
{
    if (cells.size() < nCells) {
        UniversalError eo(label + ": planned-packet load balance has fewer cells than the decomposition");
        eo.addEntry("cells.size()", static_cast<double>(cells.size()));
        eo.addEntry("Ncells", static_cast<double>(nCells));
        throw eo;
    }
    bool const haveVolume = runtime.volumeEmissionCellLuminosity.size() == nCells;
    bool const haveFace = runtime.fluxSourceCellLuminosity.size() == nCells;
    bool const bounded = capLuminosity > 0.0 && std::isfinite(capLuminosity);
    double const packetLimit = WeightBoundedPacketLimit(GlobalEmittingCells(runtime, nCells));
    // The plan is sharded; fetch the counts of the local cells.
    std::unordered_map<size_t, double> const localPlan =
        LocalizeShardedCellValues(plan.photonsByCell, cells, nCells);
    std::vector<size_t> predicted(nCells, 0);
    uint64_t localPredicted = 0;
    for (size_t i = 0; i < nCells; ++i) {
        // STORM's per-cell emission is the face-source plus the volume energy.
        double const luminosity = (haveVolume ? runtime.volumeEmissionCellLuminosity[i] : 0.0) +
                                  (haveFace ? runtime.fluxSourceCellLuminosity[i] : 0.0);
        size_t const byWeight = bounded && luminosity > 0.0
            ? static_cast<size_t>(std::clamp(std::ceil(luminosity / capLuminosity), 1.0, packetLimit))
            : 1;
        size_t photons = 0;
        auto const it = localPlan.find(cells[i].ID);
        if (it != localPlan.end()) {
            // ApplyNeymanAllocationToControl makes a learned cell with plan n
            // emit 1 + max(1, n - 1) packets.
            photons = 1 + static_cast<size_t>(std::max(1.0, it->second - 1.0));
            if (capLearned && bounded && luminosity > 0.0)
                photons = std::max(photons, byWeight);
        } else if (luminosity > 0.0) {
            photons = byWeight;
        }
        predicted[i] = photons;
        localPredicted += photons;
    }
    uint64_t predictedSum = localPredicted;
    uint64_t predictedMax = localPredicted;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &predictedSum, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &predictedMax, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
#endif
    if (rank == 0)
        std::cout << label << " cap_luminosity=" << capLuminosity
                  << " erg/s planned_learned_packets=" << plan.totalPhotons
                  << " predicted_packets=" << predictedSum
                  << " max_rank_predicted_packets_before_lb=" << predictedMax
                  << " mean_rank=" << static_cast<double>(predictedSum) / std::max(1, mpiSize)
                  << std::endl;
    PredictedProbePackets result;
    result.perCell = std::move(predicted);
    result.total = predictedSum;
    return result;
}

void PrintVmRSS(std::string const&, int) {}



} // namespace imc_postprocess_tde

namespace imc_postprocess_tde {

void PrintBirthWeightSummary(std::string const& label,
                             RadiationIMC::GroupSamplingDiagnostics const& finalTotals,
                             int rank)
{
    if (rank != 0)
        return;
    using Diag = RadiationIMC::GroupSamplingDiagnostics;
    for (size_t c = 0; c < Diag::kBirthClasses; ++c) {
        size_t total = 0;
        for (size_t const n : finalTotals.birthWeightHistogram[c])
            total += n;
        if (total == 0)
            continue;
        std::cout << "BIRTH_WEIGHT_FINAL " << label << " class=" << c << " kind=" << (c % 4)
                  << " exploration=" << (c / 4) << " births=" << total
                  << " max=" << finalTotals.birthWeightMax[c]
                  << " decades_from_1e30=" << BandList(finalTotals.birthWeightHistogram[c]) << std::endl;
    }
}

} // namespace imc_postprocess_tde
