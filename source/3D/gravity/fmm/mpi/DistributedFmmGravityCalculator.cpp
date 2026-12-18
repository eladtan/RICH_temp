#include "3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp"

#ifdef RICH_MPI

#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <limits>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "3D/gravity/fmm/FmmDualTreeTraversal.hpp"
#include "3D/gravity/fmm/FmmKernels.hpp"
#include "3D/gravity/fmm/FmmPasses.hpp"
#include "3D/gravity/fmm/FmmTaylorExpansion.hpp"
#include "3D/gravity/fmm/mpi/FmmPatchDistributedSolver.hpp"
#include "3D/gravity/fmm/mpi/FmmGlobalDyadicLattice.hpp"
#include "3D/gravity/fmm/mpi/FmmPackets.hpp"
#include "3D/gravity/fmm/mpi/FmmRecordExchange.hpp"
#include <MeshDecomposer3D/hilbert/HilbertOrder3D.hpp>
#include "misc/universal_error.hpp"
#include "VOLT/Host.hpp"

namespace
{

// True for +0.0 exactly (not -0.0, not NaN).
bool IsPositiveZero(double Value)
{
    double const Zero = 0.0;
    return std::memcmp(&Value, &Zero, sizeof(double)) == 0;
}

inline bool DoubleBitsEqual(double First, double Second)
{
    std::uint64_t FirstBits = 0;
    std::uint64_t SecondBits = 0;
    std::memcpy(&FirstBits, &First, sizeof(FirstBits));
    std::memcpy(&SecondBits, &Second, sizeof(SecondBits));
    return FirstBits == SecondBits;
}

inline std::uint64_t MixOriginHash(int OriginRank, std::uint64_t OriginIndex)
{
    std::uint64_t Mixed = (static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(OriginRank)) << 40) ^
        OriginIndex;
    Mixed += 0x9e3779b97f4a7c15ull;
    Mixed = (Mixed ^ (Mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    Mixed = (Mixed ^ (Mixed >> 27)) * 0x94d049bb133111ebull;
    return Mixed ^ (Mixed >> 31);
}
typedef std::chrono::steady_clock Clock;

// Each extra forced level costs roughly eight nodes per particle once leaves
// hold a single body. This only catches runaway depth; the real signal is the
// requested LET payload reported by the FMMLET diagnostic.
constexpr std::size_t kMaxNodesPerParticle = 64;

// Sentinel shared with FmmLetPlan::executeDeferredTargets for a collective
// clean fallback from single-wave micro-LET to multi-wave rebuildTopology().
constexpr char kMicroLetBudgetFallbackError[] =
    "FmmLetPlan::executeDeferredTargets: micro-LET memory budget exceeded; fallback to topology rebuild required";

struct GravityOwnerParticle
{
    double position[3] = {0.0, 0.0, 0.0};
    double mass = 0.0;
    std::uint64_t cellId = 0;
    std::uint64_t originIndex = 0;
    std::uint64_t mortonKey = 0;
    int originRank = -1;
    int reserved = 0;
};

struct GravityOwnerResult
{
    double acceleration[3] = {0.0, 0.0, 0.0};
    double potential = 0.0;
    std::uint64_t originIndex = 0;
    int originRank = -1;
    int reserved = 0;
};

struct CompactGravityOwnerResult {
    double acceleration[3] = {0.0, 0.0, 0.0};
    std::uint32_t originIndex = 0;
    std::uint32_t reserved = 0;
};

// 56-byte wire record for compact forward redistribution: packs the 1-bit
// target flag into bit 63 of the <=61-bit key, shrinks originIndex to 32-bit,
// and drops originRank (reconstructed from ReceiveCounts[peer] on receive).
struct CompactGravityOwnerParticle {
    double position[3] = {0.0, 0.0, 0.0};
    double mass = 0.0;
    std::uint64_t cellId = 0;
    std::uint64_t mortonKeyAndTarget = 0;
    std::uint32_t originIndex = 0;
    std::uint32_t reserved = 0;
};

struct ForwardSortKey {
    std::uint64_t mortonKey = 0;
    std::uint32_t localIndex = 0;
    std::uint32_t reserved = 0;
};

// 56-byte wire record for incremental forward gravity-owner delta exchange.
// Top 2 bits of opAndOriginRank encode the operation (0=UpdateInPlace,
// 1=Delete, 2=Insert); bottom 30 bits store originRank (< 2^30).
struct IncrementalGravityDelta {
    double position[3] = {0.0, 0.0, 0.0};
    double mass = 0.0;
    std::uint64_t cellId = 0;
    std::uint64_t mortonKeyAndTarget = 0;
    std::uint32_t originIndex = 0;
    std::uint32_t opAndOriginRank = 0;
};

struct PendingSenderUpdate {
    std::uint32_t sendPos = 0;
    CompactGravityOwnerParticle nextParticle;
};

struct ParticleOrderKey {
    std::uint64_t mortonKey = 0;
    std::uint64_t cellId = 0;
    int originRank = 0;
    std::uint64_t originIndex = 0;
};

constexpr std::uint32_t kDeltaOpShift = 30u;
constexpr std::uint32_t kDeltaRankMask = (UINT32_C(1) << kDeltaOpShift) - 1u;
constexpr std::uint32_t kDeltaOpUpdate = 0u;
constexpr std::uint32_t kDeltaOpDelete = 1u;
constexpr std::uint32_t kDeltaOpInsert = 2u;

constexpr std::uint64_t kForwardTargetBit = UINT64_C(1) << 63;
constexpr std::uint64_t kForwardKeyMask = ~kForwardTargetBit;

static_assert(sizeof(IncrementalGravityDelta) == 56,
              "Incremental gravity delta records must be 56 bytes");
static_assert(std::is_trivially_copyable<IncrementalGravityDelta>::value,
              "Incremental gravity delta records must be wire-copyable");

inline bool ParticleBeforeKey(const GravityOwnerParticle& Particle,
                              const ParticleOrderKey& Key)
{
    if(Particle.mortonKey != Key.mortonKey)
        return Particle.mortonKey < Key.mortonKey;
    if(Particle.cellId != Key.cellId)
        return Particle.cellId < Key.cellId;
    if(Particle.originRank != Key.originRank)
        return Particle.originRank < Key.originRank;
    return Particle.originIndex < Key.originIndex;
}

inline bool ParticleMatchesKey(const GravityOwnerParticle& Particle,
                               const ParticleOrderKey& Key)
{
    return Particle.mortonKey == Key.mortonKey &&
        Particle.cellId == Key.cellId &&
        Particle.originRank == Key.originRank &&
        Particle.originIndex == Key.originIndex;
}

inline bool ParticleOrderLess(const GravityOwnerParticle& First,
                              const GravityOwnerParticle& Second)
{
    if(First.mortonKey != Second.mortonKey)
        return First.mortonKey < Second.mortonKey;
    if(First.cellId != Second.cellId)
        return First.cellId < Second.cellId;
    if(First.originRank != Second.originRank)
        return First.originRank < Second.originRank;
    return First.originIndex < Second.originIndex;
}

inline bool KeyOrderLess(const ParticleOrderKey& First,
                         const ParticleOrderKey& Second)
{
    if(First.mortonKey != Second.mortonKey)
        return First.mortonKey < Second.mortonKey;
    if(First.cellId != Second.cellId)
        return First.cellId < Second.cellId;
    if(First.originRank != Second.originRank)
        return First.originRank < Second.originRank;
    return First.originIndex < Second.originIndex;
}

static_assert(std::is_trivially_copyable<GravityOwnerParticle>::value,
              "Gravity redistribution particles must be wire-copyable");
static_assert(std::is_trivially_copyable<GravityOwnerResult>::value,
              "Gravity redistribution results must be wire-copyable");
static_assert(sizeof(CompactGravityOwnerResult) == 32,
              "Compact gravity redistribution results must be 32 bytes");
static_assert(std::is_trivially_copyable<CompactGravityOwnerResult>::value,
              "Compact gravity redistribution results must be wire-copyable");
static_assert(sizeof(CompactGravityOwnerParticle) == 56,
              "Compact forward gravity particles must be 56 bytes");
static_assert(std::is_trivially_copyable<CompactGravityOwnerParticle>::value,
              "Compact forward gravity particles must be wire-copyable");

// Packed 24x8 Hilbert transition table (192 bytes in L1), derived once per
// process from HilbertCurve3D<Vector3D> so every state and octant matches
// HilbertCurve3D<Vector3D>::Hilbert3D_xyz2d bit-for-bit.
struct FastHilbertLut {
    std::uint8_t Transition[24][8];
};

const FastHilbertLut& GetFastHilbertLut()
{
    static const FastHilbertLut Lut = [] {
        FastHilbertLut Table{};
        const HilbertCurve3D<Vector3D> RefCurve;
        const auto ProbeOctants = [&](int Depth, std::uint32_t Px,
                                      std::uint32_t Py, std::uint32_t Pz,
                                      std::uint8_t OutOct[8]) -> std::uint32_t {
            const double Step = std::ldexp(1.0, -(Depth + 1));
            std::uint32_t Sig = 0;
            for(std::uint32_t Cell = 0; Cell < 8; ++Cell) {
                const std::uint32_t Bx = (Cell >> 2) & 1u;
                const std::uint32_t By = (Cell >> 1) & 1u;
                const std::uint32_t Bz = Cell & 1u;
                const Vector3D Pt(
                    (static_cast<double>((Px << 1) | Bx) + 0.5) * Step,
                    (static_cast<double>((Py << 1) | By) + 0.5) * Step,
                    (static_cast<double>((Pz << 1) | Bz) + 0.5) * Step);
                const std::uint8_t Oct = static_cast<std::uint8_t>(
                    RefCurve.Hilbert3D_xyz2d(Pt, Depth + 1) & 7ull);
                OutOct[Cell] = Oct;
                Sig |= static_cast<std::uint32_t>(Oct) << (3u * Cell);
            }
            return Sig;
        };

        struct StateSeed {
            int Depth = 0;
            std::uint32_t Px = 0;
            std::uint32_t Py = 0;
            std::uint32_t Pz = 0;
            std::uint8_t Oct[8] = {};
        };
        std::unordered_map<std::uint32_t, std::uint8_t> StateBySig;
        std::vector<StateSeed> States;
        States.reserve(24);

        StateSeed Root;
        const std::uint32_t RootSig = ProbeOctants(0, 0, 0, 0, Root.Oct);
        StateBySig[RootSig] = 0;
        States.push_back(Root);

        for(std::size_t S = 0; S < States.size(); ++S) {
            const StateSeed Cur = States[S];
            for(std::uint32_t Cell = 0; Cell < 8; ++Cell) {
                const std::uint32_t Bx = (Cell >> 2) & 1u;
                const std::uint32_t By = (Cell >> 1) & 1u;
                const std::uint32_t Bz = Cell & 1u;
                const int NextDepth = Cur.Depth + 1;
                if(NextDepth > 15)
                    throw UniversalError(
                        "DistributedFmmGravityCalculator: FastHilbertLut BFS exceeded depth");
                StateSeed Child;
                Child.Depth = NextDepth;
                Child.Px = (Cur.Px << 1) | Bx;
                Child.Py = (Cur.Py << 1) | By;
                Child.Pz = (Cur.Pz << 1) | Bz;
                const std::uint32_t ChildSig = ProbeOctants(
                    Child.Depth, Child.Px, Child.Py, Child.Pz, Child.Oct);
                auto It = StateBySig.find(ChildSig);
                std::uint8_t NextState = 0;
                if(It == StateBySig.end()) {
                    if(States.size() >= 24)
                        throw UniversalError(
                            "DistributedFmmGravityCalculator: FastHilbertLut exceeded 24 states");
                    NextState = static_cast<std::uint8_t>(States.size());
                    StateBySig[ChildSig] = NextState;
                    States.push_back(Child);
                } else {
                    NextState = It->second;
                }
                Table.Transition[S][Cell] = static_cast<std::uint8_t>(
                    (static_cast<unsigned>(NextState) << 3u) |
                    static_cast<unsigned>(Cur.Oct[Cell]));
            }
        }
        return Table;
    }();
    return Lut;
}

inline std::uint32_t QuantizeHilbertAxis(double Value, double Scale)
{
    // Exact bit vector of (Value > 2^-1, ..., Value > 2^-K) for Value in [0, 1]
    // using Sterbenz-exact power-of-two scaling: ceil(Value * 2^K) - 1 (0 at 0).
    const double Scaled = Value * Scale;
    std::uint32_t Bits = static_cast<std::uint32_t>(Scaled);
    if(Bits != 0u && static_cast<double>(Bits) == Scaled)
        --Bits;
    return Bits;
}

inline std::uint64_t ComputeFastHilbertKey(const Vector3D& UnitPoint,
                                           int KeyLevel,
                                           const FastHilbertLut& Lut)
{
    if(KeyLevel <= 0)
        return 0;
    const double Scale = std::ldexp(1.0, KeyLevel);
    const std::uint32_t Ix = QuantizeHilbertAxis(UnitPoint.x, Scale);
    const std::uint32_t Iy = QuantizeHilbertAxis(UnitPoint.y, Scale);
    const std::uint32_t Iz = QuantizeHilbertAxis(UnitPoint.z, Scale);
    std::uint64_t Key = 0;
    std::uint8_t State = 0;
    for(int Shift = KeyLevel - 1; Shift >= 0; --Shift) {
        const std::uint32_t Cell =
            (((Ix >> Shift) & 1u) << 2u) |
            (((Iy >> Shift) & 1u) << 1u) |
            ((Iz >> Shift) & 1u);
        const std::uint8_t Entry = Lut.Transition[State][Cell];
        Key = (Key << 3u) | static_cast<std::uint64_t>(Entry & 7u);
        State = static_cast<std::uint8_t>(Entry >> 3u);
    }
    return Key;
}

// 11-bit LSD radix sort on mortonKey followed by exact (cellId, localIndex)
// tie-breaking on equal-key runs (originRank is constant before sending).
void SortForwardKeysRadix(std::vector<ForwardSortKey>& Keys,
                          std::vector<ForwardSortKey>& Scratch,
                          const std::vector<std::uint64_t>& CellIds)
{
    const std::size_t Count = Keys.size();
    if(Count <= 1)
        return;

    std::uint64_t OrDiff = 0;
    const std::uint64_t FirstKey = Keys[0].mortonKey;
    for(std::size_t i = 1; i < Count; ++i)
        OrDiff |= (Keys[i].mortonKey ^ FirstKey);

    if(OrDiff != 0) {
        Scratch.resize(Count);
        ForwardSortKey* Src = Keys.data();
        ForwardSortKey* Dst = Scratch.data();
        bool Swapped = false;
        constexpr std::size_t Buckets = 2048;
        std::uint32_t Counts[Buckets];
        for(unsigned Shift = 0; Shift < 64; Shift += 11) {
            if(((OrDiff >> Shift) & 0x7FFull) == 0)
                continue;
            std::memset(Counts, 0, sizeof(Counts));
            for(std::size_t i = 0; i < Count; ++i)
                ++Counts[(Src[i].mortonKey >> Shift) & 0x7FFull];
            std::uint32_t Offset = 0;
            for(std::size_t b = 0; b < Buckets; ++b) {
                const std::uint32_t C = Counts[b];
                Counts[b] = Offset;
                Offset += C;
            }
            for(std::size_t i = 0; i < Count; ++i) {
                const std::size_t Bucket = static_cast<std::size_t>(
                    (Src[i].mortonKey >> Shift) & 0x7FFull);
                Dst[Counts[Bucket]++] = Src[i];
            }
            std::swap(Src, Dst);
            Swapped = !Swapped;
        }
        if(Swapped)
            Keys.swap(Scratch);
    }

    // Resolve any equal-mortonKey runs by exact (cellId, originIndex) order.
    std::size_t RunStart = 0;
    while(RunStart + 1 < Count) {
        if(Keys[RunStart].mortonKey != Keys[RunStart + 1].mortonKey) {
            ++RunStart;
            continue;
        }
        std::size_t RunEnd = RunStart + 2;
        while(RunEnd < Count && Keys[RunEnd].mortonKey == Keys[RunStart].mortonKey)
            ++RunEnd;
        std::sort(Keys.begin() + static_cast<std::ptrdiff_t>(RunStart),
                  Keys.begin() + static_cast<std::ptrdiff_t>(RunEnd),
                  [&CellIds](const ForwardSortKey& First,
                             const ForwardSortKey& Second) {
                      const std::uint64_t FirstCell = CellIds[First.localIndex];
                      const std::uint64_t SecondCell = CellIds[Second.localIndex];
                      if(FirstCell != SecondCell)
                          return FirstCell < SecondCell;
                      return First.localIndex < Second.localIndex;
                  });
        RunStart = RunEnd;
    }
}

inline bool CompactRunBefore(const CompactGravityOwnerParticle& First,
                             int FirstPeer,
                             const CompactGravityOwnerParticle& Second,
                             int SecondPeer)
{
    const std::uint64_t FirstKey = First.mortonKeyAndTarget & kForwardKeyMask;
    const std::uint64_t SecondKey = Second.mortonKeyAndTarget & kForwardKeyMask;
    if(FirstKey != SecondKey)
        return FirstKey < SecondKey;
    if(First.cellId != Second.cellId)
        return First.cellId < Second.cellId;
    if(FirstPeer != SecondPeer)
        return FirstPeer < SecondPeer;
    return First.originIndex < Second.originIndex;
}

inline GravityOwnerParticle UnpackCompactForwardParticle(
    const CompactGravityOwnerParticle& Compact,
    int OriginRank)
{
    GravityOwnerParticle Particle;
    Particle.position[0] = Compact.position[0];
    Particle.position[1] = Compact.position[1];
    Particle.position[2] = Compact.position[2];
    Particle.mass = Compact.mass;
    Particle.cellId = Compact.cellId;
    Particle.originIndex = static_cast<std::uint64_t>(Compact.originIndex);
    Particle.mortonKey = Compact.mortonKeyAndTarget & kForwardKeyMask;
    Particle.originRank = OriginRank;
    Particle.reserved = (Compact.mortonKeyAndTarget & kForwardTargetBit) != 0 ? 1 : 0;
    return Particle;
}

// K-way merge of per-sender sorted CompactGravityOwnerParticle runs from
// MPI_Alltoallv into globally sorted GravityOwnerParticle output.
void MergeCompactForwardRuns(
    const std::vector<CompactGravityOwnerParticle>& Received,
    const std::vector<int>& ReceiveCounts,
    const std::vector<int>& ReceiveDisplacements,
    int Size,
    std::vector<GravityOwnerParticle>& Output)
{
    struct Run {
        std::size_t Cursor = 0;
        std::size_t End = 0;
        int Peer = 0;
    };
    std::vector<Run> Runs;
    Runs.reserve(static_cast<std::size_t>(std::min(Size, 64)));
    for(int Peer = 0; Peer < Size; ++Peer) {
        const int Bytes = ReceiveCounts[static_cast<std::size_t>(Peer)];
        if(Bytes <= 0)
            continue;
        const std::size_t Start = static_cast<std::size_t>(
            ReceiveDisplacements[static_cast<std::size_t>(Peer)]) /
            sizeof(CompactGravityOwnerParticle);
        const std::size_t Count = static_cast<std::size_t>(Bytes) /
            sizeof(CompactGravityOwnerParticle);
        Runs.push_back(Run{Start, Start + Count, Peer});
    }

    Output.resize(Received.size());
    if(Runs.empty())
        return;
    if(Runs.size() == 1) {
        const Run& Only = Runs[0];
        for(std::size_t i = 0; i < Only.End - Only.Cursor; ++i)
            Output[i] = UnpackCompactForwardParticle(
                Received[Only.Cursor + i], Only.Peer);
        return;
    }

    if(Runs.size() <= 8) {
        std::size_t OutIdx = 0;
        std::size_t ActiveRuns = Runs.size();
        while(ActiveRuns > 0) {
            std::size_t Best = 0;
            for(std::size_t r = 1; r < ActiveRuns; ++r) {
                if(CompactRunBefore(Received[Runs[r].Cursor], Runs[r].Peer,
                                    Received[Runs[Best].Cursor], Runs[Best].Peer))
                    Best = r;
            }
            Output[OutIdx++] = UnpackCompactForwardParticle(
                Received[Runs[Best].Cursor], Runs[Best].Peer);
            ++Runs[Best].Cursor;
            if(Runs[Best].Cursor == Runs[Best].End) {
                --ActiveRuns;
                if(Best != ActiveRuns)
                    Runs[Best] = Runs[ActiveRuns];
            }
        }
        return;
    }

    // Binary min-heap of active run indices for K > 8.
    std::vector<std::size_t> Heap(Runs.size());
    for(std::size_t i = 0; i < Runs.size(); ++i)
        Heap[i] = i;
    const auto SiftDown = [&](std::size_t Pos, std::size_t HeapSize) {
        while(true) {
            std::size_t Smallest = Pos;
            const std::size_t Left = 2 * Pos + 1;
            const std::size_t Right = Left + 1;
            if(Left < HeapSize &&
               CompactRunBefore(Received[Runs[Heap[Left]].Cursor],
                                Runs[Heap[Left]].Peer,
                                Received[Runs[Heap[Smallest]].Cursor],
                                Runs[Heap[Smallest]].Peer))
                Smallest = Left;
            if(Right < HeapSize &&
               CompactRunBefore(Received[Runs[Heap[Right]].Cursor],
                                Runs[Heap[Right]].Peer,
                                Received[Runs[Heap[Smallest]].Cursor],
                                Runs[Heap[Smallest]].Peer))
                Smallest = Right;
            if(Smallest == Pos)
                break;
            std::swap(Heap[Pos], Heap[Smallest]);
            Pos = Smallest;
        }
    };
    for(std::size_t i = Heap.size() / 2; i > 0; --i)
        SiftDown(i - 1, Heap.size());

    std::size_t HeapSize = Heap.size();
    std::size_t OutIdx = 0;
    while(HeapSize > 0) {
        const std::size_t BestRun = Heap[0];
        Output[OutIdx++] = UnpackCompactForwardParticle(
            Received[Runs[BestRun].Cursor], Runs[BestRun].Peer);
        ++Runs[BestRun].Cursor;
        if(Runs[BestRun].Cursor == Runs[BestRun].End) {
            --HeapSize;
            if(HeapSize > 0) {
                Heap[0] = Heap[HeapSize];
                SiftDown(0, HeapSize);
            }
        } else {
            SiftDown(0, HeapSize);
        }
    }
}

struct GravityOwnerLoad
{
    unsigned long long incoming = 0;
    unsigned long long total = 0;
    unsigned long long maxCount = 0;
    int maxRank = 0;
    double mean = 0.0;
};

// Phase 1 of forward gravity-owner redistribution: validates send byte counts,
// exchanges byte counts via MPI_Alltoall, and computes the exact collective
// GravityOwnerLoad and ReceiveDisplacements without MPI_Reduce_scatter_block.
// Also reduces LocalDebtTriggered into GlobalDebtTriggered in the same
// pre-Alltoall collective so straggler-debt decisions are rank-uniform.
template<typename T>
GravityOwnerLoad exchangeForwardCountsAndMeasureLoad(
    const std::vector<std::size_t>& RecordCounts,
    std::size_t LocalCount,
    bool LocalDebtTriggered,
    int Rank,
    int Size,
    std::vector<int>& SendCounts,
    std::vector<int>& SendDisplacements,
    std::vector<int>& ReceiveCounts,
    std::vector<int>& ReceiveDisplacements,
    bool& GlobalDebtTriggered,
    const MPI_Comm& Comm,
    const char* Context)
{
    if(RecordCounts.size() != static_cast<std::size_t>(Size))
        throw UniversalError(std::string(Context) + ": invalid peer table");
    SendCounts.assign(static_cast<std::size_t>(Size), 0);
    ReceiveCounts.assign(static_cast<std::size_t>(Size), 0);
    SendDisplacements.assign(static_cast<std::size_t>(Size), 0);
    ReceiveDisplacements.assign(static_cast<std::size_t>(Size), 0);
    const std::size_t IntLimit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t TotalSendRecords = 0;
    bool LocalSendValid = true;
    for(int Peer = 0; Peer < Size; ++Peer) {
        const std::size_t Count = RecordCounts[static_cast<std::size_t>(Peer)];
        LocalSendValid = LocalSendValid && Count <= IntLimit / sizeof(T) &&
            TotalSendRecords <= IntLimit / sizeof(T) - Count;
        if(!LocalSendValid)
            break;
        SendCounts[static_cast<std::size_t>(Peer)] = static_cast<int>(Count * sizeof(T));
        SendDisplacements[static_cast<std::size_t>(Peer)] = static_cast<int>(TotalSendRecords * sizeof(T));
        TotalSendRecords += Count;
    }

    const unsigned long long LocalPre[3] = {
        static_cast<unsigned long long>(LocalCount),
        LocalSendValid ? 0ull : 1ull,
        LocalDebtTriggered ? 1ull : 0ull};
    unsigned long long GlobalPre[3] = {0ull, 0ull, 0ull};
    MPI_Allreduce(LocalPre, GlobalPre, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, Comm);
    if(GlobalPre[1] != 0ull) {
        UniversalError error(std::string(Context) + ": send byte counts exceed MPI int");
        error.addEntry("record_bytes", sizeof(T));
        error.addEntry("local_rank", Rank);
        error.addEntry("local_send_records", LocalCount);
        error.addEntry("local_send_valid", LocalSendValid ? 1 : 0);
        throw error;
    }
    GlobalDebtTriggered = GlobalPre[2] != 0ull;

    MPI_Alltoall(SendCounts.data(), 1, MPI_INT,
                 ReceiveCounts.data(), 1, MPI_INT, Comm);

    // Exact power-of-two finite sentinel (2^52) above any physically possible
    // record count, so malformed receive counts are detected collectively in
    // the same MAXLOC reduction without risking FP exceptions.
    constexpr double kMalformedLoadSentinel = 4503599627370496.0;
    unsigned long long ReceiveBytes = 0;
    bool Malformed = false;
    for(int Peer = 0; Peer < Size; ++Peer) {
        const int Bytes = ReceiveCounts[static_cast<std::size_t>(Peer)];
        if(Bytes < 0 || Bytes % static_cast<int>(sizeof(T)) != 0) {
            Malformed = true;
            continue;
        }
        ReceiveBytes += static_cast<unsigned long long>(Bytes);
    }
    const unsigned long long IncomingRecords = ReceiveBytes / sizeof(T);
    const bool InvalidCount = Malformed ||
        static_cast<double>(IncomingRecords) >= kMalformedLoadSentinel;

    struct {
        double Value;
        int Rank;
    } LocalLoad{InvalidCount ? kMalformedLoadSentinel : static_cast<double>(IncomingRecords), Rank},
      Worst{0.0, 0};
    MPI_Allreduce(&LocalLoad, &Worst, 1, MPI_DOUBLE_INT, MPI_MAXLOC, Comm);
    if(Worst.Value >= kMalformedLoadSentinel)
        throw UniversalError(std::string(Context) + ": invalid receive byte counts");

    GravityOwnerLoad Load;
    Load.incoming = IncomingRecords;
    Load.total = GlobalPre[0];
    Load.maxCount = static_cast<unsigned long long>(Worst.Value);
    Load.maxRank = Worst.Rank;
    Load.mean = Size > 0 ? static_cast<double>(Load.total) / static_cast<double>(Size) : 0.0;

    if(ReceiveBytes <= static_cast<unsigned long long>(IntLimit)) {
        std::size_t Offset = 0;
        for(int Peer = 0; Peer < Size; ++Peer) {
            ReceiveDisplacements[static_cast<std::size_t>(Peer)] = static_cast<int>(Offset);
            Offset += static_cast<std::size_t>(ReceiveCounts[static_cast<std::size_t>(Peer)]);
        }
    }
    return Load;
}

// Phase 2 of forward gravity-owner redistribution: executes MPI_Alltoallv
// using SendCounts, ReceiveCounts, and displacements already validated by
// Phase 1 and the collective owner-limit check.
template<typename T>
void completeFlatForwardExchange(
    const T* Flat,
    std::size_t TotalSendRecords,
    const std::vector<int>& SendCounts,
    const std::vector<int>& SendDisplacements,
    const std::vector<int>& ReceiveCounts,
    const std::vector<int>& ReceiveDisplacements,
    unsigned long long ExpectedReceiveRecords,
    std::vector<T>& Received,
    const MPI_Comm& Comm,
    const char* Context)
{
    const std::size_t IntLimit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if(ExpectedReceiveRecords > IntLimit / sizeof(T))
        throw UniversalError(std::string(Context) + ": receive total exceeds MPI int");
    Received.resize(static_cast<std::size_t>(ExpectedReceiveRecords));
    MPI_Alltoallv(
        TotalSendRecords == 0 ? nullptr : Flat,
        SendCounts.data(), SendDisplacements.data(), MPI_BYTE,
        Received.empty() ? nullptr : Received.data(),
        ReceiveCounts.data(), ReceiveDisplacements.data(), MPI_BYTE, Comm);
}

// Flat all-to-all record exchange for records already laid out by destination:
// RecordCounts[peer] consecutive records of Flat go to peer; Received and the
// count arrays retain their capacity across calls.
template<typename T>
void exchangeFlatRecordsByRank(const T* Flat, const std::vector<std::size_t>& RecordCounts, std::vector<T>& Received,
    std::vector<int>& SendCounts, std::vector<int>& SendDisplacements, std::vector<int>& ReceiveCounts,
    std::vector<int>& ReceiveDisplacements, const MPI_Comm& Comm, const char* Context)
{
    int Size = 1;
    MPI_Comm_size(Comm, &Size);
    if(RecordCounts.size() != static_cast<std::size_t>(Size))
        throw UniversalError(std::string(Context) + ": invalid peer table");
    SendCounts.assign(static_cast<std::size_t>(Size), 0);
    ReceiveCounts.assign(static_cast<std::size_t>(Size), 0);
    SendDisplacements.assign(static_cast<std::size_t>(Size), 0);
    ReceiveDisplacements.assign(static_cast<std::size_t>(Size), 0);
    const std::size_t IntLimit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t TotalSendRecords = 0;
    bool LocalValid = true;
    for(int Peer = 0; Peer < Size; ++Peer)
    {
        const std::size_t Count = RecordCounts[static_cast<std::size_t>(Peer)];
        LocalValid = LocalValid && Count <= IntLimit / sizeof(T) && TotalSendRecords <= IntLimit / sizeof(T) - Count;
        if(!LocalValid)
            break;
        SendCounts[static_cast<std::size_t>(Peer)] = static_cast<int>(Count * sizeof(T));
        SendDisplacements[static_cast<std::size_t>(Peer)] = static_cast<int>(TotalSendRecords * sizeof(T));
        TotalSendRecords += Count;
    }
    int LocalValidInt = LocalValid ? 1 : 0;
    int GlobalValidInt = 0;
    MPI_Allreduce(&LocalValidInt, &GlobalValidInt, 1, MPI_INT, MPI_LAND, Comm);
    if(GlobalValidInt == 0)
        throw UniversalError(std::string(Context) + ": byte counts exceed MPI int");
    MPI_Alltoall(SendCounts.data(), 1, MPI_INT, ReceiveCounts.data(), 1, MPI_INT, Comm);
    std::size_t TotalReceiveBytes = 0;
    for(int Peer = 0; Peer < Size; ++Peer)
    {
        const int Bytes = ReceiveCounts[static_cast<std::size_t>(Peer)];
        if(Bytes < 0 || Bytes % static_cast<int>(sizeof(T)) != 0 ||
           TotalReceiveBytes > IntLimit - static_cast<std::size_t>(Bytes))
            LocalValid = false;
        if(LocalValid)
        {
            ReceiveDisplacements[static_cast<std::size_t>(Peer)] = static_cast<int>(TotalReceiveBytes);
            TotalReceiveBytes += static_cast<std::size_t>(Bytes);
        }
    }
    LocalValidInt = LocalValid ? 1 : 0;
    GlobalValidInt = 0;
    MPI_Allreduce(&LocalValidInt, &GlobalValidInt, 1, MPI_INT, MPI_LAND, Comm);
    if(GlobalValidInt == 0)
        throw UniversalError(std::string(Context) + ": invalid receive byte counts");
    Received.resize(TotalReceiveBytes / sizeof(T));
    MPI_Alltoallv(TotalSendRecords == 0 ? nullptr : Flat, SendCounts.data(), SendDisplacements.data(), MPI_BYTE,
        Received.empty() ? nullptr : Received.data(), ReceiveCounts.data(), ReceiveDisplacements.data(), MPI_BYTE,
        Comm);
}

// Gravity owner of each record, computed once per record: the number of splitters not above its key (the original
// std::upper_bound), found by a cursor that moves forward while the keys do not decrease (std::upper_bound restarts it
// after a decrease). Fills Destinations and RecordCounts; returns true when the destinations do not decrease along
// Records, so that Records is already laid out by destination.
bool computeForwardDestinations(const std::vector<GravityOwnerParticle>& Records,
    const std::vector<std::uint64_t>& Splitters, int Size, std::vector<int>& Destinations,
    std::vector<std::size_t>& RecordCounts)
{
    Destinations.resize(Records.size());
    RecordCounts.assign(static_cast<std::size_t>(Size), 0);
    std::size_t Cursor = 0;
    bool Ordered = true;
    for(std::size_t Index = 0; Index < Records.size(); ++Index)
    {
        const std::uint64_t Key = Records[Index].mortonKey;
        if(Index > 0 && Key < Records[Index - 1].mortonKey)
            Cursor = static_cast<std::size_t>(std::upper_bound(Splitters.begin(), Splitters.end(), Key) -
                Splitters.begin());
        while(Cursor < Splitters.size() && Splitters[Cursor] <= Key)
            ++Cursor;
        const int Destination = static_cast<int>(Cursor);
        Ordered = Ordered && (Index == 0 || Destination >= Destinations[Index - 1]);
        Destinations[Index] = Destination;
        ++RecordCounts[static_cast<std::size_t>(Destination)];
    }
    return Ordered;
}

// The send records laid out by destination, in Records order within a destination (the order of the original
// per-destination push_back): Records itself when ordered, otherwise a stable counting sort into Packed.
const GravityOwnerParticle* layoutForwardRecords(const std::vector<GravityOwnerParticle>& Records, bool Ordered,
    const std::vector<int>& Destinations, const std::vector<std::size_t>& RecordCounts,
    std::vector<std::size_t>& Offsets, std::vector<GravityOwnerParticle>& Packed)
{
    if(Ordered)
        return Records.empty() ? nullptr : Records.data();
    Offsets.assign(RecordCounts.size(), 0);
    std::size_t Running = 0;
    for(std::size_t Destination = 0; Destination < RecordCounts.size(); ++Destination)
    {
        Offsets[Destination] = Running;
        Running += RecordCounts[Destination];
    }
    Packed.resize(Records.size());
    for(std::size_t Index = 0; Index < Records.size(); ++Index)
        Packed[Offsets[static_cast<std::size_t>(Destinations[Index])]++] = Records[Index];
    return Packed.empty() ? nullptr : Packed.data();
}

double elapsed(const Clock::time_point& start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool finiteVector(const Vector3D& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

bool sameRoot(const FmmRootGeometry& first, const FmmRootGeometry& second)
{
    return first.active == second.active &&
        (!first.active || (first.center.x == second.center.x &&
                           first.center.y == second.center.y &&
                           first.center.z == second.center.z &&
                           first.halfSize == second.halfSize &&
                           first.latticeId == second.latticeId &&
                           first.latticeCenterX == second.latticeCenterX &&
                           first.latticeCenterY == second.latticeCenterY &&
                           first.latticeCenterZ == second.latticeCenterZ &&
                           first.latticeHalfUnits == second.latticeHalfUnits &&
                            first.latticeAligned == second.latticeAligned));
}

std::size_t scaledPersistentCapacity(std::size_t leafCapacity,
                                     double factor,
                                     bool roundUp)
{
    const long double scaled = static_cast<long double>(leafCapacity) *
        static_cast<long double>(factor);
    const long double maximum = static_cast<long double>(
        std::numeric_limits<std::size_t>::max());
    if(!(scaled >= 0.0L) || scaled > maximum)
        throw UniversalError(
            "DistributedFmmGravityCalculator: persistent tree capacity overflow");
    const long double rounded = roundUp ? std::ceil(scaled) : std::floor(scaled);
    return static_cast<std::size_t>(rounded);
}

// Strict unsigned decimal for environment overrides: digits only (no sign,
// blank or trailing text) and no overflow.
bool parseUnsignedDecimal(const char* text, std::uint64_t& value)
{
    if(text == nullptr || text[0] == '\0')
        return false;
    std::uint64_t result = 0;
    for(const char* cursor = text; *cursor != '\0'; ++cursor)
    {
        if(*cursor < '0' || *cursor > '9')
            return false;
        const std::uint64_t digit = static_cast<std::uint64_t>(*cursor - '0');
        if(result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
            return false;
        result = result * 10 + digit;
    }
    value = result;
    return true;
}

std::size_t persistentSplitCapacity(std::size_t leafCapacity,
                                    double factor)
{
    if(leafCapacity == std::numeric_limits<std::size_t>::max())
        throw UniversalError(
            "DistributedFmmGravityCalculator: leaf capacity cannot support hysteresis");
    return std::max(leafCapacity + 1,
                    scaledPersistentCapacity(leafCapacity, factor, true));
}

// Splitting even one persistent leaf on one rank forces every rank in the
// communicator to rebuild the LET plan, which takes seconds on large runs
// while keeping an overfull leaf adds only O(n^2) exact direct P2P work on
// that single rank.  Scale the split hysteresis smoothly with communicator
// size above 16 ranks (1.0x for <=16 ranks, up to 2.0x at >=256 ranks) so
// small communicators and regression tests honor persistentLeafSplitFactor
// verbatim while large runs avoid multi-second global rebuilds from a single
// leaf marginally crossing 4x leafCapacity.
std::size_t effectivePersistentSplitCapacity(std::size_t leafCapacity,
                                             double factor,
                                             int commSize)
{
    double effectiveFactor = factor;
    if(commSize > 16)
    {
        const double scale = std::min(
            2.0,
            1.0 + 0.25 * std::log2(static_cast<double>(commSize) / 16.0));
        effectiveFactor *= scale;
    }
    return persistentSplitCapacity(leafCapacity, effectiveFactor);
}

std::size_t persistentMergeCapacity(std::size_t leafCapacity,
                                    double factor)
{
    return std::min(leafCapacity - 1,
                    scaledPersistentCapacity(leafCapacity, factor, false));
}

void progressLetExchange(void* context)
{
    static_cast<FmmLetPlan*>(context)->progressExecute();
}

// The radius the LET and process admissibility tests consume for a node.
double planningRadius(const FmmNode& node)
{
    return node.radius > 0.0 ? node.radius : std::sqrt(3.0) * node.halfSize;
}

std::vector<std::uint64_t> structuralTopologySignature(const FmmTree& tree)
{
    static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
                  "Distributed FMM topology signatures require <=64-bit size_t");
    std::vector<std::uint64_t> signature;
    if(tree.nodes().size() > std::numeric_limits<std::size_t>::max() / 2)
        throw UniversalError(
            "DistributedFmmGravityCalculator: topology signature size overflow");
    signature.reserve(2 * tree.nodes().size());
    for(const FmmNode& node : tree.nodes())
    {
        signature.push_back(node.spatialKey);
        const std::uint64_t metadata =
            static_cast<std::uint64_t>(node.childMask) |
            (static_cast<std::uint64_t>(node.isLeaf() ? 1u : 0u) << 8u) |
            (static_cast<std::uint64_t>(node.depth) << 9u);
        signature.push_back(metadata);
    }
    return signature;
}

std::vector<std::uint64_t> leafOccupancySignature(const FmmTree& tree)
{
    static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
                  "Distributed FMM occupancy signatures require <=64-bit size_t");
    std::vector<std::uint64_t> signature;
    if(tree.leafCount() > std::numeric_limits<std::size_t>::max() / 2)
        throw UniversalError(
            "DistributedFmmGravityCalculator: occupancy signature size overflow");
    signature.reserve(2 * tree.leafCount());
    for(const FmmNode& node : tree.nodes())
    {
        if(!node.isLeaf())
            continue;
        signature.push_back(node.spatialKey);
        signature.push_back(static_cast<std::uint64_t>(node.particleCount()));
    }
    return signature;
}

struct ProcessCoefficientStore
{
    explicit ProcessCoefficientStore(std::size_t count):
        coefficientCount(count) {}

    std::size_t ensure(std::size_t node)
    {
        const auto found = slotByNode.find(node);
        if(found != slotByNode.end())
            return found->second * coefficientCount;
        const std::size_t slot = slotByNode.size();
        if(coefficientCount == 0 ||
           slot == std::numeric_limits<std::size_t>::max() ||
           slot + 1 > std::numeric_limits<std::size_t>::max() / coefficientCount)
            throw UniversalError("ProcessCoefficientStore: storage size overflow");
        slotByNode[node] = slot;
        values.resize((slot + 1) * coefficientCount, 0.0);
        return slot * coefficientCount;
    }

    std::size_t offset(std::size_t node) const
    {
        const auto found = slotByNode.find(node);
        if(found == slotByNode.end())
            throw UniversalError("ProcessCoefficientStore: missing node");
        return found->second * coefficientCount;
    }

    void zero(std::size_t node)
    {
        const std::size_t begin = ensure(node);
        std::fill(values.begin() + static_cast<std::ptrdiff_t>(begin),
                  values.begin() + static_cast<std::ptrdiff_t>(begin + coefficientCount),
                  0.0);
    }

    void add(std::size_t node, const double* coefficients)
    {
        const std::size_t begin = ensure(node);
        for(std::size_t i = 0; i < coefficientCount; ++i)
            values[begin + i] += coefficients[i];
    }

    std::size_t bytesOwned() const
    {
        const std::size_t mapEntryBytes =
            sizeof(std::pair<const std::size_t, std::size_t>) +
            2 * sizeof(void*);
        return values.capacity() * sizeof(double) +
               slotByNode.size() * mapEntryBytes;
    }

    void release()
    {
        std::vector<double>().swap(values);
        std::unordered_map<std::size_t, std::size_t>().swap(slotByNode);
    }

    std::size_t coefficientCount;
    std::unordered_map<std::size_t, std::size_t> slotByNode;
    std::vector<double> values;
};

FmmNode processView(const FmmProcessNode& processNode, std::size_t offset)
{
    FmmNode result;
    result.center = processNode.center;
    result.halfSize = processNode.halfSize;
    result.radius = processNode.radius;
    result.multipoleOffset = offset;
    result.localOffset = offset;
    return result;
}

void appendProcessCoefficients(std::vector<char>& buffer,
                               std::size_t node,
                               const ProcessCoefficientStore& store,
                               std::uint64_t topologyEpoch)
{
    FmmProcessCoefficientHeader header;
    header.stamp = fmmPacketStamp(FmmPacketKind::ProcessCoefficient,
                                  topologyEpoch);
    header.nodeIndex = static_cast<std::uint64_t>(node);
    FmmPacketIO::appendPod(buffer, header);
    const std::size_t begin = store.offset(node);
    FmmPacketIO::appendDoubles(buffer, store.values.data() + begin,
                               store.coefficientCount);
}

void parseProcessCoefficients(
    const FmmPeerExchangeResult& received,
    ProcessCoefficientStore& store,
    const FmmProcessTree& tree,
    std::uint64_t topologyEpoch)
{
    std::unordered_set<std::size_t> receivedNodes;
    for(const FmmReceivedMessage& message : received.messages())
    {
        const FmmByteView view = received.view(message);
        std::size_t offset = 0;
        while(offset < view.size)
        {
            const FmmProcessCoefficientHeader header =
                FmmPacketIO::readPod<FmmProcessCoefficientHeader>(view, offset);
            validateFmmPacketStamp(header.stamp,
                FmmPacketKind::ProcessCoefficient, topologyEpoch,
                "parseProcessCoefficients");
            if(header.nodeIndex >= tree.nodes().size())
                throw UniversalError("parseProcessCoefficients: node index out of range");
            const std::size_t node = static_cast<std::size_t>(header.nodeIndex);
            if(tree.nodes()[node].owner != message.source)
                throw UniversalError("parseProcessCoefficients: coefficient sent by non-owner");
            if(!receivedNodes.insert(node).second)
                throw UniversalError("parseProcessCoefficients: duplicate node coefficient");
            const std::size_t begin = store.ensure(node);
            FmmPacketIO::readDoubles(view, offset,
                                     store.values.data() + begin,
                                     store.coefficientCount);
        }
    }
}

void parseAndAddProcessCoefficients(
    const FmmPeerExchangeResult& received,
    ProcessCoefficientStore& store,
    const FmmProcessTree& tree,
    std::uint64_t topologyEpoch,
    int rank)
{
    std::unordered_set<std::size_t> receivedNodes;
    std::vector<double> coefficients(store.coefficientCount);
    for(const FmmReceivedMessage& message : received.messages())
    {
        const FmmByteView view = received.view(message);
        std::size_t offset = 0;
        while(offset < view.size)
        {
            const FmmProcessCoefficientHeader header =
                FmmPacketIO::readPod<FmmProcessCoefficientHeader>(view, offset);
            validateFmmPacketStamp(header.stamp,
                FmmPacketKind::ProcessCoefficient, topologyEpoch,
                "parseAndAddProcessCoefficients");
            if(header.nodeIndex >= tree.nodes().size())
                throw UniversalError("parseAndAddProcessCoefficients: node index out of range");
            const std::size_t node = static_cast<std::size_t>(header.nodeIndex);
            const FmmProcessNode& target = tree.nodes()[node];
            if(target.owner != rank || target.parent == FmmProcessTree::invalidIndex() ||
               tree.nodes()[target.parent].owner != message.source)
                throw UniversalError("parseAndAddProcessCoefficients: invalid downward sender");
            if(!receivedNodes.insert(node).second)
                throw UniversalError("parseAndAddProcessCoefficients: duplicate node coefficient");
            FmmPacketIO::readDoubles(view, offset, coefficients.data(),
                                     coefficients.size());
            store.add(node, coefficients.data());
        }
    }
}


// Gravity-owner splitters sampled from every rank's key-sorted particles:
// each rank contributes size-1 local-quantile keys, rank 0 takes equal-count
// quantiles of the pooled samples (blended with Hilbert-volume quantiles when
// volumeWeight > 0) and broadcasts them.  Collective on comm.
template<typename RecordT>
std::vector<std::uint64_t> sampleGravitySplitters(
    const std::vector<RecordT>& sortedParticles,
    int rank,
    int size,
    const MPI_Comm& comm,
    double volumeWeight,
    int keyLevel)
{
    const std::size_t localSampleCount = std::min(
        sortedParticles.size(),
        static_cast<std::size_t>(std::max(0, size - 1)));
    std::vector<std::uint64_t> localSamples(localSampleCount);
    for(std::size_t sample = 0; sample < localSampleCount; ++sample)
    {
        const std::size_t index =
            ((sample + 1) * sortedParticles.size()) /
            (localSampleCount + 1);
        localSamples[sample] = sortedParticles[
            std::min(index, sortedParticles.size() - 1)].mortonKey;
    }
    const int localSampleCountInt = static_cast<int>(localSampleCount);
    std::vector<int> sampleCounts;
    if(rank == 0)
        sampleCounts.resize(static_cast<std::size_t>(size));
    MPI_Gather(&localSampleCountInt, 1, MPI_INT,
               rank == 0 ? sampleCounts.data() : nullptr,
               1, MPI_INT, 0, comm);
    std::vector<int> sampleDisplacements;
    std::vector<std::uint64_t> gatheredSamples;
    if(rank == 0)
    {
        sampleDisplacements.resize(static_cast<std::size_t>(size));
        std::size_t totalSamples = 0;
        for(int peer = 0; peer < size; ++peer)
        {
            sampleDisplacements[static_cast<std::size_t>(peer)] =
                static_cast<int>(totalSamples);
            totalSamples += static_cast<std::size_t>(
                sampleCounts[static_cast<std::size_t>(peer)]);
        }
        if(totalSamples > static_cast<std::size_t>(
               std::numeric_limits<int>::max()))
            throw UniversalError(
                "DistributedFmmGravityCalculator: too many Morton samples");
        gatheredSamples.resize(totalSamples);
    }
    MPI_Gatherv(
        localSamples.empty() ? nullptr : localSamples.data(),
        localSampleCountInt, MPI_UNSIGNED_LONG_LONG,
        rank == 0 && !gatheredSamples.empty() ?
            gatheredSamples.data() : nullptr,
        rank == 0 ? sampleCounts.data() : nullptr,
        rank == 0 ? sampleDisplacements.data() : nullptr,
        MPI_UNSIGNED_LONG_LONG, 0, comm);

    std::vector<std::uint64_t> splitters(
        static_cast<std::size_t>(std::max(0, size - 1)),
        std::numeric_limits<std::uint64_t>::max());
    if(rank == 0 && !gatheredSamples.empty())
    {
        std::sort(gatheredSamples.begin(), gatheredSamples.end());
        const long double maximumHilbertKey = static_cast<long double>(
            (UINT64_C(1) << (3 * keyLevel)) - UINT64_C(1));
        // Never give a rank fewer than one eighth of the equal-particle
        // sample occupancy. This prevents large empty key gaps from
        // creating idle ranks while still allowing an 8x shift of rank
        // capacity toward the sparse atmosphere.
        const std::size_t minimumSamplesPerRank = std::max<std::size_t>(
            1, gatheredSamples.size() /
               (static_cast<std::size_t>(size) * 8));
        std::size_t previousIndex = 0;
        for(int boundary = 1; boundary < size; ++boundary)
        {
            std::size_t index = 0;
            if(volumeWeight == 0.0)
            {
                index = std::min(gatheredSamples.size() - 1,
                    static_cast<std::size_t>(boundary) *
                        gatheredSamples.size() /
                        static_cast<std::size_t>(size));
            }
            else
            {
                const long double target =
                    static_cast<long double>(boundary) /
                    static_cast<long double>(size);
                std::size_t lower = 0;
                std::size_t upper = gatheredSamples.size();
                while(lower < upper)
                {
                    const std::size_t middle = lower + (upper - lower) / 2;
                    const long double particleFraction =
                        static_cast<long double>(middle + 1) /
                        static_cast<long double>(gatheredSamples.size());
                    const long double volumeFraction =
                        static_cast<long double>(gatheredSamples[middle]) /
                        maximumHilbertKey;
                    const long double score =
                        (1.0L - volumeWeight) * particleFraction +
                        volumeWeight * volumeFraction;
                    if(score < target)
                        lower = middle + 1;
                    else
                        upper = middle;
                }
                const std::size_t sampleCount = gatheredSamples.size();
                index = std::min(lower, sampleCount - 1);
                const std::size_t minimumIndex = boundary == 1 ?
                    minimumSamplesPerRank - 1 :
                    previousIndex + minimumSamplesPerRank;
                const std::size_t reservedSamples =
                    static_cast<std::size_t>(size - boundary) *
                    minimumSamplesPerRank;
                if(sampleCount > reservedSamples &&
                   minimumIndex <= sampleCount - reservedSamples - 1)
                {
                    const std::size_t maximumIndex =
                        sampleCount - reservedSamples - 1;
                    index = std::max(minimumIndex,
                                     std::min(index, maximumIndex));
                }
                else
                {
                    // Too few samples to give every remaining rank its
                    // minimum occupancy (e.g. fewer particles than ranks):
                    // keep the boundaries monotone and allow repeated ones,
                    // which leaves some ranks empty.
                    index = std::min(std::max(index, previousIndex),
                                     sampleCount - 1);
                }
            }
            splitters[static_cast<std::size_t>(boundary - 1)] =
                gatheredSamples[index];
            previousIndex = index;
        }
    }
    if(!splitters.empty())
        MPI_Bcast(splitters.data(), static_cast<int>(splitters.size()),
                  MPI_UNSIGNED_LONG_LONG, 0, comm);
    return splitters;
}

void collectiveRequire(bool localOk,
                       const std::string& localMessage,
                       const char* context,
                       const MPI_Comm& comm)
{
    int local = localOk ? 1 : 0;
    int global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
    if(global == 0)
    {
        if(localOk)
            throw UniversalError(std::string(context) + ": failed on another MPI rank");
        throw UniversalError(localMessage.empty() ? std::string(context) : localMessage);
    }
}
}

// Persistent forward-redistribution scratch buffers; every vector is cleared,
// assigned, or resized before use so only capacity carries across solves.
struct DistributedFmmGravityCalculator::ForwardBuffers
{
    std::vector<GravityOwnerParticle> Particles;
    std::vector<GravityOwnerParticle> Received;
    std::vector<GravityOwnerParticle> Packed;
    std::vector<ForwardSortKey> SortKeys;
    std::vector<ForwardSortKey> SortScratch;
    std::vector<CompactGravityOwnerParticle> CompactSend;
    std::vector<CompactGravityOwnerParticle> CompactReceived;
    std::vector<int> Destinations;
    std::vector<std::size_t> RecordCounts;
    std::vector<std::size_t> Offsets;
    std::vector<int> SendCounts;
    std::vector<int> SendDisplacements;
    std::vector<int> ReceiveCounts;
    std::vector<int> ReceiveDisplacements;
    std::vector<Vector3D> OwnedPositions;
    std::vector<double> OwnedMasses;
    std::vector<std::uint64_t> OwnedCellIds;
    std::vector<unsigned char> OwnedTargets;
    // Incremental forward-redistribution cache metadata (reuses existing
    // CompactSend [with reserved = owner rank], Particles, and Owned* vectors
    // so extra persistent RSS is ~120 bytes/rank).
    bool CachedValid = false;
    bool CachedUseHilbert = false;
    int CachedKeyLevel = 0;
    std::uint64_t CachedSplitterEpoch = 0;
    std::size_t CachedInputCount = 0;
    double CachedDomain[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    GravityOwnerLoad CachedLoad;
    std::uint64_t CachedOwnershipChecksum = 0;
};

// Persistent return-redistribution scratch buffers; every vector is assigned or
// resized before use so only capacity carries across solves.
struct DistributedFmmGravityCalculator::ReturnBuffers {
    std::vector<CompactGravityOwnerResult> CompactSend;
    std::vector<CompactGravityOwnerResult> CompactReceived;
    std::vector<GravityOwnerResult> FullSend;
    std::vector<GravityOwnerResult> FullReceived;
    std::vector<std::size_t> RecordCounts;
    std::vector<std::size_t> Offsets;
    std::vector<int> SendCounts;
    std::vector<int> SendDisplacements;
    std::vector<int> ReceiveCounts;
    std::vector<int> ReceiveDisplacements;
    std::vector<unsigned char> Filled;
};

DistributedFmmGravityCalculator::DistributedFmmGravityCalculator(
    FmmGravityOptions options,
    FmmDistributedOptions distributedOptions,
    const MPI_Comm& comm):
    options_(options),
    distributedOptions_(distributedOptions),
    comm_(MPI_COMM_NULL),
    rank_(0),
    size_(1),
    rootInitialized_(false),
    lastEffectiveMaxLeafHalfSize_(0.0),
    lastLocalTopologyHash_(0),
    topologyEpoch_(0),
    topologyRebuildCount_(0),
    processTopologyRebuildCount_(0),
    letTopologyRebuildCount_(0),
    solveCount_(0),
    lastSolveDomain_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    lastSolveLatticeId_(0),
    domainInitialized_(false),
    pendingSplitterResample_(false),
    gravityOwnerImbalanceAtSample_(1.0),
    gravityResampleCount_(0),
    gravitySplitterEpoch_(0),
    letPlanAgeSolves_(0),
    processPlanAgeSolves_(0),
    processBuildRootRadius_(0.0)
{
    int initialized = 0;
    MPI_Initialized(&initialized);
    if(initialized == 0)
        throw UniversalError("DistributedFmmGravityCalculator: MPI must be initialized before construction");
    if(comm == MPI_COMM_NULL)
        throw UniversalError("DistributedFmmGravityCalculator: communicator is null");
    MPI_Comm_dup(comm, &comm_);
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);

    bool localOptionsOk = true;
    std::string localOptionsError;
    if(options_.expansionOrder < 1 || options_.expansionOrder > FMM_MAX_ORDER)
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: invalid expansion order";
    }
    else if(!(options_.thetaCritical > 0.0) || options_.thetaCritical > 1.0 ||
            !std::isfinite(options_.thetaCritical))
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: invalid theta";
    }
    else if(options_.leafCapacity == 0)
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: leaf capacity is zero";
    }
    else if(options_.maxDepth <= 0 || options_.maxDepth > FMM_MAX_TREE_DEPTH)
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: invalid maximum tree depth";
    }
    else if(!(options_.maxLeafHalfSize >= 0.0) ||
            !std::isfinite(options_.maxLeafHalfSize))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid maximum leaf half-size";
    }
    else if(distributedOptions_.maxLeafHalfSizeLevel < 0 ||
            distributedOptions_.maxLeafHalfSizeLevel > FMM_MAX_TREE_DEPTH)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid maximum leaf half-size level";
    }
    else if(!(distributedOptions_.rootSlackFactor >= 1.0) ||
            !std::isfinite(distributedOptions_.rootSlackFactor))
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: invalid root slack factor";
    }
    else if(!(distributedOptions_.hilbertGravityVolumeWeight >= 0.0) ||
            !(distributedOptions_.hilbertGravityVolumeWeight < 1.0) ||
            !std::isfinite(
                distributedOptions_.hilbertGravityVolumeWeight))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid Hilbert gravity volume weight";
    }
    else if(distributedOptions_.maxRemoteBytes < 2)
    {
        localOptionsOk = false;
        localOptionsError = "DistributedFmmGravityCalculator: remote memory budget is too small";
    }
    else if(distributedOptions_.shareLetPayloadsWithinNode &&
            distributedOptions_.letPayloadHandlersPerNode == 0)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: node payload handler count is zero";
    }
    else if(distributedOptions_.quantizedLetParticlePayload &&
            !distributedOptions_.compactLetParticlePayload)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: quantized LET particles require compact particles";
    }
    else if(distributedOptions_.replicateProcessMultipoles &&
            distributedOptions_.enablePatchForest)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: replicated process multipoles require one tree per rank";
    }
    else if(distributedOptions_.persistentLocalTreeTopology &&
            (!(distributedOptions_.persistentLeafSplitFactor > 1.0) ||
             !std::isfinite(distributedOptions_.persistentLeafSplitFactor)))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid persistent split factor";
    }
    else if(distributedOptions_.persistentLocalTreeTopology &&
            (!(distributedOptions_.persistentLeafMergeFactor >= 0.0) ||
             !(distributedOptions_.persistentLeafMergeFactor < 1.0) ||
             !std::isfinite(distributedOptions_.persistentLeafMergeFactor)))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid persistent merge factor";
    }
    else if(distributedOptions_.letStalenessDiagnostics &&
            !distributedOptions_.persistentLocalTreeTopology)
    {
        // The optimistic stale count takes a source's radius at build as a
        // lower bound on its radius now, which holds only for the monotone
        // retained envelope of a persistent tree.
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: letStalenessDiagnostics requires persistentLocalTreeTopology";
    }
    else if(distributedOptions_.minimumPatchLevel < 0 ||
            distributedOptions_.minimumPatchLevel > FMM_MAX_TREE_DEPTH ||
            distributedOptions_.maximumPatchLevel < 0 ||
            distributedOptions_.maximumPatchLevel > FMM_MAX_TREE_DEPTH ||
            distributedOptions_.minimumPatchLevel >
                distributedOptions_.maximumPatchLevel)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid patch level bounds";
    }
    else if(distributedOptions_.maxLocalPatchCount == 0 ||
            distributedOptions_.maxTargetPatchesPerWave == 0)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: invalid patch count limits";
    }
    else if(distributedOptions_.enablePatchForest &&
            distributedOptions_.maxReplicatedDescriptorBytes <
                sizeof(FmmPatchRootDescriptor))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: replicated patch descriptor budget is too small";
    }
    else if(!(distributedOptions_.gravityOwnerImbalanceTrigger > 1.0) ||
            !std::isfinite(distributedOptions_.gravityOwnerImbalanceTrigger))
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: gravity owner imbalance trigger must be finite and > 1";
    }
    else if(distributedOptions_.maxGravityOwnerBytesPerRank <
                sizeof(GravityOwnerParticle) ||
            distributedOptions_.maxGravityOwnerBytesPerRank >
                FmmRecordExchange::kMaxTransportBytes)
    {
        localOptionsOk = false;
        localOptionsError =
            "DistributedFmmGravityCalculator: gravity owner byte limit must lie in [record size, INT_MAX]";
    }
    if(localOptionsOk && distributedOptions_.persistentLocalTreeTopology)
    {
        try
        {
            (void) effectivePersistentSplitCapacity(options_.leafCapacity,
                distributedOptions_.persistentLeafSplitFactor, size_);
            (void) persistentMergeCapacity(options_.leafCapacity,
                distributedOptions_.persistentLeafMergeFactor);
        }
        catch(const UniversalError&)
        {
            localOptionsOk = false;
            localOptionsError =
                "DistributedFmmGravityCalculator: invalid persistent tree capacities";
        }
    }

    int localValid = localOptionsOk ? 1 : 0;
    int globalValid = 0;
    MPI_Allreduce(&localValid, &globalValid, 1, MPI_INT, MPI_LAND, comm_);
    if(globalValid == 0)
    {
        MPI_Comm doomed = comm_;
        comm_ = MPI_COMM_NULL;
        MPI_Comm_free(&doomed);
        throw UniversalError(localOptionsOk ?
            "DistributedFmmGravityCalculator: invalid options on another MPI rank" :
            localOptionsError);
    }

    constexpr int doubleOptionCount = 8;
    const double localDoubleOptions[] = {
        options_.thetaCritical, distributedOptions_.rootSlackFactor,
        distributedOptions_.persistentLeafSplitFactor,
        distributedOptions_.persistentLeafMergeFactor,
        options_.maxLeafHalfSize,
        distributedOptions_.hilbertGravityVolumeWeight,
        distributedOptions_.gravityOwnerImbalanceTrigger,
        distributedOptions_.letParticlePayloadSlackFactor};
    static_assert(sizeof(localDoubleOptions) / sizeof(localDoubleOptions[0]) ==
                      doubleOptionCount,
                  "every double option must take part in the consistency check");
    double minimumDoubleOptions[doubleOptionCount] = {};
    double maximumDoubleOptions[doubleOptionCount] = {};
    MPI_Allreduce(localDoubleOptions, minimumDoubleOptions, doubleOptionCount,
                  MPI_DOUBLE, MPI_MIN, comm_);
    MPI_Allreduce(localDoubleOptions, maximumDoubleOptions, doubleOptionCount,
                  MPI_DOUBLE, MPI_MAX, comm_);

    constexpr int integerOptionCount = 40;
    const unsigned long long localIntegerOptions[] = {
        static_cast<unsigned long long>(options_.expansionOrder),
        static_cast<unsigned long long>(options_.leafCapacity),
        static_cast<unsigned long long>(options_.maxDepth),
        options_.computePotential ? 1ull : 0ull,
        options_.validateFinite ? 1ull : 0ull,
        static_cast<unsigned long long>(options_.maxOperatorCacheBytes),
        static_cast<unsigned long long>(distributedOptions_.maxRemoteBytes),
        distributedOptions_.rebuildTopologyEverySolve ? 1ull : 0ull,
        distributedOptions_.reuseInteractionPlansAcrossLeafCountChanges ? 1ull : 0ull,
        distributedOptions_.persistentLocalTreeTopology ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.maxLeafHalfSizeLevel),
        distributedOptions_.enableLeafM2P ? 1ull : 0ull,
        static_cast<unsigned long long>(distributedOptions_.maxLetWaveBytes),
        distributedOptions_.enablePatchForest ? 1ull : 0ull,
        static_cast<unsigned long long>(distributedOptions_.minimumPatchLevel),
        static_cast<unsigned long long>(distributedOptions_.maximumPatchLevel),
        static_cast<unsigned long long>(
            distributedOptions_.targetParticlesPerPatch),
        static_cast<unsigned long long>(distributedOptions_.maxLocalPatchCount),
        static_cast<unsigned long long>(
            distributedOptions_.maxTargetPatchesPerWave),
        distributedOptions_.useLocalPatchLet ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.maxReplicatedDescriptorBytes),
        distributedOptions_.shareLetPayloadsWithinNode ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.letPayloadHandlersPerNode),
        distributedOptions_.spatiallyRedistributeForGravity ? 1ull : 0ull,
        distributedOptions_.replicateProcessMultipoles ? 1ull : 0ull,
        distributedOptions_.reuseBoundedLetWavesAcrossLeafCountChanges ?
            1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.directErrorSampleCount),
        static_cast<unsigned long long>(
            distributedOptions_.directErrorSampleSolve),
        distributedOptions_.useHilbertGravityRedistribution ? 1ull : 0ull,
        distributedOptions_.compactLetParticlePayload ? 1ull : 0ull,
        distributedOptions_.compactLetMultipolePayload ? 1ull : 0ull,
        distributedOptions_.quantizedLetParticlePayload ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.minSolvesBetweenStructuralChanges),
        distributedOptions_.resampleGravitySplitters ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.maxGravityOwnerBytesPerRank),
        distributedOptions_.letStalenessDiagnostics ? 1ull : 0ull,
        // The trace's reductions are collective, so every rank must agree.
        distributedOptions_.emitSolveTrace ? 1ull : 0ull,
        distributedOptions_.globallyBalanceProcessNodeOwners ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.letParticlePayloadSlackCount),
        static_cast<unsigned long long>(
            distributedOptions_.directErrorSamplePeriod)};
    static_assert(sizeof(localIntegerOptions) / sizeof(localIntegerOptions[0]) ==
                      integerOptionCount,
                  "every integer option must take part in the consistency check");
    unsigned long long minimumIntegerOptions[integerOptionCount] = {};
    unsigned long long maximumIntegerOptions[integerOptionCount] = {};
    MPI_Allreduce(localIntegerOptions, minimumIntegerOptions,
                  integerOptionCount, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm_);
    MPI_Allreduce(localIntegerOptions, maximumIntegerOptions,
                  integerOptionCount, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm_);

    bool optionsMatch = true;
    for(int i = 0; i < doubleOptionCount; ++i)
        optionsMatch = optionsMatch &&
            minimumDoubleOptions[i] == maximumDoubleOptions[i];
    for(int i = 0; i < integerOptionCount; ++i)
        optionsMatch = optionsMatch &&
            minimumIntegerOptions[i] == maximumIntegerOptions[i];
    if(!optionsMatch)
    {
        MPI_Comm doomed = comm_;
        comm_ = MPI_COMM_NULL;
        MPI_Comm_free(&doomed);
        throw UniversalError(
            "DistributedFmmGravityCalculator: inconsistent options across MPI ranks");
    }
    readRuntimeSettings();
}

// Collective on comm_ (called once, from the constructor).  Rank 0 of comm_
// reads and validates the environment; every rank adopts its result, and an
// invalid value throws the same error on every rank.
void DistributedFmmGravityCalculator::readRuntimeSettings()
{
    enum Field
    {
        fError, fTrace, fResplit, fWindow, fSamples, fEvery,
        fFieldCount
    };
    unsigned long long values[fFieldCount] = {
        0ull, 0ull,
        distributedOptions_.resampleGravitySplitters ? 1ull : 0ull,
        static_cast<unsigned long long>(
            distributedOptions_.minSolvesBetweenStructuralChanges),
        0ull, 0ull};
    if(rank_ == 0)
    {
        const auto set = [](const char* text) {
            return text != nullptr && text[0] != '\0';
        };
        const char* const trace = std::getenv("RICH_FMM_TRACE");
        values[fTrace] = set(trace) &&
            !(trace[0] == '0' && trace[1] == '\0') ? 1ull : 0ull;
        const char* const resplit = std::getenv("RICH_FMM_GRAVITY_RESPLIT");
        if(set(resplit))
        {
            if(resplit[0] == '0' && resplit[1] == '\0')
                values[fResplit] = 0ull;
            else if(resplit[0] == '1' && resplit[1] == '\0')
                values[fResplit] = 1ull;
            else
                values[fError] = 1ull;
        }
        std::uint64_t parsed = 0;
        const char* const window = std::getenv("RICH_FMM_STRUCTURAL_INTERVAL");
        if(values[fError] == 0ull && set(window))
        {
            if(parseUnsignedDecimal(window, parsed))
                values[fWindow] = static_cast<unsigned long long>(parsed);
            else
                values[fError] = 2ull;
        }
        const char* const samples =
            std::getenv("RICH_FMM_DIRECT_ERROR_SAMPLES");
        if(values[fError] == 0ull && set(samples))
        {
            if(parseUnsignedDecimal(samples, parsed))
                values[fSamples] = static_cast<unsigned long long>(parsed);
            else
                values[fError] = 3ull;
        }
        const char* const every = std::getenv("RICH_FMM_DIRECT_ERROR_EVERY");
        if(values[fError] == 0ull && set(every))
        {
            if(parseUnsignedDecimal(every, parsed))
                values[fEvery] = static_cast<unsigned long long>(parsed);
            else
                values[fError] = 4ull;
        }
        if(values[fError] == 0ull && values[fSamples] != 0ull &&
           values[fEvery] == 0ull)
            values[fError] = 5ull;
    }
    MPI_Bcast(values, fFieldCount, MPI_UNSIGNED_LONG_LONG, 0, comm_);
    if(values[fError] != 0ull)
    {
        const char* const messages[6] = {
            "",
            "RICH_FMM_GRAVITY_RESPLIT must be 0 or 1",
            "RICH_FMM_STRUCTURAL_INTERVAL must be an unsigned decimal integer",
            "RICH_FMM_DIRECT_ERROR_SAMPLES must be an unsigned decimal integer",
            "RICH_FMM_DIRECT_ERROR_EVERY must be an unsigned decimal integer",
            "RICH_FMM_DIRECT_ERROR_SAMPLES > 0 requires RICH_FMM_DIRECT_ERROR_EVERY >= 1"};
        const unsigned long long code = std::min(values[fError], 5ull);
        MPI_Comm doomed = comm_;
        comm_ = MPI_COMM_NULL;
        MPI_Comm_free(&doomed);
        throw UniversalError(
            std::string("DistributedFmmGravityCalculator: ") +
            messages[code]);
    }
    runtime_.balanceTrace = values[fTrace] != 0ull;
    runtime_.gravityResplit = values[fResplit] != 0ull;
    runtime_.structuralChangeWindow =
        static_cast<std::uint64_t>(values[fWindow]);
    runtime_.directErrorSamples = static_cast<std::uint64_t>(values[fSamples]);
    runtime_.directErrorEvery = static_cast<std::uint64_t>(values[fEvery]);
}

DistributedFmmGravityCalculator::~DistributedFmmGravityCalculator()
{
    patchSolver_.reset();
    processUpExchange_.clear();
    processM2LExchange_.clear();
    processDownExchange_.clear();
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    if(initialized != 0)
        MPI_Finalized(&finalized);
    if(comm_ != MPI_COMM_NULL && initialized != 0 && finalized == 0)
        MPI_Comm_free(&comm_);
    comm_ = MPI_COMM_NULL;
}

void DistributedFmmGravityCalculator::validateInputs(
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const Vector3D& domainLower,
    const Vector3D& domainUpper,
    std::vector<double>* positiveKernelPotential) const
{
    if(positions.size() != masses.size() || positions.size() != cellIds.size())
        throw UniversalError("DistributedFmmGravityCalculator::solve: input size mismatch");
    if(options_.computePotential != (positiveKernelPotential != nullptr))
        throw UniversalError("DistributedFmmGravityCalculator::solve: potential option mismatch");
    if(!finiteVector(domainLower) || !finiteVector(domainUpper) ||
       !(domainLower.x < domainUpper.x) ||
       !(domainLower.y < domainUpper.y) ||
       !(domainLower.z < domainUpper.z))
        throw UniversalError("DistributedFmmGravityCalculator::solve: invalid domain");
    for(std::size_t i = 0; i < positions.size(); ++i)
    {
        if(!finiteVector(positions[i]) || !std::isfinite(masses[i]))
        {
            UniversalError error("DistributedFmmGravityCalculator::solve: non-finite input");
            error.addEntry("particle", i);
            throw error;
        }
        if(positions[i].x < domainLower.x || positions[i].x > domainUpper.x ||
           positions[i].y < domainLower.y || positions[i].y > domainUpper.y ||
           positions[i].z < domainLower.z || positions[i].z > domainUpper.z)
        {
            UniversalError error("DistributedFmmGravityCalculator::solve: particle lies outside domain");
            error.addEntry("particle", i);
            throw error;
        }
    }
}

// The bound has to be one global length rather than a per-rank one, because
// admissibility compares local nodes against descriptors from every other rank.
double DistributedFmmGravityCalculator::effectiveMaxLeafHalfSize(
    const Vector3D& domainLower,
    const Vector3D& domainUpper) const
{
    if(options_.maxLeafHalfSize > 0.0)
        return options_.maxLeafHalfSize;
    if(distributedOptions_.maxLeafHalfSizeLevel <= 0)
        return 0.0;
    const FmmRootGeometry globalRoot =
        FmmRootGeometry::fromDomain(domainLower, domainUpper, true);
    const double bound = std::ldexp(globalRoot.halfSize,
                                    -distributedOptions_.maxLeafHalfSizeLevel);
    return std::isfinite(bound) && bound > 0.0 ? bound : 0.0;
}

bool DistributedFmmGravityCalculator::structuralWindowOpen() const {
    const std::uint64_t Window = runtime_.structuralChangeWindow;
    return currentSolveFullTargets_ &&
        (Window == 0 ||
         allActiveSolveCount_ - lastAllActiveStructuralChangeSolve_ >= Window);
}

DistributedFmmGravityCalculator::LocalTopologyChange
DistributedFmmGravityCalculator::prepareLocalTree(
    const std::vector<Vector3D>& positions,
    const Vector3D& domainLower,
    const Vector3D& domainUpper)
{
    FmmGravityOptions treeOptions = options_;
    treeOptions.maxLeafHalfSize =
        effectiveMaxLeafHalfSize(domainLower, domainUpper);

    FmmRootGeometry nextRoot;
    if(!positions.empty())
    {
        // A retained root must also lie on the current domain's lattice: when the
        // domain changes (a growing box), every rank that rebuilds moves to the new
        // lattice, and a rank that kept its old root would publish a lattice id
        // the others reject as a stale LET source root.
        bool contained = !forceFreshLocalTree_ &&
            rootInitialized_ && localRoot_.active &&
            localRoot_.latticeId ==
                FmmRootGeometry::fromDomain(domainLower, domainUpper, true).latticeId;
        if(contained)
        {
            for(const Vector3D& point : positions)
            {
                if(!localRoot_.contains(point))
                {
                    contained = false;
                    break;
                }
            }
        }
        nextRoot = contained ? localRoot_ :
            FmmRootGeometry::containingPointsOnDyadicLattice(
                positions, domainLower, domainUpper,
                distributedOptions_.rootSlackFactor, options_.maxDepth);
    }

    LocalTopologyChange change;
    // A changed bound invalidates any retained topology, since the split
    // decision that produced it no longer holds.
    change.rootGeometryChanged =
        !rootInitialized_ || !sameRoot(localRoot_, nextRoot) ||
        treeOptions.maxLeafHalfSize != lastEffectiveMaxLeafHalfSize_;
    if(distributedOptions_.persistentLocalTreeTopology)
    {
        FmmPersistentTreeStats persistentStats;
        const bool initializeFromScratch =
            change.rootGeometryChanged || localTree_.nodes().empty() ||
            forceFreshLocalTree_;
        // Batch capacity-driven structural changes.  Splitting one leaf makes
        // every rank re-plan, so outside the window the capacities are set so
        // that no leaf splits and only a completely emptied subtree merges
        // (below): otherwise the tree keeps its shape and only its occupancy
        // moves, which the plan already tolerates.  A leaf therefore carries a
        // few more particles than its nominal capacity for at most one window,
        // paying a little extra P2P against a rebuild that costs far more.
        const bool structuralChangeAllowed = initializeFromScratch ||
            structuralWindowOpen();
        const std::size_t splitCapacity = structuralChangeAllowed ?
            effectivePersistentSplitCapacity(options_.leafCapacity,
                distributedOptions_.persistentLeafSplitFactor, size_) :
            std::numeric_limits<std::size_t>::max();
        const std::size_t mergeCapacity = structuralChangeAllowed ?
            persistentMergeCapacity(options_.leafCapacity,
                distributedOptions_.persistentLeafMergeFactor) :
            static_cast<std::size_t>(0);
        // On all-active solves inside a closed structural window, mergeCapacity
        // 0 still merges completely emptied internal subtrees. On masked
        // partial solves, retain empty internal nodes until an open all-active
        // window so partial substeps do not force merge-only LET rebuilds.
        const bool allowEmptyInternalNodes =
            !currentSolveFullTargets_ && !structuralChangeAllowed;
        localTree_.buildPersistent(
            positions, nextRoot, treeOptions,
            splitCapacity, mergeCapacity,
            initializeFromScratch, persistentStats,
            allowEmptyInternalNodes);
        change.persistentTreeRefit =
            !initializeFromScratch && !positions.empty();
        change.persistentLeafSplits = persistentStats.leafSplits;
        change.persistentSubtreeMerges = persistentStats.subtreeMerges;
        change.persistentEmptyLeaves = persistentStats.emptyLeaves;
    }
    else
    {
        localTree_.build(positions, nextRoot, treeOptions);
    }
    // Only the oversized-domain ranks can trip this, so throwing would leave
    // the rest of the communicator waiting in the next collective. Abort with a
    // printed reason instead, matching the convention in FmmPeerExchange.
    if(treeOptions.maxLeafHalfSize > 0.0 && !positions.empty() &&
       localTree_.nodes().size() / positions.size() > kMaxNodesPerParticle)
    {
        std::fprintf(stderr,
            "DistributedFmmGravityCalculator abort on MPI rank %d: leaf "
            "half-size bound produced an excessive local tree; raise "
            "maxLeafHalfSizeLevel\n"
            "nodes=%zu particles=%zu nodesPerParticle=%.2f "
            "maxLeafHalfSize=%.6e limit=%zu\n",
            rank_, localTree_.nodes().size(), positions.size(),
            static_cast<double>(localTree_.nodes().size()) /
                static_cast<double>(positions.size()),
            treeOptions.maxLeafHalfSize, kMaxNodesPerParticle);
        std::fflush(stderr);
        MPI_Abort(comm_, 94);
    }
    const std::uint64_t hash = localTree_.topologyHash();
    std::vector<std::uint64_t> structuralSignature =
        structuralTopologySignature(localTree_);
    std::vector<std::uint64_t> occupancySignature =
        leafOccupancySignature(localTree_);
    change.leafTopologyChanged =
        structuralSignature != lastLocalStructuralSignature_;
    change.leafOccupancyChanged =
        occupancySignature != lastLocalOccupancySignature_;
    change.countOnlyLeafChange = !change.rootGeometryChanged &&
        !change.leafTopologyChanged && change.leafOccupancyChanged;
    localRoot_ = nextRoot;
    lastEffectiveMaxLeafHalfSize_ = treeOptions.maxLeafHalfSize;
    lastLocalTopologyHash_ = hash;
    lastLocalStructuralSignature_.swap(structuralSignature);
    lastLocalOccupancySignature_.swap(occupancySignature);
    rootInitialized_ = true;
    return change;
}

FmmPatchRootDescriptor DistributedFmmGravityCalculator::localRootDescriptor() const
{
    FmmPatchRootDescriptor result;
    result.ownerRank = rank_;
    result.patchId = FMM_COMPAT_PATCH_ID;
    result.active = localTree_.nodes().empty() ? 0 : 1;
    result.topologyHash = lastLocalTopologyHash_;
    result.epoch = topologyEpoch_;
    if(result.active != 0)
    {
        const FmmNode& root = localTree_.nodes()[0];
        result.center[0] = root.center.x;
        result.center[1] = root.center.y;
        result.center[2] = root.center.z;
        result.halfSize = root.halfSize;
        result.radius = root.radius;
        result.particleCount = static_cast<std::uint64_t>(root.particleCount());
        result.latticeId = root.latticeId;
        result.latticeCenter[0] = root.latticeCenterX;
        result.latticeCenter[1] = root.latticeCenterY;
        result.latticeCenter[2] = root.latticeCenterZ;
        result.latticeHalfUnits = root.latticeHalfUnits;
        result.rootLeaf = root.isLeaf() ? 1 : 0;
        result.childMask = static_cast<int>(root.childMask);
    }
    return result;
}

void DistributedFmmGravityCalculator::updateLetReuseDiagnostics(
    bool letRebuilt,
    bool processRebuilt)
{
    const std::vector<FmmNode>& nodes = localTree_.nodes();
    if(processRebuilt)
        processBuildRootRadius_ = nodes.empty() ? 0.0 : planningRadius(nodes[0]);
    // -1 marks a rank that holds no tree now or held none at the last
    // process rebuild.
    stats_.rootRadiusGrowthRatio =
        nodes.empty() || !(processBuildRootRadius_ > 0.0) ? -1.0 :
        planningRadius(nodes[0]) / processBuildRootRadius_;
    // On a rebuild the growth flags stay false: nothing is retained yet, so
    // they read "not measured" (let_plan_age_solves is then 0).
    if(letRebuilt)
    {
        for(int e = 0; e < 4; ++e)
            stats_.planningRadiusGrowthBeyond[e] = false;
        letBuildPlanningRadius_.resize(nodes.size());
        for(std::size_t i = 0; i < nodes.size(); ++i)
            letBuildPlanningRadius_[i] = planningRadius(nodes[i]);
        return;
    }
    // Without a LET rebuild the local tree keeps its structure, and with it
    // the node order the retained plan indexes.
    // Throwing would leave the other ranks waiting in the next collective, so
    // abort with a printed reason, as for the leaf half-size bound.
    if(nodes.size() != letBuildPlanningRadius_.size())
    {
        std::fprintf(stderr,
            "DistributedFmmGravityCalculator abort on MPI rank %d: local tree "
            "changed under a retained LET plan\nnodes=%zu snapshot=%zu\n",
            rank_, nodes.size(), letBuildPlanningRadius_.size());
        std::fflush(stderr);
        MPI_Abort(comm_, 95);
        // Should MPI_Abort return, never read past the snapshot below.
        throw UniversalError("DistributedFmmGravityCalculator: local tree "
                             "changed under a retained LET plan");
    }
    const double growthLimits[4] = {1.0, 1.1, 1.3, 1.6};
    for(std::size_t i = 0; i < nodes.size(); ++i)
    {
        const double current = planningRadius(nodes[i]);
        for(int e = 0; e < 4; ++e)
            if(current > growthLimits[e] * letBuildPlanningRadius_[i])
                stats_.planningRadiusGrowthBeyond[e] = true;
    }
}

void DistributedFmmGravityCalculator::rebuildTopology(
    const std::vector<Vector3D>& positions,
    bool rebuildProcessTopology)
{
    const Clock::time_point topologyStart = Clock::now();
    if(topologyEpoch_ == std::numeric_limits<std::uint64_t>::max() ||
       topologyRebuildCount_ == std::numeric_limits<std::uint64_t>::max() ||
       letTopologyRebuildCount_ == std::numeric_limits<std::uint64_t>::max() ||
       (rebuildProcessTopology && processTopologyRebuildCount_ ==
            std::numeric_limits<std::uint64_t>::max()))
        throw UniversalError(
            "DistributedFmmGravityCalculator::rebuildTopology: topology epoch overflow");
    ++topologyEpoch_;
    ++topologyRebuildCount_;
    ++letTopologyRebuildCount_;
    if(rebuildProcessTopology)
        ++processTopologyRebuildCount_;

    const Clock::time_point descriptorStart = Clock::now();
    const FmmPatchRootDescriptor local = localRootDescriptor();
    rootDescriptors_.resize(static_cast<std::size_t>(size_));
    MPI_Allgather(&local, static_cast<int>(sizeof(FmmPatchRootDescriptor)), MPI_BYTE,
                  rootDescriptors_.data(),
                  static_cast<int>(sizeof(FmmPatchRootDescriptor)), MPI_BYTE,
                  comm_);
    stats_.rootDescriptorExchangeSeconds = elapsed(descriptorStart);

    stats_.processTopologyRebuilt = rebuildProcessTopology;
    stats_.letTopologyRebuilt = true;
    if(rebuildProcessTopology)
    {
        const Clock::time_point processStart = Clock::now();
        processTree_.build(rootDescriptors_);
        processPlan_ = FmmProcessTraversal::build(
            processTree_, options_.thetaCritical, topologyEpoch_, rank_, comm_);

        std::set<int> upPeers;
        std::set<int> downPeers;
        for(std::size_t i = 0; i < processTree_.nodes().size(); ++i)
        {
            const FmmProcessNode& node = processTree_.nodes()[i];
            if(node.owner == rank_ &&
               node.parent != FmmProcessTree::invalidIndex())
            {
                const int parentOwner = processTree_.nodes()[node.parent].owner;
                if(parentOwner != rank_)
                    upPeers.insert(parentOwner);
            }
            if(node.owner == rank_ && !node.isLeaf())
            {
                const int leftOwner = processTree_.nodes()[node.left].owner;
                const int rightOwner = processTree_.nodes()[node.right].owner;
                if(leftOwner != rank_)
                    downPeers.insert(leftOwner);
                if(rightOwner != rank_)
                    downPeers.insert(rightOwner);
            }
        }
        std::vector<int> m2lPeers;
        for(const auto& entry : processPlan_.processSendNodesByRank)
            m2lPeers.push_back(entry.first);
        const bool upReset = processUpExchange_.resetIfChanged(
            comm_, std::vector<int>(upPeers.begin(), upPeers.end()));
        const bool m2lReset = processM2LExchange_.resetIfChanged(comm_, m2lPeers);
        const bool downReset = processDownExchange_.resetIfChanged(
            comm_, std::vector<int>(downPeers.begin(), downPeers.end()));
        stats_.processCommunicatorsReused =
            !upReset && !m2lReset && !downReset;
        stats_.processTopologySeconds = elapsed(processStart);
    }
    else
    {
        stats_.processCommunicatorsReused = true;
    }

    operatorCache_.clear();

    letPlan_.build(localTree_, positions, rootDescriptors_, processPlan_,
                   options_.thetaCritical, topologyEpoch_, comm_,
                   !rebuildProcessTopology,
                   distributedOptions_.enableLeafM2P,
                   distributedOptions_.letStalenessDiagnostics,
                   distributedOptions_.compactLetParticlePayload,
                   distributedOptions_.quantizedLetParticlePayload,
                   distributedOptions_.compactLetMultipolePayload,
                   distributedOptions_.maxLetWaveBytes,
                   fmmTaylorCoefficientCount(options_.expansionOrder),
                   stats_, true);
    stats_.topologyRebuildSeconds = elapsed(topologyStart);
}

void DistributedFmmGravityCalculator::solveRedistributed(
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const Vector3D& domainLower,
    const Vector3D& domainUpper,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    const std::vector<unsigned char>* targetMask)
{
    const Clock::time_point fullStart = Clock::now();
    const Clock::time_point redistributionStart = Clock::now();
    if(!ForwardBuffers_)
        ForwardBuffers_.reset(new ForwardBuffers());
    ForwardBuffers& Buffers = *ForwardBuffers_;
    std::vector<GravityOwnerParticle>& localParticles = Buffers.Particles;
    const FmmGlobalDyadicLattice lattice =
        FmmGlobalDyadicLattice::fromDomain(domainLower, domainUpper);
    // A level-20 octant path is a 60-bit Morton key. It is fine enough that
    // equal-key runs are negligible for a moving Voronoi mesh, while retaining
    // a common, deterministic spatial order on every rank.
    const int keyLevel = std::min(20, FMM_MAX_TREE_DEPTH);
    const Vector3D domainExtent = domainUpper - domainLower;
    const bool UseCompactForward =
        currentSolveCompactReturnEligible_ && keyLevel <= 20;

    const double currentDomain[6] = {
        domainLower.x, domainLower.y, domainLower.z,
        domainUpper.x, domainUpper.y, domainUpper.z};
    const bool resplitEnabled = runtime_.gravityResplit;
    const bool splittersMissing = gravityRedistributionSplitters_.size() !=
        static_cast<std::size_t>(std::max(0, size_ - 1));
    const bool domainChangedSinceSplitters = !splittersMissing &&
        (pendingSplitterResample_ ||
         !std::equal(currentDomain, currentDomain + 6, gravitySplitterDomain_));
    const bool localDebtTriggered = resplitEnabled &&
        gravityRebuildCostSeconds_ > 0.0 &&
        gravityImbalanceDebtSeconds_ >= gravityRebuildCostSeconds_;
    const double splitterVolumeWeight =
        distributedOptions_.useHilbertGravityRedistribution ?
        distributedOptions_.hilbertGravityVolumeWeight : 0.0;
    const bool balanceTrace = runtime_.balanceTrace;
    const unsigned long long ownerLimitRecords =
        static_cast<unsigned long long>(
            distributedOptions_.maxGravityOwnerBytesPerRank /
            sizeof(GravityOwnerParticle));
    const auto imbalanceOf = [](const GravityOwnerLoad& measured) {
        return measured.mean > 0.0 ?
            static_cast<double>(measured.maxCount) / measured.mean : 0.0;
    };
    const auto DecideResample = [&](const GravityOwnerLoad& measured,
                                    bool globalDebtTriggered,
                                    const char*& reasonLabel,
                                    int& reasonMask) {
        reasonLabel = nullptr;
        reasonMask = 0;
        if(size_ <= 1)
            return;
        if(resplitEnabled && domainChangedSinceSplitters) {
            reasonLabel = "domain-change";
            reasonMask = FmmSolveStats::gravityResampleDomain;
        } else if(measured.maxCount > ownerLimitRecords) {
            reasonLabel = "owner-limit";
            reasonMask = FmmSolveStats::gravityResampleOwnerLimit;
        } else if(resplitEnabled &&
                  (imbalanceOf(measured) >
                       distributedOptions_.gravityOwnerImbalanceTrigger *
                       gravityOwnerImbalanceAtSample_ ||
                   globalDebtTriggered)) {
            reasonLabel = "imbalance";
            reasonMask = FmmSolveStats::gravityResampleImbalance;
        }
    };
    const auto LogResample = [&](const char* reasonLabel,
                                 const GravityOwnerLoad& before,
                                 const GravityOwnerLoad& after) {
        if(rank_ != 0)
            return;
        std::printf(
            "FMM gravity splitters resampled: reason=%s epoch=%llu "
            "resamples=%llu owner_max_before=%llu (%.2fx mean, rank %d) "
            "owner_max_after=%llu (%.2fx mean, rank %d) mean=%.1f "
            "particles=%llu ranks=%d\n",
            reasonLabel,
            static_cast<unsigned long long>(gravitySplitterEpoch_),
            static_cast<unsigned long long>(gravityResampleCount_),
            before.maxCount, imbalanceOf(before), before.maxRank,
            after.maxCount, imbalanceOf(after), after.maxRank,
            after.mean, after.total, size_);
        std::fflush(stdout);
    };
    const auto LogInitialSample = [&](const GravityOwnerLoad& measured) {
        if(rank_ != 0)
            return;
        std::printf(
            "FMM gravity splitters sampled: epoch=%llu owner_max=%llu "
            "(%.2fx mean, rank %d) mean=%.1f particles=%llu ranks=%d\n",
            static_cast<unsigned long long>(gravitySplitterEpoch_),
            measured.maxCount, imbalanceOf(measured), measured.maxRank,
            measured.mean, measured.total, size_);
        std::fflush(stdout);
    };
    const auto CheckOwnerLimit = [&](const GravityOwnerLoad& measured,
                                     const GravityOwnerLoad& before,
                                     bool resampled) {
        if(measured.maxCount <= ownerLimitRecords)
            return;
        UniversalError error(
            "DistributedFmmGravityCalculator: a gravity owner exceeds its byte limit");
        error.addEntry("worst_rank", measured.maxRank);
        error.addEntry("worst_owner_records", measured.maxCount);
        error.addEntry("mean_owner_records", measured.mean);
        error.addEntry("imbalance_max_over_mean", imbalanceOf(measured));
        error.addEntry("global_particle_total", measured.total);
        error.addEntry("record_bytes", sizeof(GravityOwnerParticle));
        error.addEntry("limit_bytes",
                       distributedOptions_.maxGravityOwnerBytesPerRank);
        error.addEntry("worst_owner_records_before_resample", before.maxCount);
        error.addEntry("resampled_this_solve", resampled ? 1 : 0);
        error.addEntry("splitter_epoch", gravitySplitterEpoch_);
        throw error;
    };

    bool resampledThisSolve = false;
    int resampleReason = 0;
    GravityOwnerLoad load;
    GravityOwnerLoad loadBefore;
    unsigned long long diagFreshMin = 0;
    unsigned long long diagFreshMax = 0;
    double diagSeconds = 0.0;
    std::uint64_t ownershipChecksum = 0;
    std::vector<Vector3D>& ownedPositions = Buffers.OwnedPositions;
    std::vector<double>& ownedMasses = Buffers.OwnedMasses;
    std::vector<std::uint64_t>& ownedCellIds = Buffers.OwnedCellIds;
    std::vector<unsigned char>& ownedTargets = Buffers.OwnedTargets;
    bool incrementalCompleted = false;

    // Incremental forward redistribution for partial masked solves when the
    // splitter partition and domain are unchanged.  Global-dt (targetMask ==
    // nullptr) and all-active full solves never enter this branch (0 ULP
    // Global invariance, 0 extra collectives).
    const bool TryIncrementalCollective =
        UseCompactForward &&
        targetMask != nullptr &&
        !currentSolveFullTargets_ &&
        !splittersMissing &&
        !domainChangedSinceSplitters &&
        !balanceTrace &&
        size_ > 1 &&
        static_cast<std::uint64_t>(size_) <= kDeltaRankMask;

    if(TryIncrementalCollective) {
        const std::size_t InputCount = positions.size();
        const std::size_t MaxDeltaRecords =
            static_cast<std::size_t>(std::numeric_limits<int>::max()) /
            sizeof(IncrementalGravityDelta);
        bool localReady =
            Buffers.CachedValid &&
            !localDebtTriggered &&
            InputCount == Buffers.CachedInputCount &&
            Buffers.CompactSend.size() == InputCount &&
            Buffers.CachedSplitterEpoch == gravitySplitterEpoch_ &&
            Buffers.CachedKeyLevel == keyLevel &&
            Buffers.CachedUseHilbert == distributedOptions_.useHilbertGravityRedistribution &&
            std::equal(currentDomain, currentDomain + 6, Buffers.CachedDomain);

        std::vector<PendingSenderUpdate> pendingUpdates;
        std::size_t localDeltaCount = 0;
        std::size_t localMoveOps = 0;
        if(localReady) {
            Buffers.RecordCounts.assign(static_cast<std::size_t>(size_), 0);
            const std::size_t LocalDeltaCap = std::min(
                MaxDeltaRecords, std::max<std::size_t>(1024, InputCount / 2));
            const FastHilbertLut* Lut =
                distributedOptions_.useHilbertGravityRedistribution ?
                &GetFastHilbertLut() : nullptr;
            for(std::size_t s = 0; s < InputCount; ++s) {
                const CompactGravityOwnerParticle& Prev = Buffers.CompactSend[s];
                const std::uint32_t Idx = Prev.originIndex;
                if(Idx >= InputCount || Prev.reserved >= static_cast<std::uint32_t>(size_)) {
                    localReady = false;
                    break;
                }
                const Vector3D& Pos = positions[Idx];
                const double Mass = masses[Idx];
                const std::uint64_t Id = cellIds[Idx];
                const bool PosSame =
                    DoubleBitsEqual(Prev.position[0], Pos.x) &&
                    DoubleBitsEqual(Prev.position[1], Pos.y) &&
                    DoubleBitsEqual(Prev.position[2], Pos.z);
                const bool MassSame = DoubleBitsEqual(Prev.mass, Mass);
                const bool IdSame = (Prev.cellId == Id);
                const bool OldTarget = (Prev.mortonKeyAndTarget & kForwardTargetBit) != 0;
                const bool NewTarget = (*targetMask)[Idx] != 0;
                if(PosSame && MassSame && IdSame && OldTarget == NewTarget)
                    continue;

                const std::uint64_t OldKey = Prev.mortonKeyAndTarget & kForwardKeyMask;
                const std::uint32_t OldOwner = Prev.reserved;
                std::uint64_t NewKey = OldKey;
                std::uint32_t NewOwner = OldOwner;
                if(!PosSame) {
                    if(Lut != nullptr) {
                        const Vector3D unitPoint(
                            std::max(0.0, std::min(1.0,
                                (Pos.x - domainLower.x) / domainExtent.x)),
                            std::max(0.0, std::min(1.0,
                                (Pos.y - domainLower.y) / domainExtent.y)),
                            std::max(0.0, std::min(1.0,
                                (Pos.z - domainLower.z) / domainExtent.z)));
                        NewKey = ComputeFastHilbertKey(unitPoint, keyLevel, *Lut);
                    } else {
                        NewKey = lattice.patchIdAtLevel(Pos, keyLevel);
                        if((NewKey & kForwardTargetBit) != 0) {
                            localReady = false;
                            break;
                        }
                    }
                    if(NewKey != OldKey) {
                        NewOwner = static_cast<std::uint32_t>(
                            std::upper_bound(gravityRedistributionSplitters_.begin(),
                                             gravityRedistributionSplitters_.end(),
                                             NewKey) -
                            gravityRedistributionSplitters_.begin());
                    }
                }
                const bool SameOrderSlot =
                    (NewOwner == OldOwner && NewKey == OldKey && IdSame);
                const std::size_t AddedRecords = SameOrderSlot ? 1u : 2u;
                if(localDeltaCount + AddedRecords > LocalDeltaCap) {
                    localReady = false;
                    break;
                }
                CompactGravityOwnerParticle Next;
                Next.position[0] = Pos.x;
                Next.position[1] = Pos.y;
                Next.position[2] = Pos.z;
                Next.mass = Mass;
                Next.cellId = Id;
                Next.mortonKeyAndTarget = NewKey | (NewTarget ? kForwardTargetBit : 0ull);
                Next.originIndex = Idx;
                Next.reserved = NewOwner;
                pendingUpdates.push_back(PendingSenderUpdate{
                    static_cast<std::uint32_t>(s), Next});
                if(SameOrderSlot) {
                    ++Buffers.RecordCounts[static_cast<std::size_t>(OldOwner)];
                } else {
                    ++Buffers.RecordCounts[static_cast<std::size_t>(OldOwner)];
                    ++Buffers.RecordCounts[static_cast<std::size_t>(NewOwner)];
                    ++localMoveOps;
                }
                localDeltaCount += AddedRecords;
            }
        }

        const unsigned long long localVote[4] = {
            localReady ? 0ull : 1ull,
            localReady ? static_cast<unsigned long long>(localDeltaCount) : 0ull,
            static_cast<unsigned long long>(InputCount),
            localReady ? static_cast<unsigned long long>(localMoveOps) : 0ull};
        unsigned long long globalVote[4] = {0ull, 0ull, 0ull, 0ull};
        MPI_Allreduce(localVote, globalVote, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm_);

        const bool useIncremental =
            globalVote[0] == 0ull &&
            globalVote[2] > 0ull &&
            globalVote[1] <= std::max<unsigned long long>(1024ull, globalVote[2] / 4ull);

        if(useIncremental) {
            std::vector<IncrementalGravityDelta> deltaReceived;
            if(globalVote[1] > 0ull) {
                Buffers.Offsets.assign(static_cast<std::size_t>(size_), 0);
                std::size_t Running = 0;
                for(int Peer = 0; Peer < size_; ++Peer) {
                    Buffers.Offsets[static_cast<std::size_t>(Peer)] = Running;
                    Running += Buffers.RecordCounts[static_cast<std::size_t>(Peer)];
                }
                std::vector<IncrementalGravityDelta> deltaSend(localDeltaCount);
                const std::uint32_t RankBits = static_cast<std::uint32_t>(rank_);
                for(const PendingSenderUpdate& Upd : pendingUpdates) {
                    const CompactGravityOwnerParticle& Prev = Buffers.CompactSend[Upd.sendPos];
                    const CompactGravityOwnerParticle& Next = Upd.nextParticle;
                    const std::uint64_t OldKey = Prev.mortonKeyAndTarget & kForwardKeyMask;
                    const std::uint64_t NewKey = Next.mortonKeyAndTarget & kForwardKeyMask;
                    const std::uint32_t OldOwner = Prev.reserved;
                    const std::uint32_t NewOwner = Next.reserved;
                    if(NewOwner == OldOwner && NewKey == OldKey && Next.cellId == Prev.cellId) {
                        IncrementalGravityDelta& Out =
                            deltaSend[Buffers.Offsets[static_cast<std::size_t>(OldOwner)]++];
                        Out.position[0] = Next.position[0];
                        Out.position[1] = Next.position[1];
                        Out.position[2] = Next.position[2];
                        Out.mass = Next.mass;
                        Out.cellId = Next.cellId;
                        Out.mortonKeyAndTarget = Next.mortonKeyAndTarget;
                        Out.originIndex = Next.originIndex;
                        Out.opAndOriginRank = (kDeltaOpUpdate << kDeltaOpShift) | RankBits;
                    } else {
                        IncrementalGravityDelta& Del =
                            deltaSend[Buffers.Offsets[static_cast<std::size_t>(OldOwner)]++];
                        Del.position[0] = 0.0;
                        Del.position[1] = 0.0;
                        Del.position[2] = 0.0;
                        Del.mass = 0.0;
                        Del.cellId = Prev.cellId;
                        Del.mortonKeyAndTarget = OldKey;
                        Del.originIndex = Prev.originIndex;
                        Del.opAndOriginRank = (kDeltaOpDelete << kDeltaOpShift) | RankBits;

                        IncrementalGravityDelta& Ins =
                            deltaSend[Buffers.Offsets[static_cast<std::size_t>(NewOwner)]++];
                        Ins.position[0] = Next.position[0];
                        Ins.position[1] = Next.position[1];
                        Ins.position[2] = Next.position[2];
                        Ins.mass = Next.mass;
                        Ins.cellId = Next.cellId;
                        Ins.mortonKeyAndTarget = Next.mortonKeyAndTarget;
                        Ins.originIndex = Next.originIndex;
                        Ins.opAndOriginRank = (kDeltaOpInsert << kDeltaOpShift) | RankBits;
                    }
                }
                Buffers.SendCounts.assign(static_cast<std::size_t>(size_), 0);
                Buffers.ReceiveCounts.assign(static_cast<std::size_t>(size_), 0);
                Buffers.SendDisplacements.assign(static_cast<std::size_t>(size_), 0);
                Buffers.ReceiveDisplacements.assign(static_cast<std::size_t>(size_), 0);
                std::size_t SendDisp = 0;
                for(int Peer = 0; Peer < size_; ++Peer) {
                    const std::size_t Bytes =
                        Buffers.RecordCounts[static_cast<std::size_t>(Peer)] *
                        sizeof(IncrementalGravityDelta);
                    Buffers.SendCounts[static_cast<std::size_t>(Peer)] = static_cast<int>(Bytes);
                    Buffers.SendDisplacements[static_cast<std::size_t>(Peer)] = static_cast<int>(SendDisp);
                    SendDisp += Bytes;
                }
                MPI_Alltoall(Buffers.SendCounts.data(), 1, MPI_INT,
                             Buffers.ReceiveCounts.data(), 1, MPI_INT, comm_);
                const std::size_t IntLimit =
                    static_cast<std::size_t>(std::numeric_limits<int>::max());
                std::size_t TotalReceiveBytes = 0;
                bool RecvValid = true;
                for(int Peer = 0; Peer < size_; ++Peer) {
                    const int Bytes = Buffers.ReceiveCounts[static_cast<std::size_t>(Peer)];
                    if(Bytes < 0 ||
                       Bytes % static_cast<int>(sizeof(IncrementalGravityDelta)) != 0 ||
                       TotalReceiveBytes > IntLimit - static_cast<std::size_t>(Bytes)) {
                        RecvValid = false;
                        break;
                    }
                    Buffers.ReceiveDisplacements[static_cast<std::size_t>(Peer)] =
                        static_cast<int>(TotalReceiveBytes);
                    TotalReceiveBytes += static_cast<std::size_t>(Bytes);
                }
                int LocalRecvOk = RecvValid ? 1 : 0;
                int GlobalRecvOk = 0;
                MPI_Allreduce(&LocalRecvOk, &GlobalRecvOk, 1, MPI_INT, MPI_LAND, comm_);
                if(GlobalRecvOk == 0)
                    throw UniversalError(
                        "DistributedFmmGravityCalculator incremental gravity-owner exchange: invalid receive byte counts");
                deltaReceived.resize(TotalReceiveBytes / sizeof(IncrementalGravityDelta));
                unsigned char dummySendByte = 0;
                unsigned char dummyRecvByte = 0;
                MPI_Alltoallv(
                    deltaSend.empty() ? static_cast<const void*>(&dummySendByte)
                                      : static_cast<const void*>(deltaSend.data()),
                    Buffers.SendCounts.data(), Buffers.SendDisplacements.data(), MPI_BYTE,
                    deltaReceived.empty() ? static_cast<void*>(&dummyRecvByte)
                                          : static_cast<void*>(deltaReceived.data()),
                    Buffers.ReceiveCounts.data(), Buffers.ReceiveDisplacements.data(), MPI_BYTE,
                    comm_);
            }

            // Invalidate cache before mutating localParticles / CompactSend so
            // any exception forces a clean full forward rebuild on next solve.
            Buffers.CachedValid = false;
            ownershipChecksum = Buffers.CachedOwnershipChecksum;

            std::size_t numDeletes = 0;
            std::size_t numInserts = 0;
            for(const IncrementalGravityDelta& Rec : deltaReceived) {
                const std::uint32_t Op = Rec.opAndOriginRank >> kDeltaOpShift;
                if(Op == kDeltaOpDelete)
                    ++numDeletes;
                else if(Op == kDeltaOpInsert)
                    ++numInserts;
            }

            const bool OwnedArraysAligned =
                numDeletes == 0 && numInserts == 0 &&
                ownedPositions.size() == localParticles.size() &&
                ownedMasses.size() == localParticles.size() &&
                ownedCellIds.size() == localParticles.size();
            if(OwnedArraysAligned && ownedTargets.size() != localParticles.size()) {
                ownedTargets.resize(localParticles.size());
                for(std::size_t i = 0; i < localParticles.size(); ++i)
                    ownedTargets[i] = localParticles[i].reserved != 0 ? 1u : 0u;
            }

            // Pass 1: apply in-place updates while localParticles holds old keys.
            for(const IncrementalGravityDelta& Rec : deltaReceived) {
                const std::uint32_t Op = Rec.opAndOriginRank >> kDeltaOpShift;
                if(Op != kDeltaOpUpdate)
                    continue;
                const ParticleOrderKey Key{
                    Rec.mortonKeyAndTarget & kForwardKeyMask,
                    Rec.cellId,
                    static_cast<int>(Rec.opAndOriginRank & kDeltaRankMask),
                    static_cast<std::uint64_t>(Rec.originIndex)};
                const auto It = std::lower_bound(
                    localParticles.begin(), localParticles.end(), Key, ParticleBeforeKey);
                if(It == localParticles.end() || !ParticleMatchesKey(*It, Key))
                    throw UniversalError(
                        "DistributedFmmGravityCalculator: incremental update target missing");
                const std::size_t Slot = static_cast<std::size_t>(It - localParticles.begin());
                It->position[0] = Rec.position[0];
                It->position[1] = Rec.position[1];
                It->position[2] = Rec.position[2];
                It->mass = Rec.mass;
                It->reserved = (Rec.mortonKeyAndTarget & kForwardTargetBit) != 0 ? 1 : 0;
                if(OwnedArraysAligned) {
                    ownedPositions[Slot] = Vector3D(
                        Rec.position[0], Rec.position[1], Rec.position[2]);
                    ownedMasses[Slot] = Rec.mass;
                    ownedTargets[Slot] = It->reserved != 0 ? 1u : 0u;
                }
            }

            // Pass 2: apply deletes and inserts in one linear sorted merge.
            if(numDeletes > 0 || numInserts > 0) {
                std::vector<ParticleOrderKey> deletes;
                std::vector<GravityOwnerParticle> inserts;
                deletes.reserve(numDeletes);
                inserts.reserve(numInserts);
                for(const IncrementalGravityDelta& Rec : deltaReceived) {
                    const std::uint32_t Op = Rec.opAndOriginRank >> kDeltaOpShift;
                    const int OriginRank = static_cast<int>(Rec.opAndOriginRank & kDeltaRankMask);
                    if(Op == kDeltaOpDelete) {
                        deletes.push_back(ParticleOrderKey{
                            Rec.mortonKeyAndTarget & kForwardKeyMask,
                            Rec.cellId,
                            OriginRank,
                            static_cast<std::uint64_t>(Rec.originIndex)});
                    } else if(Op == kDeltaOpInsert) {
                        GravityOwnerParticle P;
                        P.position[0] = Rec.position[0];
                        P.position[1] = Rec.position[1];
                        P.position[2] = Rec.position[2];
                        P.mass = Rec.mass;
                        P.cellId = Rec.cellId;
                        P.originIndex = static_cast<std::uint64_t>(Rec.originIndex);
                        P.mortonKey = Rec.mortonKeyAndTarget & kForwardKeyMask;
                        P.originRank = OriginRank;
                        P.reserved = (Rec.mortonKeyAndTarget & kForwardTargetBit) != 0 ? 1 : 0;
                        inserts.push_back(P);
                    }
                }
                if(deletes.size() > 1)
                    std::sort(deletes.begin(), deletes.end(), KeyOrderLess);
                if(inserts.size() > 1)
                    std::sort(inserts.begin(), inserts.end(), ParticleOrderLess);

                std::vector<GravityOwnerParticle> merged;
                if(localParticles.size() + inserts.size() >= deletes.size())
                    merged.reserve(localParticles.size() + inserts.size() - deletes.size());
                std::size_t pIdx = 0;
                std::size_t dIdx = 0;
                std::size_t iIdx = 0;
                while(pIdx < localParticles.size()) {
                    const GravityOwnerParticle& Cur = localParticles[pIdx];
                    if(dIdx < deletes.size() && ParticleMatchesKey(Cur, deletes[dIdx])) {
                        ownershipChecksum -= MixOriginHash(Cur.originRank, Cur.originIndex);
                        ++pIdx;
                        ++dIdx;
                        continue;
                    }
                    while(iIdx < inserts.size() && ParticleOrderLess(inserts[iIdx], Cur)) {
                        ownershipChecksum += MixOriginHash(
                            inserts[iIdx].originRank, inserts[iIdx].originIndex);
                        merged.push_back(inserts[iIdx++]);
                    }
                    merged.push_back(Cur);
                    ++pIdx;
                }
                while(iIdx < inserts.size()) {
                    ownershipChecksum += MixOriginHash(
                        inserts[iIdx].originRank, inserts[iIdx].originIndex);
                    merged.push_back(inserts[iIdx++]);
                }
                if(dIdx != deletes.size())
                    throw UniversalError(
                        "DistributedFmmGravityCalculator: incremental delete target missing");
                localParticles.swap(merged);
            }

            if(globalVote[3] == 0ull) {
                load = Buffers.CachedLoad;
                load.incoming = static_cast<unsigned long long>(localParticles.size());
                loadBefore = load;
            } else {
                struct {
                    double Value;
                    int Rank;
                } LocalLoad{static_cast<double>(localParticles.size()), rank_},
                  Worst{0.0, 0};
                MPI_Allreduce(&LocalLoad, &Worst, 1, MPI_DOUBLE_INT, MPI_MAXLOC, comm_);
                load.incoming = static_cast<unsigned long long>(localParticles.size());
                load.total = globalVote[2];
                load.maxCount = static_cast<unsigned long long>(Worst.Value);
                load.maxRank = Worst.Rank;
                load.mean = size_ > 0 ?
                    static_cast<double>(load.total) / static_cast<double>(size_) : 0.0;
                loadBefore = load;
            }

            const char* resampleReasonLabel = nullptr;
            DecideResample(load, false, resampleReasonLabel, resampleReason);
            if(resampleReasonLabel == nullptr) {
                pendingSplitterResample_ = false;
                CheckOwnerLimit(load, loadBefore, false);
                if(!OwnedArraysAligned) {
                    ownedPositions.resize(localParticles.size());
                    ownedMasses.resize(localParticles.size());
                    ownedCellIds.resize(localParticles.size());
                    ownedTargets.resize(localParticles.size());
                    VOLT::HostParallelFor("rich.gravity.fmm", localParticles.size(), [&](std::size_t index)
                    {
                        const GravityOwnerParticle& particle = localParticles[index];
                        ownedPositions[index] = Vector3D(
                            particle.position[0], particle.position[1], particle.position[2]);
                        ownedMasses[index] = particle.mass;
                        ownedCellIds[index] = particle.cellId;
                        ownedTargets[index] = particle.reserved != 0 ? 1u : 0u;
                    });
                }
                for(const PendingSenderUpdate& Upd : pendingUpdates)
                    Buffers.CompactSend[Upd.sendPos] = Upd.nextParticle;
                Buffers.CachedLoad = load;
                Buffers.CachedOwnershipChecksum = ownershipChecksum;
                Buffers.CachedValid = true;
                incrementalCompleted = true;
            } else {
                resampleReason = 0;
            }
        }
    }

    if(!incrementalCompleted) {
        Buffers.CachedValid = false;
        localParticles.clear();
    if(UseCompactForward) {
        std::vector<ForwardSortKey>& SortKeys = Buffers.SortKeys;
        SortKeys.resize(positions.size());
        if(distributedOptions_.useHilbertGravityRedistribution) {
            const FastHilbertLut& Lut = GetFastHilbertLut();
            VOLT::HostParallelFor("rich.gravity.fmm", positions.size(), [&](std::size_t index) {
                const Vector3D unitPoint(
                    std::max(0.0, std::min(1.0,
                        (positions[index].x - domainLower.x) / domainExtent.x)),
                    std::max(0.0, std::min(1.0,
                        (positions[index].y - domainLower.y) / domainExtent.y)),
                    std::max(0.0, std::min(1.0,
                        (positions[index].z - domainLower.z) / domainExtent.z)));
                SortKeys[index].mortonKey =
                    ComputeFastHilbertKey(unitPoint, keyLevel, Lut);
                SortKeys[index].localIndex = static_cast<std::uint32_t>(index);
                SortKeys[index].reserved = 0;
            });
        } else {
            VOLT::HostParallelFor("rich.gravity.fmm", positions.size(), [&](std::size_t index) {
                const std::uint64_t Key = lattice.patchIdAtLevel(
                    positions[index], keyLevel);
                if((Key & kForwardTargetBit) != 0)
                    throw UniversalError(
                        "DistributedFmmGravityCalculator: Morton key overflowed target bit");
                SortKeys[index].mortonKey = Key;
                SortKeys[index].localIndex = static_cast<std::uint32_t>(index);
                SortKeys[index].reserved = 0;
            });
        }

        SortForwardKeysRadix(SortKeys, Buffers.SortScratch, cellIds);

        const auto PackCompact = [&](const std::vector<std::uint64_t>& Splitters) {
            Buffers.RecordCounts.assign(static_cast<std::size_t>(size_), 0);
            Buffers.CompactSend.resize(SortKeys.size());
            std::size_t Cursor = 0;
            for(std::size_t i = 0; i < SortKeys.size(); ++i) {
                const std::uint64_t Key = SortKeys[i].mortonKey;
                while(Cursor < Splitters.size() && Splitters[Cursor] <= Key)
                    ++Cursor;
                ++Buffers.RecordCounts[Cursor];
            }
            VOLT::HostParallelFor("rich.gravity.fmm", SortKeys.size(), [&](std::size_t i) {
                const std::uint64_t Key = SortKeys[i].mortonKey;
                const std::uint32_t Idx = SortKeys[i].localIndex;
                CompactGravityOwnerParticle& Out = Buffers.CompactSend[i];
                Out.position[0] = positions[Idx].x;
                Out.position[1] = positions[Idx].y;
                Out.position[2] = positions[Idx].z;
                Out.mass = masses[Idx];
                Out.cellId = cellIds[Idx];
                const bool IsTarget =
                    targetMask != nullptr && (*targetMask)[Idx] != 0;
                Out.mortonKeyAndTarget = Key | (IsTarget ? kForwardTargetBit : 0ull);
                Out.originIndex = Idx;
                Out.reserved = 0;
            });
        };

        if(splittersMissing) {
            std::copy(currentDomain, currentDomain + 6, gravitySplitterDomain_);
            gravityImbalanceDebtSeconds_ = 0.0;
            gravityBaselinePending_ = true;
            gravityRedistributionSplitters_ = sampleGravitySplitters(
                SortKeys, rank_, size_, comm_, splitterVolumeWeight, keyLevel);
            ++gravitySplitterEpoch_;
            gravitySplitterSolve_ = solveCount_;
            resampledThisSolve = true;
            resampleReason = FmmSolveStats::gravityResampleMissing;
        }

        PackCompact(gravityRedistributionSplitters_);

        bool globalDebtTriggered = false;
        load = exchangeForwardCountsAndMeasureLoad<CompactGravityOwnerParticle>(
            Buffers.RecordCounts, SortKeys.size(), localDebtTriggered,
            rank_, size_, Buffers.SendCounts, Buffers.SendDisplacements,
            Buffers.ReceiveCounts, Buffers.ReceiveDisplacements,
            globalDebtTriggered, comm_,
            "DistributedFmmGravityCalculator gravity-owner exchange");
        loadBefore = load;
        if(resampledThisSolve)
            gravityOwnerImbalanceAtSample_ = std::max(1.0, imbalanceOf(load));

        const char* resampleReasonLabel = nullptr;
        if(!resampledThisSolve)
            DecideResample(load, globalDebtTriggered, resampleReasonLabel,
                           resampleReason);
        pendingSplitterResample_ = false;
        if(resampleReasonLabel != nullptr && !resampledThisSolve && size_ > 1) {
            std::copy(currentDomain, currentDomain + 6, gravitySplitterDomain_);
            gravityImbalanceDebtSeconds_ = 0.0;
            gravityBaselinePending_ = true;
            gravityRedistributionSplitters_ = sampleGravitySplitters(
                SortKeys, rank_, size_, comm_, splitterVolumeWeight, keyLevel);
            ++gravitySplitterEpoch_;
            ++gravityResampleCount_;
            gravitySplitterSolve_ = solveCount_;
            resampledThisSolve = true;
            PackCompact(gravityRedistributionSplitters_);
            bool ignoredDebt = false;
            load = exchangeForwardCountsAndMeasureLoad<CompactGravityOwnerParticle>(
                Buffers.RecordCounts, SortKeys.size(), false,
                rank_, size_, Buffers.SendCounts, Buffers.SendDisplacements,
                Buffers.ReceiveCounts, Buffers.ReceiveDisplacements,
                ignoredDebt, comm_,
                "DistributedFmmGravityCalculator gravity-owner exchange");
            gravityOwnerImbalanceAtSample_ = std::max(1.0, imbalanceOf(load));
            LogResample(resampleReasonLabel, loadBefore, load);
        } else if(resampledThisSolve) {
            LogInitialSample(load);
        }
        CheckOwnerLimit(load, loadBefore, resampledThisSolve);

        const Clock::time_point diagStart = Clock::now();
        if(balanceTrace && size_ > 1) {
            const std::vector<std::uint64_t> freshSplitters = resampledThisSolve ?
                gravityRedistributionSplitters_ :
                sampleGravitySplitters(SortKeys, rank_, size_, comm_,
                                       splitterVolumeWeight, keyLevel);
            std::vector<unsigned long long> diagHistogram(
                static_cast<std::size_t>(size_), 0ull);
            for(const ForwardSortKey& entry : SortKeys)
                ++diagHistogram[static_cast<std::size_t>(
                    std::upper_bound(freshSplitters.begin(), freshSplitters.end(),
                                     entry.mortonKey) -
                    freshSplitters.begin())];
            std::vector<unsigned long long> diagTotals(diagHistogram.size(), 0ull);
            MPI_Reduce(diagHistogram.data(), diagTotals.data(),
                       static_cast<int>(diagHistogram.size()),
                       MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm_);
            if(rank_ == 0) {
                diagFreshMin = *std::min_element(diagTotals.begin(),
                                                 diagTotals.end());
                diagFreshMax = *std::max_element(diagTotals.begin(),
                                                 diagTotals.end());
            }
        }
        diagSeconds = balanceTrace ? elapsed(diagStart) : 0.0;

        completeFlatForwardExchange<CompactGravityOwnerParticle>(
            Buffers.CompactSend.empty() ? nullptr : Buffers.CompactSend.data(),
            Buffers.CompactSend.size(), Buffers.SendCounts,
            Buffers.SendDisplacements, Buffers.ReceiveCounts,
            Buffers.ReceiveDisplacements, load.incoming,
            Buffers.CompactReceived, comm_,
            "DistributedFmmGravityCalculator gravity-owner exchange");

        MergeCompactForwardRuns(
            Buffers.CompactReceived, Buffers.ReceiveCounts,
            Buffers.ReceiveDisplacements, size_, localParticles);
    } else {
        HilbertCurve3D<Vector3D> hilbertCurve;
        localParticles.resize(positions.size());
        VOLT::HostParallelFor("rich.gravity.fmm", positions.size(), [&](std::size_t index)
        {
            GravityOwnerParticle& particle = localParticles[index];
            particle.position[0] = positions[index].x;
            particle.position[1] = positions[index].y;
            particle.position[2] = positions[index].z;
            particle.mass = masses[index];
            particle.cellId = cellIds[index];
            particle.originIndex = static_cast<std::uint64_t>(index);
            if(distributedOptions_.useHilbertGravityRedistribution)
            {
                const Vector3D unitPoint(
                    std::max(0.0, std::min(1.0,
                        (positions[index].x - domainLower.x) / domainExtent.x)),
                    std::max(0.0, std::min(1.0,
                        (positions[index].y - domainLower.y) / domainExtent.y)),
                    std::max(0.0, std::min(1.0,
                        (positions[index].z - domainLower.z) / domainExtent.z)));
                particle.mortonKey = hilbertCurve.Hilbert3D_xyz2d(
                    unitPoint, keyLevel);
            }
            else
            {
                particle.mortonKey = lattice.patchIdAtLevel(
                    positions[index], keyLevel);
            }
            particle.originRank = rank_;
            // The target flag travels with the particle to its gravity owner.
            particle.reserved = targetMask != nullptr &&
                (*targetMask)[index] != 0 ? 1 : 0;
        });
        std::sort(localParticles.begin(), localParticles.end(),
            [](const GravityOwnerParticle& first,
               const GravityOwnerParticle& second) {
                return std::tie(first.mortonKey, first.cellId,
                                first.originRank, first.originIndex) <
                       std::tie(second.mortonKey, second.cellId,
                                second.originRank, second.originIndex);
            });

        const auto PackFull = [&](const std::vector<std::uint64_t>& Splitters)
            -> const GravityOwnerParticle* {
            const bool Ordered = computeForwardDestinations(
                localParticles, Splitters, size_, Buffers.Destinations,
                Buffers.RecordCounts);
            return layoutForwardRecords(
                localParticles, Ordered, Buffers.Destinations,
                Buffers.RecordCounts, Buffers.Offsets, Buffers.Packed);
        };

        if(splittersMissing) {
            std::copy(currentDomain, currentDomain + 6, gravitySplitterDomain_);
            gravityImbalanceDebtSeconds_ = 0.0;
            gravityBaselinePending_ = true;
            gravityRedistributionSplitters_ = sampleGravitySplitters(
                localParticles, rank_, size_, comm_, splitterVolumeWeight,
                keyLevel);
            ++gravitySplitterEpoch_;
            gravitySplitterSolve_ = solveCount_;
            resampledThisSolve = true;
            resampleReason = FmmSolveStats::gravityResampleMissing;
        }

        const GravityOwnerParticle* FlatSend =
            PackFull(gravityRedistributionSplitters_);

        bool globalDebtTriggered = false;
        load = exchangeForwardCountsAndMeasureLoad<GravityOwnerParticle>(
            Buffers.RecordCounts, localParticles.size(), localDebtTriggered,
            rank_, size_, Buffers.SendCounts, Buffers.SendDisplacements,
            Buffers.ReceiveCounts, Buffers.ReceiveDisplacements,
            globalDebtTriggered, comm_,
            "DistributedFmmGravityCalculator gravity-owner exchange");
        loadBefore = load;
        if(resampledThisSolve)
            gravityOwnerImbalanceAtSample_ = std::max(1.0, imbalanceOf(load));

        const char* resampleReasonLabel = nullptr;
        if(!resampledThisSolve)
            DecideResample(load, globalDebtTriggered, resampleReasonLabel,
                           resampleReason);
        pendingSplitterResample_ = false;
        if(resampleReasonLabel != nullptr && !resampledThisSolve && size_ > 1) {
            std::copy(currentDomain, currentDomain + 6, gravitySplitterDomain_);
            gravityImbalanceDebtSeconds_ = 0.0;
            gravityBaselinePending_ = true;
            gravityRedistributionSplitters_ = sampleGravitySplitters(
                localParticles, rank_, size_, comm_, splitterVolumeWeight,
                keyLevel);
            ++gravitySplitterEpoch_;
            ++gravityResampleCount_;
            gravitySplitterSolve_ = solveCount_;
            resampledThisSolve = true;
            FlatSend = PackFull(gravityRedistributionSplitters_);
            bool ignoredDebt = false;
            load = exchangeForwardCountsAndMeasureLoad<GravityOwnerParticle>(
                Buffers.RecordCounts, localParticles.size(), false,
                rank_, size_, Buffers.SendCounts, Buffers.SendDisplacements,
                Buffers.ReceiveCounts, Buffers.ReceiveDisplacements,
                ignoredDebt, comm_,
                "DistributedFmmGravityCalculator gravity-owner exchange");
            gravityOwnerImbalanceAtSample_ = std::max(1.0, imbalanceOf(load));
            LogResample(resampleReasonLabel, loadBefore, load);
        } else if(resampledThisSolve) {
            LogInitialSample(load);
        }
        CheckOwnerLimit(load, loadBefore, resampledThisSolve);

        const Clock::time_point diagStart = Clock::now();
        if(balanceTrace && size_ > 1) {
            const std::vector<std::uint64_t> freshSplitters = resampledThisSolve ?
                gravityRedistributionSplitters_ :
                sampleGravitySplitters(localParticles, rank_, size_, comm_,
                                       splitterVolumeWeight, keyLevel);
            std::vector<unsigned long long> diagHistogram(
                static_cast<std::size_t>(size_), 0ull);
            for(const GravityOwnerParticle& particle : localParticles)
                ++diagHistogram[static_cast<std::size_t>(
                    std::upper_bound(freshSplitters.begin(), freshSplitters.end(),
                                     particle.mortonKey) -
                    freshSplitters.begin())];
            std::vector<unsigned long long> diagTotals(diagHistogram.size(), 0ull);
            MPI_Reduce(diagHistogram.data(), diagTotals.data(),
                       static_cast<int>(diagHistogram.size()),
                       MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, comm_);
            if(rank_ == 0) {
                diagFreshMin = *std::min_element(diagTotals.begin(),
                                                 diagTotals.end());
                diagFreshMax = *std::max_element(diagTotals.begin(),
                                                 diagTotals.end());
            }
        }
        // Keep the redistribution/total timers measuring the same work as before.
        diagSeconds = balanceTrace ? elapsed(diagStart) : 0.0;

        completeFlatForwardExchange<GravityOwnerParticle>(
            FlatSend, localParticles.size(), Buffers.SendCounts,
            Buffers.SendDisplacements, Buffers.ReceiveCounts,
            Buffers.ReceiveDisplacements, load.incoming, Buffers.Received, comm_,
            "DistributedFmmGravityCalculator gravity-owner exchange");
        localParticles.swap(Buffers.Received);
        std::sort(localParticles.begin(), localParticles.end(),
            [](const GravityOwnerParticle& first,
               const GravityOwnerParticle& second) {
                return std::tie(first.mortonKey, first.cellId,
                                first.originRank, first.originIndex) <
                       std::tie(second.mortonKey, second.cellId,
                                second.originRank, second.originIndex);
            });
    }

    // Order-independent fingerprint of the owned particle set (origin rank
    // and index), for comparing ownership between calculators.
    ownershipChecksum = 0;
    for(const GravityOwnerParticle& particle : localParticles)
        ownershipChecksum += MixOriginHash(particle.originRank, particle.originIndex);
    ownedPositions.resize(localParticles.size());
    ownedMasses.resize(localParticles.size());
    ownedCellIds.resize(localParticles.size());
    if(targetMask != nullptr)
        ownedTargets.resize(localParticles.size());
    else
        ownedTargets.clear();
    VOLT::HostParallelFor("rich.gravity.fmm", localParticles.size(), [&](std::size_t index)
    {
        const GravityOwnerParticle& particle = localParticles[index];
        ownedPositions[index] = Vector3D(
            particle.position[0], particle.position[1], particle.position[2]);
        ownedMasses[index] = particle.mass;
        ownedCellIds[index] = particle.cellId;
        if(targetMask != nullptr)
            ownedTargets[index] = particle.reserved != 0 ? 1u : 0u;
    });
    if(UseCompactForward && size_ > 0 &&
       static_cast<std::uint64_t>(size_) <= kDeltaRankMask &&
       Buffers.CompactSend.size() == positions.size()) {
        std::size_t Cursor = 0;
        const std::vector<std::uint64_t>& Splitters = gravityRedistributionSplitters_;
        for(std::size_t i = 0; i < Buffers.CompactSend.size(); ++i) {
            const std::uint64_t Key = Buffers.CompactSend[i].mortonKeyAndTarget & kForwardKeyMask;
            while(Cursor < Splitters.size() && Splitters[Cursor] <= Key)
                ++Cursor;
            Buffers.CompactSend[i].reserved = static_cast<std::uint32_t>(Cursor);
        }
        Buffers.CachedSplitterEpoch = gravitySplitterEpoch_;
        std::copy(currentDomain, currentDomain + 6, Buffers.CachedDomain);
        Buffers.CachedKeyLevel = keyLevel;
        Buffers.CachedUseHilbert = distributedOptions_.useHilbertGravityRedistribution;
        Buffers.CachedInputCount = positions.size();
        Buffers.CachedLoad = load;
        Buffers.CachedOwnershipChecksum = ownershipChecksum;
        Buffers.CachedValid = true;
    }
    }
    const double beforeSolveRedistributionSeconds = elapsed(
        redistributionStart) - diagSeconds;
    std::vector<Vector3D> ownedAcceleration;
    std::vector<double> ownedPotential;
    // resampledThisSolve derives from collective decisions, so every rank
    // rebuilds together.
    forceFreshLocalTree_ = resampledThisSolve;
    solveOwned(ownedPositions, ownedMasses, ownedCellIds,
               domainLower, domainUpper, ownedAcceleration,
               positiveKernelPotential == nullptr ? nullptr : &ownedPotential,
               targetMask == nullptr ? nullptr : &ownedTargets);
    forceFreshLocalTree_ = false;
    // solveOwned starts from fresh stats, so the redistribution figures are
    // recorded after it.
    stats_.gravitySplittersResampled = resampledThisSolve;
    stats_.gravityParticleTotal = load.total;
    stats_.gravityOwnerMaxCount = load.maxCount;
    stats_.gravityOwnerMaxCountBeforeResample = loadBefore.maxCount;
    stats_.gravityOwnerMeanCount = load.mean;
    stats_.gravitySplitterEpoch = gravitySplitterEpoch_;
    if(balanceTrace)
    {
        stats_.diagInputParticleCount = positions.size();
        stats_.diagSplitterSolve = gravitySplitterSolve_;
        stats_.diagFreshOwnedCountMin = diagFreshMin;
        stats_.diagFreshOwnedCountMax = diagFreshMax;
    }

    // Straggler cost of this solve: the slowest rank's compute time above the
    // mean (every rank waits for it in the LET exchange), and the measured cost
    // of a process-topology rebuild when this solve paid one.  Only warm
    // solves (no LET topology rebuild) measure steady imbalance: a rebuild
    // solve's local traversal also pays plan construction and operator-cache
    // population.  The first warm solve after a sampling sets the baseline
    // (the straggler time a fresh split leaves); later warm solves accumulate
    // the excess above it as debt that a re-sampling can repay.
    // processTopologyRebuilt and letTopologyRebuilt derive from Allreduced
    // topology terms, so every rank updates this state identically.
    {
        const double busy = stats_.upwardSeconds +
            stats_.localTraversalSeconds + stats_.letM2LSeconds +
            stats_.letM2PSeconds + stats_.letP2PSeconds +
            stats_.downwardSeconds;
        // A mask that selects every particle on every rank (an all-active
        // individual event) leaves the busy time to the source ownership, as
        // an unmasked solve does: third entry 1 if some rank's mask is partial.
        const bool localPartialMask = targetMask != nullptr &&
            std::any_of(targetMask->begin(), targetMask->end(),
                        [](unsigned char target) { return target == 0; });
        const double localMaxima[3] = {busy, stats_.topologyRebuildSeconds,
                                       localPartialMask ? 1.0 : 0.0};
        double globalMaxima[3] = {0.0, 0.0, 0.0};
        double busySum = 0.0;
        MPI_Allreduce(localMaxima, globalMaxima, 3, MPI_DOUBLE, MPI_MAX, comm_);
        MPI_Allreduce(&busy, &busySum, 1, MPI_DOUBLE, MPI_SUM, comm_);
        if(stats_.processTopologyRebuilt)
            gravityRebuildCostSeconds_ = globalMaxima[1];
        const double excess = std::max(0.0,
            globalMaxima[0] - busySum / static_cast<double>(size_));
        // A pruned solve's busy time follows its targets, not the source
        // ownership the splitters balance, so it neither sets the baseline
        // nor adds debt (targetMask is agreed on every rank).  A full mask
        // does both (without it, individual stepping never re-samples: the
        // TDE's gravity owner grew from 36k to 103k particles, mean 36k, and
        // the full-solve straggler excess from 0.05 to 0.7 s over 0.64 time
        // units, job 10232755).
        const bool fullTargets = targetMask == nullptr || globalMaxima[2] == 0.0;
        if(!stats_.letTopologyRebuilt && fullTargets)
        {
            if(gravityBaselinePending_)
            {
                gravityBaselineExcessSeconds_ = excess;
                gravityBaselinePending_ = false;
            }
            else
                gravityImbalanceDebtSeconds_ += std::max(0.0,
                    excess - gravityBaselineExcessSeconds_);
        }
        stats_.gravityResampleEnabled = resplitEnabled;
        stats_.gravityResampleReason = resampleReason;
        stats_.gravityResampleCount = gravityResampleCount_;
        stats_.gravityStragglerExcessSeconds = excess;
        stats_.gravityStragglerBaselineSeconds = gravityBaselineExcessSeconds_;
        stats_.gravityStragglerBaselinePending = gravityBaselinePending_;
        stats_.gravityStragglerDebtSeconds = gravityImbalanceDebtSeconds_;
        stats_.gravityResampleThresholdSeconds = gravityRebuildCostSeconds_;
        stats_.gravityOwnershipChecksum = ownershipChecksum;
    }

    const Clock::time_point returnStart = Clock::now();
    // A masked solve returns only its targets: the caller reads only the
    // target slots (FastMultipoleAcceleration3D::EvaluateIndividualTargets),
    // and every other slot is left at the zero assigned below.  The target
    // flag travelled with each particle (reserved).  targetMask is agreed on
    // every rank and the exchange below is the same collective sequence with
    // or without it; only the record counts shrink.
    const bool SparseReturn = targetMask != nullptr;
    const auto OmitReturnParticle = [&](std::size_t Index) {
        return SparseReturn && localParticles[Index].reserved == 0 &&
            IsPositiveZero(ownedAcceleration[Index].x) &&
            IsPositiveZero(ownedAcceleration[Index].y) &&
            IsPositiveZero(ownedAcceleration[Index].z) &&
            (positiveKernelPotential == nullptr ||
             IsPositiveZero(ownedPotential[Index]));
    };
    if(!ReturnBuffers_)
        ReturnBuffers_.reset(new ReturnBuffers());
    ReturnBuffers& RetBuf = *ReturnBuffers_;
    RetBuf.RecordCounts.assign(static_cast<std::size_t>(size_), 0);
    std::size_t TotalSendCount = 0;
    for(std::size_t Index = 0; Index < localParticles.size(); ++Index) {
        if(OmitReturnParticle(Index))
            continue;
        const int OriginRank = localParticles[Index].originRank;
        if(OriginRank < 0 || OriginRank >= size_)
            throw UniversalError(
                "DistributedFmmGravityCalculator: invalid origin rank in gravity-result exchange");
        ++RetBuf.RecordCounts[static_cast<std::size_t>(OriginRank)];
        ++TotalSendCount;
    }
    RetBuf.Offsets.assign(static_cast<std::size_t>(size_), 0);
    std::size_t RunningOffset = 0;
    for(int Peer = 0; Peer < size_; ++Peer) {
        RetBuf.Offsets[static_cast<std::size_t>(Peer)] = RunningOffset;
        RunningOffset += RetBuf.RecordCounts[static_cast<std::size_t>(Peer)];
    }
    const bool UseCompactRecord =
        positiveKernelPotential == nullptr && currentSolveCompactReturnEligible_;
    std::size_t ReturnedCount = 0;
    acceleration.assign(positions.size(), Vector3D());
    if(positiveKernelPotential != nullptr)
        positiveKernelPotential->assign(positions.size(), 0.0);
    RetBuf.Filled.assign(positions.size(), 0);
    if(UseCompactRecord) {
        RetBuf.CompactSend.resize(TotalSendCount);
        for(std::size_t Index = 0; Index < localParticles.size(); ++Index) {
            if(OmitReturnParticle(Index))
                continue;
            const GravityOwnerParticle& Particle = localParticles[Index];
            if(Particle.originIndex > static_cast<std::uint64_t>(
                   std::numeric_limits<std::uint32_t>::max()))
                throw UniversalError(
                    "DistributedFmmGravityCalculator: compact return origin index overflow");
            CompactGravityOwnerResult& Slot =
                RetBuf.CompactSend[RetBuf.Offsets[
                    static_cast<std::size_t>(Particle.originRank)]++];
            Slot.acceleration[0] = ownedAcceleration[Index].x;
            Slot.acceleration[1] = ownedAcceleration[Index].y;
            Slot.acceleration[2] = ownedAcceleration[Index].z;
            Slot.originIndex = static_cast<std::uint32_t>(Particle.originIndex);
            Slot.reserved = 0;
        }
        exchangeFlatRecordsByRank(
            RetBuf.CompactSend.empty() ? nullptr : RetBuf.CompactSend.data(),
            RetBuf.RecordCounts, RetBuf.CompactReceived,
            RetBuf.SendCounts, RetBuf.SendDisplacements,
            RetBuf.ReceiveCounts, RetBuf.ReceiveDisplacements,
            comm_, "DistributedFmmGravityCalculator gravity-result exchange");
        for(const CompactGravityOwnerResult& Result : RetBuf.CompactReceived) {
            const std::size_t Index = static_cast<std::size_t>(Result.originIndex);
            if(Index >= positions.size() || RetBuf.Filled[Index] != 0)
                throw UniversalError(
                    "DistributedFmmGravityCalculator: invalid returned gravity result");
            acceleration[Index] = Vector3D(
                Result.acceleration[0], Result.acceleration[1],
                Result.acceleration[2]);
            RetBuf.Filled[Index] = 1;
        }
        ReturnedCount = RetBuf.CompactReceived.size();
    } else {
        RetBuf.FullSend.resize(TotalSendCount);
        for(std::size_t Index = 0; Index < localParticles.size(); ++Index) {
            if(OmitReturnParticle(Index))
                continue;
            const GravityOwnerParticle& Particle = localParticles[Index];
            GravityOwnerResult& Slot =
                RetBuf.FullSend[RetBuf.Offsets[
                    static_cast<std::size_t>(Particle.originRank)]++];
            Slot.acceleration[0] = ownedAcceleration[Index].x;
            Slot.acceleration[1] = ownedAcceleration[Index].y;
            Slot.acceleration[2] = ownedAcceleration[Index].z;
            Slot.potential = positiveKernelPotential == nullptr ? 0.0 :
                ownedPotential[Index];
            Slot.originIndex = Particle.originIndex;
            Slot.originRank = Particle.originRank;
            Slot.reserved = 0;
        }
        exchangeFlatRecordsByRank(
            RetBuf.FullSend.empty() ? nullptr : RetBuf.FullSend.data(),
            RetBuf.RecordCounts, RetBuf.FullReceived,
            RetBuf.SendCounts, RetBuf.SendDisplacements,
            RetBuf.ReceiveCounts, RetBuf.ReceiveDisplacements,
            comm_, "DistributedFmmGravityCalculator gravity-result exchange");
        for(const GravityOwnerResult& Result : RetBuf.FullReceived) {
            if(Result.originRank != rank_ ||
               Result.originIndex >= positions.size() ||
               RetBuf.Filled[static_cast<std::size_t>(Result.originIndex)] != 0)
                throw UniversalError(
                    "DistributedFmmGravityCalculator: invalid returned gravity result");
            const std::size_t Index = static_cast<std::size_t>(Result.originIndex);
            acceleration[Index] = Vector3D(
                Result.acceleration[0], Result.acceleration[1],
                Result.acceleration[2]);
            if(positiveKernelPotential != nullptr)
                (*positiveKernelPotential)[Index] = Result.potential;
            RetBuf.Filled[Index] = 1;
        }
        ReturnedCount = RetBuf.FullReceived.size();
    }
    bool MissingResult = false;
    for(std::size_t Index = 0; Index < RetBuf.Filled.size() && !MissingResult; ++Index)
        MissingResult = RetBuf.Filled[Index] == 0 && (!SparseReturn || (*targetMask)[Index] != 0);
    if(MissingResult)
        throw UniversalError(
            "DistributedFmmGravityCalculator: missing returned gravity result");
    const double ReturnSeconds = elapsed(returnStart);
    stats_.gravityRedistributionForwardSeconds = beforeSolveRedistributionSeconds;
    stats_.gravityRedistributionReturnSeconds = ReturnSeconds;
    stats_.gravityReturnedResultCount = static_cast<std::uint64_t>(ReturnedCount);
    stats_.gravityRedistributionSeconds =
        beforeSolveRedistributionSeconds + ReturnSeconds;
    stats_.totalSeconds = elapsed(fullStart) - diagSeconds -
        stats_.diagSeconds;
    stats_.diagSeconds += diagSeconds;
}

void DistributedFmmGravityCalculator::solve(
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const Vector3D& domainLower,
    const Vector3D& domainUpper,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    const std::vector<unsigned char>* targetMask)
{
    bool localInputsValid = true;
    std::string localInputError;
    try
    {
        validateInputs(positions, masses, cellIds, domainLower, domainUpper,
                       positiveKernelPotential);
        if(targetMask != nullptr && targetMask->size() != positions.size())
            throw UniversalError(
                "DistributedFmmGravityCalculator::solve: target mask size differs from the particle count");
    }
    catch(const UniversalError& error)
    {
        localInputsValid = false;
        localInputError = error.getErrorMessage();
    }
    const double localDomain[6] = {
        domainLower.x, domainLower.y, domainLower.z,
        domainUpper.x, domainUpper.y, domainUpper.z};

    // One MIN reduction performs the old validity AND, domain MIN, and domain
    // MAX (encoded as MIN of the negated values). Invalid ranks contribute
    // zero domain values, which are ignored because validity is checked first.
    // Entries 13 and 14 agree whether every rank passed a target mask; entry
    // 15 agrees whether every rank targets all local particles; entry 16
    // agrees whether every rank's particle index fits in uint32_t.
    const bool LocalFullTargets = targetMask == nullptr ||
        std::all_of(targetMask->begin(), targetMask->end(),
                    [](unsigned char Flag) { return Flag != 0; });
    const bool LocalCompactReturnEligible =
        positions.size() <= static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max());
    double localValidation[17] = {};
    localValidation[0] = localInputsValid ? 1.0 : 0.0;
    for(int i = 0; i < 6; ++i)
    {
        const double value = localInputsValid ? localDomain[i] : 0.0;
        localValidation[1 + i] = value;
        localValidation[7 + i] = -value;
    }
    localValidation[13] = targetMask != nullptr ? 1.0 : 0.0;
    localValidation[14] = -localValidation[13];
    localValidation[15] = LocalFullTargets ? 1.0 : 0.0;
    localValidation[16] = LocalCompactReturnEligible ? 1.0 : 0.0;
    double globalValidation[17] = {};
    MPI_Allreduce(localValidation, globalValidation, 17, MPI_DOUBLE, MPI_MIN,
                  comm_);
    if(globalValidation[0] != 1.0)
    {
        if(!localInputsValid)
            throw UniversalError(localInputError.empty() ?
                "DistributedFmmGravityCalculator::solve input validation" :
                localInputError);
        throw UniversalError(
            "DistributedFmmGravityCalculator::solve input validation failed on another MPI rank");
    }
    bool commonDomain = true;
    for(int i = 0; i < 6; ++i)
        commonDomain = commonDomain &&
            globalValidation[1 + i] == -globalValidation[7 + i];
    if(!commonDomain)
        throw UniversalError(
            "DistributedFmmGravityCalculator::solve: domain bounds differ across MPI ranks");
    if(globalValidation[13] != -globalValidation[14])
        throw UniversalError(
            "DistributedFmmGravityCalculator::solve: target mask given on some MPI ranks only");

    currentSolveFullTargets_ = globalValidation[15] == 1.0;
    currentSolveCompactReturnEligible_ = globalValidation[16] == 1.0;
    ++solveCount_;
    if(currentSolveFullTargets_)
        ++allActiveSolveCount_;

    // The reduced domain is bit-identical on every rank, so comparing it with
    // the previous solve's is a rank-uniform decision without a collective.
    // A resize (UpdateBox) moves every redistribution key, so the splitters
    // are marked stale; solveRedistributed measures the stale partition before
    // replacing them. When the global dyadic lattice also changes, retained
    // local roots would stay on the old lattice while rebuilt ones snap to the
    // new lattice and the LET plan rejects that mix, so every rank rebuilds its
    // root.
    const std::uint64_t currentLatticeId =
        FmmRootGeometry::fromDomain(domainLower, domainUpper, true).latticeId;
    bool domainChanged = false;
    for(int i = 0; i < 6; ++i)
        domainChanged = domainChanged ||
            globalValidation[1 + i] != lastSolveDomain_[i];
    domainChanged = domainChanged && domainInitialized_;
    const bool latticeChanged = domainChanged &&
        currentLatticeId != lastSolveLatticeId_;
    if(domainChanged)
    {
        if(distributedOptions_.spatiallyRedistributeForGravity)
            pendingSplitterResample_ = true;
        if(latticeChanged)
            rootInitialized_ = false;
    }
    std::copy(globalValidation + 1, globalValidation + 7, lastSolveDomain_);
    lastSolveLatticeId_ = currentLatticeId;
    domainInitialized_ = true;

    // A solve given a target mask (the individual-timestep caller) skips
    // every interaction and leaf evaluation whose target subtree holds no
    // target, and masks out non-target particles within active leaves. A solve
    // without a mask (global stepping) evaluates all particles. The direct-sum
    // error sample reads accelerations of arbitrary particles, so its solves
    // are never pruned; the patch-forest solver has no pruning.
    const std::uint64_t firstSample = distributedOptions_.directErrorSampleSolve;
    const std::uint64_t samplePeriod =
        distributedOptions_.directErrorSamplePeriod;
    const bool configuredDirectSampleSolve =
        distributedOptions_.directErrorSampleCount != 0 &&
        (solveCount_ == firstSample ||
         (samplePeriod != 0 && solveCount_ > firstSample &&
          (solveCount_ - firstSample) % samplePeriod == 0));
    const bool directSampleSolve = runtime_.directErrorSamples != 0 ?
        solveCount_ % runtime_.directErrorEvery == 0 :
        configuredDirectSampleSolve;
    const std::vector<unsigned char>* const pruneMask =
        targetMask != nullptr && !directSampleSolve &&
        !distributedOptions_.enablePatchForest ? targetMask : nullptr;
    if(distributedOptions_.spatiallyRedistributeForGravity)
        solveRedistributed(positions, masses, cellIds, domainLower,
                           domainUpper, acceleration,
                           positiveKernelPotential, pruneMask);
    else
        solveOwned(positions, masses, cellIds, domainLower, domainUpper,
                   acceleration, positiveKernelPotential, pruneMask);
    stats_.gravityDomainChanged = domainChanged;

    // RICH_FMM_DIRECT_ERROR_SAMPLES=n with RICH_FMM_DIRECT_ERROR_EVERY=k
    // (read and validated at construction) samples n targets against a
    // distributed direct sum on every k-th solve (an accuracy diagnostic; it
    // replaces the configured single solve).
    if(runtime_.directErrorSamples != 0)
    {
        if(solveCount_ % runtime_.directErrorEvery == 0)
        {
            std::size_t const configured =
                distributedOptions_.directErrorSampleCount;
            distributedOptions_.directErrorSampleCount =
                static_cast<std::size_t>(runtime_.directErrorSamples);
            sampleDirectAccelerationError(positions, masses, acceleration);
            distributedOptions_.directErrorSampleCount = configured;
        }
    }
    else if(configuredDirectSampleSolve)
        sampleDirectAccelerationError(positions, masses, acceleration);
}

void DistributedFmmGravityCalculator::sampleDirectAccelerationError(
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<Vector3D>& acceleration)
{
    const Clock::time_point sampleStart = Clock::now();
    const unsigned long long localCount =
        static_cast<unsigned long long>(positions.size());
    unsigned long long globalCount = 0;
    unsigned long long globalOffset = 0;
    MPI_Allreduce(&localCount, &globalCount, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, comm_);
    MPI_Exscan(&localCount, &globalOffset, 1, MPI_UNSIGNED_LONG_LONG,
               MPI_SUM, comm_);
    if(rank_ == 0)
        globalOffset = 0;

    const std::size_t sampleCount = static_cast<std::size_t>(std::min(
        static_cast<unsigned long long>(
            distributedOptions_.directErrorSampleCount), globalCount));
    if(sampleCount == 0)
        return;

    // One sample per equal-population stratum prevents duplicates while the
    // fixed SplitMix64 seed keeps production comparisons reproducible.
    const std::uint64_t sampleSeed = UINT64_C(0x6a09e667f3bcc909);
    const auto splitMix64 = [](std::uint64_t value) {
        value += UINT64_C(0x9e3779b97f4a7c15);
        value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
        return value ^ (value >> 31);
    };
    std::vector<unsigned long long> targetIndices(sampleCount, 0);
    std::vector<double> targetPositions(3 * sampleCount, 0.0);
    std::vector<double> targetAccelerations(3 * sampleCount, 0.0);
    std::vector<int> targetOwnerCounts(sampleCount, 0);
    for(std::size_t sample = 0; sample < sampleCount; ++sample)
    {
        const unsigned long long begin =
            (static_cast<unsigned long long>(sample) * globalCount) /
            static_cast<unsigned long long>(sampleCount);
        const unsigned long long end =
            (static_cast<unsigned long long>(sample + 1) * globalCount) /
            static_cast<unsigned long long>(sampleCount);
        const unsigned long long width = end - begin;
        const unsigned long long globalIndex = begin +
            splitMix64(sampleSeed + static_cast<std::uint64_t>(sample)) % width;
        targetIndices[sample] = globalIndex;
        if(globalIndex >= globalOffset &&
           globalIndex - globalOffset < localCount)
        {
            const std::size_t localIndex = static_cast<std::size_t>(
                globalIndex - globalOffset);
            targetPositions[3 * sample] = positions[localIndex].x;
            targetPositions[3 * sample + 1] = positions[localIndex].y;
            targetPositions[3 * sample + 2] = positions[localIndex].z;
            targetAccelerations[3 * sample] = acceleration[localIndex].x;
            targetAccelerations[3 * sample + 1] = acceleration[localIndex].y;
            targetAccelerations[3 * sample + 2] = acceleration[localIndex].z;
            targetOwnerCounts[sample] = 1;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, targetPositions.data(),
                  static_cast<int>(targetPositions.size()), MPI_DOUBLE,
                  MPI_SUM, comm_);
    MPI_Allreduce(MPI_IN_PLACE, targetAccelerations.data(),
                  static_cast<int>(targetAccelerations.size()), MPI_DOUBLE,
                  MPI_SUM, comm_);
    MPI_Allreduce(MPI_IN_PLACE, targetOwnerCounts.data(),
                  static_cast<int>(targetOwnerCounts.size()), MPI_INT,
                  MPI_SUM, comm_);
    if(std::find_if(targetOwnerCounts.begin(), targetOwnerCounts.end(),
           [](int count) { return count != 1; }) != targetOwnerCounts.end())
        throw UniversalError(
            "DistributedFmmGravityCalculator: sampled target owner mismatch");

    // Compute distances in double (matching the FMM kernels), but use long
    // double accumulators to make summation roundoff negligible compared with
    // the approximation error under test.
    std::vector<long double> direct(3 * sampleCount, 0.0L);
    for(std::size_t sample = 0; sample < sampleCount; ++sample)
    {
        const double targetX = targetPositions[3 * sample];
        const double targetY = targetPositions[3 * sample + 1];
        const double targetZ = targetPositions[3 * sample + 2];
        for(std::size_t source = 0; source < positions.size(); ++source)
        {
            if(targetIndices[sample] ==
               globalOffset + static_cast<unsigned long long>(source))
                continue;
            const double dx = targetX - positions[source].x;
            const double dy = targetY - positions[source].y;
            const double dz = targetZ - positions[source].z;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if(!(r2 > 0.0) || !std::isfinite(r2))
                throw UniversalError(
                    "DistributedFmmGravityCalculator: singular sampled direct pair");
            const double invR = 1.0 / std::sqrt(r2);
            const double factor = masses[source] * invR * invR * invR;
            direct[3 * sample] -=
                static_cast<long double>(factor * dx);
            direct[3 * sample + 1] -=
                static_cast<long double>(factor * dy);
            direct[3 * sample + 2] -=
                static_cast<long double>(factor * dz);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, direct.data(),
                  static_cast<int>(direct.size()), MPI_LONG_DOUBLE,
                  MPI_SUM, comm_);

    std::vector<double> relativeErrors;
    relativeErrors.reserve(sampleCount);
    double relativeSum = 0.0;
    double relativeSquareSum = 0.0;
    double absoluteSum = 0.0;
    double maximumRelative = 0.0;
    for(std::size_t sample = 0; sample < sampleCount; ++sample)
    {
        const long double dx =
            static_cast<long double>(targetAccelerations[3 * sample]) -
            direct[3 * sample];
        const long double dy =
            static_cast<long double>(targetAccelerations[3 * sample + 1]) -
            direct[3 * sample + 1];
        const long double dz =
            static_cast<long double>(targetAccelerations[3 * sample + 2]) -
            direct[3 * sample + 2];
        const long double absolute = std::sqrt(dx * dx + dy * dy + dz * dz);
        const long double reference = std::sqrt(
            direct[3 * sample] * direct[3 * sample] +
            direct[3 * sample + 1] * direct[3 * sample + 1] +
            direct[3 * sample + 2] * direct[3 * sample + 2]);
        const double relative = static_cast<double>(reference > 0.0L ?
            absolute / reference : absolute);
        relativeErrors.push_back(relative);
        relativeSum += relative;
        relativeSquareSum += relative * relative;
        absoluteSum += static_cast<double>(absolute);
        maximumRelative = std::max(maximumRelative, relative);
    }
    std::sort(relativeErrors.begin(), relativeErrors.end());
    const auto percentile = [&relativeErrors](double fraction) {
        const std::size_t index = static_cast<std::size_t>(std::ceil(
            fraction * static_cast<double>(relativeErrors.size()))) - 1;
        return relativeErrors[std::min(index, relativeErrors.size() - 1)];
    };
    stats_.directErrorSampleCount = sampleCount;
    stats_.directErrorMeanRelativeAcceleration =
        relativeSum / static_cast<double>(sampleCount);
    stats_.directErrorRmsRelativeAcceleration = std::sqrt(
        relativeSquareSum / static_cast<double>(sampleCount));
    stats_.directErrorMaxRelativeAcceleration = maximumRelative;
    stats_.directErrorMedianRelativeAcceleration = percentile(0.50);
    stats_.directErrorP90RelativeAcceleration = percentile(0.90);
    stats_.directErrorP99RelativeAcceleration = percentile(0.99);
    stats_.directErrorMeanAbsoluteAcceleration =
        absoluteSum / static_cast<double>(sampleCount);
    stats_.directErrorSampleSeconds = elapsed(sampleStart);
    if(rank_ == 0)
    {
        std::printf(
            "fmm_tde_sample_error solve=%llu samples=%zu seed=%llu "
            "expansion_order=%d theta=%.17g leaf_capacity=%zu "
            "mean_relative_acceleration_error=%.17g "
            "rms_relative_acceleration_error=%.17g "
            "median_relative_acceleration_error=%.17g "
            "p90_relative_acceleration_error=%.17g "
            "p99_relative_acceleration_error=%.17g "
            "max_relative_acceleration_error=%.17g "
            "mean_absolute_acceleration_error=%.17g "
            "sample_seconds=%.17g\n",
            static_cast<unsigned long long>(solveCount_), sampleCount,
            static_cast<unsigned long long>(sampleSeed),
            options_.expansionOrder, options_.thetaCritical,
            options_.leafCapacity,
            stats_.directErrorMeanRelativeAcceleration,
            stats_.directErrorRmsRelativeAcceleration,
            stats_.directErrorMedianRelativeAcceleration,
            stats_.directErrorP90RelativeAcceleration,
            stats_.directErrorP99RelativeAcceleration,
            stats_.directErrorMaxRelativeAcceleration,
            stats_.directErrorMeanAbsoluteAcceleration,
            stats_.directErrorSampleSeconds);
        std::fflush(stdout);
    }
}

void DistributedFmmGravityCalculator::solveOwned(
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const Vector3D& domainLower,
    const Vector3D& domainUpper,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    const std::vector<unsigned char>* targetMask)
{

    if(distributedOptions_.enablePatchForest)
    {
        if(!patchSolver_)
        {
            patchSolver_.reset(new FmmPatchDistributedSolver(
                options_, distributedOptions_, comm_));
        }
        patchSolver_->solve(positions, masses, cellIds, domainLower,
                            domainUpper, acceleration,
                            positiveKernelPotential, stats_);
        return;
    }

    const Clock::time_point totalStart = Clock::now();
    const bool balanceTrace = runtime_.balanceTrace;
    stats_ = FmmSolveStats();
    stats_.particleCount = positions.size();
    stats_.mpiRankCount = static_cast<std::size_t>(size_);
    stats_.operatorCacheBytesAtSolveStart = operatorCache_.bytesOwned();
    stats_.operatorCacheEntriesAtSolveStart = operatorCache_.entries();

    const Clock::time_point buildStart = Clock::now();
    // Same on every rank: the window, solve count and clock are collective.
    const bool WindowOpen = structuralWindowOpen();
    const LocalTopologyChange localChange =
        prepareLocalTree(positions, domainLower, domainUpper);
    const bool occupancyRequiresRebuild =
        localChange.leafOccupancyChanged &&
        (!distributedOptions_.reuseInteractionPlansAcrossLeafCountChanges ||
         (distributedOptions_.maxLetWaveBytes > 0 &&
          !distributedOptions_.reuseBoundedLetWavesAcrossLeafCountChanges));
    // After a gravity-owner re-sampling every plan is rebuilt: the owned
    // particles changed, so retained planning radii (multipole admissibility)
    // are no longer valid even where a root cube or leaf structure repeats.
    const bool localTreeTopologyChanged =
        localChange.rootGeometryChanged || localChange.leafTopologyChanged ||
        occupancyRequiresRebuild || forceFreshLocalTree_;
    stats_.localRootGeometryChanged = localChange.rootGeometryChanged;
    stats_.localLeafTopologyChanged = localChange.leafTopologyChanged;
    stats_.localLeafOccupancyChanged = localChange.leafOccupancyChanged;
    stats_.localCountOnlyLeafChange = localChange.countOnlyLeafChange;
    stats_.operatorCacheBudgetBytes = options_.maxOperatorCacheBytes;
    FmmPasses::updateTreeStats(localTree_, stats_);
    stats_.buildSeconds = elapsed(buildStart);

    // Pruned solve: flag the tree nodes with a target below them.
    const std::vector<unsigned char>* nodeTargets = nullptr;
    if(targetMask != nullptr)
    {
        const Clock::time_point maskStart = Clock::now();
        if(targetMask->size() != positions.size())
            throw UniversalError(
                "DistributedFmmGravityCalculator::solve: target mask does not match the owned particles");
        stats_.targetPruneActive = true;
        stats_.targetParticleCount = static_cast<std::uint64_t>(
            std::count_if(targetMask->begin(), targetMask->end(),
                          [](unsigned char flag) { return flag != 0; }));
        if(localTree_.nodes().empty())
            nodeTargetMask_.clear();
        else
            stats_.targetNodeCount = FmmPasses::markTargetNodes(
                localTree_, *targetMask, nodeTargetMask_);
        nodeTargets = &nodeTargetMask_;
        stats_.targetMaskSeconds = elapsed(maskStart);
    }
    const std::vector<unsigned char>* const ParticleTargets = targetMask;
    // The LET plan holds the masks only for this solve's executions.
    struct LetTargetMaskScope
    {
        FmmLetPlan& plan;
        LetTargetMaskScope(FmmLetPlan& letPlan,
                           const std::vector<unsigned char>* mask,
                           const std::vector<unsigned char>* particleMask):
            plan(letPlan)
        {
            plan.setTargetNodeMask(mask);
            plan.setParticleTargetMask(particleMask);
        }
        ~LetTargetMaskScope()
        {
            plan.setTargetNodeMask(nullptr);
            plan.setParticleTargetMask(nullptr);
        }
    };

    acceleration.assign(positions.size(), Vector3D());
    if(positiveKernelPotential != nullptr)
        positiveKernelPotential->assign(positions.size(), 0.0);

    const FmmTaylorExpansion layout(options_.expansionOrder);
    if(!localTree_.nodes().empty())
    {
        FmmPasses::allocate(localTree_, layout, localMultipoles_, localLocals_);
        const Clock::time_point upwardStart = Clock::now();
        FmmPasses::upward(localTree_, positions, masses, layout, localMultipoles_);
        stats_.upwardSeconds = elapsed(upwardStart);
    }
    else
    {
        localMultipoles_.clear();
        localLocals_.clear();
    }

    long double localMassExtended = 0.0L;
    long double localAbsoluteMassExtended = 0.0L;
    for(double mass : masses)
    {
        localMassExtended += static_cast<long double>(mass);
        localAbsoluteMassExtended += std::abs(static_cast<long double>(mass));
    }

    const double localMassTerms[2] = {
        static_cast<double>(localMassExtended),
        static_cast<double>(localAbsoluteMassExtended)};
    double globalMassTerms[2] = {0.0, 0.0};
    MPI_Allreduce(localMassTerms, globalMassTerms, 2, MPI_DOUBLE, MPI_SUM, comm_);

    // On-demand micro-LET safety cap per rank: if a few deferred empty leaves
    // receive particles on a warm solve, satisfy them via a sparse micro-LET
    // instead of triggering a full 960-rank LET topology rebuild. If any rank
    // exceeds these caps, has an invalid deferred index, disables leaf M2P
    // (where a coarse deferred leaf would descend dense remote cores to P2P),
    // or configures a tight wave/remote budget (< 16 MiB / < 32 MiB), fall
    // back cleanly to multi-wave rebuildTopology().
    constexpr std::size_t kMicroLetMaxDeferredLeavesPerRank = 32;
    constexpr std::size_t kMicroLetMaxDeferredParticlesPerRank = 256;
    constexpr std::size_t kMicroLetMinWaveBudgetBytes =
        static_cast<std::size_t>(16) * 1024 * 1024;
    std::vector<std::uint32_t> localDeferredNodes;
    std::size_t localDeferredParticles = 0;
    bool localDeferredInvalid = false;
    if(!localChange.rootGeometryChanged && !localChange.leafTopologyChanged &&
       !forceFreshLocalTree_)
    {
        letPlan_.collectOccupiedDeferredTargets(
            localTree_, nodeTargets, localDeferredNodes,
            localDeferredParticles, localDeferredInvalid);
    }
    const bool microLetDisabledByOptions =
        !distributedOptions_.enableLeafM2P ||
        distributedOptions_.maxRemoteBytes < 2 * kMicroLetMinWaveBudgetBytes ||
        (distributedOptions_.maxLetWaveBytes > 0 &&
         distributedOptions_.maxLetWaveBytes < kMicroLetMinWaveBudgetBytes);
    const bool localDeferredOverflow =
        localDeferredInvalid ||
        (!localDeferredNodes.empty() && microLetDisabledByOptions) ||
        localDeferredNodes.size() > kMicroLetMaxDeferredLeavesPerRank ||
        localDeferredParticles > kMicroLetMaxDeferredParticlesPerRank;
    const bool localHasMicroDeferred =
        !localDeferredOverflow && !localDeferredNodes.empty();
    const unsigned long long localTopologyTerms[11] = {
        static_cast<unsigned long long>(positions.size()),
        localChange.rootGeometryChanged ? 1ull : 0ull,
        localChange.leafTopologyChanged ? 1ull : 0ull,
        localChange.leafOccupancyChanged ? 1ull : 0ull,
        localChange.countOnlyLeafChange ? 1ull : 0ull,
        localChange.persistentTreeRefit ? 1ull : 0ull,
        static_cast<unsigned long long>(localChange.persistentLeafSplits),
        static_cast<unsigned long long>(localChange.persistentSubtreeMerges),
        static_cast<unsigned long long>(localChange.persistentEmptyLeaves),
        localDeferredOverflow ? 1ull : 0ull,
        localHasMicroDeferred ? 1ull : 0ull};
    unsigned long long globalTopologyTerms[11] = {};
    MPI_Allreduce(localTopologyTerms, globalTopologyTerms, 11,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm_);

    stats_.totalMass = globalMassTerms[0];
    const double totalAbsoluteMass = globalMassTerms[1];
    stats_.ranksWithRootGeometryChange =
        static_cast<std::size_t>(globalTopologyTerms[1]);
    stats_.ranksWithLeafTopologyChange =
        static_cast<std::size_t>(globalTopologyTerms[2]);
    stats_.ranksWithLeafOccupancyChange =
        static_cast<std::size_t>(globalTopologyTerms[3]);
    stats_.ranksWithCountOnlyLeafChange =
        static_cast<std::size_t>(globalTopologyTerms[4]);
    stats_.persistentTreeRefitRankCount =
        static_cast<std::size_t>(globalTopologyTerms[5]);
    stats_.persistentLeafSplitCount =
        static_cast<std::uint64_t>(globalTopologyTerms[6]);
    stats_.persistentSubtreeMergeCount =
        static_cast<std::uint64_t>(globalTopologyTerms[7]);
    stats_.persistentEmptyLeafCount =
        static_cast<std::uint64_t>(globalTopologyTerms[8]);
    if(!std::isfinite(stats_.totalMass) || !std::isfinite(totalAbsoluteMass))
        throw UniversalError(
            "DistributedFmmGravityCalculator::solve: non-finite global mass sum");

    stats_.topologyRebuildForced =
        distributedOptions_.rebuildTopologyEverySolve;
    // forceFreshLocalTree_ follows the OR-reduced re-sampling decision, so it
    // is the same on every rank.
    const bool processTopologyChanged =
        stats_.topologyRebuildForced || globalTopologyTerms[1] != 0ull ||
        forceFreshLocalTree_;
    const bool globalOccupancyRequiresRebuild =
        (!distributedOptions_.reuseInteractionPlansAcrossLeafCountChanges ||
         (distributedOptions_.maxLetWaveBytes > 0 &&
          !distributedOptions_.reuseBoundedLetWavesAcrossLeafCountChanges)) &&
        globalTopologyTerms[3] != 0ull;
    const bool letTopologyChanged =
        processTopologyChanged || globalTopologyTerms[2] != 0ull ||
        globalOccupancyRequiresRebuild || globalTopologyTerms[9] != 0ull;
    const bool runMicroDeferredLet =
        !letTopologyChanged && globalTopologyTerms[10] != 0ull;
    stats_.countOnlyTopologyReused =
        globalTopologyTerms[4] != 0ull && !letTopologyChanged;
    if(letTopologyChanged)
    {
        localDeferredNodes.clear();
        rebuildTopology(positions, processTopologyChanged);
        // Only a rebuild on a solve where capacity-driven changes were
        // allowed restarts the structural window.  Rebuilds forced while it
        // is closed (a changed root, a re-sampling, or an internal node that
        // emptied completely and merged) must not postpone the next window,
        // or repeated forced rebuilds could defer capacity splits forever.
        if(WindowOpen)
            lastAllActiveStructuralChangeSolve_ = allActiveSolveCount_;
    }
    else
    {
        stats_.processCommunicatorsReused = true;
        stats_.letCommunicatorReused = true;
    }
    letPlanAgeSolves_ = letTopologyChanged ? 0 : letPlanAgeSolves_ + 1;
    processPlanAgeSolves_ = processTopologyChanged ? 0 :
        processPlanAgeSolves_ + 1;
    stats_.letPlanAgeSolves = letPlanAgeSolves_;
    stats_.processPlanAgeSolves = processPlanAgeSolves_;
    stats_.letM2LSourceCount = letPlan_.m2lSourceCount();
    stats_.letP2PSourceCount = letPlan_.p2pSourceCount();
    // The stale-interaction counts are taken later, in FmmLetPlan's
    // finishExecute, where only interactions that actually run are seen.
    if(distributedOptions_.letStalenessDiagnostics)
        updateLetReuseDiagnostics(letTopologyChanged, processTopologyChanged);

    stats_.topologyEpoch = topologyEpoch_;
    stats_.topologyRebuildCount = topologyRebuildCount_;
    stats_.processTopologyRebuildCount = processTopologyRebuildCount_;
    stats_.letTopologyRebuildCount = letTopologyRebuildCount_;
    stats_.activeRankCount = processTree_.activeRanks().size();
    stats_.processNodeCount = processTree_.nodes().size();
    stats_.letPlannedM2LCount =
        static_cast<std::uint64_t>(letPlan_.m2lInteractions().size());
    stats_.letPlannedP2PBlockCount =
        static_cast<std::uint64_t>(letPlan_.p2pInteractions().size());

    ProcessCoefficientStore processMultipoles(layout.coefficientCount());
    ProcessCoefficientStore processLocals(layout.coefficientCount());

    const Clock::time_point processUpStart = Clock::now();
    const std::size_t localLeaf = processTree_.leafForRank(rank_);
    if(localLeaf != FmmProcessTree::invalidIndex())
    {
        if(localTree_.nodes().empty())
            throw UniversalError("DistributedFmmGravityCalculator::solve: active process leaf has no local tree");
    }

    if(distributedOptions_.replicateProcessMultipoles)
    {
        const std::size_t coefficients = layout.coefficientCount();
        if(coefficients == 0 ||
           coefficients > static_cast<std::size_t>(
               std::numeric_limits<int>::max()) ||
           static_cast<std::size_t>(size_) >
               std::numeric_limits<std::size_t>::max() / coefficients)
            throw UniversalError(
                "DistributedFmmGravityCalculator::solve: replicated process multipoles overflow");
        std::vector<double> localRootMultipole(coefficients, 0.0);
        if(localLeaf != FmmProcessTree::invalidIndex())
        {
            const std::size_t offset = localTree_.nodes()[0].multipoleOffset;
            std::copy(localMultipoles_.begin() +
                      static_cast<std::ptrdiff_t>(offset),
                      localMultipoles_.begin() +
                      static_cast<std::ptrdiff_t>(offset + coefficients),
                      localRootMultipole.begin());
        }
        std::vector<double> gatheredRootMultipoles(
            static_cast<std::size_t>(size_) * coefficients, 0.0);
        MPI_Allgather(localRootMultipole.data(), static_cast<int>(coefficients),
                      MPI_DOUBLE, gatheredRootMultipoles.data(),
                      static_cast<int>(coefficients), MPI_DOUBLE, comm_);
        for(int peer = 0; peer < size_; ++peer)
        {
            const std::size_t leaf = processTree_.leafForRank(peer);
            if(leaf == FmmProcessTree::invalidIndex())
                continue;
            const std::size_t destination = processMultipoles.ensure(leaf);
            const std::size_t source = static_cast<std::size_t>(peer) *
                coefficients;
            std::copy(gatheredRootMultipoles.begin() +
                      static_cast<std::ptrdiff_t>(source),
                      gatheredRootMultipoles.begin() +
                      static_cast<std::ptrdiff_t>(source + coefficients),
                      processMultipoles.values.begin() +
                      static_cast<std::ptrdiff_t>(destination));
        }
        for(std::size_t depth = processTree_.maxDepth(); depth > 0; --depth)
        {
            for(std::size_t parentIndex : processTree_.levels()[depth - 1])
            {
                const FmmProcessNode& parent = processTree_.nodes()[parentIndex];
                if(parent.isLeaf())
                    continue;
                processMultipoles.zero(parentIndex);
                const std::size_t parentOffset = processMultipoles.offset(parentIndex);
                FmmNode parentView = processView(parent, parentOffset);
                const std::size_t children[2] = {parent.left, parent.right};
                for(std::size_t childIndex : children)
                {
                    const std::size_t childOffset = processMultipoles.offset(childIndex);
                    FmmNode childView = processView(processTree_.nodes()[childIndex],
                                                    childOffset);
                    FmmKernels::translateM2M(childView, parentView, layout,
                                             processMultipoles.values);
                }
            }
        }
    }
    else
    {
        if(localLeaf != FmmProcessTree::invalidIndex())
        {
            const std::size_t begin = processMultipoles.ensure(localLeaf);
            std::copy(localMultipoles_.begin() + static_cast<std::ptrdiff_t>(
                          localTree_.nodes()[0].multipoleOffset),
                      localMultipoles_.begin() + static_cast<std::ptrdiff_t>(
                          localTree_.nodes()[0].multipoleOffset +
                          layout.coefficientCount()),
                      processMultipoles.values.begin() +
                          static_cast<std::ptrdiff_t>(begin));
        }
        if(!processTree_.nodes().empty())
        {
            for(std::size_t depth = processTree_.maxDepth(); depth > 0; --depth)
            {
                std::unordered_map<int, std::vector<char>> sendBuffers;
                for(std::size_t nodeIndex : processTree_.levels()[depth])
                {
                    const FmmProcessNode& node = processTree_.nodes()[nodeIndex];
                    if(node.owner != rank_)
                        continue;
                    const int parentOwner = processTree_.nodes()[node.parent].owner;
                    if(parentOwner != rank_)
                        appendProcessCoefficients(sendBuffers[parentOwner],
                                                  nodeIndex,
                                                  processMultipoles,
                                                  topologyEpoch_);
                }
                const auto received = processUpExchange_.exchangeBytes(
                    sendBuffers, &stats_.bytesSent, &stats_.bytesReceived);
                parseProcessCoefficients(received, processMultipoles,
                                         processTree_, topologyEpoch_);

                for(std::size_t parentIndex :
                    processTree_.levels()[depth - 1])
                {
                    const FmmProcessNode& parent =
                        processTree_.nodes()[parentIndex];
                    if(parent.owner != rank_ || parent.isLeaf())
                        continue;
                    processMultipoles.zero(parentIndex);
                    const std::size_t parentOffset =
                        processMultipoles.offset(parentIndex);
                    FmmNode parentView = processView(parent, parentOffset);
                    const std::size_t children[2] = {
                        parent.left, parent.right};
                    for(std::size_t childIndex : children)
                    {
                        const std::size_t childOffset =
                            processMultipoles.offset(childIndex);
                        FmmNode childView = processView(
                            processTree_.nodes()[childIndex], childOffset);
                        FmmKernels::translateM2M(
                            childView, parentView, layout,
                            processMultipoles.values);
                    }
                }
            }
        }
    }
    stats_.peakProcessBytes = std::max(stats_.peakProcessBytes,
        processMultipoles.bytesOwned() + processLocals.bytesOwned());
    stats_.processUpwardSeconds = elapsed(processUpStart);

    double localRootMass = 0.0;
    if(!processTree_.nodes().empty() &&
       processTree_.nodes()[processTree_.root()].owner == rank_)
    {
        const std::size_t rootOffset = processMultipoles.offset(processTree_.root());
        localRootMass = processMultipoles.values[rootOffset + layout.index(0, 0, 0)];
    }
    MPI_Allreduce(&localRootMass, &stats_.rootMass, 1, MPI_DOUBLE, MPI_SUM, comm_);
    if(!std::isfinite(stats_.rootMass))
        throw UniversalError(
            "DistributedFmmGravityCalculator::solve: non-finite global root mass");
    const std::uint64_t globalParticleCount =
        static_cast<std::uint64_t>(globalTopologyTerms[0]);
    const long double accumulationFactor = static_cast<long double>(
        std::max<std::uint64_t>(1, globalParticleCount));
    const double massTolerance = static_cast<double>(
        256.0L * std::numeric_limits<double>::epsilon() * accumulationFactor *
        std::max(1.0L, static_cast<long double>(totalAbsoluteMass)));
    if(std::abs(stats_.rootMass - stats_.totalMass) > massTolerance)
        throw UniversalError("DistributedFmmGravityCalculator::solve: global root mass mismatch");

    const Clock::time_point processInteractionStart = Clock::now();
    if(!distributedOptions_.replicateProcessMultipoles)
    {
        std::unordered_map<int, std::vector<char>> processM2LSends;
        for(const auto& entry : processPlan_.processSendNodesByRank)
        {
            for(std::size_t nodeIndex : entry.second)
                appendProcessCoefficients(processM2LSends[entry.first],
                                          nodeIndex, processMultipoles,
                                          topologyEpoch_);
        }
        FmmPeerExchangeResult processM2LReceived =
            processM2LExchange_.exchangeBytes(
                processM2LSends, &stats_.bytesSent, &stats_.bytesReceived);
        parseProcessCoefficients(processM2LReceived, processMultipoles,
                                 processTree_, topologyEpoch_);
        processM2LReceived.releaseStorage();
    }

    std::vector<double> derivativeScratch;
    derivativeScratch.reserve(layout.coefficientCount());
    std::vector<double> processOperatorScratch;
    processOperatorScratch.reserve(layout.m2lTerms().size());
    for(const FmmProcessM2LPair& pair : processPlan_.localM2LPairs)
    {
        const std::size_t sourceOffset = processMultipoles.offset(pair.sourceNode);
        const std::size_t targetOffset = processLocals.ensure(pair.targetNode);
        FmmNode source = processView(processTree_.nodes()[pair.sourceNode], sourceOffset);
        FmmNode target = processView(processTree_.nodes()[pair.targetNode], targetOffset);
        const Vector3D displacement = target.center - source.center;
        FmmKernels::computeM2LOperator(displacement, layout,
                                       derivativeScratch, processOperatorScratch);
        FmmKernels::translateM2L(source, target, layout,
                                 processMultipoles.values, processLocals.values,
                                 processOperatorScratch);
        ++stats_.processOperatorCacheMisses;
        ++stats_.processOperatorCacheBypasses;
        ++stats_.m2lCount;
        ++stats_.processM2LCount;
    }
    stats_.peakProcessBytes = std::max(stats_.peakProcessBytes,
        processMultipoles.bytesOwned() + processLocals.bytesOwned() +
        derivativeScratch.capacity() * sizeof(double) +
        processOperatorScratch.capacity() * sizeof(double));
    stats_.processInteractionSeconds = elapsed(processInteractionStart);
    std::vector<double>().swap(processOperatorScratch);
    std::vector<double>().swap(derivativeScratch);

    const Clock::time_point processDownStart = Clock::now();
    std::vector<double> translatedProcessLocal(
        2 * layout.coefficientCount(), 0.0);
    if(!processTree_.nodes().empty())
    {
        if(processTree_.nodes()[processTree_.root()].owner == rank_)
            processLocals.ensure(processTree_.root());
        for(std::size_t depth = 0; depth < processTree_.maxDepth(); ++depth)
        {
            std::unordered_map<int, std::vector<char>> sendBuffers;
            for(std::size_t parentIndex : processTree_.levels()[depth])
            {
                const FmmProcessNode& parent = processTree_.nodes()[parentIndex];
                if(parent.owner != rank_ || parent.isLeaf())
                    continue;
                const std::size_t parentOffset = processLocals.ensure(parentIndex);
                const std::size_t children[2] = {parent.left, parent.right};
                for(std::size_t childIndex : children)
                {
                    const FmmProcessNode& childNode = processTree_.nodes()[childIndex];
                    std::fill(translatedProcessLocal.begin(),
                              translatedProcessLocal.end(), 0.0);
                    std::copy(processLocals.values.begin() +
                              static_cast<std::ptrdiff_t>(parentOffset),
                              processLocals.values.begin() +
                              static_cast<std::ptrdiff_t>(parentOffset +
                                                           layout.coefficientCount()),
                              translatedProcessLocal.begin());
                    FmmNode parentView = processView(parent, 0);
                    FmmNode childView = processView(childNode,
                                                    layout.coefficientCount());
                    FmmKernels::translateL2L(parentView, childView, layout,
                                             translatedProcessLocal);
                    if(childNode.owner == rank_)
                    {
                        processLocals.add(childIndex,
                            translatedProcessLocal.data() + layout.coefficientCount());
                    }
                    else
                    {
                        FmmProcessCoefficientHeader header;
                        header.stamp = fmmPacketStamp(
                            FmmPacketKind::ProcessCoefficient, topologyEpoch_);
                        header.nodeIndex = static_cast<std::uint64_t>(childIndex);
                        std::vector<char>& buffer = sendBuffers[childNode.owner];
                        FmmPacketIO::appendPod(buffer, header);
                        FmmPacketIO::appendDoubles(buffer,
                            translatedProcessLocal.data() + layout.coefficientCount(),
                            layout.coefficientCount());
                    }
                }
            }
            const FmmPeerExchangeResult received =
                processDownExchange_.exchangeBytes(
                    sendBuffers, &stats_.bytesSent, &stats_.bytesReceived);
            parseAndAddProcessCoefficients(received, processLocals, processTree_,
                                           topologyEpoch_, rank_);
            stats_.peakProcessBytes = std::max(stats_.peakProcessBytes,
                processMultipoles.bytesOwned() + processLocals.bytesOwned() +
                translatedProcessLocal.capacity() * sizeof(double));
        }

        if(localLeaf != FmmProcessTree::invalidIndex())
        {
            const std::size_t processOffset = processLocals.ensure(localLeaf);
            const std::size_t localOffset = localTree_.nodes()[0].localOffset;
            for(std::size_t i = 0; i < layout.coefficientCount(); ++i)
                localLocals_[localOffset + i] +=
                    processLocals.values[processOffset + i];
        }
    }
    stats_.processDownwardSeconds = elapsed(processDownStart);
    processMultipoles.release();
    processLocals.release();
    std::vector<double>().swap(translatedProcessLocal);

    Clock::time_point interactionStart = Clock::now();
    FmmSolveStats statsBeforeInteractions;
    std::vector<double> rootLocalSnapshot;
    if(runMicroDeferredLet)
    {
        statsBeforeInteractions = stats_;
        if(!localTree_.nodes().empty())
        {
            const std::size_t localOffset = localTree_.nodes()[0].localOffset;
            rootLocalSnapshot.assign(
                localLocals_.begin() + static_cast<std::ptrdiff_t>(localOffset),
                localLocals_.begin() + static_cast<std::ptrdiff_t>(
                    localOffset + layout.coefficientCount()));
        }
    }

    bool attemptMicroDeferredLet = runMicroDeferredLet;
    while(true)
    {
        bool microBudgetFallback = false;
        double letBeginSeconds = 0.0;
        Clock::time_point letFinishStart = Clock::now();
        {
            const LetTargetMaskScope letTargetMaskScope(
                letPlan_, nodeTargets, ParticleTargets);
            // Pack and start the large LET payload before local work. The count
            // exchange is already complete, so progress calls advance the payload.
            const Clock::time_point letBeginStart = Clock::now();
            letPlan_.beginExecute(0, localTree_, positions, masses, cellIds, layout,
                                  localMultipoles_, localLocals_, acceleration,
                                  positiveKernelPotential,
                                  distributedOptions_.maxRemoteBytes, stats_);
            letBeginSeconds = elapsed(letBeginStart);

            // Populate the shared operator cache with the small, balanced local M2L
            // operator set before rank-dependent LET interactions consume the remaining
            // byte budget.  This ordering is intentional: when the cache is saturated,
            // local misses otherwise become repeated uncached operator generations.
            const Clock::time_point localTraversalStart = Clock::now();
            if(!localTree_.nodes().empty())
            {
                const bool localPlanMustRebuild = localTreeTopologyChanged ||
                    distributedOptions_.rebuildTopologyEverySolve;
                const bool ZeroTargetsOnRank =
                    nodeTargets != nullptr && stats_.targetNodeCount == 0;
                const bool PlanReusable = !localPlanMustRebuild &&
                    FmmDualTreeTraversal::localPlanReusable(localTree_, localInteractionPlan_);

                if(ZeroTargetsOnRank) {
                    if(localPlanMustRebuild)
                        localInteractionPlan_.clear();
                    letPlan_.progressExecute();
                    stats_.diagLocalP2PPairCount = 0;
                    stats_.diagLocalM2LCount = 0;
                    stats_.diagLocalP2PBlockCount = 0;
                    stats_.localInteractionPlanReused = PlanReusable;
                    stats_.localPlannedM2LCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.m2lPairs.size());
                    stats_.localPlannedP2PBlockCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.p2pPairs.size());
                } else if(!currentSolveFullTargets_ && !PlanReusable) {
                    if(localPlanMustRebuild)
                        localInteractionPlan_.clear();
                    const std::uint64_t diagPairsBefore = stats_.p2pPairCount;
                    const std::uint64_t diagM2LBefore = stats_.m2lCount;
                    const std::uint64_t diagBlocksBefore = stats_.p2pBlockCount;
                    FmmDualTreeTraversal::runDirectLocal(
                        localTree_, positions, masses, layout, localMultipoles_,
                        localLocals_, options_.thetaCritical, acceleration,
                        positiveKernelPotential, operatorCache_,
                        options_.maxOperatorCacheBytes, stats_,
                        progressLetExchange, &letPlan_, nodeTargets, ParticleTargets);
                    stats_.diagLocalP2PPairCount = stats_.p2pPairCount - diagPairsBefore;
                    stats_.diagLocalM2LCount = stats_.m2lCount - diagM2LBefore;
                    stats_.diagLocalP2PBlockCount = stats_.p2pBlockCount - diagBlocksBefore;
                    stats_.localInteractionPlanReused = false;
                    stats_.localPlannedM2LCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.m2lPairs.size());
                    stats_.localPlannedP2PBlockCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.p2pPairs.size());
                } else {
                    bool planReused = false;
                    if(PlanReusable) {
                        planReused = true;
                    } else {
                        FmmDualTreeTraversal::buildLocalPlan(
                            localTree_, options_.thetaCritical, localInteractionPlan_);
                    }
                    const std::uint64_t diagPairsBefore = stats_.p2pPairCount;
                    const std::uint64_t diagM2LBefore = stats_.m2lCount;
                    const std::uint64_t diagBlocksBefore = stats_.p2pBlockCount;
                    FmmDualTreeTraversal::runLocalPlan(
                        localTree_, localInteractionPlan_, positions, masses, layout,
                        localMultipoles_, localLocals_, acceleration,
                        positiveKernelPotential, operatorCache_,
                        options_.maxOperatorCacheBytes, stats_,
                        progressLetExchange, &letPlan_, nodeTargets, ParticleTargets);
                    stats_.diagLocalP2PPairCount = stats_.p2pPairCount - diagPairsBefore;
                    stats_.diagLocalM2LCount = stats_.m2lCount - diagM2LBefore;
                    stats_.diagLocalP2PBlockCount =
                        stats_.p2pBlockCount - diagBlocksBefore;
                    stats_.localInteractionPlanReused = planReused;
                    stats_.localPlannedM2LCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.m2lPairs.size());
                    stats_.localPlannedP2PBlockCount =
                        static_cast<std::uint64_t>(localInteractionPlan_.p2pPairs.size());
                }
            }
            else
            {
                localInteractionPlan_.clear();
                letPlan_.progressExecute();
            }
            stats_.localInteractionPlanBytes = localInteractionPlan_.bytesOwned();
            stats_.localTraversalSeconds = elapsed(localTraversalStart);

            letFinishStart = Clock::now();
            letPlan_.finishExecute(0, localTree_, positions, layout, localLocals_,
                                   acceleration, positiveKernelPotential,
                                   operatorCache_, distributedOptions_.maxRemoteBytes,
                                   options_.maxOperatorCacheBytes, stats_);
            // Only wave 0 can be overlapped with local traversal. Remaining waves run
            // back to back; every rank must participate because the payload exchange is
            // a neighborhood collective, even when its own groups are empty.
            for(std::size_t wave = 1; wave < letPlan_.waveCount(); ++wave)
            {
                letPlan_.beginExecute(wave, localTree_, positions, masses, cellIds,
                                      layout, localMultipoles_, localLocals_,
                                      acceleration, positiveKernelPotential,
                                      distributedOptions_.maxRemoteBytes, stats_);
                letPlan_.finishExecute(wave, localTree_, positions, layout,
                                       localLocals_, acceleration,
                                       positiveKernelPotential, operatorCache_,
                                       distributedOptions_.maxRemoteBytes,
                                       options_.maxOperatorCacheBytes, stats_);
            }
            if(attemptMicroDeferredLet)
            {
                try
                {
                    letPlan_.executeDeferredTargets(
                        localTree_, positions, masses, cellIds, rootDescriptors_,
                        processPlan_, layout, localMultipoles_, localLocals_,
                        acceleration, positiveKernelPotential, operatorCache_,
                        localDeferredNodes, distributedOptions_.enableLeafM2P,
                        distributedOptions_.maxRemoteBytes,
                        distributedOptions_.maxLetWaveBytes, stats_);
                }
                catch(const UniversalError& err)
                {
                    if(err.getErrorMessage() == kMicroLetBudgetFallbackError)
                        microBudgetFallback = true;
                    else
                        throw;
                }
            }
        }
        if(!microBudgetFallback)
        {
            stats_.letExecuteSeconds = letBeginSeconds + elapsed(letFinishStart);
            stats_.diagLetP2PPairCount = stats_.p2pPairCount -
                stats_.diagLocalP2PPairCount;
            break;
        }

        // Single-wave micro-LET exceeded the memory/wave budget on at least one
        // rank. Collectively fall back to a multi-wave LET rebuild and replay
        // the interaction phase from the post-process-downward snapshot.
        const std::uint64_t attemptBytesSent =
            stats_.bytesSent - statsBeforeInteractions.bytesSent;
        const std::uint64_t attemptBytesReceived =
            stats_.bytesReceived - statsBeforeInteractions.bytesReceived;
        const std::size_t attemptPeakRemoteBytes = stats_.peakRemoteBytes;
        stats_ = statsBeforeInteractions;
        stats_.bytesSent += attemptBytesSent;
        stats_.bytesReceived += attemptBytesReceived;
        stats_.peakRemoteBytes = std::max(
            stats_.peakRemoteBytes, attemptPeakRemoteBytes);
        stats_.letCommunicatorReused = false;
        stats_.countOnlyTopologyReused = false;
        localDeferredNodes.clear();
        rebuildTopology(positions, false);
        if(WindowOpen)
            lastAllActiveStructuralChangeSolve_ = allActiveSolveCount_;
        letPlanAgeSolves_ = 0;
        stats_.letPlanAgeSolves = 0;
        stats_.letM2LSourceCount = letPlan_.m2lSourceCount();
        stats_.letP2PSourceCount = letPlan_.p2pSourceCount();
        if(distributedOptions_.letStalenessDiagnostics)
            updateLetReuseDiagnostics(true, false);
        stats_.topologyEpoch = topologyEpoch_;
        stats_.topologyRebuildCount = topologyRebuildCount_;
        stats_.letTopologyRebuildCount = letTopologyRebuildCount_;
        stats_.letPlannedM2LCount =
            static_cast<std::uint64_t>(letPlan_.m2lInteractions().size());
        stats_.letPlannedP2PBlockCount =
            static_cast<std::uint64_t>(letPlan_.p2pInteractions().size());

        acceleration.assign(positions.size(), Vector3D());
        if(positiveKernelPotential != nullptr)
            positiveKernelPotential->assign(positions.size(), 0.0);
        std::fill(localLocals_.begin(), localLocals_.end(), 0.0);
        if(!localTree_.nodes().empty())
        {
            const std::size_t localOffset = localTree_.nodes()[0].localOffset;
            std::copy(rootLocalSnapshot.begin(), rootLocalSnapshot.end(),
                      localLocals_.begin() + static_cast<std::ptrdiff_t>(localOffset));
        }
        interactionStart = Clock::now();
        attemptMicroDeferredLet = false;
    }
    if(stats_.peakRemoteBytes > distributedOptions_.maxRemoteBytes)
        throw UniversalError("DistributedFmmGravityCalculator::solve: LET memory budget exceeded");

    stats_.interactionSeconds = elapsed(interactionStart);

    const Clock::time_point downwardStart = Clock::now();
    if(!localTree_.nodes().empty())
        FmmPasses::downward(localTree_, positions, layout, localLocals_,
                            acceleration, positiveKernelPotential, nodeTargets,
                            &stats_.downwardTargetPrunedLeafCount,
                            ParticleTargets);
    stats_.downwardSeconds = elapsed(downwardStart);

    stats_.localTreeBytes = localTree_.bytesOwned();
    stats_.localMultipoleBytes =
        localMultipoles_.capacity() * sizeof(double);
    stats_.localLocalBytes = localLocals_.capacity() * sizeof(double);
    stats_.letPlanBytes = letPlan_.bytesOwned();
    stats_.operatorCacheBytes = operatorCache_.bytesOwned();
    stats_.operatorCacheEntries = operatorCache_.entries();
    stats_.operatorCacheMaxEntries = operatorCache_.maxEntries();
    stats_.bytesOwned = stats_.localTreeBytes +
        stats_.localMultipoleBytes + stats_.localLocalBytes +
        stats_.localInteractionPlanBytes + operatorCache_.bytesOwned() +
        rootDescriptors_.capacity() * sizeof(FmmPatchRootDescriptor) +
        lastLocalStructuralSignature_.capacity() * sizeof(std::uint64_t) +
        lastLocalOccupancySignature_.capacity() * sizeof(std::uint64_t) +
        processTree_.bytesOwned() + processPlan_.bytesOwned() +
        stats_.letPlanBytes + processUpExchange_.bytesOwned() +
        processM2LExchange_.bytesOwned() + processDownExchange_.bytesOwned() +
        letBuildPlanningRadius_.capacity() * sizeof(double);

    if(options_.validateFinite)
    {
        bool localOutputFinite = true;
        std::size_t firstInvalid = 0;
        for(std::size_t i = 0; i < acceleration.size(); ++i)
        {
            if(!finiteVector(acceleration[i]) ||
               (positiveKernelPotential != nullptr &&
                !std::isfinite((*positiveKernelPotential)[i])))
            {
                localOutputFinite = false;
                firstInvalid = i;
                break;
            }
        }
        std::string message;
        if(!localOutputFinite)
            message = "DistributedFmmGravityCalculator::solve: non-finite output at local particle " +
                std::to_string(firstInvalid);
        collectiveRequire(localOutputFinite, message,
            "DistributedFmmGravityCalculator::solve output validation", comm_);
    }
#ifdef __GLIBC__
    if(stats_.processTopologyRebuilt)
        malloc_trim(0);
#endif
    stats_.totalSeconds = elapsed(totalStart);

    // Print-only (RICH_FMM_TRACE): local leaf occupancy, depth-cap and
    // geometry of this rank's gravity tree.  No communication.
    if(balanceTrace)
    {
        const Clock::time_point diagStart = Clock::now();
        stats_.diagFilled = true;
        stats_.diagSolveIndex = solveCount_;
        stats_.diagDomainLower[0] = domainLower.x;
        stats_.diagDomainLower[1] = domainLower.y;
        stats_.diagDomainLower[2] = domainLower.z;
        stats_.diagDomainUpper[0] = domainUpper.x;
        stats_.diagDomainUpper[1] = domainUpper.y;
        stats_.diagDomainUpper[2] = domainUpper.z;
        const std::size_t diagSplitCapacity =
            distributedOptions_.persistentLocalTreeTopology ?
            effectivePersistentSplitCapacity(options_.leafCapacity,
                distributedOptions_.persistentLeafSplitFactor, size_) :
            options_.leafCapacity;
        const std::size_t diagDepthCap =
            static_cast<std::size_t>(options_.maxDepth);
        double squared = 0.0;
        for(const FmmNode& node : localTree_.nodes())
        {
            if(!node.isLeaf())
                continue;
            const std::size_t count = node.particleCount();
            squared += static_cast<double>(count) * static_cast<double>(count);
            stats_.diagLeavesOverCapacity +=
                count > options_.leafCapacity ? 1 : 0;
            stats_.diagLeavesOverSplitCapacity +=
                count > diagSplitCapacity ? 1 : 0;
            if(node.depth >= diagDepthCap)
            {
                ++stats_.diagLeavesAtDepthCap;
                stats_.diagMaxLeafAtDepthCap =
                    std::max(stats_.diagMaxLeafAtDepthCap, count);
            }
        }
        stats_.diagLeafSquaredOccupancy = squared;
        if(!localTree_.nodes().empty())
        {
            const FmmNode& root = localTree_.nodes()[0];
            stats_.diagRootHalfSize = root.halfSize;
            stats_.diagRootCenter[0] = root.center.x;
            stats_.diagRootCenter[1] = root.center.y;
            stats_.diagRootCenter[2] = root.center.z;
        }
        if(!positions.empty())
        {
            Vector3D lower = positions.front();
            Vector3D upper = positions.front();
            for(const Vector3D& point : positions)
            {
                lower.x = std::min(lower.x, point.x);
                lower.y = std::min(lower.y, point.y);
                lower.z = std::min(lower.z, point.z);
                upper.x = std::max(upper.x, point.x);
                upper.y = std::max(upper.y, point.y);
                upper.z = std::max(upper.z, point.z);
            }
            stats_.diagParticleExtent[0] = upper.x - lower.x;
            stats_.diagParticleExtent[1] = upper.y - lower.y;
            stats_.diagParticleExtent[2] = upper.z - lower.z;
        }
        stats_.diagSeconds = elapsed(diagStart);
    }
}

#endif // RICH_MPI
