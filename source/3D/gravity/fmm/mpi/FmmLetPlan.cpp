#include "3D/gravity/fmm/mpi/FmmLetPlan.hpp"

#ifdef RICH_MPI

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "3D/gravity/fmm/FmmKernels.hpp"
#include "3D/gravity/fmm/FmmTargetGroups.hpp"
#include "misc/universal_error.hpp"

namespace
{
typedef std::chrono::steady_clock Clock;

double elapsed(const Clock::time_point& start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::uint64_t mixBits(std::uint64_t value)
{
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

// Scale-free M2L operator key plus the bit pattern of its inverse scale.
typedef std::tuple<std::uint64_t, std::uint64_t, std::uint64_t,
                   std::uint64_t, std::uint64_t> GeometryKey;

struct GeometryKeyHash
{
    std::size_t operator()(const GeometryKey& key) const noexcept
    {
        // One multiply per component and a single finalizer: this runs once
        // per M2L interaction.
        std::uint64_t hash = std::get<0>(key) * 0x9e3779b97f4a7c15ull;
        hash = (hash ^ std::get<1>(key)) * 0xff51afd7ed558ccdull;
        hash = (hash ^ std::get<2>(key)) * 0xc4ceb9fe1a85ec53ull;
        hash = (hash ^ std::get<3>(key)) * 0x9e3779b97f4a7c15ull;
        return static_cast<std::size_t>(mixBits(hash ^ std::get<4>(key)));
    }
};

// (owner rank, patch ID, requested parent key) of one descriptor request.
typedef std::tuple<int, std::uint64_t, std::uint64_t> DescriptorRequestKey;

struct DescriptorRequestKeyHash
{
    std::size_t operator()(const DescriptorRequestKey& key) const noexcept
    {
        std::uint64_t hash = mixBits(static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(std::get<0>(key))));
        hash = mixBits(hash ^ std::get<1>(key));
        return static_cast<std::size_t>(mixBits(hash ^ std::get<2>(key)));
    }
};

bool finiteVector(const Vector3D& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

double geometricRadius(const FmmNode& node);

bool boundingSpheresOverlap(const FmmNode& target,
                            const FmmRemoteNodeDescriptor& source)
{
    const Vector3D delta = target.center - source.centerVector();
    const double radius = geometricRadius(target) + source.geometricRadius();
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z <=
           radius * radius;
}

double geometricRadius(const FmmNode& node)
{
    return node.radius > 0.0 ? node.radius :
        std::sqrt(3.0) * node.halfSize;
}

// letStalenessDiagnostics: FmmLetPlan::admissible() and m2pAdmissible() with
// the source radius supplied by the caller, negated.  Both are monotone in
// that radius, so failing with a smaller radius implies failing with a larger.
bool m2lInadmissible(const FmmNode& target, const Vector3D& sourceCenter,
                     double sourceRadius, double thetaCritical)
{
    const Vector3D delta = target.center - sourceCenter;
    const double distanceSquared =
        delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
    const double radius = geometricRadius(target) + sourceRadius;
    if(distanceSquared <= radius * radius)
        return true;
    const double distance = std::sqrt(distanceSquared);
    return !(distance > 0.0 && radius <= thetaCritical * distance);
}

bool m2pInadmissible(const FmmNode& target, const Vector3D& sourceCenter,
                     double sourceRadius,
                     const std::vector<std::size_t>& particleOrder,
                     const std::vector<Vector3D>& positions,
                     double thetaCritical)
{
    for(std::size_t k = target.particleBegin; k < target.particleEnd; ++k)
    {
        const Vector3D delta = positions[particleOrder[k]] - sourceCenter;
        const double distanceSquared =
            delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
        if(!(distanceSquared > 0.0) ||
           sourceRadius > thetaCritical * std::sqrt(distanceSquared))
            return true;
    }
    return false;
}

bool validRemoteDescriptor(const FmmRemoteNodeDescriptor& descriptor,
                           bool allowEmptyInternalNodes = false)
{
    const Vector3D center = descriptor.centerVector();
    return finiteVector(center) &&
        descriptor.halfSize > 0.0 && std::isfinite(descriptor.halfSize) &&
        descriptor.radius >= 0.0 && std::isfinite(descriptor.radius) &&
        descriptor.halfSize <= std::numeric_limits<double>::max() / std::sqrt(3.0) &&
        std::isfinite(center.x - descriptor.halfSize) &&
        std::isfinite(center.x + descriptor.halfSize) &&
        std::isfinite(center.y - descriptor.halfSize) &&
        std::isfinite(center.y + descriptor.halfSize) &&
        std::isfinite(center.z - descriptor.halfSize) &&
        std::isfinite(center.z + descriptor.halfSize) &&
        descriptor.spatialKey != 0 &&
        (allowEmptyInternalNodes || descriptor.particleCount != 0 ||
         descriptor.isLeaf != 0) &&
        (descriptor.isLeaf == 0 || descriptor.isLeaf == 1) &&
        descriptor.childMask >= 0 && descriptor.childMask <= 255 &&
        ((descriptor.isLeaf != 0 && descriptor.childMask == 0) ||
         (descriptor.isLeaf == 0 && descriptor.childMask != 0));
}

int bitCount(unsigned int value)
{
    int count = 0;
    while(value != 0)
    {
        count += static_cast<int>(value & 1u);
        value >>= 1u;
    }
    return count;
}

template<typename T>
std::vector<T> readVector(FmmByteView buffer)
{
    if(buffer.size % sizeof(T) != 0)
        throw UniversalError("FmmLetPlan: malformed fixed-size packet vector");
    std::vector<T> result(buffer.size / sizeof(T));
    if(buffer.size != 0)
        std::memcpy(result.data(), buffer.data, buffer.size);
    return result;
}

template<typename T>
const T* packetArray(FmmByteView buffer, std::size_t offset,
                     std::size_t count)
{
    if(count > FmmPacketIO::remaining(buffer, offset) / sizeof(T))
        throw UniversalError("FmmLetPlan: malformed packet array");
    const char* data = buffer.data + offset;
    if(reinterpret_cast<std::uintptr_t>(data) % alignof(T) != 0)
        throw UniversalError("FmmLetPlan: misaligned packet array");
    return reinterpret_cast<const T*>(data);
}

struct RemoteMultipolePayload
{
    FmmPatchKey sourcePatch;
    std::uint64_t spatialKey = 0;
    std::uint32_t sourceIndex = std::numeric_limits<std::uint32_t>::max();
    const double* coefficients = nullptr;
    bool active = false;
};

struct RemoteParticlePayload
{
    FmmPatchKey sourcePatch;
    std::uint64_t spatialKey = 0;
    std::uint32_t sourceIndex = std::numeric_limits<std::uint32_t>::max();
    const FmmWireParticle* particles = nullptr;
    const FmmCompactPatchWireParticle* compactParticles = nullptr;
    const FmmQuantizedPatchWireParticle* quantizedParticles = nullptr;
    Vector3D sourceCenter;
    double sourceHalfSize = 0.0;
    double massScale = 0.0;
    std::size_t particleCount = 0;
};

template<typename Payload>
bool payloadLess(const Payload& first, const Payload& second)
{
    return std::tie(first.sourcePatch, first.spatialKey) <
           std::tie(second.sourcePatch, second.spatialKey);
}

template<typename Payload>
const Payload* findPayload(const std::vector<Payload>& payloads,
                           const FmmPatchKey& sourcePatch,
                           std::uint64_t spatialKey)
{
    const auto found = std::lower_bound(payloads.begin(), payloads.end(),
        std::make_pair(sourcePatch, spatialKey),
        [](const Payload& payload,
           const std::pair<FmmPatchKey, std::uint64_t>& key)
        {
            return std::make_pair(payload.sourcePatch, payload.spatialKey) < key;
        });
    if(found == payloads.end() || found->sourcePatch != sourcePatch ||
       found->spatialKey != spatialKey)
        return nullptr;
    return &*found;
}

[[noreturn]] void abortLetInvariant(const MPI_Comm& comm, const char* message,
                                    const char* detail = nullptr)
{
    int rank = -1;
    MPI_Comm_rank(comm, &rank);
    std::fprintf(stderr, "FMM LET abort on MPI rank %d: %s\n", rank, message);
    if(detail != nullptr && detail[0] != '\0')
        std::fprintf(stderr, "%s\n", detail);
    std::fflush(stderr);
    MPI_Abort(comm, 92);
    throw UniversalError(message);
}

std::size_t saturatingAdd(std::size_t first, std::size_t second)
{
    return second > std::numeric_limits<std::size_t>::max() - first ?
        std::numeric_limits<std::size_t>::max() : first + second;
}

std::size_t saturatingMultiply(std::size_t first, std::size_t second)
{
    return first != 0 && second > std::numeric_limits<std::size_t>::max() / first ?
        std::numeric_limits<std::size_t>::max() : first * second;
}

std::size_t particleWireBytes(bool compact, bool quantized)
{
    if(quantized)
        return sizeof(FmmQuantizedPatchWireParticle);
    return compact ? sizeof(FmmCompactPatchWireParticle) :
                     sizeof(FmmWireParticle);
}

std::size_t particleRecordScaleBytes(bool quantized)
{
    return quantized ? sizeof(double) : 0;
}

std::size_t payloadHeaderBytes(bool compactMultipoles)
{
    return compactMultipoles ? sizeof(FmmCompactPayloadRecordHeader) :
                               sizeof(FmmPayloadRecordHeader);
}

std::size_t multipoleWireElementBytes(bool compactMultipoles)
{
    return compactMultipoles ? sizeof(float) : sizeof(double);
}

void appendFloatMultipoles(std::vector<char>& buffer, const double* values,
                           std::size_t count)
{
    if(count > (std::numeric_limits<std::size_t>::max() - buffer.size()) /
               sizeof(float))
        throw UniversalError(
            "FmmLetPlan::execute: compact multipole payload overflow");
    const std::size_t oldSize = buffer.size();
    buffer.resize(oldSize + count * sizeof(float));
    char* destination = buffer.data() + oldSize;
    for(std::size_t i = 0; i < count; ++i)
    {
        const float converted = static_cast<float>(values[i]);
        if(!std::isfinite(converted))
            throw UniversalError(
                "FmmLetPlan::execute: compact multipole conversion overflow");
        std::memcpy(destination + i * sizeof(float), &converted,
                    sizeof(converted));
    }
}

std::int16_t quantizeSignedUnit(double value)
{
    if(!std::isfinite(value))
        throw UniversalError(
            "FmmLetPlan::execute: non-finite quantized payload value");
    const double bounded = std::max(-1.0, std::min(1.0, value));
    return static_cast<std::int16_t>(std::llround(bounded * 32767.0));
}

std::int64_t shiftedLatticeCoordinate(std::int64_t center,
                                      std::uint64_t offset,
                                      bool upper)
{
    if(offset > static_cast<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max()))
        throw UniversalError("FmmLetPlan: lattice offset overflow");
    const std::int64_t signedOffset = static_cast<std::int64_t>(offset);
    if((upper && center > std::numeric_limits<std::int64_t>::max() - signedOffset) ||
       (!upper && center < std::numeric_limits<std::int64_t>::min() + signedOffset))
        throw UniversalError("FmmLetPlan: lattice center overflow");
    return upper ? center + signedOffset : center - signedOffset;
}

void applyRemoteLatticeMetadata(std::uint64_t latticeId,
                                const std::int64_t rootCenter[3],
                                std::uint64_t rootHalfUnits,
                                std::uint64_t spatialKey,
                                FmmNode& node)
{
    if(latticeId == 0 || rootHalfUnits == 0 || spatialKey == 0)
        throw UniversalError("FmmLetPlan: invalid remote lattice metadata");
    std::array<unsigned int, FMM_MAX_TREE_DEPTH> reversedOctants{};
    std::size_t depth = 0;
    std::uint64_t cursor = spatialKey;
    while(cursor != 1)
    {
        if(cursor == 0 || depth >= reversedOctants.size())
            throw UniversalError("FmmLetPlan: malformed remote spatial key");
        reversedOctants[depth++] = static_cast<unsigned int>(cursor & 7u);
        cursor >>= 3u;
    }

    std::int64_t coordinates[3] = {rootCenter[0], rootCenter[1], rootCenter[2]};
    std::uint64_t halfUnits = rootHalfUnits;
    for(std::size_t reverse = depth; reverse > 0; --reverse)
    {
        if(halfUnits < 2 || (halfUnits & 1u) != 0)
            throw UniversalError("FmmLetPlan: indivisible remote lattice root");
        halfUnits /= 2;
        const unsigned int octant = reversedOctants[reverse - 1];
        coordinates[0] = shiftedLatticeCoordinate(
            coordinates[0], halfUnits, (octant & 4u) != 0);
        coordinates[1] = shiftedLatticeCoordinate(
            coordinates[1], halfUnits, (octant & 2u) != 0);
        coordinates[2] = shiftedLatticeCoordinate(
            coordinates[2], halfUnits, (octant & 1u) != 0);
    }

    node.latticeId = latticeId;
    node.latticeCenterX = coordinates[0];
    node.latticeCenterY = coordinates[1];
    node.latticeCenterZ = coordinates[2];
    node.latticeHalfUnits = halfUnits;
    node.latticeAligned = 1;
}

// Empty-leaf deferral thresholds:
// 1. Distant empty leaves (strictly separated from every occupied local
//    particle by > max(4 * occ.halfSize, 0.25 * target.halfSize)) cannot be
//    entered on warm solves, so defer them aggressively to eliminate latent
//    core-overlap P2P bloat and keep LET plan memory compact.
// 2. Adjacent empty leaves (near local particles that may drift across an
//    octant face on the next step) are NOT deferred for normal neighbor
//    overlap (avoiding warm LET rebuild churn), and are only capped if they
//    would pull a multi-rank core surge (> 32k P2P blocks or > 512k remote
//    particles, ~6 MB compact quantized payload).
constexpr std::uint64_t kDistantEmptyLeafDeferSourceParticles = 8192;
constexpr std::uint32_t kDistantEmptyLeafMaxPlannedP2PBlocks = 4096;
constexpr std::uint64_t kDistantEmptyLeafMaxPlannedP2PParticles = 65536;
constexpr std::uint32_t kAdjacentEmptyLeafMaxPlannedP2PBlocks = 32768;
constexpr std::uint64_t kAdjacentEmptyLeafMaxPlannedP2PParticles = 524288;

bool isEmptyLeafFarFromLocalParticles(const FmmTree& localTree,
                                      const std::vector<Vector3D>& positions,
                                      const FmmNode& target)
{
    const std::vector<FmmNode>& nodes = localTree.nodes();
    if(nodes.empty() || nodes[0].particleCount() == 0)
        return true;

    const double minTargetSep = 0.25 * target.halfSize;
    constexpr double kMaxSquareSafe = 1e150;
    std::array<std::size_t, 512> stack;
    std::size_t top = 0;
    stack[top++] = 0;
    while(top > 0)
    {
        const FmmNode& node = nodes[stack[--top]];
        if(node.particleCount() == 0)
            continue;
        const double dx = std::max(0.0,
            std::abs(target.center.x - node.center.x) -
            (target.halfSize + node.halfSize));
        const double dy = std::max(0.0,
            std::abs(target.center.y - node.center.y) -
            (target.halfSize + node.halfSize));
        const double dz = std::max(0.0,
            std::abs(target.center.z - node.center.z) -
            (target.halfSize + node.halfSize));
        const double nodeSep =
            (node.halfSize < 0.25 * std::numeric_limits<double>::max()) ?
            (4.0 * node.halfSize) : std::numeric_limits<double>::max();
        const double upperSafeSep = std::max(nodeSep, minTargetSep);
        if(dx > upperSafeSep || dy > upperSafeSep || dz > upperSafeSep)
            continue;
        if(upperSafeSep < kMaxSquareSafe &&
           dx * dx + dy * dy + dz * dz > upperSafeSep * upperSafeSep)
            continue;
        if(node.isLeaf())
        {
            const double leafSafeSep = upperSafeSep;
            const bool canSquare = leafSafeSep < kMaxSquareSafe;
            const double leafSafeSepSq = canSquare ? leafSafeSep * leafSafeSep : 0.0;
            const std::vector<std::size_t>& order = localTree.particleOrder();
            for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
            {
                const Vector3D& pos = positions[order[k]];
                const double pdx = std::max(0.0,
                    std::abs(target.center.x - pos.x) - target.halfSize);
                const double pdy = std::max(0.0,
                    std::abs(target.center.y - pos.y) - target.halfSize);
                const double pdz = std::max(0.0,
                    std::abs(target.center.z - pos.z) - target.halfSize);
                if(pdx > leafSafeSep || pdy > leafSafeSep || pdz > leafSafeSep)
                    continue;
                if(!canSquare ||
                   pdx * pdx + pdy * pdy + pdz * pdz <= leafSafeSepSq)
                    return false;
            }
            continue;
        }
        for(int octant = 0; octant < 8; ++octant)
        {
            const std::size_t child = localTree.childIndex(node, octant);
            if(child != std::numeric_limits<std::size_t>::max() &&
               nodes[child].particleCount() > 0)
            {
                if(top >= stack.size())
                    return false;
                stack[top++] = child;
            }
        }
    }
    return true;
}

constexpr int kMicroLetTagDescRequest = 2047;
constexpr int kMicroLetTagDescReply = 2048;
constexpr int kMicroLetTagPayloadRequest = 2049;
constexpr int kMicroLetTagPayloadReply = 2050;
// Sentinel shared with DistributedFmmGravityCalculator::solveOwned for a
// collective clean fallback from single-wave micro-LET to multi-wave rebuild.
constexpr char kMicroLetBudgetFallbackError[] =
    "FmmLetPlan::executeDeferredTargets: micro-LET memory budget exceeded; fallback to topology rebuild required";

struct MicroLetPayloadRequest
{
    std::uint64_t patchId = 0;
    std::uint64_t spatialKey = 0;
    std::uint32_t kind = 0;
    std::uint32_t reserved = 0;
};

struct MicroLetPayloadHeader
{
    std::uint64_t patchId = 0;
    std::uint64_t spatialKey = 0;
    std::uint64_t count = 0;
    std::uint32_t kind = 0;
    std::uint32_t reserved = 0;
};

static_assert(sizeof(MicroLetPayloadRequest) == 24,
              "Micro-LET payload request must stay 8-byte aligned");
static_assert(sizeof(MicroLetPayloadHeader) == 32,
              "Micro-LET payload header must stay 8-byte aligned");

std::pair<std::size_t, std::size_t> exchangeSparseBytes(
    const MPI_Comm& comm,
    int rank,
    const std::unordered_map<int, std::vector<char>>& sendBuffers,
    std::size_t maxSendBytes,
    std::size_t maxReceiveBytes,
    int tag,
    std::uint64_t* bytesSent,
    std::uint64_t* bytesReceived,
    std::vector<std::pair<int, std::vector<char>>>& receivedMessages,
    bool& budgetExceeded)
{
    receivedMessages.clear();
    budgetExceeded = false;
    int commSize = 0;
    MPI_Comm_size(comm, &commSize);
    if(commSize <= 1)
        return std::make_pair(std::size_t(0), std::size_t(0));

    std::vector<unsigned long long> sendCounts(
        static_cast<std::size_t>(commSize), 0ull);
    std::size_t totalSendBytes = 0;
    for(const auto& entry : sendBuffers)
    {
        if(entry.second.empty())
            continue;
        if(entry.first < 0 || entry.first >= commSize || entry.first == rank)
            abortLetInvariant(comm,
                "FmmLetPlan::executeDeferredTargets: invalid sparse peer rank");
        const std::size_t size = entry.second.size();
        sendCounts[static_cast<std::size_t>(entry.first)] =
            static_cast<unsigned long long>(size);
        totalSendBytes = saturatingAdd(totalSendBytes, size);
    }
    bool localBudgetExceeded = totalSendBytes > maxSendBytes;

    std::vector<unsigned long long> recvCounts(
        static_cast<std::size_t>(commSize), 0ull);
    MPI_Alltoall(sendCounts.data(), 1, MPI_UNSIGNED_LONG_LONG,
                 recvCounts.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);

    constexpr std::size_t kMaxChunk =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t totalRecvBytes = 0;
    std::size_t recvPeerCount = 0;
    std::size_t totalRequests = 0;
    for(int peer = 0; peer < commSize; ++peer)
    {
        const unsigned long long rCount =
            recvCounts[static_cast<std::size_t>(peer)];
        const unsigned long long sCount =
            sendCounts[static_cast<std::size_t>(peer)];
        if(rCount != 0ull)
        {
            if(rCount > static_cast<unsigned long long>(
                   std::numeric_limits<std::size_t>::max()))
                abortLetInvariant(comm,
                    "FmmLetPlan::executeDeferredTargets: receive size overflow");
            const std::size_t rBytes = static_cast<std::size_t>(rCount);
            totalRecvBytes = saturatingAdd(totalRecvBytes, rBytes);
            ++recvPeerCount;
            totalRequests = saturatingAdd(
                totalRequests, (rBytes - 1u) / kMaxChunk + 1u);
        }
        if(sCount != 0ull)
        {
            const std::size_t sBytes = static_cast<std::size_t>(sCount);
            totalRequests = saturatingAdd(
                totalRequests, (sBytes - 1u) / kMaxChunk + 1u);
        }
    }
    if(totalRecvBytes > maxReceiveBytes)
        localBudgetExceeded = true;
    int localExceeded = localBudgetExceeded ? 1 : 0;
    int globalExceeded = 0;
    MPI_Allreduce(&localExceeded, &globalExceeded, 1, MPI_INT, MPI_LOR, comm);
    if(globalExceeded != 0)
    {
        budgetExceeded = true;
        return std::make_pair(std::size_t(0), std::size_t(0));
    }
    if(totalRequests > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        abortLetInvariant(comm,
            "FmmLetPlan::executeDeferredTargets: sparse MPI request count overflow");

    if(totalRequests == 0)
        return std::make_pair(std::size_t(0), std::size_t(0));

    receivedMessages.reserve(recvPeerCount);
    for(int peer = 0; peer < commSize; ++peer)
    {
        const std::size_t rBytes =
            static_cast<std::size_t>(recvCounts[static_cast<std::size_t>(peer)]);
        if(rBytes == 0)
            continue;
        receivedMessages.emplace_back(peer, std::vector<char>(rBytes));
    }

    std::vector<MPI_Request> requests;
    requests.reserve(totalRequests);
    for(auto& message : receivedMessages)
    {
        const std::size_t total = message.second.size();
        for(std::size_t offset = 0; offset < total; offset += kMaxChunk)
        {
            const int chunk = static_cast<int>(
                std::min(kMaxChunk, total - offset));
            requests.push_back(MPI_REQUEST_NULL);
            MPI_Irecv(message.second.data() + offset, chunk, MPI_BYTE,
                      message.first, tag, comm, &requests.back());
        }
    }
    for(int peer = 0; peer < commSize; ++peer)
    {
        const std::size_t sBytes =
            static_cast<std::size_t>(sendCounts[static_cast<std::size_t>(peer)]);
        if(sBytes == 0)
            continue;
        const std::vector<char>& buffer = sendBuffers.at(peer);
        for(std::size_t offset = 0; offset < sBytes; offset += kMaxChunk)
        {
            const int chunk = static_cast<int>(
                std::min(kMaxChunk, sBytes - offset));
            requests.push_back(MPI_REQUEST_NULL);
            MPI_Isend(buffer.data() + offset, chunk, MPI_BYTE,
                      peer, tag, comm, &requests.back());
        }
    }
    if(!requests.empty())
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE);

    if(bytesSent != nullptr)
        *bytesSent += static_cast<std::uint64_t>(totalSendBytes);
    if(bytesReceived != nullptr)
        *bytesReceived += static_cast<std::uint64_t>(totalRecvBytes);
    return std::make_pair(totalSendBytes, totalRecvBytes);
}

FmmRemoteNodeDescriptor makeNodeDescriptor(
    const FmmNode& node,
    const FmmPatchKey& patch,
    std::uint64_t topologyEpoch)
{
    FmmRemoteNodeDescriptor result;
    result.center[0] = node.center.x;
    result.center[1] = node.center.y;
    result.center[2] = node.center.z;
    result.halfSize = node.halfSize;
    result.radius = node.radius;
    result.spatialKey = node.spatialKey;
    result.patchId = patch.patchId;
    result.particleCount = static_cast<std::uint64_t>(node.particleCount());
    result.topologyEpoch = topologyEpoch;
    result.sourceRank = patch.ownerRank;
    result.isLeaf = node.isLeaf() ? 1 : 0;
    result.childMask = static_cast<int>(node.childMask);
    return result;
}

void appendDescriptorRepliesForView(
    FmmByteView view,
    const FmmTree& localTree,
    const std::unordered_map<std::uint64_t, std::size_t>& localNodeByKey,
    const FmmPatchKey& localPatch,
    std::uint64_t topologyEpoch,
    const char* context,
    std::vector<char>& replyBuf)
{
    const std::vector<FmmNode>& nodes = localTree.nodes();
    std::size_t offset = 0;
    while(offset < view.size)
    {
        const FmmDescriptorRequest request =
            FmmPacketIO::readPod<FmmDescriptorRequest>(view, offset);
        validateFmmPacketStamp(request.stamp,
            FmmPacketKind::DescriptorRequest, topologyEpoch, context);
        if(request.patchId == 0 || request.patchId != FMM_COMPAT_PATCH_ID)
            throw UniversalError(
                std::string(context) + ": invalid patch ID in descriptor request");
        const auto localIt = localNodeByKey.find(request.spatialKey);
        if(localIt == localNodeByKey.end() || localIt->second >= nodes.size())
            throw UniversalError(
                std::string(context) + ": requested local node does not exist");
        const FmmNode& node = nodes[localIt->second];
        if(node.isLeaf())
            throw UniversalError(
                std::string(context) + ": received child request for a leaf");
        int childCount = 0;
        for(int octant = 0; octant < 8; ++octant)
            if(localTree.childIndex(node, octant) !=
               std::numeric_limits<std::size_t>::max())
                ++childCount;
        int ordinal = 0;
        for(int octant = 0; octant < 8; ++octant)
        {
            const std::size_t child = localTree.childIndex(node, octant);
            if(child == std::numeric_limits<std::size_t>::max())
                continue;
            FmmDescriptorReply reply;
            reply.stamp = fmmPacketStamp(
                FmmPacketKind::DescriptorReply, topologyEpoch);
            reply.requestedParentKey = request.spatialKey;
            reply.child = makeNodeDescriptor(
                nodes[child], localPatch, topologyEpoch);
            reply.childCount = childCount;
            reply.childOrdinal = ordinal++;
            FmmPacketIO::appendPod(replyBuf, reply);
        }
    }
}

void processDescriptorReplyView(
    FmmByteView view,
    int sourceRank,
    std::uint64_t topologyEpoch,
    bool allowEmptyInternalNodes,
    bool checkDuplicateConsistency,
    const char* context,
    const std::unordered_map<int, std::set<std::pair<std::uint64_t, std::uint64_t>>>& requestSets,
    std::unordered_map<FmmPatchKey,
        std::unordered_map<std::uint64_t, FmmRemoteNodeDescriptor>,
        FmmPatchKeyHash>& descriptorCache,
    std::unordered_map<DescriptorRequestKey, std::pair<int, unsigned int>,
        DescriptorRequestKeyHash>& replyCoverage)
{
    std::size_t offset = 0;
    while(offset < view.size)
    {
        const FmmDescriptorReply reply =
            FmmPacketIO::readPod<FmmDescriptorReply>(view, offset);
        validateFmmPacketStamp(reply.stamp,
            FmmPacketKind::DescriptorReply, topologyEpoch, context);
        if(reply.childCount <= 0 || reply.childCount > 8 ||
           reply.childOrdinal < 0 || reply.childOrdinal >= reply.childCount ||
           reply.child.sourceRank != sourceRank ||
           reply.child.patchId == 0 ||
           reply.child.topologyEpoch != topologyEpoch ||
           !validRemoteDescriptor(reply.child, allowEmptyInternalNodes) ||
           (reply.child.spatialKey >> 3u) != reply.requestedParentKey)
            throw UniversalError(
                std::string(context) + ": malformed descriptor reply");
        const auto requestRank = requestSets.find(sourceRank);
        if(requestRank == requestSets.end())
            throw UniversalError(
                std::string(context) + ": unsolicited descriptor reply");
        const FmmPatchKey sourcePatch{sourceRank, reply.child.patchId};
        if(requestRank->second.count(
               std::make_pair(reply.child.patchId,
                              reply.requestedParentKey)) == 0)
            throw UniversalError(
                std::string(context) + ": unsolicited descriptor reply");
        auto& patchMap = descriptorCache[sourcePatch];
        const auto parentIt = patchMap.find(reply.requestedParentKey);
        const unsigned int childBit = 1u <<
            static_cast<unsigned int>(reply.child.spatialKey & 7u);
        if(parentIt == patchMap.end() ||
           parentIt->second.isLeaf != 0 ||
           (static_cast<unsigned int>(parentIt->second.childMask) & childBit) == 0 ||
           bitCount(static_cast<unsigned int>(parentIt->second.childMask)) !=
               reply.childCount)
            throw UniversalError(
                std::string(context) + ": reply contradicts parent descriptor");
        auto& coverage = replyCoverage[std::make_tuple(
            sourceRank, reply.child.patchId, reply.requestedParentKey)];
        if(coverage.first == 0)
            coverage.first = reply.childCount;
        const unsigned int ordinalBit =
            1u << static_cast<unsigned int>(reply.childOrdinal);
        if(coverage.first != reply.childCount ||
           (coverage.second & ordinalBit) != 0)
            throw UniversalError(
                std::string(context) + ": inconsistent descriptor reply set");
        coverage.second |= ordinalBit;
        const auto inserted = patchMap.emplace(
            reply.child.spatialKey, reply.child);
        if(!inserted.second && checkDuplicateConsistency)
        {
            const FmmRemoteNodeDescriptor& old = inserted.first->second;
            if(old.childMask != reply.child.childMask ||
               old.isLeaf != reply.child.isLeaf ||
               old.particleCount != reply.child.particleCount ||
               old.sourceRank != reply.child.sourceRank ||
               old.patchId != reply.child.patchId ||
               old.topologyEpoch != reply.child.topologyEpoch ||
               old.halfSize != reply.child.halfSize ||
               old.center[0] != reply.child.center[0] ||
               old.center[1] != reply.child.center[1] ||
               old.center[2] != reply.child.center[2])
                throw UniversalError(
                    std::string(context) + ": inconsistent duplicate descriptor");
        }
        else if(!inserted.second)
        {
            inserted.first->second = reply.child;
        }
    }
}

void verifyDescriptorReplyCoverage(
    const std::unordered_map<int, std::set<std::pair<std::uint64_t, std::uint64_t>>>& requestSets,
    const std::unordered_map<DescriptorRequestKey, std::pair<int, unsigned int>,
        DescriptorRequestKeyHash>& replyCoverage,
    const char* context)
{
    for(const auto& requestEntry : requestSets)
    {
        for(const auto& requestKey : requestEntry.second)
        {
            const auto coverage = replyCoverage.find(std::make_tuple(
                requestEntry.first, requestKey.first, requestKey.second));
            if(coverage == replyCoverage.end() ||
               coverage->second.first != bitCount(coverage->second.second))
                throw UniversalError(
                    std::string(context) + ": incomplete descriptor reply set");
        }
    }
}

void packLeafParticlesPayload(
    const FmmTree& localTree,
    const FmmNode& node,
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    int rank,
    bool compactParticlePayload,
    bool quantizedParticlePayload,
    const char* context,
    std::vector<char>& buffer)
{
    if(quantizedParticlePayload)
    {
        if(!(node.halfSize > 0.0) || !std::isfinite(node.halfSize))
            throw UniversalError(
                std::string(context) + ": invalid quantized source half size");
        double massScale = 0.0;
        for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
        {
            const std::size_t body = localTree.particleOrder()[k];
            if(!std::isfinite(masses[body]))
                throw UniversalError(
                    std::string(context) + ": non-finite quantized source mass");
            massScale = std::max(massScale, std::abs(masses[body]));
        }
        FmmPacketIO::appendPod(buffer, massScale);
        const double inverseHalfSize = 1.0 / node.halfSize;
        const double inverseMassScale = massScale > 0.0 ?
            1.0 / massScale : 0.0;
        for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
        {
            const std::size_t body = localTree.particleOrder()[k];
            FmmQuantizedPatchWireParticle packet;
            packet.offset[0] = quantizeSignedUnit(
                (positions[body].x - node.center.x) * inverseHalfSize);
            packet.offset[1] = quantizeSignedUnit(
                (positions[body].y - node.center.y) * inverseHalfSize);
            packet.offset[2] = quantizeSignedUnit(
                (positions[body].z - node.center.z) * inverseHalfSize);
            packet.mass = quantizeSignedUnit(masses[body] * inverseMassScale);
            FmmPacketIO::appendPod(buffer, packet);
        }
    }
    else if(compactParticlePayload)
    {
        for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
        {
            const std::size_t body = localTree.particleOrder()[k];
            FmmCompactPatchWireParticle packet;
            packet.offset[0] = static_cast<float>(positions[body].x - node.center.x);
            packet.offset[1] = static_cast<float>(positions[body].y - node.center.y);
            packet.offset[2] = static_cast<float>(positions[body].z - node.center.z);
            packet.mass = static_cast<float>(masses[body]);
            if(!std::isfinite(packet.offset[0]) ||
               !std::isfinite(packet.offset[1]) ||
               !std::isfinite(packet.offset[2]) ||
               !std::isfinite(packet.mass))
                throw UniversalError(
                    std::string(context) + ": compact particle conversion overflow");
            FmmPacketIO::appendPod(buffer, packet);
        }
    }
    else
    {
        for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
        {
            const std::size_t body = localTree.particleOrder()[k];
            FmmWireParticle packet;
            packet.position[0] = positions[body].x;
            packet.position[1] = positions[body].y;
            packet.position[2] = positions[body].z;
            packet.mass = masses[body];
            packet.cellId = cellIds[body];
            packet.ownerLocalIndex = static_cast<std::uint64_t>(body);
            packet.ownerRank = rank;
            FmmPacketIO::appendPod(buffer, packet);
        }
    }
}

RemoteParticlePayload decodeLeafParticlesPayload(
    FmmByteView view,
    std::size_t& offset,
    int sourceRank,
    const FmmPatchKey& patch,
    std::uint64_t spatialKey,
    std::uint32_t receiverSourceIndex,
    std::uint64_t rawCount,
    const FmmRemoteNodeDescriptor& descriptor,
    bool compactParticlePayload,
    bool quantizedParticlePayload,
    const char* context)
{
    if(rawCount > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        throw UniversalError(
            std::string(context) + ": particle count overflow");
    const std::size_t count = static_cast<std::size_t>(rawCount);
    double massScale = 0.0;
    if(quantizedParticlePayload)
    {
        massScale = FmmPacketIO::readPod<double>(view, offset);
        if(!(massScale >= 0.0) || !std::isfinite(massScale))
            throw UniversalError(
                std::string(context) + ": malformed quantized mass scale");
    }
    const std::size_t wireBytes = particleWireBytes(
        compactParticlePayload, quantizedParticlePayload);
    if(count > FmmPacketIO::remaining(view, offset) / wireBytes)
        throw UniversalError(
            std::string(context) + ": truncated particle payload");
    if(descriptor.isLeaf == 0)
        throw UniversalError(
            std::string(context) + ": particle payload references non-leaf descriptor");

    RemoteParticlePayload payload;
    payload.sourcePatch = patch;
    payload.spatialKey = spatialKey;
    payload.sourceIndex = receiverSourceIndex;
    payload.sourceCenter = descriptor.centerVector();
    payload.sourceHalfSize = descriptor.halfSize;
    payload.massScale = massScale;
    payload.particleCount = count;
    if(quantizedParticlePayload)
    {
        payload.quantizedParticles =
            packetArray<FmmQuantizedPatchWireParticle>(view, offset, count);
    }
    else if(compactParticlePayload)
    {
        payload.compactParticles =
            packetArray<FmmCompactPatchWireParticle>(view, offset, count);
        for(std::size_t i = 0; i < count; ++i)
        {
            const FmmCompactPatchWireParticle& p = payload.compactParticles[i];
            if(!std::isfinite(p.offset[0]) || !std::isfinite(p.offset[1]) ||
               !std::isfinite(p.offset[2]) || !std::isfinite(p.mass))
                throw UniversalError(
                    std::string(context) + ": malformed compact remote particle");
        }
    }
    else
    {
        payload.particles =
            packetArray<FmmWireParticle>(view, offset, count);
        for(std::size_t i = 0; i < count; ++i)
        {
            const FmmWireParticle& p = payload.particles[i];
            if(p.ownerRank != sourceRank ||
               !finiteVector(p.positionVector()) || !std::isfinite(p.mass))
                throw UniversalError(
                    std::string(context) + ": malformed remote particle");
        }
    }
    offset += count * wireBytes;
    return payload;
}

std::uint64_t evaluateLeafM2P(
    const FmmTree& localTree,
    const FmmNode& targetNode,
    const std::vector<Vector3D>& positions,
    const Vector3D& sourceCenter,
    const FmmTaylorExpansion& layout,
    const double* multipoleCoefficients,
    const std::vector<unsigned char>* particleTargetMask,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    std::vector<double>& scratch)
{
    const bool directOrder2M2P = layout.order() == 2;
    const bool directOrder3M2P = layout.order() == 3;
    std::uint64_t evaluated = 0;
    for(std::size_t k = targetNode.particleBegin;
        k < targetNode.particleEnd; ++k)
    {
        const std::size_t body = localTree.particleOrder()[k];
        if(particleTargetMask != nullptr && (*particleTargetMask)[body] == 0)
            continue;
        const Vector3D displacement = positions[body] - sourceCenter;
        double* bodyPotential = positiveKernelPotential == nullptr ?
            nullptr : &(*positiveKernelPotential)[body];
        if(directOrder2M2P)
            FmmKernels::accumulateM2POrder2(
                displacement, multipoleCoefficients,
                acceleration[body], bodyPotential);
        else if(directOrder3M2P)
            FmmKernels::accumulateM2POrder3(
                displacement, multipoleCoefficients,
                acceleration[body], bodyPotential);
        else
            FmmKernels::accumulateM2P(
                displacement, layout, multipoleCoefficients,
                acceleration[body], bodyPotential, scratch);
        ++evaluated;
    }
    return evaluated;
}

struct RemoteP2PBlockScratch
{
    static constexpr std::size_t StackCap = 128;
    std::size_t activeStack[StackCap];
    std::vector<std::size_t> activeHeap;
    double srcXStack[StackCap];
    double srcYStack[StackCap];
    double srcZStack[StackCap];
    double srcMStack[StackCap];
    std::vector<double> srcXHeap;
    std::vector<double> srcYHeap;
    std::vector<double> srcZHeap;
    std::vector<double> srcMHeap;
};

std::uint64_t executeRemoteP2PBlock(
    const FmmTree& localTree,
    const FmmNode& targetNode,
    const std::vector<Vector3D>& positions,
    const RemoteParticlePayload& particlePayload,
    const std::vector<unsigned char>* particleTargetMask,
    int rank,
    bool allowSelfRankFallback,
    RemoteP2PBlockScratch& scratch,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    bool& coincidentDistinctBodies)
{
    const std::size_t targetSpan =
        targetNode.particleEnd - targetNode.particleBegin;
    std::size_t* activePtr = scratch.activeStack;
    if(targetSpan > RemoteP2PBlockScratch::StackCap)
    {
        scratch.activeHeap.resize(targetSpan);
        activePtr = scratch.activeHeap.data();
    }
    std::size_t activeCount = 0;
    for(std::size_t ti = targetNode.particleBegin;
        ti < targetNode.particleEnd; ++ti)
    {
        const std::size_t target = localTree.particleOrder()[ti];
        if(particleTargetMask != nullptr && (*particleTargetMask)[target] == 0)
            continue;
        activePtr[activeCount++] = target;
    }
    if(activeCount == 0)
        return 0;

    const std::size_t sourceCount = particlePayload.particleCount;
    double* srcX = scratch.srcXStack;
    double* srcY = scratch.srcYStack;
    double* srcZ = scratch.srcZStack;
    double* srcM = scratch.srcMStack;
    if(sourceCount > RemoteP2PBlockScratch::StackCap)
    {
        scratch.srcXHeap.resize(sourceCount);
        scratch.srcYHeap.resize(sourceCount);
        scratch.srcZHeap.resize(sourceCount);
        scratch.srcMHeap.resize(sourceCount);
        srcX = scratch.srcXHeap.data();
        srcY = scratch.srcYHeap.data();
        srcZ = scratch.srcZHeap.data();
        srcM = scratch.srcMHeap.data();
    }

    bool runScalarFallback = false;
    Vector3D originOffset(0.0, 0.0, 0.0);
    if(particlePayload.quantizedParticles != nullptr)
    {
        const double positionScale = particlePayload.sourceHalfSize / 32767.0;
        const double massScale = particlePayload.massScale / 32767.0;
        originOffset = particlePayload.sourceCenter;
        for(std::size_t s = 0; s < sourceCount; ++s)
        {
            const FmmQuantizedPatchWireParticle& src =
                particlePayload.quantizedParticles[s];
            srcX[s] = static_cast<double>(src.offset[0]) * positionScale;
            srcY[s] = static_cast<double>(src.offset[1]) * positionScale;
            srcZ[s] = static_cast<double>(src.offset[2]) * positionScale;
            srcM[s] = static_cast<double>(src.mass) * massScale;
        }
    }
    else if(particlePayload.compactParticles != nullptr)
    {
        originOffset = particlePayload.sourceCenter;
        for(std::size_t s = 0; s < sourceCount; ++s)
        {
            const FmmCompactPatchWireParticle& src =
                particlePayload.compactParticles[s];
            srcX[s] = static_cast<double>(src.offset[0]);
            srcY[s] = static_cast<double>(src.offset[1]);
            srcZ[s] = static_cast<double>(src.offset[2]);
            srcM[s] = static_cast<double>(src.mass);
        }
    }
    else
    {
        for(std::size_t s = 0; s < sourceCount; ++s)
        {
            const FmmWireParticle& src = particlePayload.particles[s];
            if(allowSelfRankFallback && src.ownerRank == rank)
            {
                runScalarFallback = true;
                break;
            }
            srcX[s] = src.position[0];
            srcY[s] = src.position[1];
            srcZ[s] = src.position[2];
            srcM[s] = src.mass;
        }
    }

    std::uint64_t evaluatedPairs = 0;
    if(!runScalarFallback)
    {
        std::size_t coincTarget = 0;
        std::size_t coincSource = 0;
        if(!FmmKernels::accumulateP2PSimdSoA(
               positions, activePtr, activeCount, originOffset,
               srcX, srcY, srcZ, srcM, nullptr, sourceCount,
               false, acceleration, positiveKernelPotential,
               evaluatedPairs, coincTarget, coincSource))
            coincidentDistinctBodies = true;
    }
    else
    {
        for(std::size_t ai = 0; ai < activeCount; ++ai)
        {
            const std::size_t target = activePtr[ai];
            for(std::size_t s = 0; s < sourceCount; ++s)
            {
                const FmmWireParticle& source = particlePayload.particles[s];
                if(source.ownerRank == rank &&
                   source.ownerLocalIndex == static_cast<std::uint64_t>(target))
                    continue;
                if(source.ownerRank == rank)
                    throw UniversalError(
                        "FmmLetPlan::execute: remote payload carries local body token");
                const Vector3D delta =
                    positions[target] - source.positionVector();
                const double r2 = delta.x * delta.x +
                    delta.y * delta.y + delta.z * delta.z;
                if(!(r2 > 0.0))
                {
                    coincidentDistinctBodies = true;
                    continue;
                }
                const double invR = 1.0 / std::sqrt(r2);
                const double invR3 = invR * invR * invR;
                acceleration[target] -= source.mass * delta * invR3;
                if(positiveKernelPotential != nullptr)
                    (*positiveKernelPotential)[target] += source.mass * invR;
                ++evaluatedPairs;
            }
        }
    }
    return evaluatedPairs;
}

}

FmmLetPlan::FmmLetPlan():
    waveCount_(1),
    executePending_(false), pendingMaxRemoteBytes_(0),
    pendingExchangePreparationSeconds_(0.0), pendingProgressCallCount_(0),
    pendingProgressIncompleteCount_(0), pendingCompletionProgressCall_(0),
    comm_(MPI_COMM_NULL), rank_(0), topologyEpoch_(0),
    compactParticlePayload_(false), quantizedParticlePayload_(false),
    compactMultipolePayload_(false), thetaCritical_(0.0),
    stalenessDiagnostics_(false) {}

FmmRemoteNodeDescriptor FmmLetPlan::descriptorForNode(
    const FmmNode& node,
    const FmmPatchKey& patch,
    std::uint64_t topologyEpoch)
{
    return makeNodeDescriptor(node, patch, topologyEpoch);
}

bool FmmLetPlan::admissible(const FmmNode& target,
                            const FmmRemoteNodeDescriptor& source,
                            double thetaCritical)
{
    if(boundingSpheresOverlap(target, source))
        return false;
    const Vector3D delta = target.center - source.centerVector();
    const double distance = std::sqrt(delta.x * delta.x + delta.y * delta.y +
                                      delta.z * delta.z);
    return distance > 0.0 &&
        geometricRadius(target) + source.geometricRadius() <= thetaCritical * distance;
}

bool FmmLetPlan::m2pAdmissible(const FmmNode& target,
                               const FmmRemoteNodeDescriptor& source,
                               const std::vector<std::size_t>& particleOrder,
                               const std::vector<Vector3D>& positions,
                               double thetaCritical)
{
    if(!target.isLeaf())
        return false;
    const Vector3D sourceCenter = source.centerVector();
    const double sourceRadius = source.geometricRadius();
    if(target.particleCount() == 0)
    {
        // A persistent empty leaf can receive particles on warm solves. Bound
        // the closest possible point anywhere inside the leaf cube so the M2P
        // terminal remains strictly admissible for any future occupant instead
        // of forcing empty outer leaves to descend remote dense subtrees to
        // leaf-level P2P.
        const double dx = std::max(0.0,
            std::abs(target.center.x - sourceCenter.x) - target.halfSize);
        const double dy = std::max(0.0,
            std::abs(target.center.y - sourceCenter.y) - target.halfSize);
        const double dz = std::max(0.0,
            std::abs(target.center.z - sourceCenter.z) - target.halfSize);
        const double distanceSquared = dx * dx + dy * dy + dz * dz;
        const double limit = thetaCritical * std::sqrt(distanceSquared);
        return distanceSquared > 0.0 && sourceRadius <= limit;
    }
    // The expansion is evaluated at each particle, so the binding distance is
    // that of the closest particle rather than of the enclosing cell.
    for(std::size_t k = target.particleBegin; k < target.particleEnd; ++k)
    {
        const Vector3D delta = positions[particleOrder[k]] - sourceCenter;
        const double distanceSquared =
            delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
        const double limit = thetaCritical * std::sqrt(distanceSquared);
        if(!(distanceSquared > 0.0) || sourceRadius > limit)
            return false;
    }
    return true;
}

void FmmLetPlan::build(const FmmTree& localTree,
                       const std::vector<Vector3D>& positions,
                       const std::vector<FmmPatchRootDescriptor>& rootDescriptors,
                       const FmmProcessPairPlan& processPlan,
                       double thetaCritical,
                       std::uint64_t topologyEpoch,
                       const MPI_Comm& comm,
                       bool reuseBuildStorage,
                       bool enableLeafM2P,
                       bool stalenessDiagnostics,
                       bool compactParticlePayload,
                       bool quantizedParticlePayload,
                       bool compactMultipolePayload,
                       std::size_t maxLetWaveBytes,
                       std::size_t multipoleCoefficientCount,
                       FmmSolveStats& stats,
                       bool allowEmptyInternalNodes)
{
    const Clock::time_point start = Clock::now();
    if(executePending_ || pendingExchange_.active())
        throw UniversalError(
            "FmmLetPlan::build: cannot rebuild with an active LET exchange");

    const Clock::time_point resetStart = Clock::now();
    pendingExchange_.clear();
    comm_ = comm;
    topologyEpoch_ = topologyEpoch;
    compactParticlePayload_ = compactParticlePayload;
    quantizedParticlePayload_ = quantizedParticlePayload;
    compactMultipolePayload_ = compactMultipolePayload;
    thetaCritical_ = thetaCritical;
    stalenessDiagnostics_ = stalenessDiagnostics;
    MPI_Comm_rank(comm_, &rank_);
    localNodeByKey_.clear();
    if(reuseBuildStorage)
    {
        for(auto& entry : remoteDescriptors_)
            entry.second.clear();
        for(auto& entry : subscriptionsToSend_)
            entry.second.clear();
        for(auto& entry : subscriptionsReceived_)
            entry.second.clear();
    }
    else
    {
        remoteDescriptors_.clear();
        subscriptionsToSend_.clear();
        subscriptionsReceived_.clear();
    }
    remoteLatticeRoots_.clear();
    remoteLatticeRoots_.resize(rootDescriptors.size());
    m2lInteractions_.clear();
    m2lSources_.clear();
    m2lSourceBuildRadius_.clear();
    m2lOperatorGeometries_.clear();
    m2lOperatorGeometryUseCounts_.clear();
    sparseGeometryUseCounts_.clear();
    sparseTouchedGeometries_.clear();
    sparseResolvedOperators_.clear();
    p2pInteractions_.clear();
    p2pSources_.clear();
    m2pInteractions_.clear();
    m2lWaveRanges_.clear();
    p2pWaveRanges_.clear();
    m2pWaveRanges_.clear();
    m2lTargetRanges_.clear();
    p2pTargetRanges_.clear();
    m2pTargetRanges_.clear();
    m2lTargetWaveRanges_.clear();
    p2pTargetWaveRanges_.clear();
    m2pTargetWaveRanges_.clear();
    waveCount_ = 1;
    activeM2LInteractionIndices_.clear();
    activeP2PInteractionIndices_.clear();
    activeM2PInteractionIndices_.clear();
    activeM2LSourceFlags_.clear();
    activeP2PSourceFlags_.clear();
    pendingScratch_.clear();
    workScratch_.clear();
    blockedScratch_.clear();
    stats.letBuildStorageReused = reuseBuildStorage;
    stats.letBuildResetSeconds += elapsed(resetStart);

    if(localTree.nodes().size() >
       static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
        throw UniversalError("FmmLetPlan::build: local tree exceeds compact index range");

    if(static_cast<double>(localTree.nodes().size()) >
       static_cast<double>(localNodeByKey_.bucket_count()) *
           localNodeByKey_.max_load_factor())
        localNodeByKey_.reserve(localTree.nodes().size());

    for(std::size_t i = 0; i < localTree.nodes().size(); ++i)
    {
        const auto inserted = localNodeByKey_.emplace(localTree.nodes()[i].spatialKey, i);
        if(!inserted.second)
            throw UniversalError("FmmLetPlan::build: duplicate local spatial key");
    }

    // The one-tree-per-rank compatibility LET is nearly complete on the TDE
    // geometry. Normalize it to a complete graph so every rank can select the
    // same optimized MPI_Alltoallv path; absent relationships carry zero
    // counts. This is pure MPI and retains one independently computing rank
    // per core.
    int communicatorSize = 0;
    MPI_Comm_size(comm_, &communicatorSize);
    std::vector<int> peers;
    peers.reserve(static_cast<std::size_t>(std::max(0, communicatorSize - 1)));
    for(int peer = 0; peer < communicatorSize; ++peer)
    {
        if(peer != rank_)
            peers.push_back(peer);
    }
    stats.letCommunicatorReused =
        !exchange_.resetIfChanged(comm_, peers);

    const Clock::time_point descriptorStart = Clock::now();
    std::vector<PendingPair>& pending = pendingScratch_;
    std::vector<PendingInteraction> pendingM2LInteractions;
    std::vector<PendingInteraction> pendingP2PInteractions;
    std::vector<PendingInteraction> pendingM2PInteractions;
    // Empty leaves whose cubes overlap large dense remote subtrees (e.g. a
    // coarse empty outer octant overlapping the core) would otherwise pull
    // millions of latent P2P blocks during build() and trigger >100 MB warm
    // surges if a single particle later drifts in.  Defer such empty leaves
    // and trigger a LET rebuild only if one actually receives an active target
    // particle (where m2pAdmissible evaluates at the real particle position).
    std::vector<unsigned char> deferredEmptyTarget(localTree.nodes().size(), 0u);
    std::vector<std::uint32_t> emptyTargetP2PCount(localTree.nodes().size(), 0u);
    std::vector<std::uint64_t> emptyTargetP2PParticles(localTree.nodes().size(), 0u);
    std::vector<std::uint64_t> roundOverlapParticles(localTree.nodes().size(), 0u);
    std::vector<std::int8_t> emptyTargetFarCache(localTree.nodes().size(), -1);
    bool anyDeferredEmptyTarget = false;
    auto isTargetFar = [&](std::size_t nodeIndex, const FmmNode& target) -> bool
    {
        std::int8_t& cached = emptyTargetFarCache[nodeIndex];
        if(cached < 0)
            cached = isEmptyLeafFarFromLocalParticles(localTree, positions, target) ? 1 : 0;
        return cached != 0;
    };
    for(int sourceRank : processPlan.letSourceRanks)
    {
        if(sourceRank < 0 ||
           static_cast<std::size_t>(sourceRank) >= rootDescriptors.size())
            throw UniversalError("FmmLetPlan::build: invalid source rank");
        const FmmPatchRootDescriptor& root =
            rootDescriptors[static_cast<std::size_t>(sourceRank)];
        if(root.active == 0 || root.epoch != topologyEpoch_ ||
           root.magic != FMM_MPI_PACKET_MAGIC ||
           root.version != FMM_MPI_PACKET_VERSION ||
           root.patchId == 0 ||
           root.latticeId == 0 || root.latticeHalfUnits == 0 ||
           root.latticeHalfUnits > static_cast<std::uint64_t>(
               std::numeric_limits<std::int64_t>::max()) ||
           (!localTree.nodes().empty() &&
            root.latticeId != localTree.nodes()[0].latticeId))
            throw UniversalError("FmmLetPlan::build: invalid or stale LET source root");
        const FmmPatchKey sourcePatch = root.ownerRank == sourceRank ?
            FmmPatchKey{root.ownerRank, root.patchId} :
            FmmPatchKey{};
        if(!sourcePatch.valid())
            throw UniversalError("FmmLetPlan::build: source patch identity mismatch");
        RemoteLatticeRoot& latticeRoot =
            remoteLatticeRoots_[static_cast<std::size_t>(sourceRank)];
        latticeRoot.latticeId = root.latticeId;
        latticeRoot.center[0] = root.latticeCenter[0];
        latticeRoot.center[1] = root.latticeCenter[1];
        latticeRoot.center[2] = root.latticeCenter[2];
        latticeRoot.halfUnits = root.latticeHalfUnits;
        FmmRemoteNodeDescriptor descriptor;
        descriptor.center[0] = root.center[0];
        descriptor.center[1] = root.center[1];
        descriptor.center[2] = root.center[2];
        descriptor.halfSize = root.halfSize;
        descriptor.radius = root.radius;
        descriptor.spatialKey = 1;
        descriptor.patchId = sourcePatch.patchId;
        descriptor.particleCount = root.particleCount;
        descriptor.topologyEpoch = topologyEpoch_;
        descriptor.sourceRank = sourcePatch.ownerRank;
        descriptor.isLeaf = root.rootLeaf;
        descriptor.childMask = root.childMask;
        remoteDescriptors_[sourcePatch][1] = descriptor;
        if(!localTree.nodes().empty())
            pending.push_back(PendingPair{0, sourcePatch, 1});
    }

    int descriptorRound = 0;
    while(true)
    {
        if(++descriptorRound > FMM_MAX_TREE_DEPTH + 2)
            throw UniversalError("FmmLetPlan::build: descriptor pull exceeded tree depth");
        std::unordered_map<int, std::set<std::pair<std::uint64_t, std::uint64_t>>> requestSets;
        std::vector<PendingPair>& blocked = blockedScratch_;
        std::vector<PendingPair>& work = workScratch_;
        blocked.clear();
        work.clear();
        work.swap(pending);
        std::fill(roundOverlapParticles.begin(), roundOverlapParticles.end(), 0u);

        auto lastPatchIt = remoteDescriptors_.end();
        while(!work.empty())
        {
            const PendingPair pair = work.back();
            work.pop_back();
            if(pair.targetNode >= localTree.nodes().size())
                throw UniversalError("FmmLetPlan::build: invalid target node");
            if(deferredEmptyTarget[pair.targetNode] != 0)
                continue;
            const FmmNode& target = localTree.nodes()[pair.targetNode];
            if(lastPatchIt == remoteDescriptors_.end() ||
               !(lastPatchIt->first == pair.sourcePatch))
            {
                lastPatchIt = remoteDescriptors_.find(pair.sourcePatch);
                if(lastPatchIt == remoteDescriptors_.end())
                    throw UniversalError("FmmLetPlan::build: missing remote patch cache");
            }
            const auto patchIt = lastPatchIt;
            const auto nodeIt = patchIt->second.find(pair.sourceKey);
            if(nodeIt == patchIt->second.end())
                throw UniversalError("FmmLetPlan::build: missing remote node descriptor");
            const FmmRemoteNodeDescriptor& source = nodeIt->second;
            if(source.topologyEpoch != topologyEpoch_ ||
               source.sourceRank != pair.sourcePatch.ownerRank ||
               source.patchId != pair.sourcePatch.patchId)
                throw UniversalError("FmmLetPlan::build: stale remote descriptor");

            if(admissible(target, source, thetaCritical))
            {
                pendingM2LInteractions.push_back(PendingInteraction{
                    pair.targetNode, pair.sourcePatch, pair.sourceKey});
                continue;
            }
            // A leaf target cannot shrink its own radius, so without this the
            // pair descends the source all the way to leaves and pulls
            // particles even when a coarse multipole would be accurate.
            if(enableLeafM2P && target.isLeaf() &&
               m2pAdmissible(target, source, localTree.particleOrder(),
                             positions, thetaCritical))
            {
                pendingM2PInteractions.push_back(PendingInteraction{
                    pair.targetNode, pair.sourcePatch, pair.sourceKey});
                continue;
            }
            if(target.isLeaf() && source.isLeaf != 0)
            {
                if(target.particleCount() == 0)
                {
                    const std::uint32_t p2pBlocks =
                        ++emptyTargetP2PCount[pair.targetNode];
                    const std::uint64_t p2pParticles =
                        (emptyTargetP2PParticles[pair.targetNode] += source.particleCount);
                    const bool exceedsAdjacentCap =
                        p2pBlocks > kAdjacentEmptyLeafMaxPlannedP2PBlocks ||
                        p2pParticles > kAdjacentEmptyLeafMaxPlannedP2PParticles;
                    const bool exceedsDistantCap =
                        p2pBlocks > kDistantEmptyLeafMaxPlannedP2PBlocks ||
                        p2pParticles > kDistantEmptyLeafMaxPlannedP2PParticles;
                    if(exceedsAdjacentCap ||
                       (exceedsDistantCap && isTargetFar(pair.targetNode, target)))
                    {
                        deferredEmptyTarget[pair.targetNode] = 1u;
                        anyDeferredEmptyTarget = true;
                        continue;
                    }
                }
                pendingP2PInteractions.push_back(PendingInteraction{
                    pair.targetNode, pair.sourcePatch, pair.sourceKey});
                continue;
            }

            const bool splitTarget = !target.isLeaf() &&
                (source.isLeaf != 0 || geometricRadius(target) >= source.geometricRadius());
            if(splitTarget)
            {
                for(int octant = 7; octant >= 0; --octant)
                {
                    const std::size_t child = localTree.childIndex(target, octant);
                    if(child != std::numeric_limits<std::size_t>::max())
                        work.push_back(PendingPair{child, pair.sourcePatch, pair.sourceKey});
                }
                continue;
            }

            if(target.isLeaf() && target.particleCount() == 0 &&
               source.halfSize <= 0.5 * target.halfSize)
            {
                const double overlapLimit =
                    (target.halfSize + source.halfSize) * (1.0 - 1e-9);
                if(std::abs(target.center.x - source.center[0]) < overlapLimit &&
                   std::abs(target.center.y - source.center[1]) < overlapLimit &&
                   std::abs(target.center.z - source.center[2]) < overlapLimit)
                {
                    if(source.particleCount > kDistantEmptyLeafDeferSourceParticles &&
                       isTargetFar(pair.targetNode, target))
                    {
                        deferredEmptyTarget[pair.targetNode] = 1u;
                        anyDeferredEmptyTarget = true;
                        continue;
                    }
                    // Count disjoint remote subtrees once at the halfSize band
                    // entry (root or parent > 0.5*target.halfSize) so an
                    // adjacent giant core-enclosing empty leaf defers at round
                    // 1-2 instead of pulling descriptors from hundreds of ranks.
                    if(source.spatialKey == 1 ||
                       source.halfSize > 0.25 * target.halfSize)
                    {
                        roundOverlapParticles[pair.targetNode] += source.particleCount;
                        if(roundOverlapParticles[pair.targetNode] >
                           kAdjacentEmptyLeafMaxPlannedP2PParticles)
                        {
                            deferredEmptyTarget[pair.targetNode] = 1u;
                            anyDeferredEmptyTarget = true;
                            continue;
                        }
                    }
                }
            }

            if(source.isLeaf != 0 || source.childMask == 0)
                throw UniversalError("FmmLetPlan::build: cannot split malformed remote source");
            bool haveAllChildren = true;
            for(int octant = 0; octant < 8; ++octant)
            {
                if((source.childMask & (1 << octant)) == 0)
                    continue;
                const std::uint64_t childKey =
                    (source.spatialKey << 3u) | static_cast<std::uint64_t>(octant);
                if(patchIt->second.find(childKey) == patchIt->second.end())
                {
                    haveAllChildren = false;
                    break;
                }
            }
            if(!haveAllChildren)
            {
                requestSets[pair.sourcePatch.ownerRank].insert(
                    std::make_pair(pair.sourcePatch.patchId, pair.sourceKey));
                blocked.push_back(pair);
                continue;
            }
            for(int octant = 7; octant >= 0; --octant)
            {
                if((source.childMask & (1 << octant)) == 0)
                    continue;
                const std::uint64_t childKey =
                    (source.spatialKey << 3u) | static_cast<std::uint64_t>(octant);
                work.push_back(PendingPair{pair.targetNode, pair.sourcePatch, childKey});
            }
        }

        std::unordered_map<int, std::vector<char>> requestBuffers;
        unsigned long long localRequestCount = 0;
        for(const auto& entry : requestSets)
        {
            for(const auto& key : entry.second)
            {
                FmmDescriptorRequest request;
                request.stamp = fmmPacketStamp(FmmPacketKind::DescriptorRequest,
                                               topologyEpoch_);
                request.patchId = key.first;
                request.spatialKey = key.second;
                FmmPacketIO::appendPod(requestBuffers[entry.first], request);
                ++localRequestCount;
            }
        }

        unsigned long long globalRequestCount = 0;
        MPI_Allreduce(&localRequestCount, &globalRequestCount, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm_);
        if(globalRequestCount == 0)
        {
            if(!blocked.empty())
                throw UniversalError("FmmLetPlan::build: unresolved pairs without requests");
            break;
        }

        FmmPeerExchangeResult receivedRequests = exchange_.exchangeBytes(
            requestBuffers, &stats.bytesSent, &stats.bytesReceived);
        std::unordered_map<int, std::vector<char>> replyBuffers;
        const FmmPatchKey localPatch = fmmCompatPatchKey(rank_);
        for(const FmmReceivedMessage& message : receivedRequests.messages())
        {
            appendDescriptorRepliesForView(
                receivedRequests.view(message), localTree, localNodeByKey_,
                localPatch, topologyEpoch_, "FmmLetPlan::build",
                replyBuffers[message.source]);
        }

        FmmPeerExchangeResult receivedReplies = exchange_.exchangeBytes(
            replyBuffers, &stats.bytesSent, &stats.bytesReceived);
        // Per requested parent: the announced child count and a bit per
        // received child ordinal (ordinals are validated to lie in [0, 8)).
        std::unordered_map<DescriptorRequestKey, std::pair<int, unsigned int>,
                           DescriptorRequestKeyHash> replyCoverage;
        for(const FmmReceivedMessage& message : receivedReplies.messages())
        {
            processDescriptorReplyView(
                receivedReplies.view(message), message.source, topologyEpoch_,
                allowEmptyInternalNodes, true, "FmmLetPlan::build",
                requestSets, remoteDescriptors_, replyCoverage);
        }
        verifyDescriptorReplyCoverage(
            requestSets, replyCoverage, "FmmLetPlan::build");
        pending.swap(blocked);
    }

    stats.letDescriptorTraversalSeconds += elapsed(descriptorStart);
    const Clock::time_point finalizeStart = Clock::now();
    Clock::time_point finalizePhaseStart = finalizeStart;

    if(anyDeferredEmptyTarget)
    {
        const auto isDeferred = [&](const PendingInteraction& interaction) {
            return deferredEmptyTarget[interaction.targetNode] != 0;
        };
        pendingM2LInteractions.erase(
            std::remove_if(pendingM2LInteractions.begin(),
                           pendingM2LInteractions.end(), isDeferred),
            pendingM2LInteractions.end());
        pendingM2PInteractions.erase(
            std::remove_if(pendingM2PInteractions.begin(),
                           pendingM2PInteractions.end(), isDeferred),
            pendingM2PInteractions.end());
        pendingP2PInteractions.erase(
            std::remove_if(pendingP2PInteractions.begin(),
                           pendingP2PInteractions.end(), isDeferred),
            pendingP2PInteractions.end());
    }

    std::sort(pendingM2LInteractions.begin(), pendingM2LInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return std::tie(a.targetNode, a.sourcePatch, a.sourceKey) <
                   std::tie(b.targetNode, b.sourcePatch, b.sourceKey);
        });
    const auto duplicateM2L = std::adjacent_find(
        pendingM2LInteractions.begin(), pendingM2LInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return a.targetNode == b.targetNode && a.sourcePatch == b.sourcePatch &&
                   a.sourceKey == b.sourceKey;
        });
    if(duplicateM2L != pendingM2LInteractions.end())
        throw UniversalError("FmmLetPlan::build: duplicate LET M2L interaction");

    std::sort(pendingM2PInteractions.begin(), pendingM2PInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return std::tie(a.targetNode, a.sourcePatch, a.sourceKey) <
                   std::tie(b.targetNode, b.sourcePatch, b.sourceKey);
        });
    const auto duplicateM2P = std::adjacent_find(
        pendingM2PInteractions.begin(), pendingM2PInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return a.targetNode == b.targetNode && a.sourcePatch == b.sourcePatch &&
                   a.sourceKey == b.sourceKey;
        });
    if(duplicateM2P != pendingM2PInteractions.end())
        throw UniversalError("FmmLetPlan::build: duplicate LET M2P interaction");

    stats.letFinalizeSortSeconds += elapsed(finalizePhaseStart);
    finalizePhaseStart = Clock::now();

    // Resolve each unique remote multipole source once while the topology is
    // built. Warm solves keep target-major interaction order for local-locality,
    // but use a compact direct source index instead of repeating descriptor hash
    // lookups and lattice-key reconstruction for every interaction. M2P shares
    // this table because it consumes the same multipole payload.  Sources are
    // indexed in ascending key order; the hash map only serves the lookups.
    // It is not reserved: there are far fewer sources than interactions.
    std::unordered_map<FmmRemoteNodeKey, std::uint32_t, FmmRemoteNodeKeyHash>
        sourceIndexByKey;
    for(const PendingInteraction& interaction : pendingM2LInteractions)
        sourceIndexByKey.emplace(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey}, 0u);
    for(const PendingInteraction& interaction : pendingM2PInteractions)
        sourceIndexByKey.emplace(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey}, 0u);
    if(sourceIndexByKey.size() > static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max()))
        throw UniversalError("FmmLetPlan::build: too many unique LET M2L sources");
    std::vector<FmmRemoteNodeKey> sortedSourceKeys;
    sortedSourceKeys.reserve(sourceIndexByKey.size());
    for(const auto& sourceEntry : sourceIndexByKey)
        sortedSourceKeys.push_back(sourceEntry.first);
    std::sort(sortedSourceKeys.begin(), sortedSourceKeys.end());

    m2lSources_.reserve(sortedSourceKeys.size());
    if(stalenessDiagnostics_)
        m2lSourceBuildRadius_.reserve(sortedSourceKeys.size());
    std::uint32_t nextSourceIndex = 0;
    for(const FmmRemoteNodeKey& sortedKey : sortedSourceKeys)
    {
        sourceIndexByKey.at(sortedKey) = nextSourceIndex++;
        const FmmPatchKey& sourcePatch = sortedKey.patch;
        const std::uint64_t sourceKey = sortedKey.spatialKey;
        const auto descriptorPatch = remoteDescriptors_.find(sourcePatch);
        if(descriptorPatch == remoteDescriptors_.end())
            throw UniversalError(
                "FmmLetPlan::build: missing resolved M2L source patch");
        const auto descriptorIt = descriptorPatch->second.find(sourceKey);
        if(descriptorIt == descriptorPatch->second.end())
            throw UniversalError(
                "FmmLetPlan::build: missing resolved M2L source descriptor");
        if(sourcePatch.ownerRank < 0 ||
           static_cast<std::size_t>(sourcePatch.ownerRank) >=
               remoteLatticeRoots_.size())
            throw UniversalError(
                "FmmLetPlan::build: missing resolved M2L lattice root");

        FmmNode source;
        source.center = descriptorIt->second.centerVector();
        source.halfSize = descriptorIt->second.halfSize;
        source.radius = descriptorIt->second.geometricRadius();
        const RemoteLatticeRoot& latticeRoot =
            remoteLatticeRoots_[static_cast<std::size_t>(sourcePatch.ownerRank)];
        applyRemoteLatticeMetadata(latticeRoot.latticeId, latticeRoot.center,
                                   latticeRoot.halfUnits, sourceKey, source);

        M2LSource resolved;
        resolved.sourcePatch = sourcePatch;
        resolved.spatialKey = sourceKey;
        resolved.node = source;
        m2lSources_.push_back(resolved);
        if(stalenessDiagnostics_)
            m2lSourceBuildRadius_.push_back(descriptorIt->second.radius);
    }

    m2lInteractions_.reserve(pendingM2LInteractions.size());
    for(const PendingInteraction& interaction : pendingM2LInteractions)
    {
        const auto found = sourceIndexByKey.find(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey});
        if(found == sourceIndexByKey.end())
            throw UniversalError(
                "FmmLetPlan::build: unresolved LET M2L source index");
        m2lInteractions_.push_back(FmmLetM2LInteraction{
            static_cast<std::uint32_t>(interaction.targetNode),
            found->second, 0u});
    }

    // M2P needs no translation operator, so it carries no geometry index and is
    // deliberately excluded from the operator-cache grouping below.
    m2pInteractions_.reserve(pendingM2PInteractions.size());
    for(const PendingInteraction& interaction : pendingM2PInteractions)
    {
        const auto found = sourceIndexByKey.find(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey});
        if(found == sourceIndexByKey.end())
            throw UniversalError(
                "FmmLetPlan::build: unresolved LET M2P source index");
        m2pInteractions_.push_back(FmmLetM2PInteraction{
            static_cast<std::uint32_t>(interaction.targetNode),
            found->second});
    }

    stats.letFinalizeSourceSeconds += elapsed(finalizePhaseStart);
    finalizePhaseStart = Clock::now();

    // Geometry indices follow first use in interaction order, so a hash map
    // gives the same numbering as an ordered one.
    std::unordered_map<GeometryKey, std::uint32_t, GeometryKeyHash>
        geometryIndexByKey;
    for(std::size_t interactionIndex = 0;
        interactionIndex < m2lInteractions_.size(); ++interactionIndex)
    {
        const FmmLetM2LInteraction& interaction =
            m2lInteractions_[interactionIndex];
        const std::uint32_t sourceIndex = interaction.sourceIndex;
        const FmmM2LOperatorCache::PreparedGeometry geometry =
            FmmM2LOperatorCache::prepare(
                m2lSources_[sourceIndex].node,
                localTree.nodes()[interaction.targetNode]);
        std::uint64_t inverseScaleBits = 0;
        static_assert(sizeof(inverseScaleBits) == sizeof(geometry.inverseScale),
                      "prepared inverse scale must be 64-bit");
        std::memcpy(&inverseScaleBits, &geometry.inverseScale,
                    sizeof(inverseScaleBits));
        const GeometryKey key = std::make_tuple(
            geometry.keyX, geometry.keyY, geometry.keyZ,
            geometry.keyKind, inverseScaleBits);
        auto inserted = geometryIndexByKey.emplace(
            key, static_cast<std::uint32_t>(m2lOperatorGeometries_.size()));
        if(inserted.second)
        {
            if(m2lOperatorGeometries_.size() >= static_cast<std::size_t>(
                    std::numeric_limits<std::uint32_t>::max()))
                throw UniversalError(
                    "FmmLetPlan::build: too many prepared M2L geometries");
            inserted.first->second = static_cast<std::uint32_t>(
                m2lOperatorGeometries_.size());
            m2lOperatorGeometries_.push_back(geometry);
            m2lOperatorGeometryUseCounts_.push_back(0);
        }
        m2lInteractions_[interactionIndex].geometryIndex =
            inserted.first->second;
        if(m2lOperatorGeometryUseCounts_[inserted.first->second] ==
           std::numeric_limits<std::uint64_t>::max())
            throw UniversalError(
                "FmmLetPlan::build: M2L geometry use count overflow");
        ++m2lOperatorGeometryUseCounts_[inserted.first->second];
    }
    // The persistent operator cache is intentionally byte bounded.  When the
    // complete LET operator set does not fit, resolvePreparedBatch() falls back
    // to scratch storage.  Keep all interactions that use the same scale-free
    // operator key contiguous so one scratch operator can serve the whole
    // group instead of being regenerated for every interaction.  Geometry
    // variants with different inverse scales remain separate inside a key
    // group, preserving the per-interaction physical scaling.
    std::vector<std::uint32_t> geometryOrder(
        m2lOperatorGeometries_.size());
    std::iota(geometryOrder.begin(), geometryOrder.end(), 0u);
    std::sort(geometryOrder.begin(), geometryOrder.end(),
        [&](std::uint32_t first, std::uint32_t second)
        {
            const FmmM2LOperatorCache::PreparedGeometry& a =
                m2lOperatorGeometries_[first];
            const FmmM2LOperatorCache::PreparedGeometry& b =
                m2lOperatorGeometries_[second];
            return std::tie(a.keyKind, a.keyX, a.keyY, a.keyZ,
                            a.inverseScale) <
                   std::tie(b.keyKind, b.keyX, b.keyY, b.keyZ,
                            b.inverseScale);
        });

    std::vector<std::size_t> nextSlot(m2lOperatorGeometries_.size(), 0);
    std::size_t orderedCount = 0;
    for(std::uint32_t geometryIndex : geometryOrder)
    {
        nextSlot[geometryIndex] = orderedCount;
        const std::uint64_t count =
            m2lOperatorGeometryUseCounts_[geometryIndex];
        if(count > static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max() - orderedCount))
            throw UniversalError(
                "FmmLetPlan::build: grouped M2L interaction count overflow");
        orderedCount += static_cast<std::size_t>(count);
    }
    if(orderedCount != m2lInteractions_.size())
        throw UniversalError(
            "FmmLetPlan::build: grouped M2L interaction count mismatch");

    std::vector<FmmLetM2LInteraction> orderedInteractions(orderedCount);
    for(std::size_t interactionIndex = 0;
        interactionIndex < m2lInteractions_.size(); ++interactionIndex)
    {
        const std::uint32_t geometryIndex =
            m2lInteractions_[interactionIndex].geometryIndex;
        const std::size_t destination = nextSlot[geometryIndex]++;
        orderedInteractions[destination] = m2lInteractions_[interactionIndex];
    }
    m2lInteractions_.swap(orderedInteractions);
    stats.letFinalizeGeometrySeconds += elapsed(finalizePhaseStart);
    finalizePhaseStart = Clock::now();

    std::sort(pendingP2PInteractions.begin(), pendingP2PInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return std::tie(a.targetNode, a.sourcePatch, a.sourceKey) <
                   std::tie(b.targetNode, b.sourcePatch, b.sourceKey);
        });
    const auto duplicateP2P = std::adjacent_find(
        pendingP2PInteractions.begin(), pendingP2PInteractions.end(),
        [](const PendingInteraction& a, const PendingInteraction& b)
        {
            return a.targetNode == b.targetNode && a.sourcePatch == b.sourcePatch &&
                   a.sourceKey == b.sourceKey;
        });
    if(duplicateP2P != pendingP2PInteractions.end())
        throw UniversalError("FmmLetPlan::build: duplicate LET P2P interaction");

    std::unordered_map<FmmRemoteNodeKey, std::uint32_t, FmmRemoteNodeKeyHash>
        p2pSourceIndexByKey;
    for(const PendingInteraction& interaction : pendingP2PInteractions)
        p2pSourceIndexByKey.emplace(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey}, 0u);
    if(p2pSourceIndexByKey.size() > static_cast<std::size_t>(
           std::numeric_limits<std::uint32_t>::max()))
        throw UniversalError("FmmLetPlan::build: too many unique LET P2P sources");
    std::vector<FmmRemoteNodeKey> sortedP2PSourceKeys;
    sortedP2PSourceKeys.reserve(p2pSourceIndexByKey.size());
    for(const auto& sourceEntry : p2pSourceIndexByKey)
        sortedP2PSourceKeys.push_back(sourceEntry.first);
    std::sort(sortedP2PSourceKeys.begin(), sortedP2PSourceKeys.end());
    p2pSources_.reserve(sortedP2PSourceKeys.size());
    std::uint32_t nextP2PSourceIndex = 0;
    for(const FmmRemoteNodeKey& sortedKey : sortedP2PSourceKeys)
    {
        p2pSourceIndexByKey.at(sortedKey) = nextP2PSourceIndex++;
        p2pSources_.push_back(RemoteSource{sortedKey.patch, sortedKey.spatialKey});
    }
    p2pInteractions_.reserve(pendingP2PInteractions.size());
    for(const PendingInteraction& interaction : pendingP2PInteractions)
    {
        const auto found = p2pSourceIndexByKey.find(
            FmmRemoteNodeKey{interaction.sourcePatch, interaction.sourceKey});
        if(found == p2pSourceIndexByKey.end())
            throw UniversalError("FmmLetPlan::build: unresolved LET P2P source index");
        p2pInteractions_.push_back(FmmLetP2PInteraction{
            static_cast<std::uint32_t>(interaction.targetNode), found->second});
    }

    // A (target, source) pair must reach exactly one terminal kind.  The three
    // pending lists are each sorted by (target, patch, key) and free of
    // duplicates, so a linear merge walk finds any pair shared by two kinds.
    const auto sortedInteractionsIntersect = [](
        const std::vector<PendingInteraction>& first,
        const std::vector<PendingInteraction>& second)
    {
        auto a = first.begin();
        auto b = second.begin();
        while(a != first.end() && b != second.end())
        {
            if(std::tie(a->targetNode, a->sourcePatch, a->sourceKey) <
               std::tie(b->targetNode, b->sourcePatch, b->sourceKey))
                ++a;
            else if(std::tie(b->targetNode, b->sourcePatch, b->sourceKey) <
                    std::tie(a->targetNode, a->sourcePatch, a->sourceKey))
                ++b;
            else
                return true;
        }
        return false;
    };
    if(sortedInteractionsIntersect(pendingM2LInteractions, pendingP2PInteractions))
        throw UniversalError("FmmLetPlan::build: interaction classified as both M2L and P2P");
    if(sortedInteractionsIntersect(pendingM2PInteractions, pendingM2LInteractions) ||
       sortedInteractionsIntersect(pendingM2PInteractions, pendingP2PInteractions))
        throw UniversalError(
            "FmmLetPlan::build: interaction classified as both M2P and another kind");

    stats.letFinalizeP2PSeconds += elapsed(finalizePhaseStart);
    stats.letFinalizeSeconds += elapsed(finalizeStart);
    const Clock::time_point subscriptionStart = Clock::now();

    // Every referenced source is one subscription to its owner: a multipole
    // payload for M2L and M2P sources, a particle payload for P2P sources.
    // Records are sorted by (owner rank, patch ID, spatial key, kind), which is
    // both the per-owner wire order and the order waves are planned in.
    struct SubscriptionRecord
    {
        int ownerRank;
        std::uint64_t patchId;
        std::uint64_t spatialKey;
        int kind;
        std::uint32_t sourceIndex;
        std::size_t wave;
    };
    std::vector<SubscriptionRecord> subscriptionRecords;
    {
        // The source tables are built from the interactions, so every source
        // is referenced and each table entry is one subscription.
        subscriptionRecords.reserve(m2lSources_.size() + p2pSources_.size());
        for(std::size_t i = 0; i < m2lSources_.size(); ++i)
        {
            const M2LSource& source = m2lSources_[i];
            subscriptionRecords.push_back(SubscriptionRecord{
                source.sourcePatch.ownerRank, source.sourcePatch.patchId,
                source.spatialKey,
                static_cast<int>(FmmSubscriptionKind::Multipole),
                static_cast<std::uint32_t>(i), 0});
        }
        for(std::size_t i = 0; i < p2pSources_.size(); ++i)
        {
            const RemoteSource& source = p2pSources_[i];
            subscriptionRecords.push_back(SubscriptionRecord{
                source.sourcePatch.ownerRank, source.sourcePatch.patchId,
                source.spatialKey,
                static_cast<int>(FmmSubscriptionKind::Particles),
                static_cast<std::uint32_t>(i), 0});
        }
        std::sort(subscriptionRecords.begin(), subscriptionRecords.end(),
            [](const SubscriptionRecord& a, const SubscriptionRecord& b)
            {
                return std::tie(a.ownerRank, a.patchId, a.spatialKey, a.kind) <
                       std::tie(b.ownerRank, b.patchId, b.spatialKey, b.kind);
            });
    }

    // Split this rank's request into waves no larger than maxLetWaveBytes, so
    // peak LET memory is set by configuration rather than by the union of all
    // local near fields. The subscriber owns the decision and ships the wave
    // index inside the subscription, so owners need no extra communication to
    // know which wave a record belongs to.
    std::size_t localWaveCount = 1;
    {
        std::size_t wave = 0;
        std::size_t waveBytes = 0;
        for(SubscriptionRecord& record : subscriptionRecords)
        {
            std::size_t bytes = payloadHeaderBytes(compactMultipolePayload_);
            if(record.kind == static_cast<int>(FmmSubscriptionKind::Multipole))
            {
                bytes += multipoleCoefficientCount *
                    multipoleWireElementBytes(compactMultipolePayload_);
            }
            else
            {
                const FmmPatchKey sourcePatch{record.ownerRank, record.patchId};
                const auto patchIt = remoteDescriptors_.find(sourcePatch);
                if(patchIt == remoteDescriptors_.end())
                    throw UniversalError(
                        "FmmLetPlan::build: missing descriptor patch for wave sizing");
                const auto nodeIt = patchIt->second.find(record.spatialKey);
                if(nodeIt == patchIt->second.end())
                    throw UniversalError(
                        "FmmLetPlan::build: missing descriptor for wave sizing");
                bytes += static_cast<std::size_t>(
                    nodeIt->second.particleCount) *
                    particleWireBytes(compactParticlePayload_,
                                      quantizedParticlePayload_);
                bytes += particleRecordScaleBytes(quantizedParticlePayload_);
            }
            if(maxLetWaveBytes != 0 && bytes > maxLetWaveBytes)
            {
                char detail[512];
                std::snprintf(detail, sizeof(detail),
                    "ownerRank=%d patchId=%llu spatialKey=%llu kind=%d "
                    "recordBytes=%zu maxLetWaveBytes=%zu",
                    record.ownerRank,
                    static_cast<unsigned long long>(record.patchId),
                    static_cast<unsigned long long>(record.spatialKey),
                    record.kind, bytes, maxLetWaveBytes);
                abortLetInvariant(comm_,
                    "FmmLetPlan::build: one LET payload record exceeds the wave budget",
                    detail);
            }
            if(maxLetWaveBytes != 0 && waveBytes != 0 &&
               bytes > maxLetWaveBytes - waveBytes)
            {
                ++wave;
                waveBytes = 0;
            }
            record.wave = wave;
            waveBytes += bytes;
        }
        localWaveCount = wave + 1;
    }
    stats.letSubscriptionBuildSeconds += elapsed(subscriptionStart);

    // Every rank must call the neighborhood collective the same number of
    // times, so the wave count is a global maximum. Ranks needing fewer waves
    // contribute empty groups for the remainder.
    const Clock::time_point waveSyncStart = Clock::now();
    unsigned long long localWaves =
        static_cast<unsigned long long>(localWaveCount);
    unsigned long long globalWaves = 0;
    MPI_Allreduce(&localWaves, &globalWaves, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, comm_);
    stats.letSubscriptionWaveSyncSeconds += elapsed(waveSyncStart);
    const Clock::time_point packStart = Clock::now();
    waveCount_ = static_cast<std::size_t>(globalWaves);
    if(waveCount_ == 0)
        waveCount_ = 1;
    stats.letWaveCount = waveCount_;
    stats.letLocalWaveCount = localWaveCount;

    const std::size_t unassignedWave = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> m2lSourceWave(m2lSources_.size(), unassignedWave);
    std::vector<std::size_t> p2pSourceWave(p2pSources_.size(), unassignedWave);
    std::unordered_map<int, std::vector<char>> subscriptionBuffers;
    for(std::size_t groupBegin = 0; groupBegin < subscriptionRecords.size();)
    {
        const int ownerRank = subscriptionRecords[groupBegin].ownerRank;
        std::size_t groupEnd = groupBegin;
        while(groupEnd < subscriptionRecords.size() &&
              subscriptionRecords[groupEnd].ownerRank == ownerRank)
            ++groupEnd;
        std::vector<FmmSubscription>& subscriptions = subscriptionsToSend_[ownerRank];
        std::vector<char>& buffer = subscriptionBuffers[ownerRank];
        for(std::size_t r = groupBegin; r < groupEnd; ++r)
        {
            const SubscriptionRecord& record = subscriptionRecords[r];
            if(subscriptions.size() >= static_cast<std::size_t>(
                   std::numeric_limits<std::uint32_t>::max()))
                throw UniversalError(
                    "FmmLetPlan::build: too many subscriptions for one owner");
            FmmSubscription subscription;
            subscription.stamp = fmmPacketStamp(FmmPacketKind::Subscription,
                                                topologyEpoch_);
            subscription.patchId = record.patchId;
            subscription.spatialKey = record.spatialKey;
            subscription.kind = record.kind;
            subscription.ownerSubscriptionIndex =
                static_cast<std::uint32_t>(subscriptions.size());
            subscription.receiverSourceIndex = record.sourceIndex;
            if(record.kind == static_cast<int>(FmmSubscriptionKind::Multipole))
            {
                m2lSources_[record.sourceIndex].ownerSubscriptionIndex =
                    subscription.ownerSubscriptionIndex;
                m2lSourceWave[record.sourceIndex] = record.wave;
            }
            else
            {
                p2pSources_[record.sourceIndex].ownerSubscriptionIndex =
                    subscription.ownerSubscriptionIndex;
                p2pSourceWave[record.sourceIndex] = record.wave;
            }
            subscription.waveIndex = static_cast<int>(record.wave);
            subscriptions.push_back(subscription);
            FmmPacketIO::appendPod(buffer, subscription);
        }
        groupBegin = groupEnd;
    }
    // Reorder interactions by wave and target. Warm persistent trees contain
    // many empty leaves; target-contiguous ranges let execution skip every
    // interaction of one empty target with a single particle-count test.
    {
        for(std::size_t wave : m2lSourceWave)
            if(wave == unassignedWave)
                throw UniversalError(
                    "FmmLetPlan::build: multipole source without an assigned wave");
        for(std::size_t wave : p2pSourceWave)
            if(wave == unassignedWave)
                throw UniversalError(
                    "FmmLetPlan::build: particle source without an assigned wave");
        if(waveCount_ == 1)
        {
            std::stable_sort(m2lInteractions_.begin(), m2lInteractions_.end(),
                [](const FmmLetM2LInteraction& a,
                   const FmmLetM2LInteraction& b)
                {
                    return a.targetNode < b.targetNode;
                });
            // With one wave, m2pInteractions_ and p2pInteractions_ are already
            // in exact ascending (targetNode, sourceIndex) order from their
            // sorted pending lists.
        }
        else
        {
            std::stable_sort(m2lInteractions_.begin(), m2lInteractions_.end(),
                [&m2lSourceWave](const FmmLetM2LInteraction& a,
                                 const FmmLetM2LInteraction& b)
                {
                    return std::make_pair(m2lSourceWave[a.sourceIndex],
                                          a.targetNode) <
                           std::make_pair(m2lSourceWave[b.sourceIndex],
                                          b.targetNode);
                });
            std::stable_sort(m2pInteractions_.begin(), m2pInteractions_.end(),
                [&m2lSourceWave](const FmmLetM2PInteraction& a,
                                 const FmmLetM2PInteraction& b)
                {
                    return std::make_pair(m2lSourceWave[a.sourceIndex],
                                          a.targetNode) <
                           std::make_pair(m2lSourceWave[b.sourceIndex],
                                          b.targetNode);
                });
            std::sort(p2pInteractions_.begin(), p2pInteractions_.end(),
                [&p2pSourceWave](const FmmLetP2PInteraction& a,
                                 const FmmLetP2PInteraction& b)
                {
                    return std::tie(p2pSourceWave[a.sourceIndex],
                                    a.targetNode, a.sourceIndex) <
                           std::tie(p2pSourceWave[b.sourceIndex],
                                    b.targetNode, b.sourceIndex);
                });
        }

        const auto buildRanges = [](std::size_t count,
                                    const std::vector<std::size_t>& waveOf,
                                    std::vector<std::pair<std::size_t,
                                                          std::size_t>>& ranges)
        {
            ranges.assign(count, std::make_pair(std::size_t(0), std::size_t(0)));
            std::size_t cursor = 0;
            for(std::size_t wave = 0; wave < count; ++wave)
            {
                const std::size_t begin = cursor;
                while(cursor < waveOf.size() && waveOf[cursor] == wave)
                    ++cursor;
                ranges[wave] = std::make_pair(begin, cursor);
            }
            if(cursor != waveOf.size())
                throw UniversalError(
                    "FmmLetPlan::build: interaction wave partition is not contiguous");
        };

        std::vector<std::size_t> sortedWaves(m2lInteractions_.size());
        for(std::size_t i = 0; i < m2lInteractions_.size(); ++i)
            sortedWaves[i] = m2lSourceWave[m2lInteractions_[i].sourceIndex];
        buildRanges(waveCount_, sortedWaves, m2lWaveRanges_);

        sortedWaves.assign(m2pInteractions_.size(), 0);
        for(std::size_t i = 0; i < m2pInteractions_.size(); ++i)
            sortedWaves[i] = m2lSourceWave[m2pInteractions_[i].sourceIndex];
        buildRanges(waveCount_, sortedWaves, m2pWaveRanges_);

        sortedWaves.assign(p2pInteractions_.size(), 0);
        for(std::size_t i = 0; i < p2pInteractions_.size(); ++i)
            sortedWaves[i] = p2pSourceWave[p2pInteractions_[i].sourceIndex];
        buildRanges(waveCount_, sortedWaves, p2pWaveRanges_);

        const auto buildTargetRanges = [](
            const auto& interactions,
            const std::vector<std::pair<std::size_t, std::size_t>>& waveRanges,
            std::vector<InteractionTargetRange>& targetRanges,
            std::vector<std::pair<std::size_t, std::size_t>>& targetWaveRanges)
        {
            if(interactions.size() > static_cast<std::size_t>(
                   std::numeric_limits<std::uint32_t>::max()))
                throw UniversalError(
                    "FmmLetPlan::build: target-grouped interaction index overflow");
            targetRanges.clear();
            targetWaveRanges.assign(
                waveRanges.size(), std::make_pair(std::size_t(0),
                                                  std::size_t(0)));
            for(std::size_t wave = 0; wave < waveRanges.size(); ++wave)
            {
                const std::size_t targetRangeBegin = targetRanges.size();
                std::size_t cursor = waveRanges[wave].first;
                while(cursor < waveRanges[wave].second)
                {
                    const std::size_t begin = cursor;
                    const std::uint32_t target = interactions[cursor].targetNode;
                    do
                    {
                        ++cursor;
                    }
                    while(cursor < waveRanges[wave].second &&
                          interactions[cursor].targetNode == target);
                    targetRanges.push_back(InteractionTargetRange{
                        target, static_cast<std::uint32_t>(begin),
                        static_cast<std::uint32_t>(cursor)});
                }
                targetWaveRanges[wave] = std::make_pair(
                    targetRangeBegin, targetRanges.size());
            }
        };
        buildTargetRanges(m2lInteractions_, m2lWaveRanges_,
                          m2lTargetRanges_, m2lTargetWaveRanges_);
        buildTargetRanges(m2pInteractions_, m2pWaveRanges_,
                          m2pTargetRanges_, m2pTargetWaveRanges_);
        buildTargetRanges(p2pInteractions_, p2pWaveRanges_,
                          p2pTargetRanges_, p2pTargetWaveRanges_);
        // Append deferred empty target leaves past the wave range tail so
        // warm solves detect occupancy in O(deferred) with zero struct growth.
        if(anyDeferredEmptyTarget)
        {
            for(std::size_t nodeIndex = 0;
                nodeIndex < deferredEmptyTarget.size(); ++nodeIndex)
            {
                if(deferredEmptyTarget[nodeIndex] != 0)
                    p2pTargetRanges_.push_back(InteractionTargetRange{
                        static_cast<std::uint32_t>(nodeIndex), 0u, 0u});
            }
        }
    }

    stats.letSubscriptionPackSeconds += elapsed(packStart);
    const Clock::time_point subscriptionExchangeStart = Clock::now();
    FmmPeerExchangeResult receivedSubscriptions = exchange_.exchangeBytes(
        subscriptionBuffers, &stats.bytesSent, &stats.bytesReceived);
    stats.letSubscriptionExchangeSeconds += elapsed(subscriptionExchangeStart);
    const Clock::time_point subscriptionReceiveStart = Clock::now();
    for(const FmmReceivedMessage& message : receivedSubscriptions.messages())
    {
        const FmmByteView view = receivedSubscriptions.view(message);
        std::size_t offset = 0;
        // Subscribers send each owner's records in strictly ascending
        // (patch ID, spatial key, kind) order, so a duplicate is caught by
        // comparing with the previous record.
        bool havePrevious = false;
        std::tuple<std::uint64_t, std::uint64_t, int> previous;
        std::vector<ResolvedSubscription>* received = nullptr;
        while(offset < view.size)
        {
            const FmmSubscription subscription =
                FmmPacketIO::readPod<FmmSubscription>(view, offset);
            validateFmmPacketStamp(subscription.stamp,
                FmmPacketKind::Subscription, topologyEpoch_,
                "FmmLetPlan::build subscription");
            if(subscription.patchId == 0)
                throw UniversalError("FmmLetPlan::build: subscription missing patch ID");
            if(subscription.patchId != FMM_COMPAT_PATCH_ID)
                throw UniversalError(
                    "FmmLetPlan::build: non-compat patch ID in subscription");
            if(subscription.waveIndex < 0 ||
               static_cast<std::size_t>(subscription.waveIndex) >= waveCount_)
                throw UniversalError(
                    "FmmLetPlan::build: subscription wave index out of range");
            const auto nodeIt = localNodeByKey_.find(subscription.spatialKey);
            if(nodeIt == localNodeByKey_.end())
                throw UniversalError("FmmLetPlan::build: subscription references missing local node");
            if(subscription.kind == static_cast<int>(FmmSubscriptionKind::Particles) &&
               !localTree.nodes()[nodeIt->second].isLeaf())
                throw UniversalError("FmmLetPlan::build: particle subscription references non-leaf");
            if(subscription.kind != static_cast<int>(FmmSubscriptionKind::Particles) &&
               subscription.kind != static_cast<int>(FmmSubscriptionKind::Multipole))
                throw UniversalError("FmmLetPlan::build: invalid subscription kind");
            const std::tuple<std::uint64_t, std::uint64_t, int> current(
                subscription.patchId, subscription.spatialKey, subscription.kind);
            if(havePrevious && !(previous < current))
                throw UniversalError(
                    "FmmLetPlan::build: duplicate or out-of-order subscription");
            previous = current;
            havePrevious = true;
            if(received == nullptr)
                received = &subscriptionsReceived_[message.source];
            if(subscription.ownerSubscriptionIndex != received->size())
                throw UniversalError(
                    "FmmLetPlan::build: subscription owner index mismatch");
            if(nodeIt->second > static_cast<std::size_t>(
                   std::numeric_limits<std::uint32_t>::max()))
                throw UniversalError(
                    "FmmLetPlan::build: subscribed local node index overflow");
            received->push_back(ResolvedSubscription{
                subscription, static_cast<std::uint32_t>(nodeIt->second)});
        }
    }
    stats.letSubscriptionReceiveSeconds += elapsed(subscriptionReceiveStart);

    stats.letSubscriptionSeconds += elapsed(subscriptionStart);
    const Clock::time_point compactionStart = Clock::now();

    // Descriptor pulling may visit many intermediate remote nodes.  Only
    // descriptors referenced by terminal M2L/P2P interactions are needed by
    // warm solves; discard the rest before the persistent plan is measured.
    // The terminal sources are exactly the multipole and particle source
    // tables, each already sorted and unique.
    std::vector<FmmRemoteNodeKey> retainedDescriptorKeys;
    retainedDescriptorKeys.reserve(sortedSourceKeys.size() +
                                   sortedP2PSourceKeys.size());
    std::merge(sortedSourceKeys.begin(), sortedSourceKeys.end(),
               sortedP2PSourceKeys.begin(), sortedP2PSourceKeys.end(),
               std::back_inserter(retainedDescriptorKeys));
    retainedDescriptorKeys.erase(
        std::unique(retainedDescriptorKeys.begin(),
                    retainedDescriptorKeys.end()),
        retainedDescriptorKeys.end());
    for(const FmmRemoteNodeKey& key : retainedDescriptorKeys)
    {
        const auto patchIt = remoteDescriptors_.find(key.patch);
        if(patchIt == remoteDescriptors_.end())
            throw UniversalError(
                "FmmLetPlan::build: terminal descriptor patch disappeared");
        if(patchIt->second.find(key.spatialKey) == patchIt->second.end())
            throw UniversalError(
                "FmmLetPlan::build: terminal descriptor disappeared");
    }
    for(auto patchIt = remoteDescriptors_.begin();
        patchIt != remoteDescriptors_.end();)
    {
        auto& descriptors = patchIt->second;
        const FmmPatchKey& patchKey = patchIt->first;
        const auto patchBegin = std::lower_bound(
            retainedDescriptorKeys.begin(), retainedDescriptorKeys.end(),
            FmmRemoteNodeKey{patchKey, 0ull});
        auto patchEnd = patchBegin;
        while(patchEnd != retainedDescriptorKeys.end() &&
              patchEnd->patch == patchKey)
            ++patchEnd;
        if(patchBegin == patchEnd)
        {
            descriptors.clear();
        }
        else
        {
            for(auto nodeIt = descriptors.begin(); nodeIt != descriptors.end();)
            {
                if(!std::binary_search(patchBegin, patchEnd,
                                       FmmRemoteNodeKey{patchKey, nodeIt->first}))
                    nodeIt = descriptors.erase(nodeIt);
                else
                    ++nodeIt;
            }
        }
        if(descriptors.empty() && !reuseBuildStorage)
            patchIt = remoteDescriptors_.erase(patchIt);
        else
            ++patchIt;
    }

    // Leaf-only moving-mesh rebuilds are frequent and similar in size.  Keep
    // their buckets/vector capacity so the next rebuild amortizes allocation.
    // A full rank-root/process-topology rebuild is rare and is a natural point
    // to compact a transient high-water mark.
    if(!reuseBuildStorage)
    {
        localNodeByKey_.rehash(0);
        remoteDescriptors_.rehash(0);
        for(auto& entry : remoteDescriptors_)
            entry.second.rehash(0);
        m2lInteractions_.shrink_to_fit();
        m2lSources_.shrink_to_fit();
        m2lSourceBuildRadius_.shrink_to_fit();
        m2lOperatorGeometries_.shrink_to_fit();
        m2lOperatorGeometryUseCounts_.shrink_to_fit();
        p2pInteractions_.shrink_to_fit();
        p2pSources_.shrink_to_fit();
        m2pInteractions_.shrink_to_fit();
        m2lTargetRanges_.shrink_to_fit();
        p2pTargetRanges_.shrink_to_fit();
        m2pTargetRanges_.shrink_to_fit();
        m2lTargetWaveRanges_.shrink_to_fit();
        p2pTargetWaveRanges_.shrink_to_fit();
        m2pTargetWaveRanges_.shrink_to_fit();
        activeM2LSourceFlags_.shrink_to_fit();
        activeP2PSourceFlags_.shrink_to_fit();
        pendingScratch_.shrink_to_fit();
        workScratch_.shrink_to_fit();
        blockedScratch_.shrink_to_fit();
        subscriptionsToSend_.rehash(0);
        for(auto& entry : subscriptionsToSend_)
            entry.second.shrink_to_fit();
        subscriptionsReceived_.rehash(0);
        for(auto& entry : subscriptionsReceived_)
        {
            entry.second.shrink_to_fit();
        }
    }

    stats.letPruneCompactSeconds += elapsed(compactionStart);
    stats.letPlanSeconds += elapsed(start);
}

double FmmLetPlan::optimisticSourceRadius(std::uint32_t sourceIndex) const
{
    return std::max(0.0, m2lSourceBuildRadius_[sourceIndex]);
}

double FmmLetPlan::boundSourceRadius(std::uint32_t sourceIndex) const
{
    return std::sqrt(3.0) * m2lSources_[sourceIndex].node.halfSize;
}

std::size_t FmmLetPlan::bytesOwned() const
{
    std::size_t result = saturatingAdd(
        exchange_.bytesOwned(), pendingExchange_.bytesOwned());
    result = saturatingAdd(result, saturatingMultiply(
        remoteLatticeRoots_.capacity(), sizeof(RemoteLatticeRoot)));
    const std::size_t localMapEntry =
        sizeof(std::pair<const std::uint64_t, std::size_t>) + 2 * sizeof(void*);
    result = saturatingAdd(result, saturatingMultiply(
        localNodeByKey_.bucket_count(), sizeof(void*)));
    result = saturatingAdd(result, saturatingMultiply(
        localNodeByKey_.size(), localMapEntry));

    const std::size_t remoteOuterEntry = sizeof(std::pair<const FmmPatchKey,
        std::unordered_map<std::uint64_t, FmmRemoteNodeDescriptor>>) +
        2 * sizeof(void*);
    const std::size_t remoteInnerEntry = sizeof(std::pair<
        const std::uint64_t, FmmRemoteNodeDescriptor>) + 2 * sizeof(void*);
    result = saturatingAdd(result, saturatingMultiply(
        remoteDescriptors_.bucket_count(), sizeof(void*)));
    result = saturatingAdd(result, saturatingMultiply(
        remoteDescriptors_.size(), remoteOuterEntry));
    for(const auto& entry : remoteDescriptors_)
    {
        result = saturatingAdd(result, saturatingMultiply(
            entry.second.bucket_count(), sizeof(void*)));
        result = saturatingAdd(result, saturatingMultiply(
            entry.second.size(), remoteInnerEntry));
    }

    result = saturatingAdd(result, saturatingMultiply(
        m2lInteractions_.capacity(), sizeof(FmmLetM2LInteraction)));
    result = saturatingAdd(result, saturatingMultiply(
        m2lSources_.capacity(), sizeof(M2LSource)));
    result = saturatingAdd(result, saturatingMultiply(
        m2lSourceBuildRadius_.capacity(), sizeof(double)));
    result = saturatingAdd(result, saturatingMultiply(
        m2lOperatorGeometries_.capacity(), sizeof(FmmM2LOperatorCache::PreparedGeometry)));
    result = saturatingAdd(result, saturatingMultiply(
        m2lOperatorGeometryUseCounts_.capacity(), sizeof(std::uint64_t)));
    result = saturatingAdd(result, saturatingMultiply(
        sparseGeometryUseCounts_.capacity(), sizeof(std::uint64_t)));
    result = saturatingAdd(result, saturatingMultiply(
        sparseTouchedGeometries_.capacity(), sizeof(std::uint32_t)));
    result = saturatingAdd(result, saturatingMultiply(
        sparseResolvedOperators_.capacity(), sizeof(const std::vector<double>*)));
    result = saturatingAdd(result, saturatingMultiply(
        p2pInteractions_.capacity(), sizeof(FmmLetP2PInteraction)));
    result = saturatingAdd(result, saturatingMultiply(
        p2pSources_.capacity(), sizeof(RemoteSource)));
    result = saturatingAdd(result, saturatingMultiply(
        m2pInteractions_.capacity(), sizeof(FmmLetM2PInteraction)));
    const std::size_t waveRangeBytes = sizeof(std::pair<std::size_t, std::size_t>);
    result = saturatingAdd(result, saturatingMultiply(
        m2lWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        p2pWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        m2pWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        m2lTargetRanges_.capacity(), sizeof(InteractionTargetRange)));
    result = saturatingAdd(result, saturatingMultiply(
        p2pTargetRanges_.capacity(), sizeof(InteractionTargetRange)));
    result = saturatingAdd(result, saturatingMultiply(
        m2pTargetRanges_.capacity(), sizeof(InteractionTargetRange)));
    result = saturatingAdd(result, saturatingMultiply(
        m2lTargetWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        p2pTargetWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        m2pTargetWaveRanges_.capacity(), waveRangeBytes));
    result = saturatingAdd(result, saturatingMultiply(
        activeM2LInteractionIndices_.capacity(), sizeof(std::uint32_t)));
    result = saturatingAdd(result, saturatingMultiply(
        activeP2PInteractionIndices_.capacity(), sizeof(std::uint32_t)));
    result = saturatingAdd(result, saturatingMultiply(
        activeM2PInteractionIndices_.capacity(), sizeof(std::uint32_t)));
    result = saturatingAdd(result, saturatingMultiply(
        activeM2LSourceFlags_.capacity(), sizeof(unsigned char)));
    result = saturatingAdd(result, saturatingMultiply(
        activeP2PSourceFlags_.capacity(), sizeof(unsigned char)));
    result = saturatingAdd(result, saturatingMultiply(
        pendingScratch_.capacity(), sizeof(PendingPair)));
    result = saturatingAdd(result, saturatingMultiply(
        workScratch_.capacity(), sizeof(PendingPair)));
    result = saturatingAdd(result, saturatingMultiply(
        blockedScratch_.capacity(), sizeof(PendingPair)));

    const std::size_t sentSubscriptionMapEntry =
        sizeof(std::pair<const int, std::vector<FmmSubscription>>) +
        2 * sizeof(void*);
    result = saturatingAdd(result, saturatingMultiply(
        subscriptionsToSend_.size(), sentSubscriptionMapEntry));
    for(const auto& entry : subscriptionsToSend_)
        result = saturatingAdd(result, saturatingMultiply(
            entry.second.capacity(), sizeof(FmmSubscription)));
    const std::size_t receivedSubscriptionMapEntry = sizeof(std::pair<
        const int, std::vector<ResolvedSubscription>>) + 2 * sizeof(void*);
    result = saturatingAdd(result, saturatingMultiply(
        subscriptionsReceived_.size(), receivedSubscriptionMapEntry));
    for(const auto& entry : subscriptionsReceived_)
        result = saturatingAdd(result, saturatingMultiply(
            entry.second.capacity(), sizeof(ResolvedSubscription)));

    return result;
}

void FmmLetPlan::collectOccupiedDeferredTargets(
    const FmmTree& localTree,
    const std::vector<unsigned char>* nodeTargets,
    std::vector<std::uint32_t>& outNodes,
    std::size_t& outParticles,
    bool& outInvalid) const
{
    outNodes.clear();
    outParticles = 0;
    outInvalid = false;
    const std::size_t deferredBegin = p2pTargetWaveRanges_.empty() ?
        0 : p2pTargetWaveRanges_.back().second;
    if(deferredBegin >= p2pTargetRanges_.size())
        return;
    const std::vector<FmmNode>& nodes = localTree.nodes();
    for(std::size_t i = deferredBegin; i < p2pTargetRanges_.size(); ++i)
    {
        const std::uint32_t targetNode = p2pTargetRanges_[i].targetNode;
        if(targetNode >= nodes.size() || !nodes[targetNode].isLeaf())
        {
            outInvalid = true;
            return;
        }
        const std::size_t count = nodes[targetNode].particleCount();
        if(count == 0)
            continue;
        if(nodeTargets != nullptr && targetNode < nodeTargets->size() &&
           (*nodeTargets)[targetNode] == 0)
            continue;
        outNodes.push_back(targetNode);
        outParticles = saturatingAdd(outParticles, count);
    }
}

void FmmLetPlan::executeDeferredTargets(
    const FmmTree& localTree,
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const std::vector<FmmPatchRootDescriptor>& rootDescriptors,
    const FmmProcessPairPlan& processPlan,
    const FmmTaylorExpansion& layout,
    const std::vector<double>& localMultipoles,
    std::vector<double>& localLocals,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    const FmmM2LOperatorCache& operatorCache,
    const std::vector<std::uint32_t>& occupiedDeferredNodes,
    bool enableLeafM2P,
    std::size_t maxRemoteBytes,
    std::size_t maxLetWaveBytes,
    FmmSolveStats& stats) const
{
    const Clock::time_point exchangeStart = Clock::now();
    if(executePending_ || pendingExchange_.active())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: active LET exchange in progress");
    if(comm_ == MPI_COMM_NULL || topologyEpoch_ == 0)
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: LET plan is not initialized");
    if(positions.size() != masses.size() || positions.size() != cellIds.size() ||
       acceleration.size() != positions.size() ||
       localTree.particleOrder().size() != positions.size() ||
       (positiveKernelPotential != nullptr &&
        positiveKernelPotential->size() != positions.size()))
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: inconsistent particle or output storage");
    if(layout.coefficientCount() == 0 ||
       localTree.nodes().size() > std::numeric_limits<std::size_t>::max() /
                                  layout.coefficientCount())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: expansion storage overflow");
    const std::size_t expectedExpansionSize =
        localTree.nodes().size() * layout.coefficientCount();
    if(localMultipoles.size() != expectedExpansionSize ||
       localLocals.size() != expectedExpansionSize)
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: inconsistent expansion storage");
    if(maxRemoteBytes < 2)
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: remote memory budget is too small");
    if(targetNodeMask_ != nullptr &&
       targetNodeMask_->size() != localTree.nodes().size())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: target mask does not match the tree");
    if(particleTargetMask_ != nullptr &&
       particleTargetMask_->size() != positions.size())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: particle target mask does not match the particles");

    const std::vector<FmmNode>& nodes = localTree.nodes();
    for(std::uint32_t targetNode : occupiedDeferredNodes)
    {
        if(targetNode >= nodes.size() || !nodes[targetNode].isLeaf() ||
           nodes[targetNode].particleCount() == 0 ||
           (targetNodeMask_ != nullptr && (*targetNodeMask_)[targetNode] == 0))
            throw UniversalError(
                "FmmLetPlan::executeDeferredTargets: invalid occupied deferred target");
    }

    // Build exact ancestor-coverage sets from the retained plan's M2L tables
    // so micro-LET never re-evaluates ancestor admissibility on warm radii and
    // forms an exact partition of unity over every remote particle.
    std::vector<std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>>
        coveredExact(occupiedDeferredNodes.size());
    std::vector<std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>>
        coveredAncestor(occupiedDeferredNodes.size());
    for(std::size_t d = 0; d < occupiedDeferredNodes.size(); ++d)
    {
        std::size_t ancestor = nodes[occupiedDeferredNodes[d]].parent;
        while(ancestor != std::numeric_limits<std::size_t>::max())
        {
            if(ancestor >= nodes.size())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: invalid ancestor index");
            const std::uint32_t ancestorU32 =
                static_cast<std::uint32_t>(ancestor);
            for(std::size_t wave = 0; wave < m2lTargetWaveRanges_.size(); ++wave)
            {
                const auto rangeBegin =
                    m2lTargetRanges_.begin() +
                    static_cast<std::ptrdiff_t>(m2lTargetWaveRanges_[wave].first);
                const auto rangeEnd =
                    m2lTargetRanges_.begin() +
                    static_cast<std::ptrdiff_t>(m2lTargetWaveRanges_[wave].second);
                const auto found = std::lower_bound(
                    rangeBegin, rangeEnd, ancestorU32,
                    [](const InteractionTargetRange& r, std::uint32_t target)
                    {
                        return r.targetNode < target;
                    });
                if(found != rangeEnd && found->targetNode == ancestorU32)
                {
                    for(std::uint32_t idx = found->begin; idx < found->end; ++idx)
                    {
                        const M2LSource& src =
                            m2lSources_[m2lInteractions_[idx].sourceIndex];
                        coveredExact[d].insert(
                            FmmRemoteNodeKey{src.sourcePatch, src.spatialKey});
                        std::uint64_t ancKey = src.spatialKey >> 3u;
                        while(ancKey >= 1u)
                        {
                            coveredAncestor[d].insert(
                                FmmRemoteNodeKey{src.sourcePatch, ancKey});
                            ancKey >>= 3u;
                        }
                    }
                }
            }
            ancestor = nodes[ancestor].parent;
        }
    }

    struct MicroPair
    {
        std::size_t deferredIndex = 0;
        FmmPatchKey sourcePatch;
        std::uint64_t sourceKey = 0;
    };

    std::unordered_map<FmmPatchKey,
        std::unordered_map<std::uint64_t, FmmRemoteNodeDescriptor>,
        FmmPatchKeyHash> microDescriptors;
    std::vector<MicroPair> pending;
    if(!occupiedDeferredNodes.empty())
    {
        pending.reserve(occupiedDeferredNodes.size() *
                        processPlan.letSourceRanks.size());
        for(int sourceRank : processPlan.letSourceRanks)
        {
            if(sourceRank < 0 ||
               static_cast<std::size_t>(sourceRank) >= rootDescriptors.size())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: invalid source rank");
            const FmmPatchRootDescriptor& root =
                rootDescriptors[static_cast<std::size_t>(sourceRank)];
            if(root.active == 0 || root.epoch != topologyEpoch_ ||
               root.magic != FMM_MPI_PACKET_MAGIC ||
               root.version != FMM_MPI_PACKET_VERSION ||
               root.patchId == 0 || root.ownerRank != sourceRank)
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: stale LET source root");
            const FmmPatchKey sourcePatch{root.ownerRank, root.patchId};
            FmmRemoteNodeDescriptor descriptor;
            descriptor.center[0] = root.center[0];
            descriptor.center[1] = root.center[1];
            descriptor.center[2] = root.center[2];
            descriptor.halfSize = root.halfSize;
            // rootDescriptors_ holds the build-time root radius; use the
            // conservative cube radius so root-level admissibility is immune
            // to warm particle drift. Child descriptors (spatialKey >= 8) are
            // pulled live from the owner's current localTree.
            descriptor.radius = std::max(
                root.radius, std::sqrt(3.0) * root.halfSize);
            descriptor.spatialKey = 1u;
            descriptor.patchId = sourcePatch.patchId;
            descriptor.particleCount = root.particleCount;
            descriptor.topologyEpoch = topologyEpoch_;
            descriptor.sourceRank = sourcePatch.ownerRank;
            descriptor.isLeaf = root.rootLeaf;
            descriptor.childMask = root.childMask;
            microDescriptors[sourcePatch][1u] = descriptor;
            for(std::size_t d = 0; d < occupiedDeferredNodes.size(); ++d)
            {
                if(coveredExact[d].count(
                       FmmRemoteNodeKey{sourcePatch, 1u}) == 0)
                    pending.push_back(MicroPair{d, sourcePatch, 1u});
            }
        }
    }

    std::vector<PendingInteraction> microM2L;
    std::vector<PendingInteraction> microM2P;
    std::vector<PendingInteraction> microP2P;
    std::vector<MicroPair> work;
    std::vector<MicroPair> blocked;
    int descriptorRound = 0;
    while(true)
    {
        if(++descriptorRound > FMM_MAX_TREE_DEPTH + 2)
            throw UniversalError(
                "FmmLetPlan::executeDeferredTargets: descriptor pull exceeded tree depth");
        std::unordered_map<int, std::set<std::pair<std::uint64_t, std::uint64_t>>>
            requestSets;
        blocked.clear();
        work.clear();
        work.swap(pending);

        auto lastPatchIt = microDescriptors.end();
        while(!work.empty())
        {
            const MicroPair pair = work.back();
            work.pop_back();
            const std::uint32_t targetNodeIndex =
                occupiedDeferredNodes[pair.deferredIndex];
            const FmmNode& target = nodes[targetNodeIndex];
            const FmmRemoteNodeKey sourceNodeKey{
                pair.sourcePatch, pair.sourceKey};

            if(coveredExact[pair.deferredIndex].count(sourceNodeKey) != 0)
                continue;

            if(lastPatchIt == microDescriptors.end() ||
               !(lastPatchIt->first == pair.sourcePatch))
            {
                lastPatchIt = microDescriptors.find(pair.sourcePatch);
                if(lastPatchIt == microDescriptors.end())
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: missing remote patch cache");
            }
            const auto patchIt = lastPatchIt;
            const auto nodeIt = patchIt->second.find(pair.sourceKey);
            if(nodeIt == patchIt->second.end())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: missing remote node descriptor");
            const FmmRemoteNodeDescriptor& source = nodeIt->second;

            // Live empty remote subtree (children fetched live in this solve).
            if(pair.sourceKey != 1u && source.particleCount == 0)
                continue;

            const bool mustSplitForCoverage =
                coveredAncestor[pair.deferredIndex].count(sourceNodeKey) != 0;
            if(!mustSplitForCoverage)
            {
                if(admissible(target, source, thetaCritical_))
                {
                    microM2L.push_back(PendingInteraction{
                        targetNodeIndex, pair.sourcePatch, pair.sourceKey});
                    continue;
                }
                if(enableLeafM2P &&
                   m2pAdmissible(target, source, localTree.particleOrder(),
                                 positions, thetaCritical_))
                {
                    microM2P.push_back(PendingInteraction{
                        targetNodeIndex, pair.sourcePatch, pair.sourceKey});
                    continue;
                }
                if(source.isLeaf != 0)
                {
                    microP2P.push_back(PendingInteraction{
                        targetNodeIndex, pair.sourcePatch, pair.sourceKey});
                    continue;
                }
            }

            if(source.isLeaf != 0 || source.childMask == 0)
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: cannot split malformed remote source");
            bool haveAllChildren = true;
            for(int octant = 0; octant < 8; ++octant)
            {
                if((source.childMask & (1 << octant)) == 0)
                    continue;
                const std::uint64_t childKey =
                    (source.spatialKey << 3u) | static_cast<std::uint64_t>(octant);
                if(patchIt->second.find(childKey) == patchIt->second.end())
                {
                    haveAllChildren = false;
                    break;
                }
            }
            if(!haveAllChildren)
            {
                requestSets[pair.sourcePatch.ownerRank].insert(
                    std::make_pair(pair.sourcePatch.patchId, pair.sourceKey));
                blocked.push_back(pair);
                continue;
            }
            for(int octant = 7; octant >= 0; --octant)
            {
                if((source.childMask & (1 << octant)) == 0)
                    continue;
                const std::uint64_t childKey =
                    (source.spatialKey << 3u) | static_cast<std::uint64_t>(octant);
                work.push_back(MicroPair{
                    pair.deferredIndex, pair.sourcePatch, childKey});
            }
        }

        std::unordered_map<int, std::vector<char>> requestBuffers;
        unsigned long long localRequestCount = 0;
        for(const auto& entry : requestSets)
        {
            std::vector<char>& buffer = requestBuffers[entry.first];
            buffer.reserve(entry.second.size() * sizeof(FmmDescriptorRequest));
            for(const auto& key : entry.second)
            {
                FmmDescriptorRequest request;
                request.stamp = fmmPacketStamp(
                    FmmPacketKind::DescriptorRequest, topologyEpoch_);
                request.patchId = key.first;
                request.spatialKey = key.second;
                FmmPacketIO::appendPod(buffer, request);
                ++localRequestCount;
            }
        }

        unsigned long long globalRequestCount = 0;
        MPI_Allreduce(&localRequestCount, &globalRequestCount, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm_);
        if(globalRequestCount == 0ull)
        {
            if(!blocked.empty())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: unresolved pairs without requests");
            break;
        }

        std::vector<std::pair<int, std::vector<char>>> receivedRequests;
        bool descReqBudgetExceeded = false;
        const std::pair<std::size_t, std::size_t> reqBytes =
            exchangeSparseBytes(
                comm_, rank_, requestBuffers, maxRemoteBytes / 2,
                maxRemoteBytes / 2, kMicroLetTagDescRequest,
                &stats.bytesSent, &stats.bytesReceived, receivedRequests,
                descReqBudgetExceeded);
        if(descReqBudgetExceeded)
            throw UniversalError(kMicroLetBudgetFallbackError);
        stats.peakRemoteBytes = std::max(
            stats.peakRemoteBytes,
            saturatingAdd(reqBytes.first, reqBytes.second));
        std::unordered_map<int, std::vector<char>>().swap(requestBuffers);

        std::unordered_map<int, std::vector<char>> replyBuffers;
        const FmmPatchKey localPatch = fmmCompatPatchKey(rank_);
        for(const auto& message : receivedRequests)
        {
            appendDescriptorRepliesForView(
                FmmByteView{message.second.data(), message.second.size()},
                localTree, localNodeByKey_, localPatch, topologyEpoch_,
                "FmmLetPlan::executeDeferredTargets",
                replyBuffers[message.first]);
        }
        std::vector<std::pair<int, std::vector<char>>>().swap(receivedRequests);

        std::vector<std::pair<int, std::vector<char>>> receivedReplies;
        bool descRepBudgetExceeded = false;
        const std::pair<std::size_t, std::size_t> repBytes =
            exchangeSparseBytes(
                comm_, rank_, replyBuffers, maxRemoteBytes / 2,
                maxRemoteBytes / 2, kMicroLetTagDescReply,
                &stats.bytesSent, &stats.bytesReceived, receivedReplies,
                descRepBudgetExceeded);
        if(descRepBudgetExceeded)
            throw UniversalError(kMicroLetBudgetFallbackError);
        stats.peakRemoteBytes = std::max(
            stats.peakRemoteBytes,
            saturatingAdd(repBytes.first, repBytes.second));
        std::unordered_map<int, std::vector<char>>().swap(replyBuffers);

        std::unordered_map<DescriptorRequestKey, std::pair<int, unsigned int>,
                           DescriptorRequestKeyHash> replyCoverage;
        for(const auto& message : receivedReplies)
        {
            processDescriptorReplyView(
                FmmByteView{message.second.data(), message.second.size()},
                message.first, topologyEpoch_, true, false,
                "FmmLetPlan::executeDeferredTargets",
                requestSets, microDescriptors, replyCoverage);
        }
        verifyDescriptorReplyCoverage(
            requestSets, replyCoverage,
            "FmmLetPlan::executeDeferredTargets");
        pending.swap(blocked);
    }

    // Release traversal scratch before payload exchange.
    std::vector<std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>>().swap(
        coveredExact);
    std::vector<std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>>().swap(
        coveredAncestor);
    std::vector<MicroPair>().swap(pending);
    std::vector<MicroPair>().swap(work);
    std::vector<MicroPair>().swap(blocked);

    const auto interactionLess = [](const PendingInteraction& a,
                                    const PendingInteraction& b)
    {
        return std::tie(a.targetNode, a.sourcePatch, a.sourceKey) <
               std::tie(b.targetNode, b.sourcePatch, b.sourceKey);
    };
    const auto interactionEqual = [](const PendingInteraction& a,
                                     const PendingInteraction& b)
    {
        return a.targetNode == b.targetNode && a.sourcePatch == b.sourcePatch &&
               a.sourceKey == b.sourceKey;
    };
    std::sort(microM2L.begin(), microM2L.end(), interactionLess);
    if(std::adjacent_find(microM2L.begin(), microM2L.end(), interactionEqual) !=
       microM2L.end())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: duplicate micro-M2L interaction");
    std::sort(microM2P.begin(), microM2P.end(), interactionLess);
    if(std::adjacent_find(microM2P.begin(), microM2P.end(), interactionEqual) !=
       microM2P.end())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: duplicate micro-M2P interaction");
    std::sort(microP2P.begin(), microP2P.end(), interactionLess);
    if(std::adjacent_find(microP2P.begin(), microP2P.end(), interactionEqual) !=
       microP2P.end())
        throw UniversalError(
            "FmmLetPlan::executeDeferredTargets: duplicate micro-P2P interaction");

    // Deduplicate remote multipole and particle payload requests.
    std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>
        requestedMultipoleKeys;
    for(const PendingInteraction& inter : microM2L)
        requestedMultipoleKeys.insert(
            FmmRemoteNodeKey{inter.sourcePatch, inter.sourceKey});
    for(const PendingInteraction& inter : microM2P)
        requestedMultipoleKeys.insert(
            FmmRemoteNodeKey{inter.sourcePatch, inter.sourceKey});
    std::unordered_set<FmmRemoteNodeKey, FmmRemoteNodeKeyHash>
        requestedParticleKeys;
    for(const PendingInteraction& inter : microP2P)
        requestedParticleKeys.insert(
            FmmRemoteNodeKey{inter.sourcePatch, inter.sourceKey});

    std::unordered_map<int, std::vector<char>> payloadRequestBuffers;
    for(const FmmRemoteNodeKey& key : requestedMultipoleKeys)
    {
        MicroLetPayloadRequest req;
        req.patchId = key.patch.patchId;
        req.spatialKey = key.spatialKey;
        req.kind = static_cast<std::uint32_t>(FmmSubscriptionKind::Multipole);
        FmmPacketIO::appendPod(
            payloadRequestBuffers[key.patch.ownerRank], req);
    }
    for(const FmmRemoteNodeKey& key : requestedParticleKeys)
    {
        MicroLetPayloadRequest req;
        req.patchId = key.patch.patchId;
        req.spatialKey = key.spatialKey;
        req.kind = static_cast<std::uint32_t>(FmmSubscriptionKind::Particles);
        FmmPacketIO::appendPod(
            payloadRequestBuffers[key.patch.ownerRank], req);
    }

    std::vector<std::pair<int, std::vector<char>>> receivedPayloadRequests;
    bool payReqBudgetExceeded = false;
    const std::pair<std::size_t, std::size_t> payReqBytes =
        exchangeSparseBytes(
            comm_, rank_, payloadRequestBuffers, maxRemoteBytes / 2,
            maxRemoteBytes / 2, kMicroLetTagPayloadRequest,
            &stats.bytesSent, &stats.bytesReceived, receivedPayloadRequests,
            payReqBudgetExceeded);
    if(payReqBudgetExceeded)
        throw UniversalError(kMicroLetBudgetFallbackError);
    stats.peakRemoteBytes = std::max(
        stats.peakRemoteBytes,
        saturatingAdd(payReqBytes.first, payReqBytes.second));
    std::unordered_map<int, std::vector<char>>().swap(payloadRequestBuffers);

    // Size and budget-check live outgoing payloads before reserving buffers.
    std::vector<std::size_t> plannedPeerBytes(receivedPayloadRequests.size(), 0);
    std::size_t outgoingBytes = 0;
    const std::size_t multipoleElemBytes =
        multipoleWireElementBytes(compactMultipolePayload_);
    const std::size_t multipolePadBytes =
        (compactMultipolePayload_ && ((layout.coefficientCount() & 1u) != 0u)) ?
        sizeof(float) : 0u;
    const std::size_t pWireBytes = particleWireBytes(
        compactParticlePayload_, quantizedParticlePayload_);
    const std::size_t pScaleBytes = particleRecordScaleBytes(
        quantizedParticlePayload_);
    for(std::size_t msgIdx = 0; msgIdx < receivedPayloadRequests.size(); ++msgIdx)
    {
        const auto& message = receivedPayloadRequests[msgIdx];
        const FmmByteView view{message.second.data(), message.second.size()};
        if(view.size % sizeof(MicroLetPayloadRequest) != 0)
            throw UniversalError(
                "FmmLetPlan::executeDeferredTargets: malformed payload request");
        std::size_t peerBytes = 0;
        std::size_t offset = 0;
        while(offset < view.size)
        {
            const MicroLetPayloadRequest req =
                FmmPacketIO::readPod<MicroLetPayloadRequest>(view, offset);
            if(req.patchId != FMM_COMPAT_PATCH_ID)
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: invalid patch ID in payload request");
            const auto localIt = localNodeByKey_.find(req.spatialKey);
            if(localIt == localNodeByKey_.end() ||
               localIt->second >= nodes.size())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: requested local source vanished");
            const FmmNode& node = nodes[localIt->second];
            if(req.kind == static_cast<std::uint32_t>(FmmSubscriptionKind::Multipole))
            {
                if(node.particleCount() == 0)
                    continue;
                const std::size_t recBytes = saturatingAdd(
                    sizeof(MicroLetPayloadHeader),
                    saturatingAdd(
                        saturatingMultiply(layout.coefficientCount(),
                                           multipoleElemBytes),
                        multipolePadBytes));
                peerBytes = saturatingAdd(peerBytes, recBytes);
            }
            else if(req.kind == static_cast<std::uint32_t>(FmmSubscriptionKind::Particles))
            {
                if(!node.isLeaf())
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: particle request targets non-leaf");
                if(node.particleCount() == 0)
                    continue;
                const std::size_t recBytes = saturatingAdd(
                    sizeof(MicroLetPayloadHeader),
                    saturatingAdd(
                        pScaleBytes,
                        saturatingMultiply(node.particleCount(), pWireBytes)));
                peerBytes = saturatingAdd(peerBytes, recBytes);
            }
            else
            {
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: unknown payload request kind");
            }
        }
        plannedPeerBytes[msgIdx] = peerBytes;
        outgoingBytes = saturatingAdd(outgoingBytes, peerBytes);
    }
    int localOutgoingExceeded = (outgoingBytes > maxRemoteBytes / 2) ? 1 : 0;
    int globalOutgoingExceeded = 0;
    MPI_Allreduce(&localOutgoingExceeded, &globalOutgoingExceeded, 1,
                  MPI_INT, MPI_LOR, comm_);
    if(globalOutgoingExceeded != 0)
        throw UniversalError(kMicroLetBudgetFallbackError);
    stats.letMaxOutgoingBytes = std::max(
        stats.letMaxOutgoingBytes, outgoingBytes);

    std::unordered_map<int, std::vector<char>> payloadReplyBuffers;
    for(std::size_t msgIdx = 0; msgIdx < receivedPayloadRequests.size(); ++msgIdx)
    {
        if(plannedPeerBytes[msgIdx] != 0)
            payloadReplyBuffers[receivedPayloadRequests[msgIdx].first].reserve(
                plannedPeerBytes[msgIdx]);
    }
    for(std::size_t msgIdx = 0; msgIdx < receivedPayloadRequests.size(); ++msgIdx)
    {
        const auto& message = receivedPayloadRequests[msgIdx];
        const FmmByteView view{message.second.data(), message.second.size()};
        std::size_t offset = 0;
        std::vector<char>* bufferPtr = nullptr;
        while(offset < view.size)
        {
            const MicroLetPayloadRequest req =
                FmmPacketIO::readPod<MicroLetPayloadRequest>(view, offset);
            const FmmNode& node = nodes[localNodeByKey_.at(req.spatialKey)];
            if(req.kind == static_cast<std::uint32_t>(FmmSubscriptionKind::Multipole))
            {
                if(node.particleCount() == 0)
                {
                    ++stats.letOmittedMultipolePayloadCount;
                    continue;
                }
                if(bufferPtr == nullptr)
                    bufferPtr = &payloadReplyBuffers[message.first];
                MicroLetPayloadHeader header;
                header.patchId = req.patchId;
                header.spatialKey = req.spatialKey;
                header.count = static_cast<std::uint64_t>(
                    layout.coefficientCount());
                header.kind = req.kind;
                FmmPacketIO::appendPod(*bufferPtr, header);
                if(compactMultipolePayload_)
                {
                    appendFloatMultipoles(*bufferPtr,
                        localMultipoles.data() + node.multipoleOffset,
                        layout.coefficientCount());
                    if(multipolePadBytes != 0)
                    {
                        const std::uint32_t zeroPad = 0u;
                        FmmPacketIO::appendPod(*bufferPtr, zeroPad);
                    }
                }
                else
                {
                    FmmPacketIO::appendDoubles(*bufferPtr,
                        localMultipoles.data() + node.multipoleOffset,
                        layout.coefficientCount());
                }
            }
            else
            {
                if(node.particleCount() == 0)
                {
                    ++stats.letOmittedParticlePayloadCount;
                    continue;
                }
                if(bufferPtr == nullptr)
                    bufferPtr = &payloadReplyBuffers[message.first];
                MicroLetPayloadHeader header;
                header.patchId = req.patchId;
                header.spatialKey = req.spatialKey;
                header.count = static_cast<std::uint64_t>(node.particleCount());
                header.kind = req.kind;
                FmmPacketIO::appendPod(*bufferPtr, header);
                packLeafParticlesPayload(
                    localTree, node, positions, masses, cellIds, rank_,
                    compactParticlePayload_, quantizedParticlePayload_,
                    "FmmLetPlan::executeDeferredTargets", *bufferPtr);
            }
        }
        const std::size_t actualBytes =
            bufferPtr == nullptr ? std::size_t(0) : bufferPtr->size();
        if(actualBytes != plannedPeerBytes[msgIdx])
            throw UniversalError(
                "FmmLetPlan::executeDeferredTargets: payload planning mismatch");
    }
    std::vector<std::pair<int, std::vector<char>>>().swap(
        receivedPayloadRequests);

    std::size_t receiveLimit = std::min(
        maxRemoteBytes - outgoingBytes, maxRemoteBytes / 2);
    if(maxLetWaveBytes > 0)
        receiveLimit = std::min(receiveLimit, maxLetWaveBytes);
    std::vector<std::pair<int, std::vector<char>>> receivedPayloads;
    bool payRepBudgetExceeded = false;
    const std::pair<std::size_t, std::size_t> payBytes = exchangeSparseBytes(
        comm_, rank_, payloadReplyBuffers, maxRemoteBytes / 2, receiveLimit,
        kMicroLetTagPayloadReply, &stats.bytesSent, &stats.bytesReceived,
        receivedPayloads, payRepBudgetExceeded);
    if(payRepBudgetExceeded)
        throw UniversalError(kMicroLetBudgetFallbackError);
    const std::size_t payRecvBytes = payBytes.second;
    stats.letMaxIncomingBytes = std::max(stats.letMaxIncomingBytes, payRecvBytes);
    stats.peakRemoteBytes = std::max(
        stats.peakRemoteBytes, saturatingAdd(payBytes.first, payRecvBytes));
    std::unordered_map<int, std::vector<char>>().swap(payloadReplyBuffers);

    // Decode received payloads into lookup maps keyed by (sourcePatch, spatialKey).
    std::vector<double> decodedMultipoleCoefficients;
    if(compactMultipolePayload_)
    {
        const std::size_t coeffSlots = saturatingMultiply(
            requestedMultipoleKeys.size(), layout.coefficientCount());
        const std::size_t neededDecodedBytes = saturatingMultiply(
            coeffSlots, sizeof(double));
        bool localDecodeExceeded =
            coeffSlots == std::numeric_limits<std::size_t>::max() ||
            neededDecodedBytes == std::numeric_limits<std::size_t>::max() ||
            neededDecodedBytes > maxRemoteBytes - payRecvBytes;
        if(!localDecodeExceeded)
        {
            decodedMultipoleCoefficients.reserve(coeffSlots);
            const std::size_t allocatedDecodedBytes = saturatingMultiply(
                decodedMultipoleCoefficients.capacity(), sizeof(double));
            if(allocatedDecodedBytes == std::numeric_limits<std::size_t>::max() ||
               allocatedDecodedBytes > maxRemoteBytes - payRecvBytes)
            {
                localDecodeExceeded = true;
            }
        }
        int localExceeded = localDecodeExceeded ? 1 : 0;
        int globalExceeded = 0;
        MPI_Allreduce(&localExceeded, &globalExceeded, 1,
                      MPI_INT, MPI_LOR, comm_);
        if(globalExceeded != 0)
            throw UniversalError(kMicroLetBudgetFallbackError);
    }
    std::unordered_map<FmmRemoteNodeKey, const double*, FmmRemoteNodeKeyHash>
        remoteMultipoleMap;
    std::unordered_map<FmmRemoteNodeKey, RemoteParticlePayload, FmmRemoteNodeKeyHash>
        remoteParticleMap;
    remoteMultipoleMap.reserve(requestedMultipoleKeys.size());
    remoteParticleMap.reserve(requestedParticleKeys.size());

    for(const auto& message : receivedPayloads)
    {
        const FmmByteView view{message.second.data(), message.second.size()};
        std::size_t offset = 0;
        while(offset < view.size)
        {
            const MicroLetPayloadHeader header =
                FmmPacketIO::readPod<MicroLetPayloadHeader>(view, offset);
            if(header.patchId != FMM_COMPAT_PATCH_ID)
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: invalid patch ID in payload");
            const FmmPatchKey sourcePatch{message.first, header.patchId};
            const FmmRemoteNodeKey key{sourcePatch, header.spatialKey};
            const auto patchIt = microDescriptors.find(sourcePatch);
            if(patchIt == microDescriptors.end())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: decoded payload patch vanished");
            const auto descIt = patchIt->second.find(header.spatialKey);
            if(descIt == patchIt->second.end())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: decoded payload descriptor vanished");
            if(header.kind == static_cast<std::uint32_t>(FmmSubscriptionKind::Multipole))
            {
                if(requestedMultipoleKeys.count(key) == 0)
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: unsolicited multipole payload");
                if(header.count != static_cast<std::uint64_t>(
                       layout.coefficientCount()))
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: multipole order mismatch");
                const std::size_t count = static_cast<std::size_t>(header.count);
                const double* coefficients = nullptr;
                if(compactMultipolePayload_)
                {
                    if(count > FmmPacketIO::remaining(view, offset) / sizeof(float))
                        throw UniversalError(
                            "FmmLetPlan::executeDeferredTargets: truncated compact multipole");
                    const float* compactCoeffs =
                        packetArray<float>(view, offset, count);
                    const std::size_t coeffOffset =
                        decodedMultipoleCoefficients.size();
                    if(count > decodedMultipoleCoefficients.capacity() - coeffOffset)
                        throw UniversalError(
                            "FmmLetPlan::executeDeferredTargets: excess decoded multipole payload");
                    decodedMultipoleCoefficients.resize(coeffOffset + count);
                    for(std::size_t i = 0; i < count; ++i)
                    {
                        const double converted = compactCoeffs[i];
                        if(!std::isfinite(converted))
                            throw UniversalError(
                                "FmmLetPlan::executeDeferredTargets: malformed compact multipole");
                        decodedMultipoleCoefficients[coeffOffset + i] = converted;
                    }
                    coefficients =
                        decodedMultipoleCoefficients.data() + coeffOffset;
                    offset += count * sizeof(float);
                    if(multipolePadBytes != 0)
                    {
                        if(FmmPacketIO::remaining(view, offset) < multipolePadBytes)
                            throw UniversalError(
                                "FmmLetPlan::executeDeferredTargets: truncated multipole padding");
                        offset += multipolePadBytes;
                    }
                }
                else
                {
                    if(count > FmmPacketIO::remaining(view, offset) / sizeof(double))
                        throw UniversalError(
                            "FmmLetPlan::executeDeferredTargets: truncated multipole payload");
                    coefficients = packetArray<double>(view, offset, count);
                    offset += count * sizeof(double);
                }
                if(!remoteMultipoleMap.emplace(key, coefficients).second)
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: duplicate multipole payload");
            }
            else if(header.kind == static_cast<std::uint32_t>(FmmSubscriptionKind::Particles))
            {
                if(requestedParticleKeys.count(key) == 0)
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: unsolicited particle payload");
                const RemoteParticlePayload payload = decodeLeafParticlesPayload(
                    view, offset, message.first, sourcePatch, header.spatialKey,
                    std::numeric_limits<std::uint32_t>::max(), header.count,
                    descIt->second, compactParticlePayload_,
                    quantizedParticlePayload_,
                    "FmmLetPlan::executeDeferredTargets");
                if(!remoteParticleMap.emplace(key, payload).second)
                    throw UniversalError(
                        "FmmLetPlan::executeDeferredTargets: duplicate particle payload");
            }
            else
            {
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: unknown payload kind");
            }
        }
    }
    const std::size_t decodedCoeffBytes = saturatingMultiply(
        decodedMultipoleCoefficients.capacity(), sizeof(double));
    stats.peakRemoteBytes = std::max(
        stats.peakRemoteBytes, saturatingAdd(payRecvBytes, decodedCoeffBytes));
    stats.letExchangeSeconds += elapsed(exchangeStart);

    // Execute micro-M2L directly into localLocals_ (before FmmPasses::downward).
    const Clock::time_point m2lStart = Clock::now();
    const bool useDirectOrder2M2L = layout.order() == 2;
    std::vector<double> derivativeScratch;
    std::vector<double> uncachedOperator;
    if(!useDirectOrder2M2L && !microM2L.empty())
    {
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    }
    std::uint64_t executedM2L = 0;
    std::uint64_t inactiveM2L = 0;
    for(const PendingInteraction& inter : microM2L)
    {
        const FmmRemoteNodeKey key{inter.sourcePatch, inter.sourceKey};
        const auto coeffIt = remoteMultipoleMap.find(key);
        if(coeffIt == remoteMultipoleMap.end() || coeffIt->second == nullptr)
        {
            ++inactiveM2L;
            continue;
        }
        const FmmRemoteNodeDescriptor& sourceDesc =
            microDescriptors.at(inter.sourcePatch).at(inter.sourceKey);
        const FmmNode& targetNode = nodes[inter.targetNode];
        if(useDirectOrder2M2L)
        {
            const Vector3D displacement =
                targetNode.center - sourceDesc.centerVector();
            FmmKernels::translateM2LOrder2Direct(
                displacement, coeffIt->second,
                localLocals.data() + targetNode.localOffset);
        }
        else
        {
            FmmNode sourceNode;
            sourceNode.center = sourceDesc.centerVector();
            sourceNode.halfSize = sourceDesc.halfSize;
            sourceNode.radius = sourceDesc.geometricRadius();
            if(inter.sourcePatch.ownerRank < 0 ||
               static_cast<std::size_t>(inter.sourcePatch.ownerRank) >=
                   remoteLatticeRoots_.size())
                throw UniversalError(
                    "FmmLetPlan::executeDeferredTargets: missing remote lattice root");
            const RemoteLatticeRoot& latticeRoot =
                remoteLatticeRoots_[static_cast<std::size_t>(
                    inter.sourcePatch.ownerRank)];
            applyRemoteLatticeMetadata(latticeRoot.latticeId,
                                       latticeRoot.center,
                                       latticeRoot.halfUnits,
                                       inter.sourceKey, sourceNode);
            const FmmM2LOperatorCache::PreparedGeometry geometry =
                FmmM2LOperatorCache::prepare(sourceNode, targetNode);
            const std::vector<double>* coefficients =
                operatorCache.findPrepared(geometry);
            if(coefficients == nullptr ||
               coefficients->size() != layout.m2lTerms().size())
            {
                FmmKernels::computeM2LOperator(
                    geometry.direction, layout, derivativeScratch,
                    uncachedOperator);
                coefficients = &uncachedOperator;
            }
            FmmKernels::translateM2LRaw(
                sourceNode, targetNode, layout, coeffIt->second,
                localLocals, *coefficients, geometry.inverseScale);
        }
        ++executedM2L;
    }
    stats.m2lCount += executedM2L;
    stats.letM2LCount += executedM2L;
    stats.letInactiveM2LCount += inactiveM2L;
    stats.letM2LSeconds += elapsed(m2lStart);

    // Execute micro-M2P directly into acceleration and positiveKernelPotential.
    const Clock::time_point m2pStart = Clock::now();
    std::vector<double> m2pScratch;
    if(layout.order() != 2 && layout.order() != 3 && !microM2P.empty())
        m2pScratch.reserve(layout.coefficientCount());
    std::uint64_t evaluatedM2P = 0;
    std::uint64_t inactiveM2P = 0;
    for(const PendingInteraction& inter : microM2P)
    {
        const FmmRemoteNodeKey key{inter.sourcePatch, inter.sourceKey};
        const auto coeffIt = remoteMultipoleMap.find(key);
        if(coeffIt == remoteMultipoleMap.end() || coeffIt->second == nullptr)
        {
            ++inactiveM2P;
            continue;
        }
        const Vector3D sourceCenter =
            microDescriptors.at(inter.sourcePatch).at(inter.sourceKey).centerVector();
        evaluatedM2P += evaluateLeafM2P(
            localTree, nodes[inter.targetNode], positions, sourceCenter,
            layout, coeffIt->second, particleTargetMask_, acceleration,
            positiveKernelPotential, m2pScratch);
    }
    stats.letM2PCount += evaluatedM2P;
    stats.letInactiveM2PCount += inactiveM2P;
    stats.letM2PSeconds += elapsed(m2pStart);

    // Execute micro-P2P directly into acceleration and positiveKernelPotential.
    const Clock::time_point p2pStart = Clock::now();
    bool coincidentDistinctBodies = false;
    std::uint64_t executedP2PBlocks = 0;
    std::uint64_t inactiveP2PBlocks = 0;
    std::uint64_t executedP2PPairs = 0;
    RemoteP2PBlockScratch p2pScratch;
    for(const PendingInteraction& inter : microP2P)
    {
        const FmmRemoteNodeKey key{inter.sourcePatch, inter.sourceKey};
        const auto partIt = remoteParticleMap.find(key);
        if(partIt == remoteParticleMap.end() || partIt->second.particleCount == 0)
        {
            ++inactiveP2PBlocks;
            continue;
        }
        executedP2PPairs += executeRemoteP2PBlock(
            localTree, nodes[inter.targetNode], positions, partIt->second,
            particleTargetMask_, rank_, false, p2pScratch,
            acceleration, positiveKernelPotential, coincidentDistinctBodies);
        ++executedP2PBlocks;
    }
    if(coincidentDistinctBodies)
        abortLetInvariant(comm_,
            "FmmLetPlan::executeDeferredTargets: coincident distinct MPI bodies");
    stats.p2pBlockCount += executedP2PBlocks;
    stats.letP2PBlockCount += executedP2PBlocks;
    stats.letInactiveP2PBlockCount += inactiveP2PBlocks;
    stats.p2pPairCount += executedP2PPairs;
    stats.letP2PPairCount += executedP2PPairs;
    stats.letP2PSeconds += elapsed(p2pStart);
}

void FmmLetPlan::beginExecute(
    std::size_t wave,
    const FmmTree& localTree,
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const std::vector<std::uint64_t>& cellIds,
    const FmmTaylorExpansion& layout,
    const std::vector<double>& localMultipoles,
    const std::vector<double>& localLocals,
    const std::vector<Vector3D>& acceleration,
    const std::vector<double>* positiveKernelPotential,
    std::size_t maxRemoteBytes,
    FmmSolveStats& stats)
{
    const Clock::time_point start = Clock::now();
    if(executePending_ || pendingExchange_.active())
        throw UniversalError("FmmLetPlan::beginExecute: exchange already active");
    if(comm_ == MPI_COMM_NULL || topologyEpoch_ == 0)
        throw UniversalError("FmmLetPlan::beginExecute: LET plan is not initialized");
    if(positions.size() != masses.size() || positions.size() != cellIds.size() ||
       acceleration.size() != positions.size() ||
       localTree.particleOrder().size() != positions.size() ||
       (positiveKernelPotential != nullptr &&
        positiveKernelPotential->size() != positions.size()))
        throw UniversalError("FmmLetPlan::beginExecute: inconsistent particle or output storage");
    if(layout.coefficientCount() == 0 ||
       localTree.nodes().size() > std::numeric_limits<std::size_t>::max() /
                                  layout.coefficientCount())
        throw UniversalError("FmmLetPlan::beginExecute: expansion storage overflow");
    const std::size_t expectedExpansionSize =
        localTree.nodes().size() * layout.coefficientCount();
    if(localMultipoles.size() != expectedExpansionSize ||
       localLocals.size() != expectedExpansionSize)
        throw UniversalError("FmmLetPlan::beginExecute: inconsistent expansion storage");
    if(maxRemoteBytes < 2)
        throw UniversalError("FmmLetPlan::beginExecute: remote memory budget is too small");
    if(m2lInteractions_.size() > std::numeric_limits<std::uint32_t>::max() ||
       p2pInteractions_.size() > std::numeric_limits<std::uint32_t>::max() ||
       m2pInteractions_.size() > std::numeric_limits<std::uint32_t>::max())
        throw UniversalError("FmmLetPlan::beginExecute: interaction plan is too large");
    if(wave >= waveCount_)
        throw UniversalError("FmmLetPlan::beginExecute: wave index out of range");
    if(targetNodeMask_ != nullptr &&
       targetNodeMask_->size() != localTree.nodes().size())
        throw UniversalError("FmmLetPlan::beginExecute: target mask does not match the tree");
    if(particleTargetMask_ != nullptr &&
       particleTargetMask_->size() != positions.size())
        throw UniversalError(
            "FmmLetPlan::beginExecute: particle target mask does not match the particles");
    // stats is reset per solve, but the plan survives warm solves that skip
    // build(), so restate the wave count here rather than only at build time.
    stats.letWaveCount = waveCount_;
    stats.letParticlePayloadCompacted = compactParticlePayload_;
    stats.letParticlePayloadQuantized = quantizedParticlePayload_;
    stats.letMultipolePayloadCompacted = compactMultipolePayload_;
    // Only this wave's interactions are active; the rest belong to other waves
    // and must not run here, or they would be applied more than once.
    activeM2LInteractionIndices_.clear();
    activeP2PInteractionIndices_.clear();
    activeM2PInteractionIndices_.clear();
    activeM2LSourceFlags_.assign(m2lSources_.size(), 0u);
    activeP2PSourceFlags_.assign(p2pSources_.size(), 0u);
    const std::pair<std::size_t, std::size_t> m2lTargetRange =
        m2lTargetWaveRanges_[wave];
    for(std::size_t r = m2lTargetRange.first;
        r < m2lTargetRange.second; ++r)
    {
        const InteractionTargetRange& range = m2lTargetRanges_[r];
        if(range.targetNode >= localTree.nodes().size() ||
           range.begin > range.end || range.end > m2lInteractions_.size())
            throw UniversalError("FmmLetPlan::beginExecute: invalid M2L target");
        if(localTree.nodes()[range.targetNode].particleCount() == 0)
        {
            stats.letInactiveM2LCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        if(targetNodeMask_ != nullptr &&
           (*targetNodeMask_)[range.targetNode] == 0)
        {
            stats.letTargetPrunedM2LCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        for(std::uint32_t i = range.begin; i < range.end; ++i)
        {
            activeM2LInteractionIndices_.push_back(i);
            const std::uint32_t sourceIndex = m2lInteractions_[i].sourceIndex;
            if(sourceIndex >= activeM2LSourceFlags_.size())
                throw UniversalError(
                    "FmmLetPlan::beginExecute: invalid active M2L source");
            activeM2LSourceFlags_[sourceIndex] = 1u;
        }
    }
    const std::pair<std::size_t, std::size_t> p2pTargetRange =
        p2pTargetWaveRanges_[wave];
    for(std::size_t r = p2pTargetRange.first;
        r < p2pTargetRange.second; ++r)
    {
        const InteractionTargetRange& range = p2pTargetRanges_[r];
        if(range.targetNode >= localTree.nodes().size() ||
           range.begin > range.end || range.end > p2pInteractions_.size())
            throw UniversalError("FmmLetPlan::beginExecute: invalid P2P target");
        if(localTree.nodes()[range.targetNode].particleCount() == 0)
        {
            stats.letInactiveP2PBlockCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        if(targetNodeMask_ != nullptr &&
           (*targetNodeMask_)[range.targetNode] == 0)
        {
            stats.letTargetPrunedP2PBlockCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        for(std::uint32_t i = range.begin; i < range.end; ++i)
        {
            activeP2PInteractionIndices_.push_back(i);
            const std::uint32_t sourceIndex = p2pInteractions_[i].sourceIndex;
            if(sourceIndex >= activeP2PSourceFlags_.size())
                throw UniversalError(
                    "FmmLetPlan::beginExecute: invalid active P2P source");
            activeP2PSourceFlags_[sourceIndex] = 1u;
        }
    }
    const std::pair<std::size_t, std::size_t> m2pTargetRange =
        m2pTargetWaveRanges_[wave];
    for(std::size_t r = m2pTargetRange.first;
        r < m2pTargetRange.second; ++r)
    {
        const InteractionTargetRange& range = m2pTargetRanges_[r];
        if(range.targetNode >= localTree.nodes().size() ||
           range.begin > range.end || range.end > m2pInteractions_.size())
            throw UniversalError("FmmLetPlan::beginExecute: invalid M2P target");
        if(localTree.nodes()[range.targetNode].particleCount() == 0)
        {
            stats.letInactiveM2PCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        if(targetNodeMask_ != nullptr &&
           (*targetNodeMask_)[range.targetNode] == 0)
        {
            stats.letTargetPrunedM2PCount +=
                static_cast<std::uint64_t>(range.end - range.begin);
            continue;
        }
        for(std::uint32_t i = range.begin; i < range.end; ++i)
        {
            activeM2PInteractionIndices_.push_back(i);
            const std::uint32_t sourceIndex = m2pInteractions_[i].sourceIndex;
            if(sourceIndex >= activeM2LSourceFlags_.size())
                throw UniversalError(
                    "FmmLetPlan::beginExecute: invalid active M2P source");
            activeM2LSourceFlags_[sourceIndex] = 1u;
        }
    }
    pendingProgressCallCount_ = 0;
    pendingProgressIncompleteCount_ = 0;
    pendingCompletionProgressCall_ = 0;

    // The retained topology is a safe superset: after particles move, most of
    // its target leaves are empty. Tell each source owner exactly which of its
    // retained subscription slots still feed an occupied target. Slot IDs are
    // four bytes and are exchanged before the much larger particle payload,
    // avoiding wire, decode, and packing work for inactive target branches.
    std::unordered_map<int, std::vector<char>> activeRequestBuffers;
    int lastRequestOwner = -1;
    std::vector<char>* lastRequestBuffer = nullptr;
    const auto appendActiveRequest = [&](int ownerRank,
                                         std::uint32_t ownerSubscriptionIndex)
    {
        if(ownerRank < 0 || ownerRank == rank_ ||
           ownerSubscriptionIndex ==
               std::numeric_limits<std::uint32_t>::max())
            throw UniversalError(
                "FmmLetPlan::beginExecute: invalid active subscription slot");
        if(ownerRank != lastRequestOwner || lastRequestBuffer == nullptr)
        {
            lastRequestOwner = ownerRank;
            lastRequestBuffer = &activeRequestBuffers[ownerRank];
        }
        FmmPacketIO::appendPod(*lastRequestBuffer,
                               ownerSubscriptionIndex);
    };
    for(std::size_t i = 0; i < activeM2LSourceFlags_.size(); ++i)
    {
        if(activeM2LSourceFlags_[i] == 0)
            continue;
        const M2LSource& source = m2lSources_[i];
        appendActiveRequest(source.sourcePatch.ownerRank,
                            source.ownerSubscriptionIndex);
    }
    for(std::size_t i = 0; i < activeP2PSourceFlags_.size(); ++i)
    {
        if(activeP2PSourceFlags_[i] == 0)
            continue;
        const RemoteSource& source = p2pSources_[i];
        appendActiveRequest(source.sourcePatch.ownerRank,
                            source.ownerSubscriptionIndex);
    }

    FmmPeerExchangeResult receivedActiveRequests = exchange_.exchangeBytes(
        activeRequestBuffers, &stats.bytesSent, &stats.bytesReceived,
        maxRemoteBytes);
    std::unordered_map<int, std::vector<std::uint32_t>>
        activeSubscriptionsByRank;
    std::vector<unsigned char> seen;
    for(const FmmReceivedMessage& message :
        receivedActiveRequests.messages())
    {
        const FmmByteView view = receivedActiveRequests.view(message);
        if(view.size % sizeof(std::uint32_t) != 0)
            throw UniversalError(
                "FmmLetPlan::beginExecute: malformed active subscription request");
        const auto retainedIt = subscriptionsReceived_.find(message.source);
        if(retainedIt == subscriptionsReceived_.end())
            throw UniversalError(
                "FmmLetPlan::beginExecute: request from unknown subscriber");
        std::vector<std::uint32_t>& activeSlots =
            activeSubscriptionsByRank[message.source];
        activeSlots.reserve(view.size / sizeof(std::uint32_t));
        if(seen.size() < retainedIt->second.size())
            seen.resize(retainedIt->second.size(), 0u);
        std::size_t offset = 0;
        while(offset < view.size)
        {
            const std::uint32_t slot =
                FmmPacketIO::readPod<std::uint32_t>(view, offset);
            if(slot >= retainedIt->second.size() || seen[slot] != 0)
                throw UniversalError(
                    "FmmLetPlan::beginExecute: invalid or duplicate active subscription slot");
            const ResolvedSubscription& resolved = retainedIt->second[slot];
            if(resolved.subscription.ownerSubscriptionIndex != slot ||
               resolved.subscription.waveIndex < 0 ||
               static_cast<std::size_t>(resolved.subscription.waveIndex) != wave)
                throw UniversalError(
                    "FmmLetPlan::beginExecute: active subscription slot mismatch");
            seen[slot] = 1u;
            activeSlots.push_back(slot);
        }
        for(std::uint32_t slot : activeSlots)
            seen[slot] = 0u;
    }
    std::unordered_map<int, std::vector<char>>().swap(activeRequestBuffers);
    receivedActiveRequests.releaseStorage();

    std::unordered_map<int, std::size_t> plannedBytesByRank;
    std::size_t outgoingBytes = 0;
    for(const auto& entry : activeSubscriptionsByRank)
    {
        const auto retainedIt = subscriptionsReceived_.find(entry.first);
        if(retainedIt == subscriptionsReceived_.end())
            throw UniversalError(
                "FmmLetPlan::execute: active subscriber disappeared");
        std::size_t peerBytes = 0;
        for(std::uint32_t slot : entry.second)
        {
            if(slot >= retainedIt->second.size())
                throw UniversalError(
                    "FmmLetPlan::execute: active subscription slot vanished");
            const ResolvedSubscription& resolved = retainedIt->second[slot];
            const FmmSubscription& subscription = resolved.subscription;
            if(resolved.localNodeIndex >= localTree.nodes().size())
                throw UniversalError(
                    "FmmLetPlan::execute: subscribed source node vanished");
            const FmmNode& node = localTree.nodes()[resolved.localNodeIndex];
            std::size_t payload = 0;
            if(subscription.kind == static_cast<int>(FmmSubscriptionKind::Multipole))
            {
                if(node.particleCount() == 0)
                {
                    ++stats.letOmittedMultipolePayloadCount;
                    continue;
                }
                const std::size_t wireBytes = multipoleWireElementBytes(
                    compactMultipolePayload_);
                if(layout.coefficientCount() >
                   std::numeric_limits<std::size_t>::max() / wireBytes)
                    throw UniversalError("FmmLetPlan::execute: multipole payload overflow");
                payload = layout.coefficientCount() * wireBytes;
            }
            else if(subscription.kind == static_cast<int>(FmmSubscriptionKind::Particles))
            {
                if(!node.isLeaf())
                    throw UniversalError("FmmLetPlan::execute: particle subscription targets non-leaf");
                if(node.particleCount() == 0)
                {
                    ++stats.letOmittedParticlePayloadCount;
                    continue;
                }
                const std::size_t wireBytes = particleWireBytes(
                    compactParticlePayload_, quantizedParticlePayload_);
                if(node.particleCount() >
                   std::numeric_limits<std::size_t>::max() / wireBytes)
                    throw UniversalError("FmmLetPlan::execute: particle payload overflow");
                payload = node.particleCount() * wireBytes;
                const std::size_t scaleBytes = particleRecordScaleBytes(
                    quantizedParticlePayload_);
                if(payload > std::numeric_limits<std::size_t>::max() -
                              scaleBytes)
                    throw UniversalError(
                        "FmmLetPlan::execute: particle scale payload overflow");
                payload += scaleBytes;
            }
            else
            {
                throw UniversalError("FmmLetPlan::execute: unknown subscription kind");
            }
            const std::size_t headerBytes = payloadHeaderBytes(
                compactMultipolePayload_);
            if(headerBytes >
                   std::numeric_limits<std::size_t>::max() - payload ||
               peerBytes > std::numeric_limits<std::size_t>::max() -
                           headerBytes - payload)
                throw UniversalError("FmmLetPlan::execute: outgoing payload overflow");
            peerBytes += headerBytes + payload;
        }
        if(outgoingBytes > std::numeric_limits<std::size_t>::max() - peerBytes)
            throw UniversalError("FmmLetPlan::execute: total outgoing payload overflow");
        plannedBytesByRank[entry.first] = peerBytes;
        outgoingBytes += peerBytes;
    }
    if(outgoingBytes > maxRemoteBytes / 2)
    {
        char detail[512];
        std::snprintf(detail, sizeof(detail),
            "outgoingBytes=%zu maxRemoteBytes=%zu outgoingLimit=%zu",
            outgoingBytes, maxRemoteBytes, maxRemoteBytes / 2);
        abortLetInvariant(comm_,
            "FmmLetPlan::execute: outgoing LET payload exceeds memory budget",
            detail);
    }
    stats.letMaxOutgoingBytes = std::max(
        stats.letMaxOutgoingBytes, outgoingBytes);
    stats.letPayloadPlanningSeconds += elapsed(start);

    const Clock::time_point packingStart = Clock::now();
    std::unordered_map<int, std::vector<char>> sendBuffers;
    for(const auto& entry : plannedBytesByRank)
        sendBuffers[entry.first].reserve(entry.second);
    for(const auto& entry : activeSubscriptionsByRank)
    {
        const auto retainedIt = subscriptionsReceived_.find(entry.first);
        if(retainedIt == subscriptionsReceived_.end())
            throw UniversalError(
                "FmmLetPlan::execute: active packing subscriber disappeared");
        std::vector<char>& buffer = sendBuffers[entry.first];
        for(std::uint32_t slot : entry.second)
        {
            if(slot >= retainedIt->second.size())
                throw UniversalError(
                    "FmmLetPlan::execute: active packing slot vanished");
            const ResolvedSubscription& resolved = retainedIt->second[slot];
            const FmmSubscription& subscription = resolved.subscription;
            if(resolved.localNodeIndex >= localTree.nodes().size())
                throw UniversalError(
                    "FmmLetPlan::execute: active packing node vanished");
            const FmmNode& node = localTree.nodes()[resolved.localNodeIndex];
            if(node.particleCount() == 0)
                continue;
            const auto appendHeader = [&](std::size_t count)
            {
                if(compactMultipolePayload_)
                {
                    if(count > static_cast<std::size_t>(
                           std::numeric_limits<std::uint32_t>::max()))
                        throw UniversalError(
                            "FmmLetPlan::execute: compact payload count overflow");
                    FmmCompactPayloadRecordHeader header;
                    header.receiverSourceIndex =
                        subscription.receiverSourceIndex;
                    header.count = static_cast<std::uint32_t>(count);
                    header.kind = static_cast<std::uint32_t>(
                        subscription.kind);
                    FmmPacketIO::appendPod(buffer, header);
                }
                else
                {
                    FmmPayloadRecordHeader header;
                    header.stamp = fmmPacketStamp(FmmPacketKind::LetPayload,
                                                  topologyEpoch_);
                    header.patchId = subscription.patchId;
                    header.spatialKey = subscription.spatialKey;
                    header.count = static_cast<std::uint64_t>(count);
                    header.kind = subscription.kind;
                    header.waveIndex = subscription.waveIndex;
                    FmmPacketIO::appendPod(buffer, header);
                }
            };
            if(subscription.kind == static_cast<int>(FmmSubscriptionKind::Multipole))
            {
                appendHeader(layout.coefficientCount());
                if(compactMultipolePayload_)
                    appendFloatMultipoles(buffer,
                        localMultipoles.data() + node.multipoleOffset,
                        layout.coefficientCount());
                else
                    FmmPacketIO::appendDoubles(buffer,
                        localMultipoles.data() + node.multipoleOffset,
                        layout.coefficientCount());
            }
            else
            {
                appendHeader(node.particleCount());
                packLeafParticlesPayload(
                    localTree, node, positions, masses, cellIds, rank_,
                    compactParticlePayload_, quantizedParticlePayload_,
                    "FmmLetPlan::execute", buffer);
            }
        }
        if(buffer.size() != plannedBytesByRank[entry.first])
            throw UniversalError("FmmLetPlan::execute: payload planning mismatch");
    }
    stats.letPayloadPackingSeconds += elapsed(packingStart);
    std::unordered_map<int, std::vector<std::uint32_t>>().swap(
        activeSubscriptionsByRank);

    std::size_t sendCapacityBytes = 0;
    for(const auto& entry : sendBuffers)
    {
        if(entry.second.capacity() >
           std::numeric_limits<std::size_t>::max() - sendCapacityBytes)
            throw UniversalError("FmmLetPlan::execute: send capacity overflow");
        sendCapacityBytes += entry.second.capacity();
    }
    stats.letMaxSendCapacityBytes = std::max(
        stats.letMaxSendCapacityBytes, sendCapacityBytes);
    if(sendCapacityBytes > maxRemoteBytes - outgoingBytes)
    {
        char detail[512];
        std::snprintf(detail, sizeof(detail),
            "sendCapacityBytes=%zu outgoingBytes=%zu maxRemoteBytes=%zu "
            "remainingBudget=%zu",
            sendCapacityBytes, outgoingBytes, maxRemoteBytes,
            maxRemoteBytes - outgoingBytes);
        abortLetInvariant(comm_,
            "FmmLetPlan::execute: MPI send scratch exceeds memory budget",
            detail);
    }

    // The per-peer payload and contiguous MPI send scratch coexist during
    // the neighborhood collective. Bound both, then release the per-peer
    // payload before decoding so wire and decoded payload are the only copies.
    const std::size_t receiveLimit = std::min(
        maxRemoteBytes - sendCapacityBytes - outgoingBytes,
        maxRemoteBytes / 2);
    FmmPeerExchangeTimings exchangeTimings;
    exchange_.beginExchangeBytes(
        sendBuffers, pendingExchange_, receiveLimit,
        maxRemoteBytes - sendCapacityBytes, &exchangeTimings);
    stats.letPayloadFlattenSeconds += exchangeTimings.flattenSeconds;
    stats.letCountExchangeSeconds += exchangeTimings.countExchangeSeconds;
    stats.letReceiveSetupSeconds += exchangeTimings.receiveSetupSeconds;
    stats.letPayloadLaunchSeconds += exchangeTimings.payloadLaunchSeconds;
    stats.peakRemoteBytes = std::max(stats.peakRemoteBytes,
        sendCapacityBytes + pendingExchange_.bytesOwned());
    const Clock::time_point releaseStart = Clock::now();
    std::unordered_map<int, std::vector<char>>().swap(sendBuffers);
    stats.letPayloadReleaseSeconds += elapsed(releaseStart);

    pendingMaxRemoteBytes_ = maxRemoteBytes;
    pendingExchangePreparationSeconds_ = elapsed(start);
    stats.letPreparationSeconds += pendingExchangePreparationSeconds_;
    executePending_ = true;
}

void FmmLetPlan::progressExecute()
{
    if(!executePending_)
        return;
    ++pendingProgressCallCount_;
    if(!pendingExchange_.progress())
    {
        ++pendingProgressIncompleteCount_;
        return;
    }
    if(pendingCompletionProgressCall_ == 0)
        pendingCompletionProgressCall_ = pendingProgressCallCount_;
}

void FmmLetPlan::finishExecute(
    std::size_t wave,
    const FmmTree& localTree,
    const std::vector<Vector3D>& positions,
    const FmmTaylorExpansion& layout,
    std::vector<double>& localLocals,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    FmmM2LOperatorCache& operatorCache,
    std::size_t maxRemoteBytes,
    std::size_t maxOperatorCacheBytes,
    FmmSolveStats& stats)
{
    if(!executePending_ || maxRemoteBytes != pendingMaxRemoteBytes_)
        throw UniversalError(
            "FmmLetPlan::finishExecute: no matching active exchange");
    const Clock::time_point finishStart = Clock::now();
    const bool completedBeforeFinish = pendingExchange_.completedByProgress();
    FmmPeerExchangeResult received = pendingExchange_.wait(
        &stats.bytesSent, &stats.bytesReceived);
    stats.letPayloadLifetimeSeconds +=
        pendingExchange_.payloadLifetimeSeconds();
    stats.letResidualWaitSeconds += pendingExchange_.residualWaitSeconds();
    stats.letProgressCallCount += pendingProgressCallCount_;
    stats.letProgressIncompleteCount += pendingProgressIncompleteCount_;
    stats.letCompletionProgressCall += pendingCompletionProgressCall_;
    stats.letCompletedBeforeFinishCount += completedBeforeFinish ? 1u : 0u;
    executePending_ = false;
    if(particleTargetMask_ != nullptr &&
       particleTargetMask_->size() != positions.size())
        throw UniversalError(
            "FmmLetPlan::finishExecute: particle target mask does not match the particles");
    const std::size_t exchangeWorkspaceBytes = pendingExchange_.bytesOwned();
    const std::size_t receivedWorkspaceBytes = received.bytesOwned();
    stats.letMaxIncomingBytes = std::max(
        stats.letMaxIncomingBytes, received.totalBytes());
    const std::size_t wireWorkspaceBytes = saturatingAdd(
        exchangeWorkspaceBytes, receivedWorkspaceBytes);
    if(wireWorkspaceBytes == std::numeric_limits<std::size_t>::max() ||
       wireWorkspaceBytes > maxRemoteBytes)
    {
        char detail[512];
        std::snprintf(detail, sizeof(detail),
            "wireWorkspaceBytes=%zu maxRemoteBytes=%zu "
            "exchangeWorkspaceBytes=%zu receivedWorkspaceBytes=%zu",
            wireWorkspaceBytes, maxRemoteBytes, exchangeWorkspaceBytes,
            receivedWorkspaceBytes);
        abortLetInvariant(comm_,
            "FmmLetPlan::finishExecute: exchange workspace exceeds memory budget",
            detail);
    }
    stats.peakRemoteBytes = std::max(
        stats.peakRemoteBytes, wireWorkspaceBytes);
    stats.letMaxWavePayloadBytes = std::max(
        stats.letMaxWavePayloadBytes, receivedWorkspaceBytes);

    // Owners answer only the active slot request sent at beginExecute(). Use
    // that exact upper bound for decoded storage instead of reserving for the
    // much larger persistent topology superset.
    const std::size_t expectedMultipoleRecords =
        static_cast<std::size_t>(std::count(
            activeM2LSourceFlags_.begin(), activeM2LSourceFlags_.end(), 1u));
    const std::size_t expectedParticleRecords =
        static_cast<std::size_t>(std::count(
            activeP2PSourceFlags_.begin(), activeP2PSourceFlags_.end(), 1u));
    std::size_t decodedRequestedBytes = 0;
    const auto addRequestedBytes = [&](std::size_t count, std::size_t elementSize)
    {
        const std::size_t bytes = saturatingMultiply(count, elementSize);
        decodedRequestedBytes = saturatingAdd(decodedRequestedBytes, bytes);
    };
    addRequestedBytes(expectedMultipoleRecords, sizeof(RemoteMultipolePayload));
    addRequestedBytes(expectedParticleRecords, sizeof(RemoteParticlePayload));
    if(compactMultipolePayload_)
    {
        const std::size_t coefficientSlots = saturatingMultiply(
            expectedMultipoleRecords, layout.coefficientCount());
        addRequestedBytes(coefficientSlots, sizeof(double));
    }
    addRequestedBytes(m2lSources_.size(), sizeof(const double*));
    addRequestedBytes(p2pSources_.size(),
                      sizeof(const RemoteParticlePayload*));
    if(decodedRequestedBytes == std::numeric_limits<std::size_t>::max() ||
       decodedRequestedBytes > maxRemoteBytes - wireWorkspaceBytes)
    {
        char detail[512];
        std::snprintf(detail, sizeof(detail),
            "decodedRequestedBytes=%zu maxRemoteBytes=%zu "
            "wireWorkspaceBytes=%zu remainingBudget=%zu",
            decodedRequestedBytes, maxRemoteBytes, wireWorkspaceBytes,
            maxRemoteBytes - wireWorkspaceBytes);
        abortLetInvariant(comm_,
            "FmmLetPlan::execute: decoded LET payload exceeds memory budget",
            detail);
    }

    std::vector<RemoteMultipolePayload> remoteMultipoles;
    std::vector<RemoteParticlePayload> remoteParticles;
    std::vector<double> decodedMultipoleCoefficients;
    std::vector<const double*> remoteMultipoleCoefficients(
        m2lSources_.size(), nullptr);
    std::vector<const RemoteParticlePayload*> remoteParticlePayloads(
        p2pSources_.size(), nullptr);
    remoteMultipoles.reserve(expectedMultipoleRecords);
    remoteParticles.reserve(expectedParticleRecords);
    if(compactMultipolePayload_)
    {
        const std::size_t coefficientSlots = saturatingMultiply(
            expectedMultipoleRecords, layout.coefficientCount());
        if(coefficientSlots == std::numeric_limits<std::size_t>::max())
            throw UniversalError(
                "FmmLetPlan::execute: decoded multipole count overflow");
        decodedMultipoleCoefficients.reserve(coefficientSlots);
    }
    const bool UseDirectOrder2M2L = layout.order() == 2;

    std::size_t decodedBytes = 0;
    decodedBytes = saturatingAdd(decodedBytes, saturatingMultiply(
        remoteMultipoles.capacity(), sizeof(RemoteMultipolePayload)));
    decodedBytes = saturatingAdd(decodedBytes, saturatingMultiply(
        remoteParticles.capacity(), sizeof(RemoteParticlePayload)));
    decodedBytes = saturatingAdd(decodedBytes, saturatingMultiply(
        decodedMultipoleCoefficients.capacity(), sizeof(double)));
    decodedBytes = saturatingAdd(decodedBytes, saturatingMultiply(
        remoteMultipoleCoefficients.capacity(), sizeof(const double*)));
    decodedBytes = saturatingAdd(decodedBytes, saturatingMultiply(
        remoteParticlePayloads.capacity(),
        sizeof(const RemoteParticlePayload*)));
    if(decodedBytes == std::numeric_limits<std::size_t>::max() ||
       decodedBytes > maxRemoteBytes - wireWorkspaceBytes)
    {
        char detail[512];
        std::snprintf(detail, sizeof(detail),
            "decodedBytes=%zu maxRemoteBytes=%zu wireWorkspaceBytes=%zu "
            "remainingBudget=%zu",
            decodedBytes, maxRemoteBytes, wireWorkspaceBytes,
            maxRemoteBytes - wireWorkspaceBytes);
        abortLetInvariant(comm_,
            "FmmLetPlan::execute: allocated LET payload exceeds memory budget",
            detail);
    }

    const Clock::time_point decodeStart = Clock::now();
    for(const FmmReceivedMessage& message : received.messages())
    {
        const FmmByteView view = received.view(message);
        std::size_t offset = 0;
        while(offset < view.size)
        {
            FmmPayloadRecordHeader header;
            std::uint32_t receiverSourceIndex =
                std::numeric_limits<std::uint32_t>::max();
            if(compactMultipolePayload_)
            {
                const FmmCompactPayloadRecordHeader compactHeader =
                    FmmPacketIO::readPod<FmmCompactPayloadRecordHeader>(
                        view, offset);
                if(compactHeader.kind > static_cast<std::uint32_t>(
                       std::numeric_limits<int>::max()))
                    throw UniversalError(
                        "FmmLetPlan::execute: compact payload kind overflow");
                header.patchId = FMM_COMPAT_PATCH_ID;
                header.count = compactHeader.count;
                header.kind = static_cast<int>(compactHeader.kind);
                header.waveIndex = static_cast<int>(wave);
                receiverSourceIndex = compactHeader.receiverSourceIndex;
                if(header.kind ==
                   static_cast<int>(FmmSubscriptionKind::Multipole))
                {
                    if(receiverSourceIndex >= m2lSources_.size())
                        throw UniversalError(
                            "FmmLetPlan::execute: compact multipole source index overflow");
                    const M2LSource& source =
                        m2lSources_[receiverSourceIndex];
                    if(source.sourcePatch.ownerRank != message.source)
                        throw UniversalError(
                            "FmmLetPlan::execute: compact multipole source rank mismatch");
                    header.spatialKey = source.spatialKey;
                }
                else if(header.kind ==
                        static_cast<int>(FmmSubscriptionKind::Particles))
                {
                    if(receiverSourceIndex >= p2pSources_.size())
                        throw UniversalError(
                            "FmmLetPlan::execute: compact particle source index overflow");
                    const RemoteSource& source =
                        p2pSources_[receiverSourceIndex];
                    if(source.sourcePatch.ownerRank != message.source)
                        throw UniversalError(
                            "FmmLetPlan::execute: compact particle source rank mismatch");
                    header.spatialKey = source.spatialKey;
                }
            }
            else
            {
                header = FmmPacketIO::readPod<FmmPayloadRecordHeader>(
                    view, offset);
                validateFmmPacketStamp(header.stamp,
                    FmmPacketKind::LetPayload, topologyEpoch_,
                    "FmmLetPlan::execute LET payload decode");
                if(header.patchId != FMM_COMPAT_PATCH_ID)
                    throw UniversalError(
                        "FmmLetPlan::execute: non-compat patch ID in payload");
                if(header.waveIndex < 0 ||
                   static_cast<std::size_t>(header.waveIndex) != wave)
                    throw UniversalError(
                        "FmmLetPlan::execute: payload arrived in wrong LET wave");
            }
            const FmmPatchKey patch{message.source, header.patchId};
            const auto patchIt = remoteDescriptors_.find(patch);
            if(patchIt == remoteDescriptors_.end())
                throw UniversalError(
                    "FmmLetPlan::execute: decoded payload patch vanished");
            const auto descriptorIt = patchIt->second.find(
                header.spatialKey);
            if(descriptorIt == patchIt->second.end())
                throw UniversalError(
                    "FmmLetPlan::execute: decoded payload descriptor vanished");
            if(header.kind == static_cast<int>(FmmSubscriptionKind::Multipole))
            {
                if(header.count != 0 &&
                   header.count != static_cast<std::uint64_t>(
                       layout.coefficientCount()))
                    throw UniversalError(
                        "FmmLetPlan::execute: multipole order mismatch");
                const bool active = header.count != 0;
                const double* coefficients = nullptr;
                if(active)
                {
                    const std::size_t count =
                        static_cast<std::size_t>(header.count);
                    if(remoteMultipoles.size() >= expectedMultipoleRecords)
                        throw UniversalError(
                            "FmmLetPlan::execute: excess multipole payload");
                    if(compactMultipolePayload_)
                    {
                        if(count > FmmPacketIO::remaining(view, offset) /
                                   sizeof(float))
                            throw UniversalError(
                                "FmmLetPlan::execute: truncated compact multipole payload");
                        const float* compactCoefficients = packetArray<float>(
                            view, offset, count);
                        const std::size_t coefficientOffset =
                            decodedMultipoleCoefficients.size();
                        if(count > decodedMultipoleCoefficients.capacity() -
                                   coefficientOffset)
                            throw UniversalError(
                                "FmmLetPlan::execute: excess decoded multipole payload");
                        decodedMultipoleCoefficients.resize(
                            coefficientOffset + count);
                        for(std::size_t i = 0; i < count; ++i)
                        {
                            const double converted = compactCoefficients[i];
                            if(!std::isfinite(converted))
                                throw UniversalError(
                                    "FmmLetPlan::execute: malformed compact multipole");
                            decodedMultipoleCoefficients[
                                coefficientOffset + i] = converted;
                        }
                        coefficients = decodedMultipoleCoefficients.data() +
                            coefficientOffset;
                        offset += count * sizeof(float);
                    }
                    else
                    {
                        if(count > FmmPacketIO::remaining(view, offset) /
                                   sizeof(double))
                            throw UniversalError(
                                "FmmLetPlan::execute: truncated multipole payload");
                        coefficients = packetArray<double>(view, offset, count);
                        offset += count * sizeof(double);
                    }
                }
                remoteMultipoles.push_back(RemoteMultipolePayload{
                    patch, header.spatialKey, receiverSourceIndex,
                    coefficients, active});
            }
            else if(header.kind ==
                    static_cast<int>(FmmSubscriptionKind::Particles))
            {
                if(remoteParticles.size() >= expectedParticleRecords)
                    throw UniversalError(
                        "FmmLetPlan::execute: excess particle payload");
                remoteParticles.push_back(decodeLeafParticlesPayload(
                    view, offset, message.source, patch, header.spatialKey,
                    receiverSourceIndex, header.count, descriptorIt->second,
                    compactParticlePayload_, quantizedParticlePayload_,
                    "FmmLetPlan::execute"));
                descriptorIt->second.particleCount = header.count;
            }
            else
                throw UniversalError(
                    "FmmLetPlan::execute: unknown payload kind");
        }
    }
    if(remoteMultipoles.size() > expectedMultipoleRecords ||
       remoteParticles.size() > expectedParticleRecords)
        throw UniversalError(
            "FmmLetPlan::execute: decoded LET payload size mismatch");

    if(!compactMultipolePayload_)
    {
        if(!std::is_sorted(remoteMultipoles.begin(), remoteMultipoles.end(),
                           payloadLess<RemoteMultipolePayload>))
            std::sort(remoteMultipoles.begin(), remoteMultipoles.end(),
                      payloadLess<RemoteMultipolePayload>);
        if(!std::is_sorted(remoteParticles.begin(), remoteParticles.end(),
                           payloadLess<RemoteParticlePayload>))
            std::sort(remoteParticles.begin(), remoteParticles.end(),
                      payloadLess<RemoteParticlePayload>);
    }
    stats.peakRemoteBytes = std::max(stats.peakRemoteBytes,
        wireWorkspaceBytes + decodedBytes);
    stats.letDecodeSeconds += elapsed(decodeStart);
    // Report only exchange work exposed on the critical path: preparation,
    // residual wait, and decode. Transfer time hidden by local traversal is
    // intentionally excluded from this phase timer.
    stats.letExchangeSeconds += pendingExchangePreparationSeconds_ +
        elapsed(finishStart);

    std::vector<double> derivativeScratch;
    derivativeScratch.reserve(layout.coefficientCount());
    std::vector<double> uncachedOperator;
    uncachedOperator.reserve(layout.m2lTerms().size());
    const Clock::time_point m2lStart = Clock::now();
    if(activeM2LInteractionIndices_.size() > m2lInteractions_.size())
        throw UniversalError(
            "FmmLetPlan::execute: resolved LET M2L source table mismatch");
    for(const RemoteMultipolePayload& payload : remoteMultipoles)
    {
        std::size_t sourceIndex = payload.sourceIndex;
        if(sourceIndex == static_cast<std::size_t>(
               std::numeric_limits<std::uint32_t>::max()))
        {
            const auto found = std::lower_bound(
                m2lSources_.begin(), m2lSources_.end(),
                std::make_pair(payload.sourcePatch, payload.spatialKey),
                [](const M2LSource& source,
                   const std::pair<FmmPatchKey, std::uint64_t>& key)
                {
                    return std::make_pair(source.sourcePatch,
                                          source.spatialKey) < key;
                });
            if(found == m2lSources_.end() ||
               found->sourcePatch != payload.sourcePatch ||
               found->spatialKey != payload.spatialKey)
                throw UniversalError(
                    "FmmLetPlan::execute: multipole payload references unknown source");
            sourceIndex = static_cast<std::size_t>(
                found - m2lSources_.begin());
        }
        if(sourceIndex >= m2lSources_.size() ||
           m2lSources_[sourceIndex].sourcePatch != payload.sourcePatch ||
           m2lSources_[sourceIndex].spatialKey != payload.spatialKey)
            throw UniversalError(
                "FmmLetPlan::execute: multipole payload source index mismatch");
        if(remoteMultipoleCoefficients[sourceIndex] != nullptr)
            throw UniversalError(
                "FmmLetPlan::execute: duplicate multipole source payload");
        remoteMultipoleCoefficients[sourceIndex] = payload.coefficients;
    }
    for(const RemoteParticlePayload& payload : remoteParticles)
    {
        std::size_t sourceIndex = payload.sourceIndex;
        if(sourceIndex == static_cast<std::size_t>(
               std::numeric_limits<std::uint32_t>::max()))
        {
            const auto found = std::lower_bound(
                p2pSources_.begin(), p2pSources_.end(),
                std::make_pair(payload.sourcePatch, payload.spatialKey),
                [](const RemoteSource& source,
                   const std::pair<FmmPatchKey, std::uint64_t>& key)
                {
                    return std::make_pair(source.sourcePatch,
                                          source.spatialKey) < key;
                });
            if(found == p2pSources_.end() ||
               found->sourcePatch != payload.sourcePatch ||
               found->spatialKey != payload.spatialKey)
                throw UniversalError(
                    "FmmLetPlan::execute: particle payload references unknown source");
            sourceIndex = static_cast<std::size_t>(
                found - p2pSources_.begin());
        }
        if(sourceIndex >= p2pSources_.size() ||
           p2pSources_[sourceIndex].sourcePatch != payload.sourcePatch ||
           p2pSources_[sourceIndex].spatialKey != payload.spatialKey)
            throw UniversalError(
                "FmmLetPlan::execute: particle payload source index mismatch");
        if(remoteParticlePayloads[sourceIndex] != nullptr)
            throw UniversalError(
                "FmmLetPlan::execute: duplicate particle source payload");
        remoteParticlePayloads[sourceIndex] = &payload;
    }
    const auto RecordM2LStaleness = [&](const FmmLetM2LInteraction& interaction,
                                        std::uint64_t& optimisticStale,
                                        std::uint64_t& boundStale) {
        // The source's radius now is unknown here: its radius at build
        // is a lower bound (the retained envelope only grows), its cube
        // radius an upper bound.
        const std::uint32_t sourceIndex = interaction.sourceIndex;
        const FmmNode& target = localTree.nodes()[interaction.targetNode];
        const Vector3D& center = m2lSources_[sourceIndex].node.center;
        if(m2lInadmissible(target, center,
                           optimisticSourceRadius(sourceIndex),
                           thetaCritical_)) {
            ++optimisticStale;
            ++boundStale;
        } else if(m2lInadmissible(target, center,
                                  boundSourceRadius(sourceIndex),
                                  thetaCritical_)) {
            ++boundStale;
        }
    };
    std::atomic<std::uint64_t> m2lCount{0};
    if(UseDirectOrder2M2L) {
        operatorCache.beginPhase();
        const std::size_t SourceCount = m2lSources_.size();
        const std::size_t NodeCount = localTree.nodes().size();
        std::atomic<std::uint64_t> inactiveM2LCount{0};
        std::atomic<std::uint64_t> m2lOptimisticStaleCount{0};
        std::atomic<std::uint64_t> m2lBoundStaleCount{0};
        FmmTargetGroups::ForEach(activeM2LInteractionIndices_,
            [this](std::uint32_t index) { return m2lInteractions_[index].targetNode; },
            [&](const std::uint32_t* index, const std::uint32_t* last)
            {
                std::uint64_t translated = 0;
                std::uint64_t inactive = 0;
                std::uint64_t optimisticStale = 0;
                std::uint64_t boundStale = 0;
                for(; index != last; ++index)
                {
                    const FmmLetM2LInteraction& interaction =
                        m2lInteractions_[*index];
                    const std::uint32_t sourceIndex = interaction.sourceIndex;
                    if(static_cast<std::size_t>(sourceIndex) >= SourceCount ||
                       interaction.targetNode >= NodeCount)
                        throw UniversalError(
                            "FmmLetPlan::execute: invalid retained M2L interaction");
                    const double* SourceCoeffs = remoteMultipoleCoefficients[sourceIndex];
                    if(SourceCoeffs == nullptr) {
                        ++inactive;
                        continue;
                    }
                    if(stalenessDiagnostics_)
                        RecordM2LStaleness(interaction, optimisticStale, boundStale);
                    const FmmNode& source = m2lSources_[sourceIndex].node;
                    const FmmNode& target = localTree.nodes()[interaction.targetNode];
                    const Vector3D displacement = target.center - source.center;
                    FmmKernels::translateM2LOrder2Direct(
                        displacement, SourceCoeffs,
                        localLocals.data() + target.localOffset);
                    ++translated;
                }
                m2lCount.fetch_add(translated, std::memory_order_relaxed);
                inactiveM2LCount.fetch_add(inactive, std::memory_order_relaxed);
                if(stalenessDiagnostics_) {
                    m2lOptimisticStaleCount.fetch_add(
                        optimisticStale, std::memory_order_relaxed);
                    m2lBoundStaleCount.fetch_add(
                        boundStale, std::memory_order_relaxed);
                }
            });
        stats.letInactiveM2LCount += inactiveM2LCount.load(std::memory_order_relaxed);
        stats.letM2LOptimisticStaleCount +=
            m2lOptimisticStaleCount.load(std::memory_order_relaxed);
        stats.letM2LBoundStaleCount +=
            m2lBoundStaleCount.load(std::memory_order_relaxed);
    } else {
        if(sparseGeometryUseCounts_.size() != m2lOperatorGeometries_.size())
            sparseGeometryUseCounts_.assign(m2lOperatorGeometries_.size(), 0);
        if(sparseResolvedOperators_.size() != m2lOperatorGeometries_.size())
            sparseResolvedOperators_.assign(m2lOperatorGeometries_.size(), nullptr);
        sparseTouchedGeometries_.clear();
        struct SparseCleanupGuard {
            std::vector<std::uint64_t>& Counts;
            std::vector<const std::vector<double>*>& Resolved;
            std::vector<std::uint32_t>& Touched;
            ~SparseCleanupGuard()
            {
                for(std::uint32_t GeometryIdx : Touched) {
                    Counts[GeometryIdx] = 0;
                    Resolved[GeometryIdx] = nullptr;
                }
                Touched.clear();
            }
        } CleanupGuard{sparseGeometryUseCounts_, sparseResolvedOperators_,
                       sparseTouchedGeometries_};

        std::size_t activeM2LCount = 0;
        const std::size_t SourceCount = m2lSources_.size();
        const std::size_t GeometryCount = m2lOperatorGeometries_.size();
        const std::size_t NodeCount = localTree.nodes().size();
        for(std::uint32_t interactionIndex : activeM2LInteractionIndices_) {
            const FmmLetM2LInteraction& interaction =
                m2lInteractions_[interactionIndex];
            const std::uint32_t sourceIndex = interaction.sourceIndex;
            const std::uint32_t geometryIndex = interaction.geometryIndex;
            if(static_cast<std::size_t>(sourceIndex) >= SourceCount ||
               static_cast<std::size_t>(geometryIndex) >= GeometryCount ||
               interaction.targetNode >= NodeCount)
                throw UniversalError(
                    "FmmLetPlan::execute: invalid retained M2L interaction");
            if(remoteMultipoleCoefficients[sourceIndex] == nullptr) {
                ++stats.letInactiveM2LCount;
                continue;
            }
            if(stalenessDiagnostics_)
                RecordM2LStaleness(interaction,
                                   stats.letM2LOptimisticStaleCount,
                                   stats.letM2LBoundStaleCount);
            if(sparseGeometryUseCounts_[geometryIndex] ==
               std::numeric_limits<std::uint64_t>::max())
                throw UniversalError(
                    "FmmLetPlan::execute: active geometry count overflow");
            if(sparseGeometryUseCounts_[geometryIndex] == 0)
                sparseTouchedGeometries_.push_back(geometryIndex);
            ++sparseGeometryUseCounts_[geometryIndex];
            ++activeM2LCount;
        }

        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                activeM2LCount, true);
        operatorCache.beginPhase();
        if(activeM2LCount != 0) {
            if(sparseTouchedGeometries_.size() * 16 < GeometryCount) {
                std::sort(sparseTouchedGeometries_.begin(),
                          sparseTouchedGeometries_.end());
            } else {
                sparseTouchedGeometries_.clear();
                for(std::size_t g = 0; g < GeometryCount; ++g) {
                    if(sparseGeometryUseCounts_[g] != 0)
                        sparseTouchedGeometries_.push_back(static_cast<std::uint32_t>(g));
                }
            }

            const bool operatorsResolved = operatorCache.resolvePreparedSparse(
                m2lOperatorGeometries_, sparseTouchedGeometries_,
                sparseGeometryUseCounts_, layout, derivativeScratch,
                uncachedOperator, sparseResolvedOperators_);
            // One active M2L interaction, with its operator
            const auto translate = [&](const FmmLetM2LInteraction& interaction,
                                       const double* sourceCoeffs,
                                       const std::vector<double>* coefficients)
            {
                if(coefficients == nullptr)
                    throw UniversalError(
                        "FmmLetPlan::execute: missing grouped M2L operator");
                FmmKernels::translateM2LRaw(
                    m2lSources_[interaction.sourceIndex].node,
                    localTree.nodes()[interaction.targetNode], layout,
                    sourceCoeffs, localLocals, *coefficients,
                    m2lOperatorGeometries_[interaction.geometryIndex].inverseScale);
            };
            if(operatorsResolved) {
                // Every operator is resolved: the interactions of each target run on one thread
                FmmTargetGroups::ForEach(activeM2LInteractionIndices_,
                    [this](std::uint32_t index) { return m2lInteractions_[index].targetNode; },
                    [&](const std::uint32_t* index, const std::uint32_t* last)
                    {
                        std::uint64_t translated = 0;
                        for(; index != last; ++index)
                        {
                            const FmmLetM2LInteraction& interaction =
                                m2lInteractions_[*index];
                            const double* sourceCoeffs =
                                remoteMultipoleCoefficients[interaction.sourceIndex];
                            if(sourceCoeffs == nullptr)
                                continue;
                            translate(interaction, sourceCoeffs,
                                      sparseResolvedOperators_[interaction.geometryIndex]);
                            ++translated;
                        }
                        m2lCount.fetch_add(translated, std::memory_order_relaxed);
                    });
            } else {
                // The operator cache cannot hold them all. First, serially, it takes the ones
                // it has room for, in geometry order (once: later solves find them there); then
                // each thread computes the operators the cache lacks (reusing one for a run of
                // equal geometries), and the interactions of each target still run on one thread
                for(std::uint32_t geometryIndex : sparseTouchedGeometries_) {
                    if(operatorCache.entries() >= operatorCache.maxEntries())
                        break;
                    operatorCache.getPrepared(
                        m2lOperatorGeometries_[geometryIndex], layout,
                        derivativeScratch, uncachedOperator);
                }
                FmmTargetGroups::ForEach(activeM2LInteractionIndices_,
                    [this](std::uint32_t index) { return m2lInteractions_[index].targetNode; },
                    [&](const std::uint32_t* index, const std::uint32_t* last)
                    {
                        std::vector<double> derivatives;
                        std::vector<double> computed;
                        const FmmM2LOperatorCache::PreparedGeometry* computedFor = nullptr;
                        std::uint64_t translated = 0;
                        for(; index != last; ++index)
                        {
                            const FmmLetM2LInteraction& interaction =
                                m2lInteractions_[*index];
                            const double* sourceCoeffs =
                                remoteMultipoleCoefficients[interaction.sourceIndex];
                            if(sourceCoeffs == nullptr)
                                continue;
                            const FmmM2LOperatorCache::PreparedGeometry& geometry =
                                m2lOperatorGeometries_[interaction.geometryIndex];
                            const std::vector<double>* coefficients =
                                operatorCache.findPrepared(geometry);
                            if(coefficients == nullptr)
                            {
                                if(computedFor == nullptr ||
                                   computedFor->keyX != geometry.keyX ||
                                   computedFor->keyY != geometry.keyY ||
                                   computedFor->keyZ != geometry.keyZ ||
                                   computedFor->keyKind != geometry.keyKind)
                                {
                                    FmmKernels::computeM2LOperator(
                                        geometry.direction, layout, derivatives,
                                        computed);
                                    computedFor = &geometry;
                                }
                                coefficients = &computed;
                            }
                            translate(interaction, sourceCoeffs, coefficients);
                            ++translated;
                        }
                        m2lCount.fetch_add(translated, std::memory_order_relaxed);
                    });
            }
        }
    }
    const std::uint64_t executedM2L = m2lCount.load(std::memory_order_relaxed);
    stats.m2lCount += executedM2L;
    stats.letM2LCount += executedM2L;
    stats.letOperatorCacheEntries = operatorCache.entries();
    stats.letOperatorCacheMaxEntries = operatorCache.maxEntries();
    stats.letOperatorCacheBytes = operatorCache.bytesOwned();
    stats.letOperatorCacheHits = operatorCache.hits();
    stats.letOperatorCacheMisses = operatorCache.misses();
    stats.letOperatorCacheBypasses = operatorCache.bypasses();
    stats.letOperatorIntegerKeyHits = operatorCache.integerKeyHits();
    stats.letOperatorIntegerKeyMisses = operatorCache.integerKeyMisses();
    stats.letM2LSeconds += elapsed(m2lStart);

    // M2P evaluates the remote multipole at each target particle instead of
    // translating it into a local expansion, so the target extent never enters
    // the accuracy bound. Runs before the multipole payloads are released.
    const Clock::time_point m2pStart = Clock::now();
    const bool directOrder2M2P = layout.order() == 2;
    const bool directOrder3M2P = layout.order() == 3;
    // The interactions of each target leaf run on one thread
    std::atomic<std::uint64_t> inactiveM2PCount{0};
    std::atomic<std::uint64_t> m2pCount{0};
    std::atomic<std::uint64_t> m2pOptimisticStaleCount{0};
    std::atomic<std::uint64_t> m2pBoundStaleCount{0};
    FmmTargetGroups::ForEach(activeM2PInteractionIndices_,
        [this](std::uint32_t index) { return m2pInteractions_[index].targetNode; },
        [&](const std::uint32_t* index, const std::uint32_t* last)
        {
            std::vector<double> scratch;
            if(!directOrder2M2P && !directOrder3M2P)
                scratch.reserve(layout.coefficientCount());
            std::uint64_t inactive = 0;
            std::uint64_t evaluated = 0;
            std::uint64_t optimisticStale = 0;
            std::uint64_t boundStale = 0;
            for(; index != last; ++index)
            {
                const FmmLetM2PInteraction& interaction = m2pInteractions_[*index];
                const std::uint32_t sourceIndex = interaction.sourceIndex;
                if(static_cast<std::size_t>(sourceIndex) >= m2lSources_.size())
                    throw UniversalError(
                        "FmmLetPlan::execute: invalid resolved LET M2P source index");
                if(remoteMultipoleCoefficients[sourceIndex] == nullptr)
                {
                    ++inactive;
                    continue;
                }
                const FmmNode& source = m2lSources_[sourceIndex].node;
                const FmmNode& targetNode = localTree.nodes()[interaction.targetNode];
                if(!targetNode.isLeaf())
                    throw UniversalError("FmmLetPlan::execute: M2P target is not a leaf");
                if(stalenessDiagnostics_)
                {
                    if(m2pInadmissible(targetNode, source.center,
                                       optimisticSourceRadius(sourceIndex),
                                       localTree.particleOrder(), positions,
                                       thetaCritical_))
                    {
                        ++optimisticStale;
                        ++boundStale;
                    }
                    else if(m2pInadmissible(targetNode, source.center,
                                            boundSourceRadius(sourceIndex),
                                            localTree.particleOrder(), positions,
                                            thetaCritical_))
                    {
                        ++boundStale;
                    }
                }
                evaluated += evaluateLeafM2P(
                    localTree, targetNode, positions, source.center, layout,
                    remoteMultipoleCoefficients[sourceIndex],
                    particleTargetMask_, acceleration, positiveKernelPotential,
                    scratch);
            }
            inactiveM2PCount.fetch_add(inactive, std::memory_order_relaxed);
            m2pCount.fetch_add(evaluated, std::memory_order_relaxed);
            if(stalenessDiagnostics_)
            {
                m2pOptimisticStaleCount.fetch_add(
                    optimisticStale, std::memory_order_relaxed);
                m2pBoundStaleCount.fetch_add(
                    boundStale, std::memory_order_relaxed);
            }
        });
    stats.letInactiveM2PCount += inactiveM2PCount.load(std::memory_order_relaxed);
    stats.letM2PCount += m2pCount.load(std::memory_order_relaxed);
    stats.letM2POptimisticStaleCount +=
        m2pOptimisticStaleCount.load(std::memory_order_relaxed);
    stats.letM2PBoundStaleCount +=
        m2pBoundStaleCount.load(std::memory_order_relaxed);
    stats.letM2PSeconds += elapsed(m2pStart);

    std::vector<RemoteMultipolePayload>().swap(remoteMultipoles);

    const Clock::time_point p2pStart = Clock::now();
    // Set by a block that finds coincident distinct bodies; the run aborts after the loop, on this thread (MPI)
    std::atomic<bool> coincidentDistinctBodies{false};
    std::atomic<std::uint64_t> p2pBlockCount{0};
    std::atomic<std::uint64_t> inactiveP2PBlockCount{0};
    std::atomic<std::uint64_t> p2pPairCount{0};
    // The blocks of each target leaf run on one thread
    FmmTargetGroups::ForEach(activeP2PInteractionIndices_,
        [this](std::uint32_t index) { return p2pInteractions_[index].targetNode; },
        [&](const std::uint32_t* index, const std::uint32_t* last)
        {
            RemoteP2PBlockScratch scratch;
            bool localCoincident = false;
            std::uint64_t blocks = 0;
            std::uint64_t inactive = 0;
            std::uint64_t pairs = 0;
            for(; index != last; ++index)
            {
                const FmmLetP2PInteraction& interaction =
                    p2pInteractions_[*index];
                if(interaction.sourceIndex >= p2pSources_.size())
                    throw UniversalError("FmmLetPlan::execute: invalid P2P source index");
                const RemoteParticlePayload* particlePayload =
                    remoteParticlePayloads[interaction.sourceIndex];
                if(particlePayload == nullptr) {
                    ++inactive;
                    continue;
                }
                const FmmNode& targetNode = localTree.nodes()[interaction.targetNode];
                if(!targetNode.isLeaf())
                    throw UniversalError("FmmLetPlan::execute: P2P target is not a leaf");
                if(particlePayload->particleCount == 0) {
                    ++inactive;
                    continue;
                }
                pairs += executeRemoteP2PBlock(
                    localTree, targetNode, positions, *particlePayload,
                    particleTargetMask_, rank_, true, scratch,
                    acceleration, positiveKernelPotential, localCoincident);
                ++blocks;
            }
            if(localCoincident)
                coincidentDistinctBodies.store(true, std::memory_order_relaxed);
            p2pBlockCount.fetch_add(blocks, std::memory_order_relaxed);
            inactiveP2PBlockCount.fetch_add(inactive, std::memory_order_relaxed);
            p2pPairCount.fetch_add(pairs, std::memory_order_relaxed);
        });
    if(coincidentDistinctBodies.load(std::memory_order_relaxed))
        abortLetInvariant(comm_, "FmmLetPlan::execute: coincident distinct MPI bodies");
    const std::uint64_t executedP2PBlocks = p2pBlockCount.load(std::memory_order_relaxed);
    const std::uint64_t executedP2PPairs = p2pPairCount.load(std::memory_order_relaxed);
    stats.p2pBlockCount += executedP2PBlocks;
    stats.letP2PBlockCount += executedP2PBlocks;
    stats.letInactiveP2PBlockCount +=
        inactiveP2PBlockCount.load(std::memory_order_relaxed);
    stats.p2pPairCount += executedP2PPairs;
    stats.letP2PPairCount += executedP2PPairs;
    stats.letP2PSeconds += elapsed(p2pStart);
}

void FmmLetPlan::execute(const FmmTree& localTree,
                         const std::vector<Vector3D>& positions,
                         const std::vector<double>& masses,
                         const std::vector<std::uint64_t>& cellIds,
                         const FmmTaylorExpansion& layout,
                         const std::vector<double>& localMultipoles,
                         std::vector<double>& localLocals,
                         std::vector<Vector3D>& acceleration,
                         std::vector<double>* positiveKernelPotential,
                         FmmM2LOperatorCache& operatorCache,
                         std::size_t maxRemoteBytes,
                         std::size_t maxOperatorCacheBytes,
                         FmmSolveStats& stats)
{
    for(std::size_t wave = 0; wave < waveCount_; ++wave)
    {
        beginExecute(wave, localTree, positions, masses, cellIds, layout,
                     localMultipoles, localLocals, acceleration,
                     positiveKernelPotential, maxRemoteBytes, stats);
        finishExecute(wave, localTree, positions, layout, localLocals,
                      acceleration, positiveKernelPotential, operatorCache,
                      maxRemoteBytes, maxOperatorCacheBytes, stats);
    }
}

#endif // RICH_MPI
