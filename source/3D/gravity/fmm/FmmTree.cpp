#include "3D/gravity/fmm/FmmTree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#include "VOLT/Host.hpp"
#include "misc/universal_error.hpp"

namespace
{
constexpr std::size_t kParallelParticleThreshold = 4096;
constexpr std::size_t kParallelPartitionMinChunk = 2048;
constexpr std::size_t kParallelNodeThreshold = 4096;

double sqr(double x)
{
    return x * x;
}

double nodeDistance(const Vector3D& a, const Vector3D& b)
{
    return std::sqrt(sqr(a.x - b.x) + sqr(a.y - b.y) + sqr(a.z - b.z));
}

bool finiteVector(const Vector3D& v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool sameRootGeometry(const FmmRootGeometry& first,
                      const FmmRootGeometry& second)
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

// Match RICH's existing octree convention: x is bit 2, y bit 1, z bit 0.
int octantOf(const Vector3D& point, const Vector3D& center)
{
    return (point.x >= center.x ? 4 : 0) |
           (point.y >= center.y ? 2 : 0) |
           (point.z >= center.z ? 1 : 0);
}

Vector3D childCenter(const Vector3D& center, double halfSize, int octant)
{
    const double quarter = 0.5 * halfSize;
    return Vector3D(center.x + ((octant & 4) ? quarter : -quarter),
                    center.y + ((octant & 2) ? quarter : -quarter),
                    center.z + ((octant & 1) ? quarter : -quarter));
}

int bitCount(unsigned int value)
{
    int result = 0;
    while(value != 0)
    {
        result += static_cast<int>(value & 1u);
        value >>= 1u;
    }
    return result;
}

std::int64_t childLatticeCoordinate(std::int64_t parent,
                                    std::uint64_t childHalfUnits,
                                    bool upper)
{
    if(childHalfUnits > static_cast<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max()))
        throw UniversalError("FmmTree::build: lattice half-size overflow");
    const std::int64_t offset = static_cast<std::int64_t>(childHalfUnits);
    if((upper && parent > std::numeric_limits<std::int64_t>::max() - offset) ||
       (!upper && parent < std::numeric_limits<std::int64_t>::min() + offset))
        throw UniversalError("FmmTree::build: lattice coordinate overflow");
    return upper ? parent + offset : parent - offset;
}

std::size_t childIndexOf(const FmmNode& node, int octant)
{
    if(octant < 0 || octant >= 8 || node.isLeaf() ||
       (node.childMask & (1u << octant)) == 0)
        return std::numeric_limits<std::size_t>::max();
    const unsigned int preceding = static_cast<unsigned int>(node.childMask) &
        ((1u << static_cast<unsigned int>(octant)) - 1u);
    return node.firstChild + static_cast<std::size_t>(bitCount(preceding));
}

FmmNode makeChildNode(const FmmNode& parent,
                      std::size_t parentIndex,
                      int octant,
                      std::size_t begin,
                      std::size_t count)
{
    FmmNode child;
    child.center = childCenter(parent.center, parent.halfSize, octant);
    child.halfSize = 0.5 * parent.halfSize;
    child.particleBegin = begin;
    child.particleEnd = begin + count;
    child.parent = parentIndex;
    child.depth = parent.depth + 1;
    child.spatialKey = (parent.spatialKey << 3u) |
        static_cast<std::uint64_t>(octant);
    if(parent.latticeAligned != 0)
    {
        if(parent.latticeHalfUnits < 2 || (parent.latticeHalfUnits & 1u) != 0)
            throw UniversalError("FmmTree::build: indivisible lattice half size");
        const std::uint64_t childHalfUnits = parent.latticeHalfUnits / 2;
        child.latticeId = parent.latticeId;
        child.latticeCenterX = childLatticeCoordinate(
            parent.latticeCenterX, childHalfUnits, (octant & 4) != 0);
        child.latticeCenterY = childLatticeCoordinate(
            parent.latticeCenterY, childHalfUnits, (octant & 2) != 0);
        child.latticeCenterZ = childLatticeCoordinate(
            parent.latticeCenterZ, childHalfUnits, (octant & 1) != 0);
        child.latticeHalfUnits = childHalfUnits;
        child.latticeAligned = 1;
    }
    return child;
}

void appendChildrenTo(std::vector<FmmNode>& nodes,
                      std::size_t nodeIndex,
                      const std::array<std::size_t, 8>& counts,
                      bool materializeEmptyChildren)
{
    const FmmNode node = nodes[nodeIndex];
    const std::size_t firstChild = nodes.size();
    std::uint8_t childMask = 0;
    std::size_t begin = node.particleBegin;
    for(int octant = 0; octant < 8; ++octant)
    {
        const std::size_t count = counts[static_cast<std::size_t>(octant)];
        if(count == 0 && !materializeEmptyChildren)
            continue;
        childMask |= static_cast<std::uint8_t>(1u << octant);
        nodes.push_back(makeChildNode(node, nodeIndex, octant, begin, count));
        begin += count;
    }
    nodes[nodeIndex].firstChild = firstChild;
    nodes[nodeIndex].childMask = childMask;
}

void partitionRange(const Vector3D& center,
                    std::size_t begin,
                    std::size_t end,
                    const std::vector<Vector3D>& positions,
                    std::vector<std::size_t>& particleOrder,
                    std::vector<std::size_t>& scratchOrder,
                    std::array<std::size_t, 8>& counts,
                    bool allowParallel)
{
    counts.fill(0);
    const std::size_t count = end - begin;
    if(count == 0)
        return;

    const int threads = allowParallel ? VOLT::Threads("rich.gravity.fmm") : 1;
    if(allowParallel && threads > 1 && count >= kParallelParticleThreshold)
    {
        const std::size_t numChunks = std::min<std::size_t>(
            static_cast<std::size_t>(threads),
            (count + kParallelPartitionMinChunk - 1) / kParallelPartitionMinChunk);
        if(numChunks > 1)
        {
            const std::size_t base = count / numChunks;
            const std::size_t rem = count % numChunks;
            const auto chunkBounds = [begin, base, rem](std::size_t c)
            {
                const std::size_t cBegin = begin + c * base + std::min(c, rem);
                const std::size_t cEnd = cBegin + base + (c < rem ? 1 : 0);
                return std::pair<std::size_t, std::size_t>(cBegin, cEnd);
            };

            std::vector<std::array<std::size_t, 8>> chunkCounts(numChunks);
            VOLT::HostParallelFor("rich.gravity.fmm", numChunks, [&](std::size_t c)
            {
                const auto bounds = chunkBounds(c);
                std::array<std::size_t, 8> localCounts{};
                for(std::size_t k = bounds.first; k < bounds.second; ++k)
                    ++localCounts[static_cast<std::size_t>(
                        octantOf(positions[particleOrder[k]], center))];
                chunkCounts[c] = localCounts;
            }, true, VOLT::Sched::Static);

            for(std::size_t c = 0; c < numChunks; ++c)
                for(int oct = 0; oct < 8; ++oct)
                    counts[static_cast<std::size_t>(oct)] +=
                        chunkCounts[c][static_cast<std::size_t>(oct)];

            std::array<std::size_t, 8> running{};
            running[0] = begin;
            for(int oct = 1; oct < 8; ++oct)
                running[static_cast<std::size_t>(oct)] =
                    running[static_cast<std::size_t>(oct - 1)] +
                    counts[static_cast<std::size_t>(oct - 1)];

            std::vector<std::array<std::size_t, 8>> chunkOffsets(numChunks);
            for(std::size_t c = 0; c < numChunks; ++c)
            {
                for(int oct = 0; oct < 8; ++oct)
                {
                    chunkOffsets[c][static_cast<std::size_t>(oct)] =
                        running[static_cast<std::size_t>(oct)];
                    running[static_cast<std::size_t>(oct)] +=
                        chunkCounts[c][static_cast<std::size_t>(oct)];
                }
            }

            VOLT::HostParallelFor("rich.gravity.fmm", numChunks, [&](std::size_t c)
            {
                const auto bounds = chunkBounds(c);
                std::array<std::size_t, 8> cursor = chunkOffsets[c];
                for(std::size_t k = bounds.first; k < bounds.second; ++k)
                {
                    const std::size_t original = particleOrder[k];
                    const int oct = octantOf(positions[original], center);
                    scratchOrder[cursor[static_cast<std::size_t>(oct)]++] = original;
                }
            }, true, VOLT::Sched::Static);

            VOLT::HostParallelFor("rich.gravity.fmm", numChunks, [&](std::size_t c)
            {
                const auto bounds = chunkBounds(c);
                for(std::size_t k = bounds.first; k < bounds.second; ++k)
                    particleOrder[k] = scratchOrder[k];
            }, true, VOLT::Sched::Static);
            return;
        }
    }

    for(std::size_t k = begin; k < end; ++k)
        ++counts[static_cast<std::size_t>(
            octantOf(positions[particleOrder[k]], center))];

    std::array<std::size_t, 8> cursor{};
    cursor[0] = begin;
    for(int i = 1; i < 8; ++i)
        cursor[static_cast<std::size_t>(i)] =
            cursor[static_cast<std::size_t>(i - 1)] +
            counts[static_cast<std::size_t>(i - 1)];

    for(std::size_t k = begin; k < end; ++k)
    {
        const std::size_t original = particleOrder[k];
        const int octant = octantOf(positions[original], center);
        scratchOrder[cursor[static_cast<std::size_t>(octant)]++] = original;
    }
    for(std::size_t k = begin; k < end; ++k)
        particleOrder[k] = scratchOrder[k];
}

double computeLeafRadius(const FmmNode& node,
                         const std::vector<Vector3D>& positions,
                         const std::vector<std::size_t>& particleOrder)
{
    double maxDistSq = 0.0;
    for(std::size_t k = node.particleBegin; k < node.particleEnd; ++k)
    {
        const Vector3D& point = positions[particleOrder[k]];
        const double dx = point.x - node.center.x;
        const double dy = point.y - node.center.y;
        const double dz = point.z - node.center.z;
        const double distSq = dx * dx + dy * dy + dz * dz;
        if(distSq > maxDistSq)
            maxDistSq = distSq;
    }
    return std::sqrt(maxDistSq);
}

double computeInternalRadius(const FmmNode& node, const std::vector<FmmNode>& nodes)
{
    double radius = 0.0;
    for(int octant = 0; octant < 8; ++octant)
    {
        const std::size_t child = childIndexOf(node, octant);
        if(child == std::numeric_limits<std::size_t>::max())
            continue;
        const FmmNode& childNode = nodes[child];
        if(childNode.particleCount() == 0)
            continue;
        radius = std::max(radius,
            nodeDistance(childNode.center, node.center) +
            childNode.currentRadius);
    }
    return radius;
}

void finishMetadataInVector(std::vector<FmmNode>& nodes,
                            const std::vector<Vector3D>& positions,
                            const std::vector<std::size_t>& particleOrder)
{
    for(std::size_t reverse = nodes.size(); reverse > 0; --reverse)
    {
        FmmNode& node = nodes[reverse - 1];
        const double radius = node.isLeaf() ?
            computeLeafRadius(node, positions, particleOrder) :
            computeInternalRadius(node, nodes);
        node.currentRadius = radius;
        node.radius = radius;
    }
}

bool shouldSplitRegular(const FmmNode& node, const FmmGravityOptions& options)
{
    const bool sizeRequiresSplit = node.particleCount() != 0 &&
        options.maxLeafHalfSize > 0.0 &&
        node.halfSize > options.maxLeafHalfSize;
    return (node.particleCount() > options.leafCapacity || sizeRequiresSplit) &&
           node.depth < static_cast<std::size_t>(options.maxDepth) &&
           node.halfSize > std::numeric_limits<double>::min();
}

void buildSubtreeLocal(std::vector<FmmNode>& localNodes,
                       std::size_t localIndex,
                       const std::vector<Vector3D>& positions,
                       std::vector<std::size_t>& particleOrder,
                       std::vector<std::size_t>& scratchOrder,
                       const FmmGravityOptions& options)
{
    const FmmNode node = localNodes[localIndex];
    if(!shouldSplitRegular(node, options))
        return;

    std::array<std::size_t, 8> counts{};
    partitionRange(node.center, node.particleBegin, node.particleEnd,
                   positions, particleOrder, scratchOrder, counts, false);
    appendChildrenTo(localNodes, localIndex, counts, false);

    for(int octant = 0; octant < 8; ++octant)
    {
        const std::size_t child = childIndexOf(localNodes[localIndex], octant);
        if(child != std::numeric_limits<std::size_t>::max())
            buildSubtreeLocal(localNodes, child, positions, particleOrder,
                              scratchOrder, options);
    }
}

bool shouldSplitPersistent(
    const FmmNode& node,
    const FmmGravityOptions& options,
    std::size_t splitCapacity,
    std::size_t mergeCapacity,
    bool initializeFromScratch,
    const std::vector<std::uint64_t>& previousInternalKeys,
    bool allowEmptyInternalNodes,
    bool& wasInternal)
{
    wasInternal = !initializeFromScratch &&
        std::binary_search(previousInternalKeys.begin(),
                           previousInternalKeys.end(), node.spatialKey);
    const bool canSplit =
        node.depth < static_cast<std::size_t>(options.maxDepth) &&
        node.halfSize > std::numeric_limits<double>::min();
    const bool sizeRequiresSplit = node.particleCount() != 0 &&
        options.maxLeafHalfSize > 0.0 &&
        node.halfSize > options.maxLeafHalfSize;
    return canSplit &&
        (sizeRequiresSplit ||
         (initializeFromScratch ? node.particleCount() > options.leafCapacity :
         (wasInternal ? (allowEmptyInternalNodes ||
                         node.particleCount() > mergeCapacity) :
                        node.particleCount() > splitCapacity)));
}

void buildPersistentSubtreeLocal(
    std::vector<FmmNode>& localNodes,
    std::size_t localIndex,
    const std::vector<Vector3D>& positions,
    std::vector<std::size_t>& particleOrder,
    std::vector<std::size_t>& scratchOrder,
    const FmmGravityOptions& options,
    std::size_t splitCapacity,
    std::size_t mergeCapacity,
    bool initializeFromScratch,
    const std::vector<std::uint64_t>& previousInternalKeys,
    std::size_t& leafSplits,
    std::size_t& subtreeMerges,
    bool allowEmptyInternalNodes)
{
    const FmmNode node = localNodes[localIndex];
    bool wasInternal = false;
    if(!shouldSplitPersistent(node, options, splitCapacity, mergeCapacity,
                              initializeFromScratch, previousInternalKeys,
                              allowEmptyInternalNodes, wasInternal))
    {
        if(wasInternal)
            ++subtreeMerges;
        return;
    }
    if(!initializeFromScratch && !wasInternal)
        ++leafSplits;

    std::array<std::size_t, 8> counts{};
    partitionRange(node.center, node.particleBegin, node.particleEnd,
                   positions, particleOrder, scratchOrder, counts, false);
    appendChildrenTo(localNodes, localIndex, counts, true);

    for(int octant = 0; octant < 8; ++octant)
    {
        const std::size_t child = childIndexOf(localNodes[localIndex], octant);
        if(child == std::numeric_limits<std::size_t>::max())
            throw UniversalError(
                "FmmTree::buildPersistent: full child materialization failed");
        buildPersistentSubtreeLocal(localNodes, child, positions, particleOrder,
                                    scratchOrder, options, splitCapacity,
                                    mergeCapacity, initializeFromScratch,
                                    previousInternalKeys, leafSplits,
                                    subtreeMerges, allowEmptyInternalNodes);
    }
}

struct Depth1Plan
{
    std::size_t nodeIndex = 0;
    bool split = false;
    std::uint8_t childMask = 0;
    std::size_t taskBegin = 0;
    std::size_t taskEnd = 0;
};

struct Depth2Task
{
    FmmNode rootNode;
    std::vector<FmmNode> localNodes;
    std::size_t globalSelfIndex = 0;
    std::size_t globalDescBase = 0;
    std::size_t leafSplits = 0;
    std::size_t subtreeMerges = 0;
};

// Order depth-2 tasks for OpenMP static scheduling so each worker receives a
// balanced mix of heavy and light subtrees (snake-interleaved LPT), allowing up
// to 64 threads to participate concurrently without changing final node order.
std::vector<std::size_t> buildBalancedTaskOrder(const std::vector<Depth2Task>& tasks,
                                                int threads)
{
    const std::size_t count = tasks.size();
    std::vector<std::size_t> byWeight(count);
    for(std::size_t i = 0; i < count; ++i)
        byWeight[i] = i;
    std::sort(byWeight.begin(), byWeight.end(),
        [&tasks](std::size_t a, std::size_t b)
        {
            const std::size_t pa = tasks[a].rootNode.particleCount();
            const std::size_t pb = tasks[b].rootNode.particleCount();
            if(pa != pb)
                return pa > pb;
            return a < b;
        });

    const std::size_t workers = std::min<std::size_t>(
        static_cast<std::size_t>(std::max(1, threads)), count);
    if(workers <= 1)
        return byWeight;

    const std::size_t base = count / workers;
    const std::size_t rem = count % workers;
    std::vector<std::size_t> writePos(workers, 0);
    std::size_t pos = 0;
    for(std::size_t w = 0; w < workers; ++w)
    {
        writePos[w] = pos;
        pos += base + (w < rem ? 1 : 0);
    }

    std::vector<std::size_t> order(count);
    std::size_t idx = 0;
    for(std::size_t wave = 0; wave < base; ++wave)
    {
        if((wave & 1u) == 0)
        {
            for(std::size_t w = 0; w < workers; ++w)
                order[writePos[w]++] = byWeight[idx++];
        }
        else
        {
            for(std::size_t w = workers; w > 0; --w)
                order[writePos[w - 1]++] = byWeight[idx++];
        }
    }
    for(std::size_t w = 0; w < rem; ++w)
        order[writePos[w]++] = byWeight[idx++];
    return order;
}

void mergeDepth2Subtrees(std::vector<FmmNode>& nodes,
                         const std::vector<Depth1Plan>& d1Plans,
                         std::vector<Depth2Task>& tasks,
                         const std::vector<Vector3D>& positions,
                         const std::vector<std::size_t>& particleOrder)
{
    if(!tasks.empty())
    {
        std::size_t cursor = nodes.size();
        for(const Depth1Plan& d1 : d1Plans)
        {
            if(!d1.split)
                continue;
            const std::size_t d2Count = d1.taskEnd - d1.taskBegin;
            nodes[d1.nodeIndex].firstChild = cursor;
            nodes[d1.nodeIndex].childMask = d1.childMask;
            const std::size_t d2Base = cursor;
            cursor += d2Count;
            for(std::size_t t = d1.taskBegin; t < d1.taskEnd; ++t)
            {
                tasks[t].globalSelfIndex = d2Base + (t - d1.taskBegin);
                tasks[t].globalDescBase = cursor;
                cursor += tasks[t].localNodes.size() - 1;
            }
        }
        nodes.resize(cursor);

        VOLT::HostParallelFor("rich.gravity.fmm", tasks.size(), [&](std::size_t t)
        {
            const Depth2Task& task = tasks[t];
            const std::size_t selfIdx = task.globalSelfIndex;
            const std::size_t descBase = task.globalDescBase;
            FmmNode selfNode = task.localNodes[0];
            if(!selfNode.isLeaf())
                selfNode.firstChild = descBase + (selfNode.firstChild - 1);
            nodes[selfIdx] = selfNode;
            for(std::size_t u = 1; u < task.localNodes.size(); ++u)
            {
                FmmNode desc = task.localNodes[u];
                desc.parent = (desc.parent == 0) ? selfIdx : (descBase + (desc.parent - 1));
                if(!desc.isLeaf())
                    desc.firstChild = descBase + (desc.firstChild - 1);
                nodes[descBase + (u - 1)] = desc;
            }
        }, true, VOLT::Sched::Static);
    }

    // Depth-2 and deeper metadata are already computed inside each subtree;
    // finish depth-1 nodes (parallel only if any depth-1 node is a leaf) and root.
    if(!d1Plans.empty())
    {
        bool hasDepth1Leaf = false;
        for(const Depth1Plan& d1 : d1Plans)
        {
            if(!d1.split)
            {
                hasDepth1Leaf = true;
                break;
            }
        }
        const auto finishDepth1 = [&](std::size_t i)
        {
            FmmNode& node = nodes[d1Plans[i].nodeIndex];
            const double radius = node.isLeaf() ?
                computeLeafRadius(node, positions, particleOrder) :
                computeInternalRadius(node, nodes);
            node.currentRadius = radius;
            node.radius = radius;
        };
        if(hasDepth1Leaf)
        {
            VOLT::HostParallelFor("rich.gravity.fmm", d1Plans.size(),
                                  finishDepth1, true, VOLT::Sched::Static);
        }
        else
        {
            for(std::size_t i = 0; i < d1Plans.size(); ++i)
                finishDepth1(i);
        }
    }
    const double rootRadius = nodes[0].isLeaf() ?
        computeLeafRadius(nodes[0], positions, particleOrder) :
        computeInternalRadius(nodes[0], nodes);
    nodes[0].currentRadius = rootRadius;
    nodes[0].radius = rootRadius;
}

template<typename DecideSplitFn, typename BuildDepth2Fn>
void buildParallelBelowDepth2(std::vector<FmmNode>& nodes,
                              const std::vector<Vector3D>& positions,
                              std::vector<std::size_t>& particleOrder,
                              std::vector<std::size_t>& scratchOrder,
                              std::size_t leafCapacity,
                              bool materializeEmptyChildren,
                              int threads,
                              const DecideSplitFn& decideSplit,
                              const BuildDepth2Fn& buildDepth2,
                              FmmPersistentTreeStats* persistentStats)
{
    if(!decideSplit(nodes[0]))
    {
        finishMetadataInVector(nodes, positions, particleOrder);
        return;
    }

    std::array<std::size_t, 8> rootCounts{};
    partitionRange(nodes[0].center, nodes[0].particleBegin,
                   nodes[0].particleEnd, positions, particleOrder,
                   scratchOrder, rootCounts, true);
    appendChildrenTo(nodes, 0, rootCounts, materializeEmptyChildren);

    const std::size_t depth1End = nodes.size();
    std::vector<Depth1Plan> d1Plans;
    d1Plans.reserve(depth1End - 1);
    std::vector<Depth2Task> tasks;
    tasks.reserve(64);

    for(std::size_t cIdx = 1; cIdx < depth1End; ++cIdx)
    {
        Depth1Plan d1;
        d1.nodeIndex = cIdx;
        if(decideSplit(nodes[cIdx]))
        {
            std::array<std::size_t, 8> d1Counts{};
            partitionRange(nodes[cIdx].center, nodes[cIdx].particleBegin,
                           nodes[cIdx].particleEnd, positions,
                           particleOrder, scratchOrder, d1Counts, true);
            d1.split = true;
            d1.taskBegin = tasks.size();
            std::size_t begin = nodes[cIdx].particleBegin;
            for(int octant = 0; octant < 8; ++octant)
            {
                const std::size_t count = d1Counts[static_cast<std::size_t>(octant)];
                if(count == 0 && !materializeEmptyChildren)
                    continue;
                d1.childMask |= static_cast<std::uint8_t>(1u << octant);
                Depth2Task task;
                task.rootNode = makeChildNode(nodes[cIdx], cIdx, octant, begin, count);
                tasks.push_back(std::move(task));
                begin += count;
            }
            d1.taskEnd = tasks.size();
        }
        d1Plans.push_back(d1);
    }

    if(!tasks.empty())
    {
        const std::vector<std::size_t> execOrder =
            buildBalancedTaskOrder(tasks, threads);
        VOLT::HostParallelFor("rich.gravity.fmm", execOrder.size(),
            [&](std::size_t slot)
            {
                Depth2Task& task = tasks[execOrder[slot]];
                const std::size_t estNodes =
                    (task.rootNode.particleCount() /
                     std::max<std::size_t>(1, leafCapacity)) * 2 + 16;
                task.localNodes.reserve(estNodes);
                task.localNodes.push_back(task.rootNode);
                buildDepth2(task);
                finishMetadataInVector(task.localNodes, positions, particleOrder);
            }, true, VOLT::Sched::Static);

        if(persistentStats != nullptr)
        {
            for(const Depth2Task& task : tasks)
            {
                persistentStats->leafSplits += task.leafSplits;
                persistentStats->subtreeMerges += task.subtreeMerges;
            }
        }
    }

    mergeDepth2Subtrees(nodes, d1Plans, tasks, positions, particleOrder);
}
}

void FmmTree::build(const std::vector<Vector3D>& positions,
                    const Vector3D& domainLower,
                    const Vector3D& domainUpper,
                    const FmmGravityOptions& options)
{
    const FmmRootGeometry root =
        FmmRootGeometry::fromDomain(domainLower, domainUpper, true);
    buildWithRoot(positions, root, options);
}

void FmmTree::build(const std::vector<Vector3D>& positions,
                    const FmmRootGeometry& rootGeometry,
                    const FmmGravityOptions& options)
{
    buildWithRoot(positions, rootGeometry, options);
}

void FmmTree::initializeRoot(const std::vector<Vector3D>& positions,
                             const FmmRootGeometry& rootGeometry,
                             const FmmGravityOptions& options)
{
    nodes_.clear();
    particleOrder_.resize(positions.size());
    scratchOrder_.resize(positions.size());
    preOrder_.clear();
    postOrder_.clear();

    rootGeometry.validate();
    rootGeometry_ = rootGeometry;
    if(options.leafCapacity == 0 || options.maxDepth <= 0 ||
       options.maxDepth > FMM_MAX_TREE_DEPTH)
        throw UniversalError("FmmTree::build: invalid tree options");
    if(positions.empty())
    {
        if(rootGeometry.active)
            rootGeometry_ = FmmRootGeometry();
        return;
    }
    if(!rootGeometry.active)
        throw UniversalError("FmmTree::build: non-empty tree requires an active root");

    const auto validateAndSeedParticle = [&](std::size_t i)
    {
        const Vector3D& point = positions[i];
        if(!finiteVector(point))
        {
            UniversalError eo("FmmTree::build: non-finite particle position");
            eo.addEntry("particle", i);
            throw eo;
        }
        if(!rootGeometry.contains(point))
        {
            UniversalError eo("FmmTree::build: particle lies outside supplied domain");
            eo.addEntry("particle", i);
            throw eo;
        }
        particleOrder_[i] = i;
    };
    if(positions.size() >= kParallelParticleThreshold &&
       VOLT::Threads("rich.gravity.fmm") > 1)
    {
        VOLT::HostParallelFor("rich.gravity.fmm", positions.size(),
                              validateAndSeedParticle, true, VOLT::Sched::Static);
    }
    else
    {
        for(std::size_t i = 0; i < positions.size(); ++i)
            validateAndSeedParticle(i);
    }

    FmmNode root;
    root.center = rootGeometry.center;
    root.halfSize = rootGeometry.halfSize;
    root.particleEnd = positions.size();
    root.latticeId = rootGeometry.latticeId;
    root.latticeCenterX = rootGeometry.latticeCenterX;
    root.latticeCenterY = rootGeometry.latticeCenterY;
    root.latticeCenterZ = rootGeometry.latticeCenterZ;
    root.latticeHalfUnits = rootGeometry.latticeHalfUnits;
    root.latticeAligned = rootGeometry.latticeAligned;
    nodes_.push_back(root);
}

void FmmTree::buildWithRoot(const std::vector<Vector3D>& positions,
                            const FmmRootGeometry& rootGeometry,
                            const FmmGravityOptions& options)
{
    initializeRoot(positions, rootGeometry, options);
    if(nodes_.empty())
        return;

    const int threads = VOLT::Threads("rich.gravity.fmm");
    if(threads > 1 && positions.size() >= kParallelParticleThreshold)
    {
        buildParallelBelowDepth2(
            nodes_, positions, particleOrder_, scratchOrder_,
            options.leafCapacity, false, threads,
            [&options](const FmmNode& node) { return shouldSplitRegular(node, options); },
            [&](Depth2Task& task)
            {
                buildSubtreeLocal(task.localNodes, 0, positions,
                                  particleOrder_, scratchOrder_, options);
            },
            nullptr);
    }
    else
    {
        buildNode(0, positions, options);
        finishMetadata(positions);
    }

    preOrder_.reserve(nodes_.size());
    postOrder_.reserve(nodes_.size());
    collectOrders(0);
    validateInvariants(positions.size());
}

void FmmTree::buildPersistent(
    const std::vector<Vector3D>& positions,
    const FmmRootGeometry& rootGeometry,
    const FmmGravityOptions& options,
    std::size_t splitCapacity,
    std::size_t mergeCapacity,
    bool initializeFromScratch,
    FmmPersistentTreeStats& stats,
    bool allowEmptyInternalNodes)
{
    if(!(options.persistentRadiusSlackFactor >= 1.0) ||
       !std::isfinite(options.persistentRadiusSlackFactor))
        throw UniversalError(
            "FmmTree::buildPersistent: invalid persistent radius slack factor");

    if(splitCapacity <= options.leafCapacity ||
       mergeCapacity >= options.leafCapacity ||
       mergeCapacity >= splitCapacity)
        throw UniversalError("FmmTree::buildPersistent: invalid hysteresis capacities");
    if(!initializeFromScratch &&
       (!rootGeometry_.active || nodes_.empty() ||
        !sameRootGeometry(rootGeometry_, rootGeometry)))
        throw UniversalError(
            "FmmTree::buildPersistent: retained topology has a different root");
    if(!initializeFromScratch)
    {
        for(const FmmNode& node : nodes_)
        {
            if(!node.isLeaf() && node.childMask != 0xffu)
                throw UniversalError(
                    "FmmTree::buildPersistent: retained topology is not full-octant");
        }
    }

    // The planning radius is part of the conservative interaction contract,
    // but not of the dyadic node identity. Keep the previous envelope by
    // spatial key while rebuilding particle ranges. currentRadius remains the
    // tight geometry of this solve, while radius becomes the retained planning
    // envelope used by local and remote traversal.
    std::vector<std::pair<std::uint64_t, double>> previousRadiusByKey;
    if(!initializeFromScratch)
    {
        previousRadiusByKey.reserve(nodes_.size());
        for(const FmmNode& node : nodes_)
            previousRadiusByKey.emplace_back(node.spatialKey, node.radius);
        std::sort(previousRadiusByKey.begin(), previousRadiusByKey.end());
    }

    std::vector<std::uint64_t> previousInternalKeys;
    if(!initializeFromScratch)
    {
        previousInternalKeys.reserve(nodes_.size());
        for(const FmmNode& node : nodes_)
            if(!node.isLeaf())
                previousInternalKeys.push_back(node.spatialKey);
        std::sort(previousInternalKeys.begin(), previousInternalKeys.end());
    }

    stats = FmmPersistentTreeStats();
    stats.initializedFromScratch = initializeFromScratch;
    initializeRoot(positions, rootGeometry, options);
    if(nodes_.empty())
        return;

    const int threads = VOLT::Threads("rich.gravity.fmm");
    if(threads > 1 && positions.size() >= kParallelParticleThreshold)
    {
        buildParallelBelowDepth2(
            nodes_, positions, particleOrder_, scratchOrder_,
            options.leafCapacity, true, threads,
            [&](const FmmNode& node)
            {
                bool wasInternal = false;
                const bool split = shouldSplitPersistent(
                    node, options, splitCapacity, mergeCapacity,
                    initializeFromScratch, previousInternalKeys,
                    allowEmptyInternalNodes, wasInternal);
                if(!split)
                {
                    if(wasInternal)
                        ++stats.subtreeMerges;
                    return false;
                }
                if(!initializeFromScratch && !wasInternal)
                    ++stats.leafSplits;
                return true;
            },
            [&](Depth2Task& task)
            {
                buildPersistentSubtreeLocal(
                    task.localNodes, 0, positions, particleOrder_,
                    scratchOrder_, options, splitCapacity, mergeCapacity,
                    initializeFromScratch, previousInternalKeys,
                    task.leafSplits, task.subtreeMerges,
                    allowEmptyInternalNodes);
            },
            &stats);
    }
    else
    {
        buildPersistentNode(0, positions, options, splitCapacity, mergeCapacity,
                            initializeFromScratch, previousInternalKeys, stats,
                            allowEmptyInternalNodes);
        finishMetadata(positions);
    }

    // Grow an envelope only when the actual radius breaches the previous one.
    // Contraction keeps the previous radius, which is conservative.  When a
    // breach occurs, reserve fresh multiplicative headroom.  The node's cube
    // radius is an absolute geometric upper bound required by the wire checks.
    const auto updateEnvelope = [&](std::size_t i)
    {
        FmmNode& node = nodes_[i];
        const double actualRadius = node.currentRadius;
        const double cubeRadius = std::sqrt(3.0) * node.halfSize;
        double retainedRadius = std::min(
            cubeRadius, actualRadius * options.persistentRadiusSlackFactor);

        if(!initializeFromScratch)
        {
            const auto previous = std::lower_bound(
                previousRadiusByKey.begin(), previousRadiusByKey.end(),
                node.spatialKey,
                [](const std::pair<std::uint64_t, double>& value,
                   std::uint64_t key) { return value.first < key; });
            if(previous != previousRadiusByKey.end() &&
               previous->first == node.spatialKey)
            {
                const double tolerance =
                    64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, std::max(actualRadius, previous->second));
                if(actualRadius <= previous->second + tolerance)
                    retainedRadius = std::max(actualRadius, previous->second);
            }
        }

        if(!std::isfinite(retainedRadius) || retainedRadius < actualRadius ||
           retainedRadius > cubeRadius)
            throw UniversalError(
                "FmmTree::buildPersistent: invalid retained radius envelope");
        node.radius = retainedRadius;
    };
    if(threads > 1 && nodes_.size() >= kParallelNodeThreshold)
    {
        VOLT::HostParallelFor("rich.gravity.fmm", nodes_.size(), updateEnvelope,
                              true, VOLT::Sched::Static);
    }
    else
    {
        for(std::size_t i = 0; i < nodes_.size(); ++i)
            updateEnvelope(i);
    }

    preOrder_.reserve(nodes_.size());
    postOrder_.reserve(nodes_.size());
    collectOrders(0);
    validateInvariants(positions.size());

    for(const FmmNode& node : nodes_)
        if(node.isLeaf() && node.particleCount() == 0)
            ++stats.emptyLeaves;
}

void FmmTree::partitionNode(std::size_t nodeIndex,
                            const std::vector<Vector3D>& positions,
                            std::array<std::size_t, 8>& counts)
{
    const FmmNode node = nodes_[nodeIndex];
    partitionRange(node.center, node.particleBegin, node.particleEnd,
                   positions, particleOrder_, scratchOrder_, counts, false);
}

void FmmTree::appendChildren(std::size_t nodeIndex,
                             const std::array<std::size_t, 8>& counts,
                             bool materializeEmptyChildren)
{
    appendChildrenTo(nodes_, nodeIndex, counts, materializeEmptyChildren);
}

void FmmTree::buildNode(std::size_t nodeIndex,
                        const std::vector<Vector3D>& positions,
                        const FmmGravityOptions& options)
{
    buildSubtreeLocal(nodes_, nodeIndex, positions, particleOrder_,
                      scratchOrder_, options);
}

void FmmTree::buildPersistentNode(
    std::size_t nodeIndex,
    const std::vector<Vector3D>& positions,
    const FmmGravityOptions& options,
    std::size_t splitCapacity,
    std::size_t mergeCapacity,
    bool initializeFromScratch,
    const std::vector<std::uint64_t>& previousInternalKeys,
    FmmPersistentTreeStats& stats,
    bool allowEmptyInternalNodes)
{
    buildPersistentSubtreeLocal(
        nodes_, nodeIndex, positions, particleOrder_, scratchOrder_,
        options, splitCapacity, mergeCapacity, initializeFromScratch,
        previousInternalKeys, stats.leafSplits, stats.subtreeMerges,
        allowEmptyInternalNodes);
}

void FmmTree::finishMetadata(const std::vector<Vector3D>& positions)
{
    finishMetadataInVector(nodes_, positions, particleOrder_);
}

void FmmTree::collectOrders(std::size_t nodeIndex)
{
    preOrder_.push_back(nodeIndex);
    const FmmNode node = nodes_[nodeIndex];
    for(int octant = 0; octant < 8; ++octant)
    {
        const std::size_t child = childIndex(node, octant);
        if(child != std::numeric_limits<std::size_t>::max())
            collectOrders(child);
    }
    postOrder_.push_back(nodeIndex);
}

std::size_t FmmTree::childIndex(const FmmNode& node, int octant) const
{
    return childIndexOf(node, octant);
}

void FmmTree::assignExpansionOffsets(std::size_t coefficientCount)
{
    if(coefficientCount == 0 ||
       nodes_.size() > std::numeric_limits<std::size_t>::max() / coefficientCount)
        throw UniversalError(
            "FmmTree::assignExpansionOffsets: coefficient storage overflow");
    for(std::size_t i = 0; i < nodes_.size(); ++i)
    {
        nodes_[i].multipoleOffset = i * coefficientCount;
        nodes_[i].localOffset = i * coefficientCount;
    }
}

void FmmTree::validateInvariants(std::size_t particleCount) const
{
    if(nodes_.empty() || nodes_[0].particleBegin != 0 ||
       nodes_[0].particleEnd != particleCount ||
       nodes_[0].parent != std::numeric_limits<std::size_t>::max() ||
       nodes_[0].latticeId != rootGeometry_.latticeId ||
       nodes_[0].latticeCenterX != rootGeometry_.latticeCenterX ||
       nodes_[0].latticeCenterY != rootGeometry_.latticeCenterY ||
       nodes_[0].latticeCenterZ != rootGeometry_.latticeCenterZ ||
       nodes_[0].latticeHalfUnits != rootGeometry_.latticeHalfUnits ||
       nodes_[0].latticeAligned != rootGeometry_.latticeAligned)
        throw UniversalError("FmmTree::build: invalid root invariants");
    if(preOrder_.size() != nodes_.size() || postOrder_.size() != nodes_.size())
        throw UniversalError("FmmTree::build: incomplete traversal orders");

    const auto validateNode = [&](std::size_t i)
    {
        const FmmNode& node = nodes_[i];
        if(node.particleBegin > node.particleEnd ||
           node.particleEnd > particleCount ||
           !finiteVector(node.center) || !std::isfinite(node.radius) ||
           node.radius < 0 || !std::isfinite(node.currentRadius) ||
           node.currentRadius < 0 || node.currentRadius > node.radius)
            throw UniversalError("FmmTree::build: invalid node metadata");
        if(node.isLeaf())
        {
            if(node.childMask != 0)
                throw UniversalError("FmmTree::build: leaf has child mask");
            return;
        }
        if(node.childMask == 0 || node.firstChild >= nodes_.size())
            throw UniversalError(
                "FmmTree::build: internal node has no valid children");

        std::size_t cursor = node.particleBegin;
        for(int octant = 0; octant < 8; ++octant)
        {
            const std::size_t child = childIndex(node, octant);
            if(child == std::numeric_limits<std::size_t>::max())
                continue;
            if(child >= nodes_.size() || nodes_[child].parent != i ||
               nodes_[child].particleBegin != cursor)
                throw UniversalError(
                    "FmmTree::build: invalid parent/child partition");
            if(node.latticeAligned != 0)
            {
                const FmmNode& childNode = nodes_[child];
                if(node.latticeHalfUnits < 2 ||
                   (node.latticeHalfUnits & 1u) != 0)
                    throw UniversalError(
                        "FmmTree::build: invalid parent lattice half size");
                const std::uint64_t childHalfUnits =
                    node.latticeHalfUnits / 2;
                if(childNode.latticeAligned == 0 ||
                   childNode.latticeId != node.latticeId ||
                   childNode.latticeHalfUnits != childHalfUnits ||
                   childNode.latticeCenterX != childLatticeCoordinate(
                       node.latticeCenterX, childHalfUnits,
                       (octant & 4) != 0) ||
                   childNode.latticeCenterY != childLatticeCoordinate(
                       node.latticeCenterY, childHalfUnits,
                       (octant & 2) != 0) ||
                   childNode.latticeCenterZ != childLatticeCoordinate(
                       node.latticeCenterZ, childHalfUnits,
                       (octant & 1) != 0))
                    throw UniversalError(
                        "FmmTree::build: invalid child lattice metadata");
            }
            cursor = nodes_[child].particleEnd;
        }
        if(cursor != node.particleEnd)
            throw UniversalError(
                "FmmTree::build: child ranges do not cover parent");
    };
    if(nodes_.size() >= kParallelNodeThreshold &&
       VOLT::Threads("rich.gravity.fmm") > 1)
    {
        VOLT::HostParallelFor("rich.gravity.fmm", nodes_.size(), validateNode,
                              true, VOLT::Sched::Static);
    }
    else
    {
        for(std::size_t i = 0; i < nodes_.size(); ++i)
            validateNode(i);
    }
}

std::size_t FmmTree::leafCount() const
{
    std::size_t result = 0;
    for(const FmmNode& node : nodes_)
        result += node.isLeaf() ? 1 : 0;
    return result;
}

std::size_t FmmTree::maxDepth() const
{
    std::size_t result = 0;
    for(const FmmNode& node : nodes_)
        result = std::max(result, node.depth);
    return result;
}

std::uint64_t FmmTree::topologyHash() const
{
    const std::uint64_t offset = 1469598103934665603ull;
    const std::uint64_t prime = 1099511628211ull;
    std::uint64_t hash = offset;
    for(const FmmNode& node : nodes_)
    {
        const std::uint64_t values[4] = {
            node.spatialKey,
            static_cast<std::uint64_t>(node.childMask),
            static_cast<std::uint64_t>(node.depth),
            static_cast<std::uint64_t>(node.particleCount())};
        for(std::uint64_t value : values)
        {
            for(int byte = 0; byte < 8; ++byte)
            {
                hash ^= (value >> (8 * byte)) & 0xffu;
                hash *= prime;
            }
        }
    }
    return hash;
}

std::size_t FmmTree::bytesOwned() const
{
    return nodes_.capacity() * sizeof(FmmNode) +
           particleOrder_.capacity() * sizeof(std::size_t) +
           scratchOrder_.capacity() * sizeof(std::size_t) +
           preOrder_.capacity() * sizeof(std::size_t) +
           postOrder_.capacity() * sizeof(std::size_t);
}
