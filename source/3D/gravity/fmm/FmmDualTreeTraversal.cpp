#include "3D/gravity/fmm/FmmDualTreeTraversal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

#include "3D/gravity/fmm/FmmKernels.hpp"
#include "3D/gravity/fmm/FmmTargetGroups.hpp"
#include "VOLT/Host.hpp"
#include "misc/universal_error.hpp"

namespace
{
enum class RejectionReason
{
    None,
    SameNode,
    Overlap,
    Ratio
};

double centerDistance(const FmmNode& first, const FmmNode& second)
{
    const Vector3D delta = first.center - second.center;
    return std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
}

bool cubesOverlap(const FmmNode& first, const FmmNode& second)
{
    return std::abs(first.center.x - second.center.x) <= first.halfSize + second.halfSize &&
           std::abs(first.center.y - second.center.y) <= first.halfSize + second.halfSize &&
           std::abs(first.center.z - second.center.z) <= first.halfSize + second.halfSize;
}

RejectionReason admissibility(const FmmNode& target,
                              const FmmNode& source,
                              bool identicalNode,
                              double thetaCritical)
{
    if(identicalNode)
        return RejectionReason::SameNode;
    if(cubesOverlap(target, source))
        return RejectionReason::Overlap;
    const double separation = centerDistance(target, source);
    if(!(separation > 0.0) ||
       target.radius + source.radius > thetaCritical * separation)
        return RejectionReason::Ratio;
    return RejectionReason::None;
}

void recordRejection(RejectionReason reason, FmmSolveStats& stats)
{
    if(reason == RejectionReason::SameNode)
        ++stats.rejectedSameNode;
    else if(reason == RejectionReason::Overlap)
        ++stats.rejectedOverlap;
    else if(reason == RejectionReason::Ratio)
        ++stats.rejectedRatio;
}

struct GeometryHashKey {
    std::uint64_t KeyX = 0;
    std::uint64_t KeyY = 0;
    std::uint64_t KeyZ = 0;
    std::uint64_t KeyKind = 0;
    std::uint64_t InverseScaleBits = 0;

    bool operator==(const GeometryHashKey& Other) const
    {
        return KeyX == Other.KeyX && KeyY == Other.KeyY &&
               KeyZ == Other.KeyZ && KeyKind == Other.KeyKind &&
               InverseScaleBits == Other.InverseScaleBits;
    }
};

struct GeometryHashKeyHasher {
    std::size_t operator()(const GeometryHashKey& Key) const
    {
        std::uint64_t H = Key.KeyX * 0x9e3779b97f4a7c15ull;
        H ^= Key.KeyY + 0xbf58476d1ce4e5b9ull + (H << 6) + (H >> 2);
        H ^= Key.KeyZ + 0x94d049bb133111ebull + (H << 6) + (H >> 2);
        H ^= Key.KeyKind + 0x9e3779b97f4a7c15ull + (H << 6) + (H >> 2);
        H ^= Key.InverseScaleBits + 0xbf58476d1ce4e5b9ull + (H << 6) + (H >> 2);
        return static_cast<std::size_t>(H);
    }
};

constexpr std::size_t kProgressInterval = 4096;
}

void FmmLocalInteractionPlan::clear()
{
    std::vector<M2LPair>().swap(m2lPairs);
    std::vector<P2PPair>().swap(p2pPairs);
    std::vector<TargetRange>().swap(m2lTargetRanges);
    std::vector<TargetRange>().swap(p2pTargetRanges);
    std::vector<FmmM2LOperatorCache::PreparedGeometry>().swap(geometries);
    std::vector<std::uint64_t>().swap(geometryUseCounts);
    std::vector<NodeGeometry>().swap(nodeGeometry);
    rejectedSameNode = 0;
    rejectedOverlap = 0;
    rejectedRatio = 0;
    maxTraversalStack = 0;
    initialized = false;
}

std::size_t FmmLocalInteractionPlan::bytesOwned() const
{
    return m2lPairs.capacity() * sizeof(M2LPair) +
           p2pPairs.capacity() * sizeof(P2PPair) +
           m2lTargetRanges.capacity() * sizeof(TargetRange) +
           p2pTargetRanges.capacity() * sizeof(TargetRange) +
           geometries.capacity() *
               sizeof(FmmM2LOperatorCache::PreparedGeometry) +
           geometryUseCounts.capacity() * sizeof(std::uint64_t) +
           nodeGeometry.capacity() * sizeof(NodeGeometry);
}

void FmmDualTreeTraversal::buildLocalPlan(
    const FmmTree& tree,
    double thetaCritical,
    FmmLocalInteractionPlan& plan)
{
    plan.clear();
    const std::vector<FmmNode>& nodes = tree.nodes();
    if(nodes.empty())
    {
        plan.initialized = true;
        return;
    }
    if(nodes.size() > static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max()))
        throw UniversalError(
            "FmmDualTreeTraversal::buildLocalPlan: tree exceeds compact index range");

    plan.nodeGeometry.reserve(nodes.size());
    for(const FmmNode& node : nodes)
    {
        plan.nodeGeometry.push_back(FmmLocalInteractionPlan::NodeGeometry{
            node.center, node.halfSize, node.radius, node.isLeaf()});
    }
    typedef std::pair<std::size_t, std::size_t> NodePair;
    std::unordered_map<GeometryHashKey, std::uint32_t, GeometryHashKeyHasher>
        geometryIndexByHash;
    geometryIndexByHash.reserve(std::min<std::size_t>(nodes.size() * 4, 32768));
    std::vector<NodePair> stack;
    stack.push_back(NodePair(0, 0));
    while(!stack.empty())
    {
        plan.maxTraversalStack = std::max(plan.maxTraversalStack, stack.size());
        const NodePair pair = stack.back();
        stack.pop_back();
        const FmmNode& target = nodes[pair.first];
        const FmmNode& source = nodes[pair.second];
        const RejectionReason reason = admissibility(
            target, source, pair.first == pair.second, thetaCritical);
        if(reason == RejectionReason::None)
        {
            const FmmM2LOperatorCache::PreparedGeometry geometry =
                FmmM2LOperatorCache::prepare(source, target);
            std::uint64_t inverseScaleBits = 0;
            static_assert(sizeof(inverseScaleBits) == sizeof(geometry.inverseScale),
                          "prepared inverse scale must be 64-bit");
            std::memcpy(&inverseScaleBits, &geometry.inverseScale,
                        sizeof(inverseScaleBits));
            const GeometryHashKey hashKey{
                geometry.keyX, geometry.keyY, geometry.keyZ,
                geometry.keyKind, inverseScaleBits};
            auto inserted = geometryIndexByHash.emplace(
                hashKey, static_cast<std::uint32_t>(plan.geometries.size()));
            if(inserted.second)
            {
                if(plan.geometries.size() >= static_cast<std::size_t>(
                        std::numeric_limits<std::uint32_t>::max()))
                    throw UniversalError(
                        "FmmDualTreeTraversal::buildLocalPlan: too many geometries");
                inserted.first->second =
                    static_cast<std::uint32_t>(plan.geometries.size());
                plan.geometries.push_back(geometry);
                plan.geometryUseCounts.push_back(0);
            }
            const std::uint32_t geometryIndex = inserted.first->second;

            const Vector3D delta = target.center - source.center;
            const double separation = std::sqrt(delta.x * delta.x +
                delta.y * delta.y + delta.z * delta.z);
            const double exactLimit = thetaCritical * separation;
            float conservativeLimit = static_cast<float>(exactLimit);
            if(static_cast<double>(conservativeLimit) > exactLimit)
                conservativeLimit = std::nextafter(conservativeLimit, 0.0f);
            plan.m2lPairs.push_back(FmmLocalInteractionPlan::M2LPair{
                static_cast<std::uint32_t>(pair.first),
                static_cast<std::uint32_t>(pair.second),
                geometryIndex, conservativeLimit});
            if(plan.geometryUseCounts[geometryIndex] ==
               std::numeric_limits<std::uint64_t>::max())
                throw UniversalError(
                    "FmmDualTreeTraversal::buildLocalPlan: geometry use count overflow");
            ++plan.geometryUseCounts[geometryIndex];
            continue;
        }

        if(reason == RejectionReason::SameNode)
            ++plan.rejectedSameNode;
        else if(reason == RejectionReason::Overlap)
            ++plan.rejectedOverlap;
        else if(reason == RejectionReason::Ratio)
            ++plan.rejectedRatio;

        if(target.isLeaf() && source.isLeaf())
        {
            plan.p2pPairs.push_back(FmmLocalInteractionPlan::P2PPair{
                static_cast<std::uint32_t>(pair.first),
                static_cast<std::uint32_t>(pair.second)});
            continue;
        }

        const bool splitTarget = !target.isLeaf() &&
            (source.isLeaf() || target.radius >= source.radius);
        if(splitTarget)
        {
            for(int octant = 7; octant >= 0; --octant)
            {
                const std::size_t child = tree.childIndex(target, octant);
                if(child != std::numeric_limits<std::size_t>::max())
                    stack.push_back(NodePair(child, pair.second));
            }
        }
        else
        {
            for(int octant = 7; octant >= 0; --octant)
            {
                const std::size_t child = tree.childIndex(source, octant);
                if(child != std::numeric_limits<std::size_t>::max())
                    stack.push_back(NodePair(pair.first, child));
            }
        }
    }

    if(plan.m2lPairs.size() > static_cast<std::size_t>(
           std::numeric_limits<std::uint32_t>::max()) ||
       plan.p2pPairs.size() > static_cast<std::size_t>(
           std::numeric_limits<std::uint32_t>::max()))
        throw UniversalError(
            "FmmDualTreeTraversal::buildLocalPlan: interaction plan exceeds compact range");
    // Target-major order (stable, so each target keeps the traversal's order of its pairs): runLocalPlan runs the
    // pairs of a target on one thread
    std::stable_sort(plan.m2lPairs.begin(), plan.m2lPairs.end(),
        [](const FmmLocalInteractionPlan::M2LPair& First,
           const FmmLocalInteractionPlan::M2LPair& Second) {
            return First.targetNode < Second.targetNode;
        });
    std::stable_sort(plan.p2pPairs.begin(), plan.p2pPairs.end(),
        [](const FmmLocalInteractionPlan::P2PPair& First,
           const FmmLocalInteractionPlan::P2PPair& Second) {
            return First.targetNode < Second.targetNode;
        });
    const auto BuildTargetRanges = [](
        const auto& Pairs,
        std::vector<FmmLocalInteractionPlan::TargetRange>& Ranges) {
        Ranges.clear();
        std::size_t Cursor = 0;
        while(Cursor < Pairs.size()) {
            const std::size_t Begin = Cursor;
            const std::uint32_t Target = Pairs[Cursor].targetNode;
            do {
                ++Cursor;
            } while(Cursor < Pairs.size() && Pairs[Cursor].targetNode == Target);
            Ranges.push_back(FmmLocalInteractionPlan::TargetRange{
                Target, static_cast<std::uint32_t>(Begin),
                static_cast<std::uint32_t>(Cursor)});
        }
    };
    BuildTargetRanges(plan.m2lPairs, plan.m2lTargetRanges);
    BuildTargetRanges(plan.p2pPairs, plan.p2pTargetRanges);
    plan.m2lPairs.shrink_to_fit();
    plan.p2pPairs.shrink_to_fit();
    plan.m2lTargetRanges.shrink_to_fit();
    plan.p2pTargetRanges.shrink_to_fit();
    plan.geometries.shrink_to_fit();
    plan.geometryUseCounts.shrink_to_fit();
    plan.nodeGeometry.shrink_to_fit();
    plan.initialized = true;
}

bool FmmDualTreeTraversal::localPlanReusable(
    const FmmTree& tree,
    const FmmLocalInteractionPlan& plan)
{
    if(!plan.initialized)
        return false;
    if(plan.geometryUseCounts.size() != plan.geometries.size())
        return false;

    std::uint64_t plannedM2LCount = 0;
    for(std::uint64_t count : plan.geometryUseCounts)
    {
        if(count == 0 || count >
           std::numeric_limits<std::uint64_t>::max() - plannedM2LCount)
            return false;
        plannedM2LCount += count;
    }
    if(plannedM2LCount != static_cast<std::uint64_t>(plan.m2lPairs.size()))
        return false;

    const std::vector<FmmNode>& nodes = tree.nodes();
    if(plan.nodeGeometry.size() != nodes.size())
        return false;

    bool radiiUnchanged = true;
    for(std::size_t i = 0; i < nodes.size(); ++i)
    {
        const FmmNode& node = nodes[i];
        const FmmLocalInteractionPlan::NodeGeometry& saved =
            plan.nodeGeometry[i];
        // Prepared operators depend on node centers, while overlap decisions
        // depend on half sizes and P2P terminals depend on leaf status.  A
        // change in any of those requires rebuilding the plan.
        if(node.center.x != saved.center.x ||
           node.center.y != saved.center.y ||
           node.center.z != saved.center.z ||
           node.halfSize != saved.halfSize ||
           node.isLeaf() != saved.leaf)
            return false;
        if(node.radius != saved.radius)
            radiiUnchanged = false;
    }
    if(radiiUnchanged)
        return true;

    // Centers/topology are unchanged, but particle motion changed bounding
    // radii. Preserve the old conservative reuse test in that less-common
    // case rather than forcing a topology-plan rebuild.
    for(const FmmLocalInteractionPlan::M2LPair& pair : plan.m2lPairs)
    {
        if(pair.targetNode >= nodes.size() || pair.sourceNode >= nodes.size() ||
           pair.geometryIndex >= plan.geometries.size())
            return false;
        if(nodes[pair.targetNode].radius + nodes[pair.sourceNode].radius >
           pair.admissibleRadiusSum)
            return false;
    }
    for(const FmmLocalInteractionPlan::P2PPair& pair : plan.p2pPairs)
    {
        if(pair.targetNode >= nodes.size() || pair.sourceNode >= nodes.size() ||
           !nodes[pair.targetNode].isLeaf() || !nodes[pair.sourceNode].isLeaf())
            return false;
    }
    return true;
}

void FmmDualTreeTraversal::runLocalPlan(
    const FmmTree& tree,
    const FmmLocalInteractionPlan& plan,
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const FmmTaylorExpansion& layout,
    const std::vector<double>& multipoles,
    std::vector<double>& locals,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    FmmM2LOperatorCache& operatorCache,
    std::size_t maxOperatorCacheBytes,
    FmmSolveStats& stats,
    FmmTraversalProgress progress,
    void* progressContext,
    const std::vector<unsigned char>* targetNodeMask,
    const std::vector<unsigned char>* particleTargetMask)
{
    if(!plan.initialized)
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: uninitialized plan");
    const std::vector<FmmNode>& nodes = tree.nodes();
    if(targetNodeMask != nullptr && targetNodeMask->size() != nodes.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: target mask does not match the tree");
    if(particleTargetMask != nullptr && particleTargetMask->size() != positions.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: particle target mask does not match the particles");
    // With a target mask, an interaction whose target subtree holds no target
    // particle is skipped: its result would only reach particles whose
    // acceleration the caller does not use.
    const auto untargeted = [targetNodeMask](std::uint32_t node)
    {
        return targetNodeMask != nullptr && (*targetNodeMask)[node] == 0;
    };

    // The persistent full-octant tree is a stable superset of all interactions
    // that may become active during this topology epoch. Build a cheap dynamic
    // occupancy mask so empty source/target subtrees do not resolve operators
    // or enter the hot M2L loop.
    std::vector<std::uint64_t> activeGeometryUseCounts(
        plan.geometries.size(), 0);
    std::vector<std::uint32_t> activeM2LIndices;
    std::vector<std::uint32_t> activeP2PIndices;
    const std::size_t progressEvery = kProgressInterval;
    std::size_t progressCountdown = progressEvery;
    const auto AdvanceProgress = [&](std::size_t Steps) {
        if(progress == nullptr || Steps == 0)
            return;
        if(Steps >= progressCountdown) {
            progress(progressContext);
            progressCountdown = progressEvery;
        } else {
            progressCountdown -= Steps;
        }
    };
    if(plan.m2lPairs.size() > std::numeric_limits<std::uint32_t>::max() ||
       plan.p2pPairs.size() > std::numeric_limits<std::uint32_t>::max())
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: interaction plan is too large");
    if((!plan.m2lPairs.empty() && plan.m2lTargetRanges.empty()) ||
       (!plan.p2pPairs.empty() && plan.p2pTargetRanges.empty()))
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: missing target ranges for retained plan");
    std::size_t activeM2LCount = 0;
    for(const FmmLocalInteractionPlan::TargetRange& Range : plan.m2lTargetRanges) {
        if(Range.targetNode >= nodes.size() || Range.begin > Range.end ||
           Range.end > plan.m2lPairs.size())
            throw UniversalError(
                "FmmDualTreeTraversal::runLocalPlan: invalid retained M2L target range");
        const std::size_t Span = static_cast<std::size_t>(Range.end - Range.begin);
        if(nodes[Range.targetNode].particleCount() == 0) {
            stats.localInactiveM2LCount += static_cast<std::uint64_t>(Span);
            AdvanceProgress(Span);
            continue;
        }
        if(untargeted(Range.targetNode)) {
            stats.localTargetPrunedM2LCount += static_cast<std::uint64_t>(Span);
            AdvanceProgress(Span);
            continue;
        }
        for(std::size_t pairIndex = Range.begin; pairIndex < Range.end; ++pairIndex) {
            const FmmLocalInteractionPlan::M2LPair& pair = plan.m2lPairs[pairIndex];
            if(pair.targetNode != Range.targetNode || pair.sourceNode >= nodes.size() ||
               pair.geometryIndex >= plan.geometries.size())
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: invalid retained M2L pair");
            if(nodes[pair.sourceNode].particleCount() == 0) {
                ++stats.localInactiveM2LCount;
                AdvanceProgress(1);
                continue;
            }
            activeM2LIndices.push_back(static_cast<std::uint32_t>(pairIndex));
            if(activeGeometryUseCounts[pair.geometryIndex] ==
               std::numeric_limits<std::uint64_t>::max())
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: active geometry count overflow");
            ++activeGeometryUseCounts[pair.geometryIndex];
            ++activeM2LCount;
        }
    }
    const bool DirectOrder2 = layout.order() == 2;
    std::vector<double> derivativeScratch;
    std::vector<double> uncachedOperator;
    std::vector<const std::vector<double>*> resolvedOperators;
    bool operatorsResolved = false;
    if(!DirectOrder2) {
        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                activeM2LCount, true);
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
        operatorsResolved = operatorCache.resolvePreparedBatch(
            plan.geometries, activeGeometryUseCounts, layout,
            derivativeScratch, uncachedOperator, resolvedOperators);
    }

    std::uint64_t extraCacheHits = 0;
    std::uint64_t extraCacheMisses = 0;
    std::uint64_t extraCacheBypasses = 0;
    std::uint64_t extraIntegerKeyHits = 0;
    std::uint64_t extraIntegerKeyMisses = 0;

    stats.rejectedSameNode += plan.rejectedSameNode;
    stats.rejectedOverlap += plan.rejectedOverlap;
    stats.rejectedRatio += plan.rejectedRatio;
    stats.maxTraversalStack = std::max(stats.maxTraversalStack,
                                      plan.maxTraversalStack);
    if(DirectOrder2)
    {
        // Closed-form order-2 M2L in registers: the pairs of each target run on one thread
        FmmTargetGroups::ForEach(activeM2LIndices,
            [&plan](std::uint32_t pairIndex) { return plan.m2lPairs[pairIndex].targetNode; },
            [&](const std::uint32_t* pairIndex, const std::uint32_t* last)
            {
                for(; pairIndex != last; ++pairIndex)
                {
                    const FmmLocalInteractionPlan::M2LPair& pair = plan.m2lPairs[*pairIndex];
                    const FmmNode& target = nodes[pair.targetNode];
                    const FmmNode& source = nodes[pair.sourceNode];
                    const Vector3D displacement = target.center - source.center;
                    FmmKernels::translateM2LOrder2Direct(
                        displacement,
                        multipoles.data() + source.multipoleOffset,
                        locals.data() + target.localOffset);
                }
            });
    }
    else
    {
        // One M2L pair, with its operator
        const auto translate = [&](std::uint32_t pairIndex, const std::vector<double>* coefficients,
                                   double inverseScale)
        {
            if(coefficients == nullptr)
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: missing active M2L operator");
            const FmmLocalInteractionPlan::M2LPair& pair = plan.m2lPairs[pairIndex];
            FmmKernels::translateM2L(nodes[pair.sourceNode], nodes[pair.targetNode], layout,
                                     multipoles, locals, *coefficients, inverseScale);
        };
        if(operatorsResolved)
        {
            // Every operator is resolved: the pairs of each target run on one thread
            FmmTargetGroups::ForEach(activeM2LIndices,
                [&plan](std::uint32_t pairIndex) { return plan.m2lPairs[pairIndex].targetNode; },
                [&](const std::uint32_t* pairIndex, const std::uint32_t* last)
                {
                    for(; pairIndex != last; ++pairIndex)
                    {
                        const std::uint32_t geometry = plan.m2lPairs[*pairIndex].geometryIndex;
                        translate(*pairIndex, resolvedOperators[geometry],
                                  plan.geometries[geometry].inverseScale);
                    }
                });
        }
        else
        {
            // The operator cache cannot hold all active geometries. First,
            // serially populate up to maxEntries() prioritizing the hottest
            // active geometries; then freeze a direct pointer table and run
            // all active M2L target groups in parallel with per-thread scratch.
            std::vector<unsigned char> prePopulated(plan.geometries.size(), 0u);
            if(operatorCache.entries() < operatorCache.maxEntries())
            {
                std::vector<std::uint32_t> activeGeometries;
                activeGeometries.reserve(plan.geometries.size());
                for(std::size_t g = 0; g < plan.geometries.size(); ++g)
                {
                    if(activeGeometryUseCounts[g] != 0)
                        activeGeometries.push_back(static_cast<std::uint32_t>(g));
                }
                std::sort(activeGeometries.begin(), activeGeometries.end(),
                    [&activeGeometryUseCounts](std::uint32_t first, std::uint32_t second)
                    {
                        if(activeGeometryUseCounts[first] != activeGeometryUseCounts[second])
                            return activeGeometryUseCounts[first] > activeGeometryUseCounts[second];
                        return first < second;
                    });
                for(std::uint32_t g : activeGeometries)
                {
                    if(operatorCache.entries() >= operatorCache.maxEntries())
                        break;
                    const FmmM2LOperatorCache::Lookup lookup =
                        operatorCache.getPrepared(plan.geometries[g], layout,
                                                  derivativeScratch, uncachedOperator);
                    // 1 = cached during prepopulation (0 bypasses recorded),
                    // 2 = bypassed during prepopulation (1 bypass recorded).
                    prePopulated[g] =
                        (lookup.coefficients == &uncachedOperator) ? 2u : 1u;
                    AdvanceProgress(1);
                }
            }

            resolvedOperators.assign(plan.geometries.size(), nullptr);
            for(std::size_t g = 0; g < plan.geometries.size(); ++g)
            {
                const std::uint64_t useCount = activeGeometryUseCounts[g];
                if(useCount == 0)
                    continue;
                const FmmM2LOperatorCache::PreparedGeometry& geometry = plan.geometries[g];
                const std::vector<double>* cached = operatorCache.findPrepared(geometry);
                resolvedOperators[g] = cached;
                const std::uint64_t preLookup = prePopulated[g] != 0u ? 1u : 0u;
                const std::uint64_t remaining = useCount - preLookup;
                if(cached != nullptr)
                {
                    extraCacheHits += remaining;
                    if(geometry.integerKey)
                        extraIntegerKeyHits += remaining;
                }
                else
                {
                    extraCacheMisses += remaining;
                    extraCacheBypasses +=
                        useCount - (prePopulated[g] == 2u ? 1u : 0u);
                    if(geometry.integerKey)
                        extraIntegerKeyMisses += remaining;
                }
            }

            struct alignas(64) OverflowScratch
            {
                std::vector<double> derivatives;
                std::vector<double> computed;
                const FmmM2LOperatorCache::PreparedGeometry* computedFor = nullptr;
            };
            const int numThreads = std::max(1, VOLT::Threads("rich.gravity.fmm"));
            std::vector<OverflowScratch> threadScratch(static_cast<std::size_t>(numThreads));

            FmmTargetGroups::ForEach(activeM2LIndices,
                [&plan](std::uint32_t pairIndex) { return plan.m2lPairs[pairIndex].targetNode; },
                [&](const std::uint32_t* pairIndex, const std::uint32_t* last)
                {
                    OverflowScratch localFallback;
                    OverflowScratch& scratch = [&]() -> OverflowScratch& {
                        if(numThreads == 1)
                            return threadScratch[0];
                        const int tid = VOLT::ThreadIndex();
                        if(tid >= 0 && tid < numThreads)
                            return threadScratch[static_cast<std::size_t>(tid)];
                        return localFallback;
                    }();
                    for(; pairIndex != last; ++pairIndex)
                    {
                        const std::uint32_t geometryIndex =
                            plan.m2lPairs[*pairIndex].geometryIndex;
                        const FmmM2LOperatorCache::PreparedGeometry& geometry =
                            plan.geometries[geometryIndex];
                        const std::vector<double>* coefficients =
                            resolvedOperators[geometryIndex];
                        if(coefficients == nullptr)
                        {
                            if(scratch.computedFor == nullptr ||
                               scratch.computedFor->keyX != geometry.keyX ||
                               scratch.computedFor->keyY != geometry.keyY ||
                               scratch.computedFor->keyZ != geometry.keyZ ||
                               scratch.computedFor->keyKind != geometry.keyKind)
                            {
                                FmmKernels::computeM2LOperator(
                                    geometry.direction, layout,
                                    scratch.derivatives, scratch.computed);
                                scratch.computedFor = &geometry;
                            }
                            coefficients = &scratch.computed;
                        }
                        translate(*pairIndex, coefficients, geometry.inverseScale);
                    }
                });
        }
    }
    stats.m2lCount += activeM2LIndices.size();
    if(progress != nullptr)
        progress(progressContext);
    for(const FmmLocalInteractionPlan::TargetRange& Range : plan.p2pTargetRanges) {
        if(Range.targetNode >= nodes.size() || Range.begin > Range.end ||
           Range.end > plan.p2pPairs.size())
            throw UniversalError(
                "FmmDualTreeTraversal::runLocalPlan: invalid retained P2P target range");
        const std::size_t Span = static_cast<std::size_t>(Range.end - Range.begin);
        if(nodes[Range.targetNode].particleCount() == 0) {
            stats.localInactiveP2PBlockCount += static_cast<std::uint64_t>(Span);
            AdvanceProgress(Span);
            continue;
        }
        if(untargeted(Range.targetNode)) {
            stats.localTargetPrunedP2PBlockCount += static_cast<std::uint64_t>(Span);
            AdvanceProgress(Span);
            continue;
        }
        for(std::size_t pairIndex = Range.begin; pairIndex < Range.end; ++pairIndex) {
            const FmmLocalInteractionPlan::P2PPair& pair = plan.p2pPairs[pairIndex];
            if(pair.targetNode != Range.targetNode || pair.sourceNode >= nodes.size())
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: invalid retained P2P pair");
            if(nodes[pair.sourceNode].particleCount() == 0) {
                ++stats.localInactiveP2PBlockCount;
                AdvanceProgress(1);
                continue;
            }
            activeP2PIndices.push_back(static_cast<std::uint32_t>(pairIndex));
        }
    }
    // The blocks of each target leaf run on one thread. Hoist active target
    // filtering once per target leaf, keep self-leaf (T, T) on accumulateP2P
    // (which uses upper-triangle symmetry when unmasked), and batch cross-leaf
    // sources (S != T, strictly disjoint particle sets) into L1-friendly SoA
    // chunks so target positions and accumulators stay in SIMD registers.
    constexpr std::size_t kCrossLeafChunkCapacity = 512;
    struct alignas(64) P2PThreadScratch
    {
        std::vector<std::size_t> activeTargets;
        std::vector<double> srcX;
        std::vector<double> srcY;
        std::vector<double> srcZ;
        std::vector<double> srcM;
    };
    const int p2pNumThreads = std::max(1, VOLT::Threads("rich.gravity.fmm"));
    std::vector<P2PThreadScratch> p2pThreadScratch(
        static_cast<std::size_t>(p2pNumThreads));
    const std::vector<std::size_t>& particleOrder = tree.particleOrder();
    std::atomic<std::uint64_t> p2pPairCount{0};
    FmmTargetGroups::ForEach(activeP2PIndices,
        [&plan](std::uint32_t pairIndex) { return plan.p2pPairs[pairIndex].targetNode; },
        [&](const std::uint32_t* firstPair, const std::uint32_t* lastPair)
        {
            if(firstPair == lastPair)
                return;
            P2PThreadScratch localFallback;
            P2PThreadScratch& scratch = [&]() -> P2PThreadScratch& {
                if(p2pNumThreads == 1)
                    return p2pThreadScratch[0];
                const int tid = VOLT::ThreadIndex();
                if(tid >= 0 && tid < p2pNumThreads)
                    return p2pThreadScratch[static_cast<std::size_t>(tid)];
                return localFallback;
            }();

            const std::uint32_t targetNode = plan.p2pPairs[*firstPair].targetNode;
            const FmmNode& target = nodes[targetNode];
            const std::size_t* activePtr = nullptr;
            std::size_t activeCount = 0;
            if(particleTargetMask == nullptr)
            {
                activeCount = target.particleCount();
                if(activeCount == 0)
                    return;
                activePtr = particleOrder.data() + target.particleBegin;
            }
            else
            {
                scratch.activeTargets.clear();
                for(std::size_t ti = target.particleBegin; ti < target.particleEnd; ++ti)
                {
                    const std::size_t particle = particleOrder[ti];
                    if((*particleTargetMask)[particle] != 0)
                        scratch.activeTargets.push_back(particle);
                }
                activeCount = scratch.activeTargets.size();
                if(activeCount == 0)
                    return;
                activePtr = scratch.activeTargets.data();
            }

            std::uint64_t evaluatedPairs = 0;
            std::size_t srcCount = 0;
            const std::uint32_t* batchBegin = firstPair;
            const auto flushCrossLeafBatch = [&](const std::uint32_t* batchEnd)
            {
                if(srcCount == 0)
                    return;
                std::size_t coincidentTarget = 0;
                std::size_t coincidentSourceOffset = 0;
                if(!FmmKernels::accumulateP2PSimdSoA(
                        positions, activePtr, activeCount,
                        Vector3D(0.0, 0.0, 0.0),
                        scratch.srcX.data(), scratch.srcY.data(),
                        scratch.srcZ.data(), scratch.srcM.data(),
                        nullptr, srcCount, false,
                        acceleration, positiveKernelPotential,
                        evaluatedPairs, coincidentTarget, coincidentSourceOffset))
                {
                    std::size_t resolvedSource = coincidentSourceOffset;
                    std::size_t offset = 0;
                    for(const std::uint32_t* p = batchBegin; p != batchEnd; ++p)
                    {
                        const FmmLocalInteractionPlan::P2PPair& cp = plan.p2pPairs[*p];
                        if(cp.sourceNode == targetNode)
                            continue;
                        const FmmNode& src = nodes[cp.sourceNode];
                        const std::size_t count = src.particleCount();
                        if(coincidentSourceOffset < offset + count)
                        {
                            resolvedSource =
                                particleOrder[src.particleBegin + (coincidentSourceOffset - offset)];
                            break;
                        }
                        offset += count;
                    }
                    UniversalError eo(
                        "FmmKernels::accumulateP2P: coincident source and target positions");
                    eo.addEntry("target_index", coincidentTarget);
                    eo.addEntry("source_index", resolvedSource);
                    throw eo;
                }
                srcCount = 0;
                batchBegin = batchEnd;
            };

            for(const std::uint32_t* pairPtr = firstPair; pairPtr != lastPair; ++pairPtr)
            {
                const FmmLocalInteractionPlan::P2PPair& pair = plan.p2pPairs[*pairPtr];
                const FmmNode& source = nodes[pair.sourceNode];
                if(pair.sourceNode == targetNode)
                {
                    flushCrossLeafBatch(pairPtr);
                    FmmKernels::accumulateP2P(
                        positions, positions, masses,
                        particleOrder, particleOrder,
                        target.particleBegin, target.particleEnd,
                        source.particleBegin, source.particleEnd,
                        true, acceleration, positiveKernelPotential, evaluatedPairs,
                        particleTargetMask);
                    batchBegin = pairPtr + 1;
                    continue;
                }
                const std::size_t addCount = source.particleCount();
                if(srcCount != 0 && srcCount + addCount > kCrossLeafChunkCapacity)
                {
                    flushCrossLeafBatch(pairPtr);
                }
                const std::size_t newSize = srcCount + addCount;
                if(newSize > scratch.srcX.size())
                {
                    scratch.srcX.resize(newSize);
                    scratch.srcY.resize(newSize);
                    scratch.srcZ.resize(newSize);
                    scratch.srcM.resize(newSize);
                }
                double* dstX = scratch.srcX.data() + srcCount;
                double* dstY = scratch.srcY.data() + srcCount;
                double* dstZ = scratch.srcZ.data() + srcCount;
                double* dstM = scratch.srcM.data() + srcCount;
                for(std::size_t k = 0; k < addCount; ++k)
                {
                    const std::size_t srcParticle = particleOrder[source.particleBegin + k];
                    const Vector3D& pos = positions[srcParticle];
                    dstX[k] = pos.x;
                    dstY[k] = pos.y;
                    dstZ[k] = pos.z;
                    dstM[k] = masses[srcParticle];
                }
                srcCount = newSize;
            }
            flushCrossLeafBatch(lastPair);
            p2pPairCount.fetch_add(evaluatedPairs, std::memory_order_relaxed);
        });
    stats.p2pPairCount += p2pPairCount.load(std::memory_order_relaxed);
    stats.p2pBlockCount += activeP2PIndices.size();
    if(progress != nullptr)
        progress(progressContext);

    stats.localOperatorCacheBytes = operatorCache.bytesOwned();
    stats.localOperatorCacheEntries = operatorCache.entries();
    stats.localOperatorCacheMaxEntries = operatorCache.maxEntries();
    stats.localOperatorCacheHits = operatorCache.hits() + extraCacheHits;
    stats.localOperatorCacheMisses = operatorCache.misses() + extraCacheMisses;
    stats.localOperatorCacheBypasses = operatorCache.bypasses() + extraCacheBypasses;
    stats.localOperatorIntegerKeyHits =
        operatorCache.integerKeyHits() + extraIntegerKeyHits;
    stats.localOperatorIntegerKeyMisses =
        operatorCache.integerKeyMisses() + extraIntegerKeyMisses;
}

void FmmDualTreeTraversal::runDirectLocal(
    const FmmTree& tree,
    const std::vector<Vector3D>& positions,
    const std::vector<double>& masses,
    const FmmTaylorExpansion& layout,
    const std::vector<double>& multipoles,
    std::vector<double>& locals,
    double thetaCritical,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    FmmM2LOperatorCache& operatorCache,
    std::size_t maxOperatorCacheBytes,
    FmmSolveStats& stats,
    FmmTraversalProgress progress,
    void* progressContext,
    const std::vector<unsigned char>* targetNodeMask,
    const std::vector<unsigned char>* particleTargetMask)
{
    const std::vector<FmmNode>& nodes = tree.nodes();
    if(targetNodeMask != nullptr && targetNodeMask->size() != nodes.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: target mask does not match the tree");
    if(particleTargetMask != nullptr && particleTargetMask->size() != positions.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: particle target mask does not match the particles");

    const auto untargeted = [targetNodeMask](std::size_t node) {
        return targetNodeMask != nullptr && (*targetNodeMask)[node] == 0;
    };
    const bool DirectOrder2 = layout.order() == 2;

    if(nodes.empty() || nodes[0].particleCount() == 0 || untargeted(0)) {
        if(!DirectOrder2)
            operatorCache.beginPhase();
        if(progress != nullptr)
            progress(progressContext);
        stats.localOperatorCacheBytes = operatorCache.bytesOwned();
        stats.localOperatorCacheEntries = operatorCache.entries();
        stats.localOperatorCacheMaxEntries = operatorCache.maxEntries();
        stats.localOperatorCacheHits = operatorCache.hits();
        stats.localOperatorCacheMisses = operatorCache.misses();
        stats.localOperatorCacheBypasses = operatorCache.bypasses();
        stats.localOperatorIntegerKeyHits = operatorCache.integerKeyHits();
        stats.localOperatorIntegerKeyMisses = operatorCache.integerKeyMisses();
        return;
    }

    std::vector<double> derivativeScratch;
    std::vector<double> uncachedOperator;
    if(!DirectOrder2) {
        const std::size_t EntryHint = std::min<std::size_t>(nodes.size() * 4, 4096);
        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                EntryHint, true);
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    }

    const std::size_t progressEvery = kProgressInterval;
    std::size_t progressCountdown = progressEvery;

    typedef std::pair<std::size_t, std::size_t> NodePair;
    std::vector<NodePair> stack;
    stack.reserve(256);
    stack.push_back(NodePair(0, 0));

    while(!stack.empty()) {
        stats.maxTraversalStack = std::max(stats.maxTraversalStack, stack.size());
        const NodePair pair = stack.back();
        stack.pop_back();
        const FmmNode& target = nodes[pair.first];
        const FmmNode& source = nodes[pair.second];
        if(target.particleCount() == 0 || source.particleCount() == 0 ||
           untargeted(pair.first))
            continue;

        const RejectionReason reason = admissibility(
            target, source, pair.first == pair.second, thetaCritical);
        if(reason == RejectionReason::None) {
            if(DirectOrder2) {
                const Vector3D displacement = target.center - source.center;
                FmmKernels::translateM2LOrder2Direct(
                    displacement,
                    multipoles.data() + source.multipoleOffset,
                    locals.data() + target.localOffset);
            } else {
                const FmmM2LOperatorCache::Lookup translationOperator =
                    operatorCache.get(source, target, layout, derivativeScratch,
                                      uncachedOperator);
                FmmKernels::translateM2L(source, target, layout, multipoles,
                                         locals,
                                         *translationOperator.coefficients,
                                         translationOperator.inverseScale);
            }
            ++stats.m2lCount;
            if(progress != nullptr && --progressCountdown == 0) {
                progress(progressContext);
                progressCountdown = progressEvery;
            }
            continue;
        }
        recordRejection(reason, stats);

        if(target.isLeaf() && source.isLeaf()) {
            FmmKernels::accumulateP2P(
                positions, positions, masses,
                tree.particleOrder(), tree.particleOrder(),
                target.particleBegin, target.particleEnd,
                source.particleBegin, source.particleEnd,
                pair.first == pair.second, acceleration, positiveKernelPotential,
                stats.p2pPairCount, particleTargetMask);
            ++stats.p2pBlockCount;
            if(progress != nullptr && --progressCountdown == 0) {
                progress(progressContext);
                progressCountdown = progressEvery;
            }
            continue;
        }

        const bool splitTarget = !target.isLeaf() &&
            (source.isLeaf() || target.radius >= source.radius);
        if(splitTarget) {
            for(int octant = 7; octant >= 0; --octant) {
                const std::size_t child = tree.childIndex(target, octant);
                if(child != std::numeric_limits<std::size_t>::max() &&
                   nodes[child].particleCount() != 0 && !untargeted(child))
                    stack.push_back(NodePair(child, pair.second));
            }
        } else {
            for(int octant = 7; octant >= 0; --octant) {
                const std::size_t child = tree.childIndex(source, octant);
                if(child != std::numeric_limits<std::size_t>::max() &&
                   nodes[child].particleCount() != 0)
                    stack.push_back(NodePair(pair.first, child));
            }
        }
    }
    if(progress != nullptr)
        progress(progressContext);

    stats.localOperatorCacheBytes = operatorCache.bytesOwned();
    stats.localOperatorCacheEntries = operatorCache.entries();
    stats.localOperatorCacheMaxEntries = operatorCache.maxEntries();
    stats.localOperatorCacheHits = operatorCache.hits();
    stats.localOperatorCacheMisses = operatorCache.misses();
    stats.localOperatorCacheBypasses = operatorCache.bypasses();
    stats.localOperatorIntegerKeyHits = operatorCache.integerKeyHits();
    stats.localOperatorIntegerKeyMisses = operatorCache.integerKeyMisses();
}

void FmmDualTreeTraversal::run(const FmmTree& targetTree,
                               const FmmTree& sourceTree,
                               const std::vector<Vector3D>& targetPositions,
                               const std::vector<Vector3D>& sourcePositions,
                               const std::vector<double>& sourceMasses,
                               const FmmTaylorExpansion& layout,
                               const std::vector<double>& sourceMultipoles,
                               std::vector<double>& targetLocals,
                               bool sameParticleSet,
                               double thetaCritical,
                               std::vector<Vector3D>& acceleration,
                               std::vector<double>* positiveKernelPotential,
                               FmmM2LOperatorCache& operatorCache,
                               std::size_t maxOperatorCacheBytes,
                               FmmSolveStats& stats)
{
    const std::vector<FmmNode>& targetNodes = targetTree.nodes();
    const std::vector<FmmNode>& sourceNodes = sourceTree.nodes();
    if(targetNodes.empty() || sourceNodes.empty())
        return;

    const bool DirectOrder2 = layout.order() == 2;
    typedef std::pair<std::size_t, std::size_t> NodePair;
    std::vector<NodePair> stack;
    stack.push_back(NodePair(0, 0));
    std::vector<double> derivativeScratch;
    std::vector<double> uncachedOperator;
    if(!DirectOrder2)
    {
        const std::size_t entryHint =
            targetNodes.size() <= std::numeric_limits<std::size_t>::max() / 8 ?
            targetNodes.size() * 8 : std::numeric_limits<std::size_t>::max();
        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                entryHint, true);
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    }

    while(!stack.empty())
    {
        stats.maxTraversalStack = std::max(stats.maxTraversalStack, stack.size());
        const NodePair pair = stack.back();
        stack.pop_back();
        const FmmNode& target = targetNodes[pair.first];
        const FmmNode& source = sourceNodes[pair.second];

        if(target.particleCount() == 0 || source.particleCount() == 0)
            continue;

        const bool identicalNode = sameParticleSet &&
            &targetTree == &sourceTree && pair.first == pair.second;
        const RejectionReason reason =
            admissibility(target, source, identicalNode, thetaCritical);
        if(reason == RejectionReason::None)
        {
            if(DirectOrder2)
            {
                const Vector3D displacement = target.center - source.center;
                FmmKernels::translateM2LOrder2Direct(
                    displacement,
                    sourceMultipoles.data() + source.multipoleOffset,
                    targetLocals.data() + target.localOffset);
            }
            else
            {
                const FmmM2LOperatorCache::Lookup translationOperator =
                    operatorCache.get(source, target, layout, derivativeScratch,
                                      uncachedOperator);
                FmmKernels::translateM2L(source, target, layout, sourceMultipoles,
                                         targetLocals,
                                         *translationOperator.coefficients,
                                         translationOperator.inverseScale);
            }
            ++stats.m2lCount;
            continue;
        }
        recordRejection(reason, stats);

        if(target.isLeaf() && source.isLeaf())
        {
            const bool pairMayShareParticles =
                sameParticleSet && (&targetTree != &sourceTree || pair.first == pair.second);
            FmmKernels::accumulateP2P(targetPositions, sourcePositions, sourceMasses,
                                      targetTree.particleOrder(), sourceTree.particleOrder(),
                                      target.particleBegin, target.particleEnd,
                                      source.particleBegin, source.particleEnd,
                                      pairMayShareParticles, acceleration,
                                      positiveKernelPotential, stats.p2pPairCount);
            ++stats.p2pBlockCount;
            continue;
        }

        const bool splitTarget = !target.isLeaf() &&
            (source.isLeaf() || target.radius >= source.radius);
        if(splitTarget)
        {
            for(int octant = 7; octant >= 0; --octant)
            {
                const std::size_t child = targetTree.childIndex(target, octant);
                if(child != std::numeric_limits<std::size_t>::max())
                    stack.push_back(NodePair(child, pair.second));
            }
        }
        else
        {
            for(int octant = 7; octant >= 0; --octant)
            {
                const std::size_t child = sourceTree.childIndex(source, octant);
                if(child != std::numeric_limits<std::size_t>::max())
                    stack.push_back(NodePair(pair.first, child));
            }
        }
    }

    stats.localOperatorCacheBytes = operatorCache.bytesOwned();
    stats.localOperatorCacheEntries = operatorCache.entries();
    stats.localOperatorCacheMaxEntries = operatorCache.maxEntries();
    stats.localOperatorCacheHits = operatorCache.hits();
    stats.localOperatorCacheMisses = operatorCache.misses();
    stats.localOperatorCacheBypasses = operatorCache.bypasses();
    stats.localOperatorIntegerKeyHits = operatorCache.integerKeyHits();
    stats.localOperatorIntegerKeyMisses = operatorCache.integerKeyMisses();
}
