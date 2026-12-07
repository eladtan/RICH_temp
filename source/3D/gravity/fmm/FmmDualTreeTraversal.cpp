#include "3D/gravity/fmm/FmmDualTreeTraversal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "3D/gravity/fmm/FmmKernels.hpp"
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

double localGeometricRadius(const FmmNode& node) {
    return node.radius > 0.0 ? node.radius : std::sqrt(3.0) * node.halfSize;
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

RejectionReason planAdmissibility(const FmmNode& target,
                                  const FmmNode& source,
                                  bool identicalNode,
                                  double thetaCritical,
                                  bool usePlanSlack) {
    if(!usePlanSlack)
        return admissibility(target, source, identicalNode, thetaCritical);
    if(identicalNode)
        return RejectionReason::SameNode;
    if(cubesOverlap(target, source))
        return RejectionReason::Overlap;
    const double separation = centerDistance(target, source);
    const double PlanTheta = 0.95 * thetaCritical;
    if(!(separation > 0.0) ||
       localGeometricRadius(target) + localGeometricRadius(source) >
           PlanTheta * separation)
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

std::size_t progressInterval()
{
    static const std::size_t interval = [] {
        const char* value = std::getenv("RICH_FMM_PROGRESS_INTERVAL");
        if(value == nullptr || value[0] == '\0')
            return static_cast<std::size_t>(4096);
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(value, &end, 10);
        if(end == value || *end != '\0' || parsed == 0 ||
           parsed > static_cast<unsigned long long>(
               std::numeric_limits<std::size_t>::max()))
            return static_cast<std::size_t>(4096);
        return static_cast<std::size_t>(parsed);
    }();
    return interval;
}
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
    FmmLocalInteractionPlan& plan,
    bool usePlanSlack,
    bool buildTargetRanges)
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
    typedef std::tuple<std::uint64_t, std::uint64_t, std::uint64_t,
                       std::uint64_t, std::uint64_t> GeometryKey;
    const bool UseHashDedup = buildTargetRanges || usePlanSlack;
    std::map<GeometryKey, std::uint32_t> geometryIndexByKey;
    std::unordered_map<GeometryHashKey, std::uint32_t, GeometryHashKeyHasher>
        geometryIndexByHash;
    if(UseHashDedup)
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
        const RejectionReason reason = planAdmissibility(
            target, source, pair.first == pair.second, thetaCritical, usePlanSlack);
        if(reason == RejectionReason::None)
        {
            const FmmM2LOperatorCache::PreparedGeometry geometry =
                FmmM2LOperatorCache::prepare(source, target);
            std::uint64_t inverseScaleBits = 0;
            static_assert(sizeof(inverseScaleBits) == sizeof(geometry.inverseScale),
                          "prepared inverse scale must be 64-bit");
            std::memcpy(&inverseScaleBits, &geometry.inverseScale,
                        sizeof(inverseScaleBits));
            std::uint32_t geometryIndex = 0;
            if(UseHashDedup) {
                const GeometryHashKey hashKey{
                    geometry.keyX, geometry.keyY, geometry.keyZ,
                    geometry.keyKind, inverseScaleBits};
                auto inserted = geometryIndexByHash.emplace(
                    hashKey, static_cast<std::uint32_t>(plan.geometries.size()));
                if(inserted.second) {
                    if(plan.geometries.size() >= static_cast<std::size_t>(
                            std::numeric_limits<std::uint32_t>::max()))
                        throw UniversalError(
                            "FmmDualTreeTraversal::buildLocalPlan: too many geometries");
                    inserted.first->second =
                        static_cast<std::uint32_t>(plan.geometries.size());
                    plan.geometries.push_back(geometry);
                    plan.geometryUseCounts.push_back(0);
                }
                geometryIndex = inserted.first->second;
            } else {
                const GeometryKey key = std::make_tuple(
                    geometry.keyX, geometry.keyY, geometry.keyZ,
                    geometry.keyKind, inverseScaleBits);
                auto inserted = geometryIndexByKey.emplace(
                    key, static_cast<std::uint32_t>(plan.geometries.size()));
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
                geometryIndex = inserted.first->second;
            }

            const Vector3D delta = target.center - source.center;
            const double separation = std::sqrt(delta.x * delta.x +
                delta.y * delta.y + delta.z * delta.z);
            const double exactLimit = thetaCritical * separation;
            double storedLimit = exactLimit;
            if(!usePlanSlack) {
                float conservativeLimit = static_cast<float>(exactLimit);
                if(static_cast<double>(conservativeLimit) > exactLimit)
                    conservativeLimit = std::nextafter(conservativeLimit, 0.0f);
                storedLimit = static_cast<double>(conservativeLimit);
            }
            plan.m2lPairs.push_back(FmmLocalInteractionPlan::M2LPair{
                static_cast<std::uint32_t>(pair.first),
                static_cast<std::uint32_t>(pair.second),
                geometryIndex, storedLimit});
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
            (source.isLeaf() ||
             (usePlanSlack ?
                 localGeometricRadius(target) >= localGeometricRadius(source) :
                 target.radius >= source.radius));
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

    if(usePlanSlack || buildTargetRanges) {
        if(plan.m2lPairs.size() > static_cast<std::size_t>(
               std::numeric_limits<std::uint32_t>::max()) ||
           plan.p2pPairs.size() > static_cast<std::size_t>(
               std::numeric_limits<std::uint32_t>::max()))
            throw UniversalError(
                "FmmDualTreeTraversal::buildLocalPlan: interaction plan exceeds compact range");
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
    }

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
    const std::vector<unsigned char>* particleTargetMask,
    std::vector<Vector3D>* verifyAcceleration,
    std::vector<double>* verifyPotential,
    bool useOrder2DirectM2L,
    bool allowCacheReset,
    bool useSimdP2P,
    std::vector<double>* verifyDirectM2LLocals,
    std::vector<Vector3D>* verifySimdP2PAcc,
    std::vector<double>* verifySimdP2PPot)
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
    if(verifyAcceleration == nullptr && verifyPotential != nullptr)
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: verify potential without verify acceleration");
    if(verifyAcceleration != nullptr &&
       (verifyAcceleration->size() != positions.size() ||
        (positiveKernelPotential != nullptr &&
         (verifyPotential == nullptr || verifyPotential->size() != positions.size())) ||
        (positiveKernelPotential == nullptr && verifyPotential != nullptr)))
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: inconsistent verify output storage");
    if(verifySimdP2PAcc == nullptr && verifySimdP2PPot != nullptr)
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: verify SIMD potential without acceleration");
    if(verifySimdP2PAcc != nullptr &&
       (verifySimdP2PAcc->size() != positions.size() ||
        (positiveKernelPotential != nullptr &&
         (verifySimdP2PPot == nullptr || verifySimdP2PPot->size() != positions.size())) ||
        (positiveKernelPotential == nullptr && verifySimdP2PPot != nullptr)))
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: inconsistent verify SIMD output storage");
    if(verifyDirectM2LLocals != nullptr && verifyDirectM2LLocals->size() != locals.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runLocalPlan: inconsistent verify M2L locals storage");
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
    const std::size_t progressEvery = progressInterval();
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
    std::size_t activeM2LCount = 0;
    if(!plan.m2lTargetRanges.empty()) {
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
    } else {
        for(std::size_t pairIndex = 0; pairIndex < plan.m2lPairs.size(); ++pairIndex)
        {
            const FmmLocalInteractionPlan::M2LPair& pair = plan.m2lPairs[pairIndex];
            if(pair.targetNode >= nodes.size() || pair.sourceNode >= nodes.size() ||
               pair.geometryIndex >= plan.geometries.size())
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: invalid retained M2L pair");
            if(nodes[pair.targetNode].particleCount() == 0 ||
               nodes[pair.sourceNode].particleCount() == 0)
            {
                ++stats.localInactiveM2LCount;
                if(progress != nullptr && --progressCountdown == 0)
                {
                    progress(progressContext);
                    progressCountdown = progressEvery;
                }
                continue;
            }
            if(untargeted(pair.targetNode))
            {
                ++stats.localTargetPrunedM2LCount;
                if(progress != nullptr && --progressCountdown == 0)
                {
                    progress(progressContext);
                    progressCountdown = progressEvery;
                }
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
    const bool DirectOrder2 = useOrder2DirectM2L && layout.order() == 2;
    const bool NeedCachedM2L = !DirectOrder2;
    std::vector<double> derivativeScratch;
    std::vector<double> uncachedOperator;
    std::vector<const std::vector<double>*> resolvedOperators;
    bool operatorsResolved = false;
    if(NeedCachedM2L) {
        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                activeM2LCount, allowCacheReset);
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
        operatorsResolved = operatorCache.resolvePreparedBatch(
            plan.geometries, activeGeometryUseCounts, layout,
            derivativeScratch, uncachedOperator, resolvedOperators);
    } else if(verifyDirectM2LLocals != nullptr) {
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    }

    stats.rejectedSameNode += plan.rejectedSameNode;
    stats.rejectedOverlap += plan.rejectedOverlap;
    stats.rejectedRatio += plan.rejectedRatio;
    stats.maxTraversalStack = std::max(stats.maxTraversalStack,
                                      plan.maxTraversalStack);
    for(std::uint32_t pairIndex : activeM2LIndices)
    {
        const FmmLocalInteractionPlan::M2LPair& pair = plan.m2lPairs[pairIndex];
        const FmmNode& target = nodes[pair.targetNode];
        const FmmNode& source = nodes[pair.sourceNode];
        if(DirectOrder2) {
            const Vector3D displacement = target.center - source.center;
            FmmKernels::translateM2LOrder2Direct(
                displacement,
                multipoles.data() + source.multipoleOffset,
                locals.data() + target.localOffset);
            if(verifyDirectM2LLocals != nullptr) {
                FmmKernels::computeM2LOperator(
                    displacement, layout, derivativeScratch, uncachedOperator);
                FmmKernels::translateM2L(
                    source, target, layout, multipoles, *verifyDirectM2LLocals,
                    uncachedOperator, 1.0);
            }
        } else {
            const std::vector<double>* coefficients = nullptr;
            double inverseScale = plan.geometries[pair.geometryIndex].inverseScale;
            if(operatorsResolved) {
                coefficients = resolvedOperators[pair.geometryIndex];
            } else {
                const FmmM2LOperatorCache::Lookup translationOperator =
                    operatorCache.getPrepared(plan.geometries[pair.geometryIndex],
                                              layout, derivativeScratch,
                                              uncachedOperator);
                coefficients = translationOperator.coefficients;
                inverseScale = translationOperator.inverseScale;
            }
            if(coefficients == nullptr)
                throw UniversalError(
                    "FmmDualTreeTraversal::runLocalPlan: missing active M2L operator");
            FmmKernels::translateM2L(source, target, layout, multipoles,
                                     locals, *coefficients, inverseScale);
            if(verifyDirectM2LLocals != nullptr) {
                FmmKernels::translateM2L(source, target, layout, multipoles,
                                         *verifyDirectM2LLocals, *coefficients,
                                         inverseScale);
            }
        }
        ++stats.m2lCount;
        if(progress != nullptr && --progressCountdown == 0)
        {
            progress(progressContext);
            progressCountdown = progressEvery;
        }
    }
    if(!plan.p2pTargetRanges.empty()) {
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
    } else {
        for(std::size_t pairIndex = 0; pairIndex < plan.p2pPairs.size(); ++pairIndex)
        {
            const FmmLocalInteractionPlan::P2PPair& pair = plan.p2pPairs[pairIndex];
            const FmmNode& target = nodes[pair.targetNode];
            const FmmNode& source = nodes[pair.sourceNode];
            if(target.particleCount() == 0 || source.particleCount() == 0)
            {
                ++stats.localInactiveP2PBlockCount;
                if(progress != nullptr && --progressCountdown == 0)
                {
                    progress(progressContext);
                    progressCountdown = progressEvery;
                }
                continue;
            }
            if(untargeted(pair.targetNode))
            {
                ++stats.localTargetPrunedP2PBlockCount;
                if(progress != nullptr && --progressCountdown == 0)
                {
                    progress(progressContext);
                    progressCountdown = progressEvery;
                }
                continue;
            }
            activeP2PIndices.push_back(static_cast<std::uint32_t>(pairIndex));
        }
    }
    std::uint64_t VerifyPairs = 0;
    std::uint64_t VerifySimdPairs = 0;
    for(std::uint32_t pairIndex : activeP2PIndices)
    {
        const FmmLocalInteractionPlan::P2PPair& pair = plan.p2pPairs[pairIndex];
        const FmmNode& target = nodes[pair.targetNode];
        const FmmNode& source = nodes[pair.sourceNode];
        FmmKernels::accumulateP2P(
            positions, positions, masses,
            tree.particleOrder(), tree.particleOrder(),
            target.particleBegin, target.particleEnd,
            source.particleBegin, source.particleEnd,
            true, acceleration, positiveKernelPotential, stats.p2pPairCount,
            particleTargetMask, useSimdP2P);
        if(verifyAcceleration != nullptr) {
            FmmKernels::accumulateP2P(
                positions, positions, masses,
                tree.particleOrder(), tree.particleOrder(),
                target.particleBegin, target.particleEnd,
                source.particleBegin, source.particleEnd,
                true, *verifyAcceleration, verifyPotential, VerifyPairs,
                nullptr, useSimdP2P);
        }
        if(verifySimdP2PAcc != nullptr) {
            FmmKernels::accumulateP2P(
                positions, positions, masses,
                tree.particleOrder(), tree.particleOrder(),
                target.particleBegin, target.particleEnd,
                source.particleBegin, source.particleEnd,
                true, *verifySimdP2PAcc, verifySimdP2PPot, VerifySimdPairs,
                particleTargetMask, false);
        }
        ++stats.p2pBlockCount;
        if(progress != nullptr && --progressCountdown == 0)
        {
            progress(progressContext);
            progressCountdown = progressEvery;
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
    const std::vector<unsigned char>* particleTargetMask,
    std::vector<Vector3D>* verifyAcceleration,
    std::vector<double>* verifyPotential,
    bool useOrder2DirectM2L,
    bool allowCacheReset,
    bool useSimdP2P,
    std::vector<double>* verifyDirectM2LLocals,
    std::vector<Vector3D>* verifySimdP2PAcc,
    std::vector<double>* verifySimdP2PPot)
{
    const std::vector<FmmNode>& nodes = tree.nodes();
    if(targetNodeMask != nullptr && targetNodeMask->size() != nodes.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: target mask does not match the tree");
    if(particleTargetMask != nullptr && particleTargetMask->size() != positions.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: particle target mask does not match the particles");
    if(verifyAcceleration == nullptr && verifyPotential != nullptr)
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: verify potential without verify acceleration");
    if(verifyAcceleration != nullptr &&
       (verifyAcceleration->size() != positions.size() ||
        (positiveKernelPotential != nullptr &&
         (verifyPotential == nullptr || verifyPotential->size() != positions.size())) ||
        (positiveKernelPotential == nullptr && verifyPotential != nullptr)))
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: inconsistent verify output storage");
    if(verifySimdP2PAcc == nullptr && verifySimdP2PPot != nullptr)
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: verify SIMD potential without acceleration");
    if(verifySimdP2PAcc != nullptr &&
       (verifySimdP2PAcc->size() != positions.size() ||
        (positiveKernelPotential != nullptr &&
         (verifySimdP2PPot == nullptr || verifySimdP2PPot->size() != positions.size())) ||
        (positiveKernelPotential == nullptr && verifySimdP2PPot != nullptr)))
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: inconsistent verify SIMD output storage");
    if(verifyDirectM2LLocals != nullptr && verifyDirectM2LLocals->size() != locals.size())
        throw UniversalError(
            "FmmDualTreeTraversal::runDirectLocal: inconsistent verify M2L locals storage");

    const auto untargeted = [targetNodeMask](std::size_t node) {
        return targetNodeMask != nullptr && (*targetNodeMask)[node] == 0;
    };
    const bool DirectOrder2 = useOrder2DirectM2L && layout.order() == 2;
    const bool NeedCachedM2L = !DirectOrder2;

    if(nodes.empty() || nodes[0].particleCount() == 0 || untargeted(0)) {
        if(NeedCachedM2L || verifyDirectM2LLocals != nullptr)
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
    if(NeedCachedM2L) {
        const std::size_t EntryHint = std::min<std::size_t>(nodes.size() * 4, 4096);
        operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                                EntryHint, allowCacheReset);
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    } else if(verifyDirectM2LLocals != nullptr) {
        operatorCache.beginPhase();
        derivativeScratch.reserve(layout.coefficientCount());
        uncachedOperator.reserve(layout.m2lTerms().size());
    }

    const std::size_t progressEvery = progressInterval();
    std::size_t progressCountdown = progressEvery;
    std::uint64_t VerifyPairs = 0;
    std::uint64_t VerifySimdPairs = 0;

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
                if(verifyDirectM2LLocals != nullptr) {
                    FmmKernels::computeM2LOperator(
                        displacement, layout, derivativeScratch, uncachedOperator);
                    FmmKernels::translateM2L(
                        source, target, layout, multipoles, *verifyDirectM2LLocals,
                        uncachedOperator, 1.0);
                }
            } else {
                const FmmM2LOperatorCache::Lookup translationOperator =
                    operatorCache.get(source, target, layout, derivativeScratch,
                                      uncachedOperator);
                FmmKernels::translateM2L(source, target, layout, multipoles,
                                         locals,
                                         *translationOperator.coefficients,
                                         translationOperator.inverseScale);
                if(verifyDirectM2LLocals != nullptr) {
                    FmmKernels::translateM2L(source, target, layout, multipoles,
                                             *verifyDirectM2LLocals,
                                             *translationOperator.coefficients,
                                             translationOperator.inverseScale);
                }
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
                true, acceleration, positiveKernelPotential, stats.p2pPairCount,
                particleTargetMask, useSimdP2P);
            if(verifyAcceleration != nullptr) {
                FmmKernels::accumulateP2P(
                    positions, positions, masses,
                    tree.particleOrder(), tree.particleOrder(),
                    target.particleBegin, target.particleEnd,
                    source.particleBegin, source.particleEnd,
                    true, *verifyAcceleration, verifyPotential, VerifyPairs,
                    nullptr, useSimdP2P);
            }
            if(verifySimdP2PAcc != nullptr) {
                FmmKernels::accumulateP2P(
                    positions, positions, masses,
                    tree.particleOrder(), tree.particleOrder(),
                    target.particleBegin, target.particleEnd,
                    source.particleBegin, source.particleEnd,
                    true, *verifySimdP2PAcc, verifySimdP2PPot, VerifySimdPairs,
                    particleTargetMask, false);
            }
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

    typedef std::pair<std::size_t, std::size_t> NodePair;
    std::vector<NodePair> stack;
    stack.push_back(NodePair(0, 0));
    const std::size_t entryHint =
        targetNodes.size() <= std::numeric_limits<std::size_t>::max() / 8 ?
        targetNodes.size() * 8 : std::numeric_limits<std::size_t>::max();
    operatorCache.configure(maxOperatorCacheBytes, layout.m2lTerms().size(),
                            entryHint);
    operatorCache.beginPhase();
    std::vector<double> derivativeScratch;
    derivativeScratch.reserve(layout.coefficientCount());
    std::vector<double> uncachedOperator;
    uncachedOperator.reserve(layout.m2lTerms().size());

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
            const FmmM2LOperatorCache::Lookup translationOperator =
                operatorCache.get(source, target, layout, derivativeScratch,
                                  uncachedOperator);
            FmmKernels::translateM2L(source, target, layout, sourceMultipoles,
                                     targetLocals,
                                     *translationOperator.coefficients,
                                     translationOperator.inverseScale);
            ++stats.m2lCount;
            continue;
        }
        recordRejection(reason, stats);

        if(target.isLeaf() && source.isLeaf())
        {
            FmmKernels::accumulateP2P(targetPositions, sourcePositions, sourceMasses,
                                      targetTree.particleOrder(), sourceTree.particleOrder(),
                                      target.particleBegin, target.particleEnd,
                                      source.particleBegin, source.particleEnd,
                                      sameParticleSet, acceleration,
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
