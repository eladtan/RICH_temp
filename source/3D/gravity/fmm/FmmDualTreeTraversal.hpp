#ifndef FMM_DUAL_TREE_TRAVERSAL_HPP
#define FMM_DUAL_TREE_TRAVERSAL_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "3D/gravity/fmm/FmmDiagnostics.hpp"
#include "3D/gravity/fmm/FmmM2LOperatorCache.hpp"
#include "3D/gravity/fmm/FmmTaylorExpansion.hpp"
#include "3D/gravity/fmm/FmmTree.hpp"

struct FmmLocalInteractionPlan
{
    struct M2LPair
    {
        std::uint32_t targetNode = 0;
        std::uint32_t sourceNode = 0;
        std::uint32_t geometryIndex = 0;
        double admissibleRadiusSum = 0.0;
    };

    struct P2PPair
    {
        std::uint32_t targetNode = 0;
        std::uint32_t sourceNode = 0;
    };

    struct TargetRange {
        std::uint32_t targetNode = 0;
        std::uint32_t begin = 0;
        std::uint32_t end = 0;
    };

    struct NodeGeometry
    {
        Vector3D center;
        double halfSize = 0.0;
        double radius = 0.0;
        bool leaf = false;
    };

    std::vector<M2LPair> m2lPairs;
    std::vector<P2PPair> p2pPairs;
    std::vector<TargetRange> m2lTargetRanges;
    std::vector<TargetRange> p2pTargetRanges;
    std::vector<FmmM2LOperatorCache::PreparedGeometry> geometries;
    std::vector<std::uint64_t> geometryUseCounts;
    std::vector<NodeGeometry> nodeGeometry;
    std::uint64_t rejectedSameNode = 0;
    std::uint64_t rejectedOverlap = 0;
    std::uint64_t rejectedRatio = 0;
    std::size_t maxTraversalStack = 0;
    bool initialized = false;

    void clear();
    std::size_t bytesOwned() const;
};

using FmmTraversalProgress = void (*)(void*);

class FmmDualTreeTraversal
{
public:
    static void buildLocalPlan(const FmmTree& tree,
                               double thetaCritical,
                               FmmLocalInteractionPlan& plan,
                               bool usePlanSlack = false,
                               bool buildTargetRanges = false);

    static bool localPlanReusable(const FmmTree& tree,
                                  const FmmLocalInteractionPlan& plan);

    static void runLocalPlan(const FmmTree& tree,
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
                             FmmTraversalProgress progress = nullptr,
                             void* progressContext = nullptr,
                             const std::vector<unsigned char>* targetNodeMask = nullptr,
                             const std::vector<unsigned char>* particleTargetMask = nullptr,
                             std::vector<Vector3D>* verifyAcceleration = nullptr,
                             std::vector<double>* verifyPotential = nullptr,
                             bool useOrder2DirectM2L = false,
                             bool allowCacheReset = false,
                             bool useSimdP2P = false,
                             std::vector<double>* verifyDirectM2LLocals = nullptr,
                             std::vector<Vector3D>* verifySimdP2PAcc = nullptr,
                             std::vector<double>* verifySimdP2PPot = nullptr);

    // Direct target-pruned DFS traversal of a single local tree at exact
    // thetaCritical, skipping untargeted subtrees without building a full plan.
    static void runDirectLocal(const FmmTree& tree,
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
                               FmmTraversalProgress progress = nullptr,
                               void* progressContext = nullptr,
                               const std::vector<unsigned char>* targetNodeMask = nullptr,
                               const std::vector<unsigned char>* particleTargetMask = nullptr,
                               std::vector<Vector3D>* verifyAcceleration = nullptr,
                               std::vector<double>* verifyPotential = nullptr,
                               bool useOrder2DirectM2L = false,
                               bool allowCacheReset = false,
                               bool useSimdP2P = false,
                               std::vector<double>* verifyDirectM2LLocals = nullptr,
                               std::vector<Vector3D>* verifySimdP2PAcc = nullptr,
                               std::vector<double>* verifySimdP2PPot = nullptr);

    static void run(const FmmTree& targetTree,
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
                    FmmSolveStats& stats);
};

#endif // FMM_DUAL_TREE_TRAVERSAL_HPP
