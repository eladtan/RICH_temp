#include "3D/gravity/fmm/FmmPasses.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "3D/gravity/fmm/FmmKernels.hpp"
#include "misc/universal_error.hpp"
#include "VOLT/Host.hpp"

namespace
{
//! \brief The tree's nodes by depth (the root's first), each depth in pre-order
std::vector<std::vector<std::size_t>> nodesByDepth(const FmmTree& tree)
{
    std::vector<std::vector<std::size_t>> levels;
    for(std::size_t nodeIndex : tree.preOrder())
    {
        const std::size_t depth = tree.nodes()[nodeIndex].depth;
        if(levels.size() <= depth)
            levels.resize(depth + 1);
        levels[depth].push_back(nodeIndex);
    }
    return levels;
}
}

void FmmPasses::allocate(FmmTree& tree,
                         const FmmTaylorExpansion& layout,
                         std::vector<double>& multipoles,
                         std::vector<double>& locals)
{
    tree.assignExpansionOffsets(layout.coefficientCount());
    if(tree.nodes().size() > std::numeric_limits<std::size_t>::max() /
                           layout.coefficientCount())
        throw UniversalError("FmmPasses::allocate: expansion storage overflow");
    const std::size_t expansionSize = tree.nodes().size() * layout.coefficientCount();
    multipoles.assign(expansionSize, 0.0);
    locals.assign(expansionSize, 0.0);
}

void FmmPasses::upward(const FmmTree& tree,
                       const std::vector<Vector3D>& positions,
                       const std::vector<double>& masses,
                       const FmmTaylorExpansion& layout,
                       std::vector<double>& multipoles)
{
    if(positions.size() != masses.size())
        throw UniversalError("FmmPasses::upward: position/mass size mismatch");
    if(layout.coefficientCount() == 0 ||
       tree.nodes().size() > std::numeric_limits<std::size_t>::max() /
                               layout.coefficientCount())
        throw UniversalError("FmmPasses::upward: expansion storage overflow");
    const std::size_t expected = tree.nodes().size() * layout.coefficientCount();
    if(multipoles.size() != expected || tree.particleOrder().size() != positions.size())
        throw UniversalError("FmmPasses::upward: inconsistent tree or expansion storage");
    // Deepest level first: a node's children are done before it, and the nodes of a level are independent
    const std::vector<std::vector<std::size_t>> levels = nodesByDepth(tree);
    for(auto level = levels.rbegin(); level != levels.rend(); ++level)
    {
        VOLT::HostParallelFor("rich.gravity.fmm", level->size(), [&](std::size_t k)
        {
            const FmmNode& node = tree.nodes()[(*level)[k]];
            if(node.particleCount() == 0)
                return;
            if(node.isLeaf())
            {
                FmmKernels::accumulateP2M(node, positions, masses, tree.particleOrder(),
                                          layout, multipoles);
                return;
            }
            for(int octant = 0; octant < 8; ++octant)
            {
                const std::size_t child = tree.childIndex(node, octant);
                if(child != std::numeric_limits<std::size_t>::max() &&
                   tree.nodes()[child].particleCount() != 0)
                    FmmKernels::translateM2M(tree.nodes()[child], node,
                                             layout, multipoles);
            }
        }, true, VOLT::Sched::Dynamic);
    }
}

void FmmPasses::downward(const FmmTree& tree,
                         const std::vector<Vector3D>& positions,
                         const FmmTaylorExpansion& layout,
                         std::vector<double>& locals,
                         std::vector<Vector3D>& acceleration,
                         std::vector<double>* positiveKernelPotential)
{
    if(layout.coefficientCount() == 0 ||
       tree.nodes().size() > std::numeric_limits<std::size_t>::max() /
                               layout.coefficientCount())
        throw UniversalError("FmmPasses::downward: expansion storage overflow");
    const std::size_t expected = tree.nodes().size() * layout.coefficientCount();
    if(locals.size() != expected || tree.particleOrder().size() != positions.size() ||
       acceleration.size() != positions.size() ||
       (positiveKernelPotential != nullptr &&
        positiveKernelPotential->size() != positions.size()))
        throw UniversalError("FmmPasses::downward: inconsistent tree or output storage");
    // Root level first: a node's parent is done before it, and the nodes of a level are independent
    for(const std::vector<std::size_t>& level : nodesByDepth(tree))
    {
        VOLT::HostParallelFor("rich.gravity.fmm", level.size(), [&](std::size_t k)
        {
            const FmmNode& node = tree.nodes()[level[k]];
            if(node.particleCount() == 0)
                return;
            if(node.parent != std::numeric_limits<std::size_t>::max())
                FmmKernels::translateL2L(tree.nodes()[node.parent], node,
                                         layout, locals);
            if(node.isLeaf())
                FmmKernels::evaluateL2P(node, positions, tree.particleOrder(), layout,
                                        locals, acceleration, positiveKernelPotential);
        }, true, VOLT::Sched::Dynamic);
    }
}

void FmmPasses::updateTreeStats(const FmmTree& tree, FmmSolveStats& stats)
{
    stats.nodeCount = tree.nodes().size();
    stats.leafCount = tree.leafCount();
    stats.maxDepth = tree.maxDepth();
    std::size_t leafParticles = 0;
    const double cubeCornerFactor = std::sqrt(3.0);
    for(const FmmNode& node : tree.nodes())
    {
        if(node.isLeaf())
        {
            leafParticles += node.particleCount();
            stats.maxLeafOccupancy = std::max(stats.maxLeafOccupancy,
                                              node.particleCount());
        }
        if(node.halfSize > 0.0)
            stats.maxRadiusRatio = std::max(stats.maxRadiusRatio,
                node.radius / (cubeCornerFactor * node.halfSize));
    }
    stats.averageLeafOccupancy = stats.leafCount == 0 ? 0.0 :
        static_cast<double>(leafParticles) / static_cast<double>(stats.leafCount);
}
