#ifndef DISTRIUBTED_GRAVITY_CALCULATOR_HPP
#define DISTRIUBTED_GRAVITY_CALCULATOR_HPP

#ifdef RICH_MPI
#include <limits>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include "3D/tessellation/Tessellation3D.hpp"
#include "DistributedGravityTree.hpp"
#include "mpi/mpi_commands.hpp"
#include "GravityTree.hpp"
#include "FlatGravityTree.hpp"
#include "GravityTypes.h"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include "VOLT/Host.hpp"

class DistributedGravityCalculator
{
public:
	struct SolveTiming
	{
		double exchangePlan = 0.0;
		double countPostAndRelease = 0.0;
		double localFlatBuild = 0.0;
		double localWalk = 0.0;
		double payloadWaitAndUnpack = 0.0;
		double remoteTreeBuild = 0.0;
		double remoteFlatBuild = 0.0;
		double remoteWalk = 0.0;
		double total = 0.0;
		double sentValues = 0.0;
		double receivedValues = 0.0;
		double remoteFlatNodes = 0.0;
		double activeExchangeNeighbors = 0.0;
	};

    DistributedGravityCalculator(const Tessellation3D &tess_, const std::vector<gravity_result_t> &masses_, double theta_, bool quadrupole_ = false, const MPI_Comm &comm_ = MPI_COMM_WORLD);

    DistributedGravityCalculator(const std::vector<Vector3D> &sourcePoints,
                                 const std::vector<gravity_result_t> &masses,
                                 const Vector3D &domainLower,
                                 const Vector3D &domainUpper,
                                 double theta,
                                 bool quadrupole = false,
                                 const MPI_Comm &comm = MPI_COMM_WORLD);

    std::vector<Vector3D> getAcceleration(const std::vector<Vector3D> &points) const;

    double getWalkTime() const { return walkTime_; }
	SolveTiming getLastSolveTiming() const { return lastSolveTiming_; }

    inline ~DistributedGravityCalculator()
    {
        delete this->gravityTree;
    }

private:
	static bool timingOptionEnabled(char const* const name)
	{
		char const* const value = std::getenv(name);
		return value != nullptr && value[0] != '\0' &&
			std::strcmp(value, "0") != 0 &&
			std::strcmp(value, "false") != 0 &&
			std::strcmp(value, "off") != 0 &&
			std::strcmp(value, "no") != 0;
	}

	static bool detailedTimingEnabled()
	{
		return RuntimeLogDetailed() ||
			timingOptionEnabled("RICH_INDIVIDUAL_PERF_TRACE");
	}

	static bool streamRemotePayloadEnabled()
	{
		return timingOptionEnabled("RICH_GRAVITY_STREAM_REMOTE_PAYLOAD");
	}

    mutable double walkTime_ = 0;
	mutable SolveTiming lastSolveTiming_;
    using LocalNode = typename GravityTree<Vector3D>::Node;

    MPI_Comm comm;
    int rank, size;
    Vector3D domainLower;
    Vector3D domainUpper;
    Vector3D treeLower;
    Vector3D treeUpper;
    std::shared_ptr<EnvironmentAgent<Vector3D>> environmentAgent;
    double theta;
    double thetaSquared;
    bool quadrupole;
    bool hasLocalSources = false;
    GravityTree<Vector3D> *gravityTree;
    std::vector<std::vector<GravityNodeData>> topNodesOfRanks;
    boost::container::flat_set<int> relevantRanks;
    const GravityTree<Vector3D>::Node *realRootOfGravityTree;
    std::vector<int> prunedRanks;
    boost::container::flat_set<int> prunedSet;
    std::vector<MassedValue<Vector3D>> prunedSummaries;
    std::vector<int> exchangeNeighbors;

    void initialize(const std::vector<MassedPoint<Vector3D>> &massedPoints);
    void validateCollective(bool localInputValid) const;
    bool remoteRequiresOpeningNode(const LocalNode *localNode,
                                   const std::vector<GravityNodeData> &remoteNodes) const;

    void getSendListHelper(const LocalNode *localNode,
                           std::vector<std::vector<MassedValue<Vector3D>>> &result,
                           const boost::container::flat_set<int> &targetRanks) const;

    std::vector<int> getActiveExchangeNeighbors(const std::vector<std::vector<MassedValue<Vector3D>>> &sendList) const;

    inline std::vector<std::vector<MassedValue<Vector3D>>> getSendList() const
    {
        std::vector<std::vector<MassedValue<Vector3D>>> result(this->size);
        if(!this->hasLocalSources || this->realRootOfGravityTree == nullptr ||
           this->relevantRanks.empty())
            return result;
        if(this->realRootOfGravityTree->isLeaf)
        {
            this->getSendListHelper(this->realRootOfGravityTree, result, this->relevantRanks);
        }
        else
        {
            for(size_t i = 0; i < CHILDREN; ++i)
            {
                if(this->realRootOfGravityTree->children[i] != nullptr)
                    this->getSendListHelper(this->realRootOfGravityTree->children[i], result, this->relevantRanks);
            }
        }
        return result;
    }
};

DistributedGravityCalculator::DistributedGravityCalculator(const Tessellation3D &tess_, const std::vector<gravity_result_t> &masses_, double theta_, bool quadrupole_, const MPI_Comm &comm_):
    comm(comm_), rank(0), size(1), domainLower(), domainUpper(),
    treeLower(), treeUpper(), environmentAgent(tess_.GetEnvironmentAgent()),
    theta(theta_),
    thetaSquared(theta_ * theta_), quadrupole(quadrupole_),
    gravityTree(nullptr), realRootOfGravityTree(nullptr)
{
    MPI_Comm_size(this->comm, &this->size);
    MPI_Comm_rank(this->comm, &this->rank);
    const std::pair<Vector3D, Vector3D> box = tess_.GetBoxCoordinates();
    this->domainLower = box.first;
    this->domainUpper = box.second;
    this->treeLower = this->domainLower;
    this->treeUpper = this->domainUpper;
    bool localInputValid = tess_.GetPointNo() == masses_.size() &&
                           std::isfinite(theta_) && theta_ >= 0.0;
    if(tess_.GetPointNo() == masses_.size())
    {
        for(size_t pointIdx = 0; pointIdx < tess_.GetPointNo(); ++pointIdx)
        {
            const Vector3D &point = tess_.GetCellCM(pointIdx);
            localInputValid = localInputValid &&
                std::isfinite(point.x) && std::isfinite(point.y) &&
                std::isfinite(point.z) && std::isfinite(masses_[pointIdx]) &&
                masses_[pointIdx] >= 0.0 &&
                point.x >= this->domainLower.x &&
                point.x <= this->domainUpper.x &&
                point.y >= this->domainLower.y &&
                point.y <= this->domainUpper.y &&
                point.z >= this->domainLower.z &&
                point.z <= this->domainUpper.z;
        }
    }
    this->validateCollective(localInputValid);

    std::vector<MassedPoint<Vector3D>> massedPoints;
    massedPoints.reserve(tess_.GetPointNo());
    for(size_t pointIdx = 0; pointIdx < tess_.GetPointNo(); ++pointIdx)
    {
        massedPoints.emplace_back(tess_.GetCellCM(pointIdx), masses_[pointIdx]);
    }
    this->initialize(massedPoints);
}

DistributedGravityCalculator::DistributedGravityCalculator(
    const std::vector<Vector3D> &sourcePoints,
    const std::vector<gravity_result_t> &masses,
    const Vector3D &domainLower_,
    const Vector3D &domainUpper_,
    double theta_,
    bool quadrupole_,
    const MPI_Comm &comm_):
    comm(comm_), rank(0), size(1), domainLower(domainLower_),
    domainUpper(domainUpper_), treeLower(domainLower_), treeUpper(domainUpper_),
    environmentAgent(), theta(theta_),
    thetaSquared(theta_ * theta_), quadrupole(quadrupole_),
    gravityTree(nullptr), realRootOfGravityTree(nullptr)
{
    MPI_Comm_size(this->comm, &this->size);
    MPI_Comm_rank(this->comm, &this->rank);
    bool localInputValid = sourcePoints.size() == masses.size() &&
                           std::isfinite(theta_) && theta_ >= 0.0;
    if(sourcePoints.size() == masses.size())
    {
        for(size_t pointIdx = 0; pointIdx < sourcePoints.size(); ++pointIdx)
        {
            const Vector3D &point = sourcePoints[pointIdx];
            localInputValid = localInputValid &&
                std::isfinite(point.x) && std::isfinite(point.y) &&
                std::isfinite(point.z) && std::isfinite(masses[pointIdx]) &&
                masses[pointIdx] >= 0.0 &&
                point.x >= this->domainLower.x &&
                point.x <= this->domainUpper.x &&
                point.y >= this->domainLower.y &&
                point.y <= this->domainUpper.y &&
                point.z >= this->domainLower.z &&
                point.z <= this->domainUpper.z;
        }
    }
    this->validateCollective(localInputValid);

    // The vector-only adapter has no tessellation environment agent.  Building
    // every local tree in the full global box makes the top-level boxes of all
    // ranks overlap, which defeats geometric pruning and can replicate most of
    // the local tree to every peer.  Use a tight, padded local box for the local
    // tree while retaining the common global domain for validation and for the
    // received remote tree.
    if(!sourcePoints.empty())
    {
        this->treeLower = sourcePoints.front();
        this->treeUpper = sourcePoints.front();
        for(const Vector3D &point : sourcePoints)
        {
            for(size_t axis = 0; axis < 3; ++axis)
            {
                this->treeLower[axis] = std::min(this->treeLower[axis], point[axis]);
                this->treeUpper[axis] = std::max(this->treeUpper[axis], point[axis]);
            }
        }
        for(size_t axis = 0; axis < 3; ++axis)
        {
            const double domainWidth = this->domainUpper[axis] - this->domainLower[axis];
            const double localWidth = this->treeUpper[axis] - this->treeLower[axis];
            const double scale = std::max({1.0,
                std::abs(this->domainLower[axis]),
                std::abs(this->domainUpper[axis]),
                std::abs(this->treeLower[axis]),
                std::abs(this->treeUpper[axis])});
            const double padding = std::max(64.0 * std::numeric_limits<double>::epsilon() * scale,
                1e-12 * std::max(domainWidth, localWidth));
            this->treeLower[axis] = std::max(this->domainLower[axis], this->treeLower[axis] - padding);
            this->treeUpper[axis] = std::min(this->domainUpper[axis], this->treeUpper[axis] + padding);
            if(!(this->treeLower[axis] < this->treeUpper[axis]))
            {
                this->treeLower[axis] = this->domainLower[axis];
                this->treeUpper[axis] = this->domainUpper[axis];
            }
        }
    }

    std::vector<MassedPoint<Vector3D>> massedPoints;
    massedPoints.reserve(sourcePoints.size());
    for(size_t pointIdx = 0; pointIdx < sourcePoints.size(); ++pointIdx)
        massedPoints.emplace_back(sourcePoints[pointIdx], masses[pointIdx]);
    this->initialize(massedPoints);
}

void DistributedGravityCalculator::validateCollective(bool localInputValid) const
{
    const bool localDomainValid =
        std::isfinite(this->domainLower.x) &&
        std::isfinite(this->domainLower.y) &&
        std::isfinite(this->domainLower.z) &&
        std::isfinite(this->domainUpper.x) &&
        std::isfinite(this->domainUpper.y) &&
        std::isfinite(this->domainUpper.z) &&
        this->domainLower.x < this->domainUpper.x &&
        this->domainLower.y < this->domainUpper.y &&
        this->domainLower.z < this->domainUpper.z;
    int localValidInt = localInputValid && localDomainValid ? 1 : 0;
    int globalValidInt = 0;
    MPI_Allreduce(&localValidInt, &globalValidInt, 1, MPI_INT, MPI_LAND, this->comm);
    if(globalValidInt == 0)
        throw UniversalError("DistributedGravityCalculator: invalid input on at least one rank");

    const double localDomain[6] = {
        this->domainLower.x, this->domainLower.y, this->domainLower.z,
        this->domainUpper.x, this->domainUpper.y, this->domainUpper.z};
    double minimumDomain[6] = {};
    double maximumDomain[6] = {};
    MPI_Allreduce(localDomain, minimumDomain, 6, MPI_DOUBLE, MPI_MIN, this->comm);
    MPI_Allreduce(localDomain, maximumDomain, 6, MPI_DOUBLE, MPI_MAX, this->comm);
    for(int i = 0; i < 6; ++i)
    {
        if(minimumDomain[i] != maximumDomain[i])
            throw UniversalError("DistributedGravityCalculator: domain differs across MPI ranks");
    }
}

bool DistributedGravityCalculator::remoteRequiresOpeningNode(
    const LocalNode *localNode,
    const std::vector<GravityNodeData> &remoteNodes) const
{
    if(localNode == nullptr || remoteNodes.empty())
        return false;
    if(this->theta == 0.0)
        return true;

    size_t const firstRemoteNode = remoteNodes.size() > 1 ? 1 : 0;
    for(size_t ri = firstRemoteNode; ri < remoteNodes.size(); ++ri)
    {
        const GravityNodeData &remote = remoteNodes[ri];
        if(remote.boundingBox.intersects(localNode->boundingBox))
            return true;
        Vector3D const cp = remote.boundingBox.closestPoint(localNode->value.CM);
        if(ShouldOpenBox(cp, localNode->boundingBox, localNode->value.CM, this->thetaSquared))
            return true;
    }
    return false;
}

void DistributedGravityCalculator::initialize(
    const std::vector<MassedPoint<Vector3D>> &massedPoints)
{
    this->hasLocalSources = !massedPoints.empty();
    std::unique_ptr<GravityTree<Vector3D>> gravTree;
    int localBuildSucceeded = 1;
    if(this->hasLocalSources)
    {
        try
        {
            gravTree.reset(new GravityTree<Vector3D>(this->treeLower, this->treeUpper, this->theta, this->quadrupole));
            gravTree->build(massedPoints);
        }
        catch(...)
        {
            localBuildSucceeded = 0;
        }
    }
    int globalBuildSucceeded = 0;
    MPI_Allreduce(&localBuildSucceeded, &globalBuildSucceeded, 1, MPI_INT,
                  MPI_LAND, this->comm);
    if(globalBuildSucceeded == 0)
        throw UniversalError(
            "DistributedGravityCalculator: local tree construction failed on at least one rank");

    this->gravityTree = gravTree.get();
    this->realRootOfGravityTree = nullptr;

    // Phase 2: Collect real root + children, Allgather across all ranks.
    // Entry [0] is the root; entries [1..] are its non-null children.
    // Empty ranks publish an empty vector while participating in all collectives.
    std::vector<GravityNodeData> myTopNodes;
    if(this->hasLocalSources && this->gravityTree != nullptr)
    {
        // Find the "real root": the first node with more than 1 child
        this->realRootOfGravityTree = this->gravityTree->getOctTree()->getRoot();
        while(this->realRootOfGravityTree != nullptr)
        {
            const LocalNode *nonNullChild = nullptr;
            bool severalChildren = false;
            for(const LocalNode *child : this->realRootOfGravityTree->children)
            {
                if(child == nullptr)
                    continue;
                if(nonNullChild == nullptr)
                    nonNullChild = child;
                else
                {
                    severalChildren = true;
                    break;
                }
            }
            if(severalChildren or (nonNullChild == nullptr))
                break;
            this->realRootOfGravityTree = nonNullChild;
        }

        if(this->realRootOfGravityTree != nullptr)
        {
            GravityNodeData rootData;
            rootData.boundingBox = this->realRootOfGravityTree->boundingBox;
            rootData.CM = this->realRootOfGravityTree->value.CM;
            rootData.mass = this->realRootOfGravityTree->value.mass;
            rootData.Q = this->realRootOfGravityTree->value.Q;
            myTopNodes.push_back(rootData);

            if(!this->realRootOfGravityTree->isLeaf)
            {
                for(size_t i = 0; i < CHILDREN; i++)
                {
                    const LocalNode *child = this->realRootOfGravityTree->children[i];
                    if(child == nullptr)
                        continue;
                    GravityNodeData childData;
                    childData.boundingBox = child->boundingBox;
                    childData.CM = child->value.CM;
                    childData.mass = child->value.mass;
                    childData.Q = child->value.Q;
                    myTopNodes.push_back(childData);
                }
            }
        }
    }
    this->topNodesOfRanks = MPI_All_cast_by_ranks(myTopNodes, this->comm);

    // Phase 3: Asymmetric pruning decision.
    // Determine remoteNeedsMyTree[r]: whether rank r requires opening any of MY
    // non-leaf top nodes (myTopNodes[1..]) rather than using my allgathered summaries.
    this->relevantRanks.clear();

    std::vector<int> remoteNeedsMyTree(this->size, 0);
    if(this->hasLocalSources && this->realRootOfGravityTree != nullptr &&
       !this->realRootOfGravityTree->isLeaf)
    {
        for(int _rank = 0; _rank < this->size; ++_rank)
        {
            if(_rank == this->rank)
                continue;
            const std::vector<GravityNodeData> &remoteNodes = this->topNodesOfRanks[_rank];
            if(remoteNodes.empty())
                continue;

            for(size_t i = 0; i < CHILDREN; ++i)
            {
                const LocalNode *child = this->realRootOfGravityTree->children[i];
                if(child == nullptr || child->isLeaf || child->value.mass == 0)
                    continue;
                if(this->remoteRequiresOpeningNode(child, remoteNodes))
                {
                    remoteNeedsMyTree[_rank] = 1;
                    break;
                }
            }
        }
    }

    // Phase 4: Exchange directional needs via MPI_Alltoall.
    // iNeedRemoteTree[r] tells me whether I need rank r's fine tree (1) or can
    // use rank r's allgathered coarse top nodes in prunedSummaries (0).
    std::vector<int> iNeedRemoteTree(this->size, 0);
    MPI_Alltoall(remoteNeedsMyTree.data(), 1, MPI_INT,
                 iNeedRemoteTree.data(), 1, MPI_INT, this->comm);

    for(int r = 0; r < this->size; ++r)
    {
        if(r == this->rank)
            continue;

        if(remoteNeedsMyTree[r] != 0)
        {
            this->relevantRanks.insert(r);
        }

        if(iNeedRemoteTree[r] == 0)
        {
            this->prunedRanks.push_back(r);
            const std::vector<GravityNodeData> &remoteNodes = this->topNodesOfRanks[r];
            if(remoteNodes.size() > 1)
            {
                for(size_t i = 1; i < remoteNodes.size(); ++i)
                {
                    if(remoteNodes[i].mass != 0)
                        this->prunedSummaries.emplace_back(remoteNodes[i].CM, remoteNodes[i].mass, remoteNodes[i].Q);
                }
            }
            else if(!remoteNodes.empty() && remoteNodes[0].mass != 0)
            {
                this->prunedSummaries.emplace_back(remoteNodes[0].CM, remoteNodes[0].mass, remoteNodes[0].Q);
            }
        }

        // Union of outgoing and incoming peers keeps sparse P2P communication
        // symmetric and deadlock-free even under asymmetric rank pruning.
        if(remoteNeedsMyTree[r] != 0 || iNeedRemoteTree[r] != 0)
        {
            this->exchangeNeighbors.push_back(r);
        }
    }

    this->prunedSet = boost::container::flat_set<int>(this->prunedRanks.begin(), this->prunedRanks.end());
    gravTree.release();
}


std::vector<Vector3D> DistributedGravityCalculator::getAcceleration(const std::vector<Vector3D> &points) const
{
    int localEmptySourceQuery = (!this->hasLocalSources && !points.empty()) ? 1 : 0;
    int globalEmptySourceQuery = 0;
    MPI_Allreduce(&localEmptySourceQuery, &globalEmptySourceQuery, 1, MPI_INT, MPI_LOR, this->comm);
    if(globalEmptySourceQuery != 0)
    {
        throw UniversalError(
            "DistributedGravityCalculator::getAcceleration: empty-source rank cannot query non-empty targets");
    }

	bool const detailedTiming = detailedTimingEnabled();
	lastSolveTiming_ = SolveTiming();
	double const solveStart = detailedTiming ? MPI_Wtime() : 0.0;
	double phaseStart = solveStart;
    std::vector<std::vector<MassedValue<Vector3D>>> sendList = this->getSendList();
    std::vector<int> activeExchangeNeighbors = this->getActiveExchangeNeighbors(sendList);
	for(std::vector<MassedValue<Vector3D>> const& destination : sendList)
		lastSolveTiming_.sentValues += static_cast<double>(destination.size());
	lastSolveTiming_.activeExchangeNeighbors =
		static_cast<double>(activeExchangeNeighbors.size());
	if(detailedTiming)
	{
		double const now = MPI_Wtime();
		lastSolveTiming_.exchangePlan = now - phaseStart;
		phaseStart = now;
	}
	bool const streamRemotePayload = streamRemotePayloadEnabled();

    // Stage 1: Flat-pack + post Isend/Irecv for counts (returns immediately)
    FlatSparseHandle flatHandle = MPI_flat_sparse_pack_and_post_counts(sendList, activeExchangeNeighbors, this->comm);
	bool payloadPosted = false;
	bool payloadFinished = false;
	auto postPayload = [&]()
	{
		if(payloadPosted)
			return;
		if(streamRemotePayload)
			MPI_flat_sparse_post_peer_payload(flatHandle, this->comm);
		else
			MPI_flat_sparse_post_payload(flatHandle, this->comm);
		payloadPosted = true;
	};
	auto finishPayload = [&]()
	{
		postPayload();
		MPI_flat_sparse_wait_payload(flatHandle);
		payloadFinished = true;
	};
	auto recordReceivedValues = [&]()
	{
		for(int const bytes : flatHandle.recvCounts)
			lastSolveTiming_.receivedValues += static_cast<double>(bytes) /
				static_cast<double>(MassedValue<Vector3D>::FLAT_BYTE_SIZE);
	};

	try
	{
    sendList.clear();
    sendList.shrink_to_fit();
	if(detailedTiming)
	{
		double const now = MPI_Wtime();
		lastSolveTiming_.countPostAndRelease = now - phaseStart;
		phaseStart = now;
	}
	if(points.empty())
	{
		postPayload();
		recordReceivedValues();
		finishPayload();
		std::vector<char>().swap(flatHandle.recvBuf);
		std::vector<std::vector<char>>().swap(flatHandle.peerRecvBufs);
		this->walkTime_ = 0.0;
		if(detailedTiming)
		{
			double const now = MPI_Wtime();
			lastSolveTiming_.payloadWaitAndUnpack = now - phaseStart;
			lastSolveTiming_.total = now - solveStart;
		}
		return {};
	}

	    // Stage 2 (overlapped with count exchange): compile and walk the local
    // source tree.  Keep remote pruned summaries out of this tree: the
    // vector-only constructor may use tight local bounds, so remote centers
    // need to be inserted into the global-domain remote tree below.
    double const walk_t0 = MPI_Wtime();
    std::vector<Vector3D> results(points.size());
	double localWalkStart = 0.0;
	double localWalkEnd = walk_t0;
	const LocalNode *localRoot =
		(this->hasLocalSources && this->gravityTree != nullptr)
			? this->gravityTree->getOctTree()->getRoot()
			: nullptr;
	if(localRoot != nullptr)
	{
		const BoundingBox<Vector3D> &localRootBB = localRoot->boundingBox;
		FlatGravityTree localFlat(*this->gravityTree);
		localWalkStart = detailedTiming ? MPI_Wtime() : 0.0;
		if(detailedTiming)
			lastSolveTiming_.localFlatBuild = localWalkStart - walk_t0;
		VOLT::HostParallelFor("rich.gravity.walk", points.size(), [&](size_t i)
		{
			thread_local FlatGravityTree::TraversalStack localScratch;
			if(localScratch.capacity() < 128)
				localScratch.reserve(128);
			results[i] = localFlat.gravity(points[i], localRootBB.contains(points[i]), localScratch);
		}, true, VOLT::Sched::Dynamic);
		localWalkEnd = MPI_Wtime();
	}
    this->walkTime_ = localWalkEnd - walk_t0;
	if(detailedTiming)
	{
		lastSolveTiming_.localWalk = (localRoot != nullptr)
			? (localWalkEnd - localWalkStart) : 0.0;
		phaseStart = localWalkEnd;
	}

    // Stage 3: Waitall on counts + post payload sends/recvs
    // Stage 4: Waitall on payload + flat-unpack
	postPayload();
	recordReceivedValues();

	std::unique_ptr<FlatGravityTree> remoteFlat;
	BoundingBox<Vector3D> remoteRootBB(this->domainLower, this->domainUpper);
	double rwalk_t0 = 0.0;
	{
	    // Build temporary tree from received data (non-pruned ranks only)
	    GravityTree<Vector3D> remoteTree(this->domainLower, this->domainUpper,
                                     this->theta, this->quadrupole);
    remoteTree.addExternalValues(this->prunedSummaries);
        if(streamRemotePayload)
        {
            finishPayload();
            MPI_flat_sparse_visit_received_by_peer<MassedValue<Vector3D>>(
                flatHandle,
                [&](rank_t const sourceRank,
                    MassedValue<Vector3D> const& value)
                {
                    if(sourceRank != this->rank &&
                       this->prunedSet.find(sourceRank) ==
                           this->prunedSet.end())
                        remoteTree.addExternalValue(value);
                });
            if(detailedTiming)
            {
                double const now = MPI_Wtime();
                lastSolveTiming_.payloadWaitAndUnpack = now - phaseStart;
                phaseStart = now;
            }
        }
        else
        {
		std::vector<std::vector<MassedValue<Vector3D>>>
			insertToTreeByRanks =
				MPI_flat_sparse_wait<MassedValue<Vector3D>>(flatHandle);
		payloadFinished = true;
		if(detailedTiming)
		{
			double const now = MPI_Wtime();
			lastSolveTiming_.payloadWaitAndUnpack = now - phaseStart;
			phaseStart = now;
		}
		for(int sourceRank = 0; sourceRank < this->size; ++sourceRank)
		{
			std::vector<MassedValue<Vector3D>>& rankData =
				insertToTreeByRanks[sourceRank];
			if(sourceRank != this->rank &&
			   this->prunedSet.find(sourceRank) == this->prunedSet.end())
				remoteTree.addExternalValues(rankData);
			std::vector<MassedValue<Vector3D>>().swap(rankData);
		}
		std::vector<std::vector<MassedValue<Vector3D>>>().swap(
			insertToTreeByRanks);
	}
    remoteTree.calculateMasses();
    if(remoteTree.getOctTree()->getRoot() != nullptr)
    {
        remoteRootBB = remoteTree.getOctTree()->getRoot()->boundingBox;
    }
	if(detailedTiming)
	{
		double const now = MPI_Wtime();
		lastSolveTiming_.remoteTreeBuild = now - phaseStart;
	}

    // Compile remote tree to flat array and walk
	    rwalk_t0 = MPI_Wtime();
	    remoteFlat.reset(new FlatGravityTree(remoteTree));
		lastSolveTiming_.remoteFlatNodes =
			static_cast<double>(remoteFlat->nodeCount());
	}
	double const remoteWalkStart = detailedTiming ? MPI_Wtime() : 0.0;
	if(detailedTiming)
		lastSolveTiming_.remoteFlatBuild = remoteWalkStart - rwalk_t0;
    VOLT::HostParallelFor("rich.gravity.walk", points.size(), [&](size_t i)
    {
        thread_local FlatGravityTree::TraversalStack remoteScratch;
        if(remoteScratch.capacity() < 128)
            remoteScratch.reserve(128);
        results[i] += remoteFlat->gravity(points[i], remoteRootBB.contains(points[i]), remoteScratch);
    }, true, VOLT::Sched::Dynamic);
	double const remoteWalkEnd = MPI_Wtime();
    this->walkTime_ += remoteWalkEnd - rwalk_t0;
	if(detailedTiming)
	{
		lastSolveTiming_.remoteWalk = remoteWalkEnd - remoteWalkStart;
		lastSolveTiming_.total = remoteWalkEnd - solveStart;
	}

    return results;
	}
	catch(...)
	{
		if(!payloadFinished)
		{
			try
			{
				finishPayload();
			}
			catch(...)
			{
				// Unmatched live requests cannot be recovered by local unwinding.
				MPI_Abort(this->comm, 1);
			}
		}
		throw;
	}
}

std::vector<int> DistributedGravityCalculator::getActiveExchangeNeighbors(
    const std::vector<std::vector<MassedValue<Vector3D>>> &sendList) const
{
    std::vector<int> sendFlags(this->size, 0);
    std::vector<int> recvFlags(this->size, 0);

    for(int r : this->exchangeNeighbors)
    {
        if(r != this->rank && !sendList[r].empty())
            sendFlags[r] = 1;
    }

    MPI_Alltoall(sendFlags.data(), 1, MPI_INT, recvFlags.data(), 1, MPI_INT, this->comm);

    std::vector<int> result;
    result.reserve(this->exchangeNeighbors.size());
    for(int r : this->exchangeNeighbors)
    {
        if(r != this->rank && (sendFlags[r] != 0 || recvFlags[r] != 0))
            result.push_back(r);
    }
    return result;
}

void DistributedGravityCalculator::getSendListHelper(const LocalNode *localNode,
    std::vector<std::vector<MassedValue<Vector3D>>> &result,
    const boost::container::flat_set<int> &targetRanks) const
{
    if(localNode == nullptr || localNode->value.mass == 0 || targetRanks.empty())
        return;

    if(localNode->isLeaf)
    {
        for(int _rank : targetRanks)
            result[_rank].emplace_back(localNode->value.CM, localNode->value.mass, localNode->value.Q);
        return;
    }

    boost::container::flat_set<int> ranksToOpen;
    typename EnvironmentAgent<Vector3D>::RanksSet tempRanks;
    bool tempRanksReady = false;
    bool tempRanksOverflow = false;

    for(int _rank : targetRanks)
    {
        const std::vector<GravityNodeData> &remoteNodes = this->topNodesOfRanks[_rank];
        if(remoteNodes.empty())
            continue;

        bool shouldOpen = false;
        if(this->theta == 0.0)
        {
            shouldOpen = true;
        }
        else
        {
            bool const contained = remoteNodes[0].boundingBox.contains(localNode->boundingBox);
            if(contained && this->environmentAgent)
            {
                if(!tempRanksReady)
                {
                    double const localWidth = localNode->boundingBox.getWidth();
                    if(this->theta <= localWidth / std::numeric_limits<double>::max())
                    {
                        tempRanksOverflow = true;
                    }
                    else
                    {
                        double const radius = std::max(localWidth / this->theta,
                                                       1.73205080756887729353 * localWidth);
                        tempRanks = this->environmentAgent->getIntersectingRanks(localNode->value.CM, radius);
                    }
                    tempRanksReady = true;
                }
                if(tempRanksOverflow)
                {
                    shouldOpen = true;
                }
                else if(tempRanks.find(_rank) != tempRanks.end())
                {
                    shouldOpen = this->remoteRequiresOpeningNode(localNode, remoteNodes);
                }
            }
            else
            {
                shouldOpen = this->remoteRequiresOpeningNode(localNode, remoteNodes);
            }
        }

        if(shouldOpen)
        {
            ranksToOpen.insert(_rank);
        }
        else
        {
            result[_rank].emplace_back(localNode->value.CM, localNode->value.mass, localNode->value.Q);
        }
    }

    if(ranksToOpen.empty())
        return;

    for(size_t i = 0; i < CHILDREN; i++)
    {
        if(localNode->children[i] != nullptr)
            this->getSendListHelper(localNode->children[i], result, ranksToOpen);
    }
}

#endif // RICH_MPI

#endif // DISTRIUBTED_GRAVITY_CALCULATOR_HPP
