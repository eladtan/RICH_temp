#ifndef FMM_DIAGNOSTICS_HPP
#define FMM_DIAGNOSTICS_HPP

#include <cstddef>
#include <cstdint>

struct FmmSolveStats
{
    std::size_t particleCount = 0;
    std::size_t nodeCount = 0;
    std::size_t leafCount = 0;
    std::size_t maxDepth = 0;
    std::size_t maxLeafOccupancy = 0;
    double averageLeafOccupancy = 0;
    std::uint64_t m2lCount = 0;
    std::uint64_t p2pBlockCount = 0;
    std::uint64_t p2pPairCount = 0;
    std::uint64_t rejectedSameNode = 0;
    std::uint64_t rejectedOverlap = 0;
    std::uint64_t rejectedRatio = 0;
    std::size_t maxTraversalStack = 0;
    double buildSeconds = 0;
    double upwardSeconds = 0;
    double interactionSeconds = 0;
    double downwardSeconds = 0;
    double totalSeconds = 0;
    double gravityRedistributionSeconds = 0;
    // gravityRedistributionSeconds split into the sources' trip to their gravity
    // owners (keys, sorts, splitter decision, exchange) and the results' trip back.
    double gravityRedistributionForwardSeconds = 0;
    double gravityRedistributionReturnSeconds = 0;
    // Results this rank received back from the gravity owners: every particle,
    // or only the targets of a masked solve.
    std::uint64_t gravityReturnedResultCount = 0;
    std::size_t directErrorSampleCount = 0;
    double directErrorMeanRelativeAcceleration = 0;
    double directErrorRmsRelativeAcceleration = 0;
    double directErrorMaxRelativeAcceleration = 0;
    double directErrorMedianRelativeAcceleration = 0;
    double directErrorP90RelativeAcceleration = 0;
    double directErrorP99RelativeAcceleration = 0;
    double directErrorMeanAbsoluteAcceleration = 0;
    double directErrorSampleSeconds = 0;
    std::size_t bytesOwned = 0;
    double totalMass = 0;
    double rootMass = 0;
    double maxRadiusRatio = 0;

    // Distributed fields are zero in serial builds.
    std::size_t mpiRankCount = 1;
    std::size_t activeRankCount = 1;
    std::size_t processNodeCount = 0;

    // Patch-forest reuse, replicated metadata, and process-owner balance.
    std::size_t localPatchCount = 0;
    std::size_t globalPatchCount = 0;
    std::size_t reusedPatchCount = 0;
    std::size_t reusedLocalPatchPlanCount = 0;
    std::size_t rebuiltLocalPatchPlanCount = 0;
    std::size_t patchNodeGeometryExpansionCount = 0;
    std::size_t patchRetainedBytes = 0;
    std::size_t patchReleasedBytes = 0;
    std::size_t replicatedDescriptorBytes = 0;
    std::size_t processTreeBytes = 0;
    std::size_t processPlanBytes = 0;
    std::size_t processOwnedNodeCount = 0;
    std::size_t processOwnedNodeCountMax = 0;
    double processOwnedNodeImbalance = 0.0;
    std::uint64_t processOwnedM2LCount = 0;
    std::uint64_t processOwnedM2LCountMax = 0;
    double processOwnedM2LImbalance = 0.0;
    bool processOwnershipGloballyBalanced = false;
    std::uint64_t letTargetSubplansReused = 0;
    std::uint64_t letTargetSubplansRebuilt = 0;
    std::uint64_t letSourceTriggeredInvalidations = 0;
    std::uint64_t letWavePlanRebuildCount = 0;
    std::uint64_t letDescriptorTraversalSkippedCount = 0;
    std::uint64_t letPayloadCapacityUpdateCount = 0;
    std::uint64_t letPayloadSourceRepackCount = 0;
    std::uint64_t letSourceGenerationCheckCount = 0;
    std::uint64_t letChangedSourcePatchCount = 0;
    std::uint64_t letReverseDependencyLookupCount = 0;
    std::uint64_t letReverseDependencyTargetCount = 0;
    std::uint64_t letReverseDependencyEdgeCount = 0;
    bool letPayloadShapeTriggeredRebuild = false;
    bool letPayloadCapacityRefreshRequired = false;
    bool letPayloadLayoutRefreshed = false;
    bool letParticlePayloadCompacted = false;
    bool letParticlePayloadQuantized = false;
    bool letMultipolePayloadCompacted = false;

    std::uint64_t processM2LCount = 0;
    std::uint64_t letM2LCount = 0;
    std::uint64_t letP2PBlockCount = 0;
    std::uint64_t letP2PPairCount = 0;
    std::uint64_t localPlannedM2LCount = 0;
    std::uint64_t localPlannedP2PBlockCount = 0;
    std::uint64_t letPlannedM2LCount = 0;
    std::uint64_t letPlannedP2PBlockCount = 0;
    std::uint64_t topologyEpoch = 0;
    std::uint64_t topologyRebuildCount = 0;
    std::uint64_t processTopologyRebuildCount = 0;
    std::uint64_t letTopologyRebuildCount = 0;
    std::size_t ranksWithRootGeometryChange = 0;
    std::size_t ranksWithLeafTopologyChange = 0;
    std::size_t ranksWithNodeGeometryChange = 0;
    std::size_t ranksWithGeometryEnvelopeChange = 0;
    std::size_t ranksWithLeafOccupancyChange = 0;
    std::size_t ranksWithCountOnlyLeafChange = 0;
    std::size_t persistentTreeRefitRankCount = 0;
    std::uint64_t persistentLeafSplitCount = 0;
    std::uint64_t persistentSubtreeMergeCount = 0;
    std::uint64_t persistentEmptyLeafCount = 0;
    std::uint64_t localInactiveM2LCount = 0;
    std::uint64_t localInactiveP2PBlockCount = 0;
    std::uint64_t letInactiveM2LCount = 0;
    std::uint64_t letInactiveP2PBlockCount = 0;
    std::uint64_t letM2PCount = 0;
    std::uint64_t letInactiveM2PCount = 0;
    // Target pruning (solve with a target mask): owned target particles,
    // tree nodes with a target below them, and the interactions and leaf
    // evaluations skipped because their target subtree holds no target.
    bool targetPruneActive = false;
    std::uint64_t targetParticleCount = 0;
    std::uint64_t targetNodeCount = 0;
    std::uint64_t localTargetPrunedM2LCount = 0;
    std::uint64_t localTargetPrunedP2PBlockCount = 0;
    std::uint64_t letTargetPrunedM2LCount = 0;
    std::uint64_t letTargetPrunedP2PBlockCount = 0;
    std::uint64_t letTargetPrunedM2PCount = 0;
    std::uint64_t downwardTargetPrunedLeafCount = 0;
    double targetMaskSeconds = 0.0;
    std::size_t letWaveCount = 1;
    std::size_t letLocalWaveCount = 1;
    std::size_t letMaxWavePayloadBytes = 0;
    std::uint64_t letZeroMultipolePayloadCount = 0;
    std::uint64_t letOmittedMultipolePayloadCount = 0;
    std::uint64_t letOmittedParticlePayloadCount = 0;
    bool localRootGeometryChanged = false;
    bool localLeafTopologyChanged = false;
    bool localNodeGeometryChanged = false;
    bool localGeometryEnvelopeChanged = false;
    bool localLeafOccupancyChanged = false;
    bool localCountOnlyLeafChange = false;
    bool processTopologyRebuilt = false;
    bool letTopologyRebuilt = false;
    bool countOnlyTopologyReused = false;
    bool topologyRebuildForced = false;
    bool processCommunicatorsReused = false;
    bool letCommunicatorReused = false;
    std::uint64_t bytesSent = 0;
    std::uint64_t bytesReceived = 0;
    std::size_t peakRemoteBytes = 0;
    std::size_t peakProcessBytes = 0;
    std::size_t letMaxOutgoingBytes = 0;
    std::size_t letMaxIncomingBytes = 0;
    std::size_t letMaxSendCapacityBytes = 0;

    // Topology construction is split into a rank-root process topology and a
    // local-leaf-dependent LET topology.  These timings expose the cost paid
    // when a moving mesh changes only the latter.
    double topologyRebuildSeconds = 0;
    double rootDescriptorExchangeSeconds = 0;
    double processTopologySeconds = 0;

    // LET rebuild storage is recycled across leaf-only moving-mesh rebuilds.
    // Full process-topology changes compact it so a transient high-water mark
    // does not become permanent.  The subphase timers identify whether the
    // remaining LET build cost is traversal, finalization, subscriptions, or
    // allocator/compaction work.
    bool letBuildStorageReused = false;
    double letBuildResetSeconds = 0;
    double letDescriptorTraversalSeconds = 0;
    double letFinalizeSeconds = 0;
    double letSubscriptionSeconds = 0;
    double letPruneCompactSeconds = 0;
    // let_subscription split: the local record and wave build, the wave-count
    // Allreduce (time spent waiting for the slowest rank), packing and
    // reordering, the subscription exchange, and decoding what was received.
    double letSubscriptionBuildSeconds = 0;
    double letSubscriptionWaveSyncSeconds = 0;
    double letSubscriptionPackSeconds = 0;
    double letSubscriptionExchangeSeconds = 0;
    double letSubscriptionReceiveSeconds = 0;
    // let_finalize split: sorting the pending M2L/M2P interactions, building
    // the multipole source table, grouping M2L geometries, and the P2P tables
    // plus the cross-kind check.
    double letFinalizeSortSeconds = 0;
    double letFinalizeSourceSeconds = 0;
    double letFinalizeGeometrySeconds = 0;
    double letFinalizeP2PSeconds = 0;
    double letPayloadLayoutRefreshSeconds = 0;
    double letInvalidationSeconds = 0;

    // Persistent distributed-memory attribution.  bytesOwned remains the
    // aggregate value; these fields expose the dominant components.
    std::size_t localTreeBytes = 0;
    std::size_t localMultipoleBytes = 0;
    std::size_t localLocalBytes = 0;
    std::size_t letPlanBytes = 0;
    std::size_t localInteractionPlanBytes = 0;
    bool localInteractionPlanReused = false;
    std::size_t operatorCacheBytes = 0;
    std::size_t operatorCacheBudgetBytes = 0;
    std::size_t operatorCacheEntries = 0;
    std::size_t operatorCacheMaxEntries = 0;
    std::size_t operatorCacheBytesAtSolveStart = 0;
    std::size_t operatorCacheEntriesAtSolveStart = 0;

    // The distributed solver owns one persistent cache shared by LET and local
    // traversal.  The phase byte/entry fields below are snapshots taken after
    // each phase; hit/miss/bypass counters are phase local.  The final shared
    // cache is reported by operatorCacheBytes/operatorCacheEntries.  The
    // process-tree M2L phase still uses reusable scratch only and therefore
    // reports bypasses but no cache bytes.
    std::size_t localOperatorCacheBytes = 0;
    std::size_t localOperatorCacheEntries = 0;
    std::size_t localOperatorCacheMaxEntries = 0;
    std::uint64_t localOperatorCacheHits = 0;
    std::uint64_t localOperatorCacheMisses = 0;
    std::uint64_t localOperatorCacheBypasses = 0;
    std::uint64_t localOperatorIntegerKeyHits = 0;
    std::uint64_t localOperatorIntegerKeyMisses = 0;
    std::size_t letOperatorCacheBytes = 0;
    std::size_t letOperatorCacheEntries = 0;
    std::size_t letOperatorCacheMaxEntries = 0;
    std::uint64_t letOperatorCacheHits = 0;
    std::uint64_t letOperatorCacheMisses = 0;
    std::uint64_t letOperatorCacheBypasses = 0;
    std::uint64_t letOperatorIntegerKeyHits = 0;
    std::uint64_t letOperatorIntegerKeyMisses = 0;
    std::uint64_t processOperatorCacheMisses = 0;
    std::uint64_t processOperatorCacheBypasses = 0;

    double processUpwardSeconds = 0;
    double processInteractionSeconds = 0;
    double processDownwardSeconds = 0;
    double letPlanSeconds = 0;
    double letExecuteSeconds = 0;
    double letExchangeSeconds = 0;

    // Detailed LET exchange instrumentation.  letPayloadLifetimeSeconds is an
    // overlapped interval and must not be added to critical-path phase totals.
    // letExchangeSeconds remains the backward-compatible exposed total:
    // preparation + residual wait + validation + decode.
    double letPreparationSeconds = 0;
    double letPayloadPlanningSeconds = 0;
    double letPayloadPackingSeconds = 0;
    double letPayloadFlattenSeconds = 0;
    double letCountExchangeSeconds = 0;
    double letReceiveSetupSeconds = 0;
    double letPayloadLaunchSeconds = 0;
    double letPayloadReleaseSeconds = 0;
    double letPayloadLifetimeSeconds = 0;
    double letResidualWaitSeconds = 0;
    double letValidationSeconds = 0;
    double letDecodeSeconds = 0;
    std::uint64_t letProgressCallCount = 0;
    std::uint64_t letProgressIncompleteCount = 0;
    std::uint64_t letCompletionProgressCall = 0;
    std::uint64_t letCompletedBeforeFinishCount = 0;

    double letM2LSeconds = 0;
    double letP2PSeconds = 0;
    double letM2PSeconds = 0;
    double localTraversalSeconds = 0;

    // Gravity-owner re-sampling (spatiallyRedistributeForGravity).  The
    // reason is a bit mask of the gravityResample* values below; the straggler
    // times are the slowest rank's compute time above the mean on this solve,
    // the baseline it is compared against (set on the first warm solve after a
    // sampling), the accumulated debt, and the threshold (last measured
    // process-topology rebuild) at which the debt triggers a re-sampling.
    static constexpr int gravityResampleMissing = 1;
    static constexpr int gravityResampleDomain = 2;
    static constexpr int gravityResampleImbalance = 4;
    static constexpr int gravityResampleOwnerLimit = 8;
    bool gravityResampleEnabled = false;
    int gravityResampleReason = 0;
    std::uint64_t gravityResampleCount = 0;
    double gravityStragglerExcessSeconds = 0;
    double gravityStragglerBaselineSeconds = 0;
    bool gravityStragglerBaselinePending = false;
    double gravityStragglerDebtSeconds = 0;
    double gravityResampleThresholdSeconds = 0;
    // Order-independent fingerprint of this rank's gravity-owned particles.
    std::uint64_t gravityOwnershipChecksum = 0;

    // Gravity-owner redistribution (spatiallyRedistributeForGravity), global
    // values.  The "before" count is the partition the splitters in force at
    // the start of the solve would have produced; it differs from the used
    // partition only when this solve resampled them.
    bool gravityDomainChanged = false;
    bool gravitySplittersResampled = false;
    std::uint64_t gravityParticleTotal = 0;
    std::uint64_t gravityOwnerMaxCount = 0;
    std::uint64_t gravityOwnerMaxCountBeforeResample = 0;
    double gravityOwnerMeanCount = 0;
    std::uint64_t gravitySplitterEpoch = 0;

    // Compat LET reuse diagnostics (one tree per rank only; the patch forest
    // leaves them, and the let_sub_* and let_fin_* timers, at zero).  Plan ages
    // and source counts are always set; the rest only with
    // FmmDistributedOptions::letStalenessDiagnostics.  The planning radius g of
    // a node is the radius the admissibility tests consume: its retained
    // radius, or the cube radius when that is zero.
    std::uint64_t letPlanAgeSolves = 0;
    std::uint64_t processPlanAgeSolves = 0;
    std::uint64_t letM2LSourceCount = 0;
    std::uint64_t letP2PSourceCount = 0;
    // Whether any local node's g exceeds (1 + eps) times its g at the last LET
    // rebuild, for eps = 0, 0.1, 0.3 and 0.6.  Not measured, so false, on a
    // solve that rebuilt the LET plan.
    bool planningRadiusGrowthBeyond[4] = {false, false, false, false};
    // The local root's g over its g at the last process rebuild; -1 when the
    // rank holds no tree now or held none then.
    double rootRadiusGrowthRatio = 0;
    // Retained M2L and M2P interactions executed this solve (non-empty target
    // and source) that fail their build-time admissibility test against the
    // current target geometry.  The source's current radius is unknown
    // locally: the optimistic count uses its radius at build (zero when it was
    // empty then), a lower bound, so it is zero on a solve that rebuilt the
    // plan; the bound count uses its cube radius, an upper bound.
    std::uint64_t letM2LOptimisticStaleCount = 0;
    std::uint64_t letM2LBoundStaleCount = 0;
    std::uint64_t letM2POptimisticStaleCount = 0;
    std::uint64_t letM2PBoundStaleCount = 0;

    // Print-only load-balance diagnostics.  Filled only while the solve trace
    // (RICH_FMM_TRACE) is on; they never influence the solve.
    bool diagFilled = false;
    double diagSeconds = 0;
    std::uint64_t diagSolveIndex = 0;
    std::uint64_t diagSplitterSolve = 0;
    std::size_t diagInputParticleCount = 0;
    std::uint64_t diagFreshOwnedCountMin = 0;
    std::uint64_t diagFreshOwnedCountMax = 0;
    double diagDomainLower[3] = {0, 0, 0};
    double diagDomainUpper[3] = {0, 0, 0};
    std::uint64_t diagLocalP2PPairCount = 0;
    std::uint64_t diagLocalM2LCount = 0;
    std::uint64_t diagLocalP2PBlockCount = 0;
    std::uint64_t diagLetP2PPairCount = 0;
    std::size_t diagLeavesOverCapacity = 0;
    std::size_t diagLeavesOverSplitCapacity = 0;
    std::size_t diagLeavesAtDepthCap = 0;
    std::size_t diagMaxLeafAtDepthCap = 0;
    double diagLeafSquaredOccupancy = 0;
    double diagRootHalfSize = 0;
    double diagRootCenter[3] = {0, 0, 0};
    double diagParticleExtent[3] = {0, 0, 0};
};

#endif // FMM_DIAGNOSTICS_HPP
