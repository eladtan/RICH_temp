#ifndef INDIVIDUAL_STEP_HPP
#define INDIVIDUAL_STEP_HPP

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "newtonian/three_dimensional/simulation/Simulation.hpp"
#include "newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "newtonian/three_dimensional/simulation/steps/PhysicsStep.hpp"

/**
 * Individual time steps as one physics step.
 *
 * Wraps the physics steps that advance together (e.g. hydro and radiation).  Every call to step() runs one
 * individual event: the cells whose interval ends at the next tick advance with their own time steps, the rest wait.
 * The step keeps the simulation clock itself (advancesTime()), balances its own cells, and moves its per-cell state
 * through the simulation's data transfer.  Optionally (SetAdaptiveIntegrationMode) it decides by measured throughput
 * whether to run its steps globally or individually.
 */
class IndividualStep : public PhysicsStep
{
public:
    using IndividualAMRCallback = std::function<IndividualAMRChangeSet(IndividualStepContext const&)>;
    using IndividualPostPhysicsCallback = std::function<void(IndividualStepContext const&)>;

    // Per-Simulation self-verifying sound-speed cache and persistent flat passive-target BVH (leaf capacity 32).
    struct IndividualWakeFastCache
    {
        struct BvhNode
        {
            double MinPos[3] = {0.0, 0.0, 0.0};
            double MaxPos[3] = {0.0, 0.0, 0.0};
            double MinVel[3] = {0.0, 0.0, 0.0};
            double MaxVel[3] = {0.0, 0.0, 0.0};
            double MaxSoundSpeed = 0.0;
            double MaxRemainingSleep = 0.0;
            std::uint32_t LeftOrStart = 0;
            std::uint32_t RightOrCount = 0;
            std::uint8_t IsLeaf = 0;
            std::uint8_t HasPassive = 0;
        };
        EquationOfState const* CachedEos = nullptr;
        std::size_t CachedTracerCount = 0;
        std::vector<std::size_t> SoundSpeedIds;
        std::vector<double> SoundSpeedDensity;
        std::vector<double> SoundSpeedPressure;
        std::vector<double> SoundSpeedTracers;
        std::vector<double> SoundSpeedValues;

        std::vector<std::size_t> BvhCellIds;
        std::vector<std::uint32_t> BvhPermutation;
        std::vector<BvhNode> BvhNodes;
        std::uint64_t BvhEventsSinceRebuild = 0;
        std::uint64_t BvhOwnershipEpoch = std::numeric_limits<std::uint64_t>::max();

        void Clear(void)
        {
            CachedEos = nullptr;
            CachedTracerCount = 0;
            SoundSpeedIds.clear();
            SoundSpeedDensity.clear();
            SoundSpeedPressure.clear();
            SoundSpeedTracers.clear();
            SoundSpeedValues.clear();
            BvhCellIds.clear();
            BvhPermutation.clear();
            BvhNodes.clear();
            BvhEventsSinceRebuild = 0;
            BvhOwnershipEpoch = std::numeric_limits<std::uint64_t>::max();
        }
    };

    IndividualStep(Simulation &sim, std::vector<std::shared_ptr<PhysicsStep>> physics,
                   IndividualTimeStepOptions options = IndividualTimeStepOptions(),
                   bool start_individual = true);

    ~IndividualStep(void) override;

    //! \brief A fresh scheduler with these options (the constructor's; a restart replaces it before the first event)
    void EnableIndividualTimeSteps(IndividualTimeStepOptions options = IndividualTimeStepOptions());

    //! \brief One individual event, or (adaptive mode, global phase) one global step of the wrapped steps
    void step(double dt) override;

    double suggestTimeStep(void) const override;

    std::string getName(void) const override { return "individual"; }

    bool advancesTime(void) const override;

    bool writesOwnStepLog(void) const override;

    void afterStep(void) override;

    void onTimeStepSet(double dt) override;

    std::vector<std::shared_ptr<PhysicsStep>> getInnerSteps(void) const override { return this->physics; }

    bool getIndividualGeneratorPoints(std::vector<Vector3D>& points) const override;

    #ifdef RICH_MPI
        // The step balances its own cells (between events)
        bool allowRebalance(void) override { return false; }

        std::string getRequiredLB(void) const override { return ""; }

        std::vector<double> getLoadBalanceWeights(void) override { return std::vector<double>(); }
    #endif // RICH_MPI

    inline const std::vector<std::shared_ptr<PhysicsStep>> &getPhysicsSteps(void) const { return this->physics; }

#ifdef RICH_MPI
    //! \brief Collective. Moves the cells' data after the tessellation exchanged points, keeping cells owned only
    void transferData(void);
#endif

    //! \brief Adds a step to the wrapped ones (it must support individual time steps)
    void addPhysics(std::shared_ptr<PhysicsStep> physicsStep);

    /** Request one all-active individual event.
     *
     * The request is process-local and clears only after the event commits.
     * Callers must not checkpoint while waiting for the requested event.
     */
    void RequestSynchronizedIndividualEvent(void);

    /** True when every owned primitive is committed at the current event tick
     * and the tessellation contains every owned cell. Collective under MPI.
     */
    bool IndividualStateSynchronized(void) const;

    /** True when the committed state can be checkpointed or switched: every
     * global step boundary, or a synchronized individual event. Collective
     * under MPI.
     */
    bool StateSynchronized(void) const;

    /** Advance individual events until StateSynchronized() is true (no-op when
     * already synchronized, including every global step boundary). Collective
     * under MPI.
     */
    void SynchronizeIndividualState(void);

    /** Committed generator position of every owned cell, in the order of
     * getCells().  Individual mode: the hydro step's canonical positions
     * (the tessellation's all-points array if no step keeps them); global
     * mode: the mesh points.  Collective under MPI: throws on every rank when
     * any rank cannot supply them.
     */
    std::vector<Vector3D> CommittedGeneratorPoints(void) const;

    /** Collective totals of one domain growth, see
     * GrowDomainAtSynchronizedIndividualState. */
    struct DomainGrowthReport
    {
        unsigned long long cells_before = 0;
        unsigned long long cells_after = 0;
        unsigned long long added_cells = 0;
        // New cells and cells whose volume changed (capped at seed_bin).
        unsigned long long reseeded_cells = 0;
        // Cells whose interval the rebuilt-mesh limits or seed_bin shortened.
        unsigned long long shortened_cells = 0;
        unsigned seed_bin = 0;
        double seconds = 0;  // MPI maximum
        MeshBuildTiming mesh_build_timing;  // rank 0
        double mass_before = 0;
        double mass_after = 0;
        double inserted_mass = 0;
        double energy_before = 0;
        double energy_after = 0;
        double inserted_energy = 0;
        // Smallest per-cell limit on the rebuilt mesh (collective minimum).
        double smallest_limit = 0;
        // Whether the acceleration cache was refreshed on the rebuilt state
        // (otherwise invalidated).
        bool accelerations_refreshed = false;
    };

    /** Grow the computational box at a synchronized individual state.
     *
     * The individual counterpart of the legacy global UpdateBox resize, with
     * the same semantics: the box becomes [ll, ur], `added_points` with the
     * primitive states `added_cells` (fresh IDs, possibly on one rank only)
     * join the owned cells, the mesh is rebuilt with rebalancing, and every
     * extensive is recomputed from its primitive on the new mesh.  The
     * individual state follows by stable ID: primitives, extensives and
     * scheduler states migrate together.  Before anything advances, every
     * cell's interval is capped by its limits evaluated on the rebuilt mesh
     * (PhysicsStep::synchronizedCellTimeStepLimits); new cells, and old cells
     * whose volume changed, also start no coarser than the finest bin in use.
     * The acceleration cache is refreshed on the rebuilt state (invalidated
     * when no step can refresh it), neighbour bins are closed,
     * topology caches are released, and the adaptive controller is told the
     * domain changed.  Collective; requires IndividualStateSynchronized().
     */
    DomainGrowthReport GrowDomainAtSynchronizedIndividualState(
        Vector3D const& ll, Vector3D const& ur,
        std::vector<Vector3D> const& added_points,
        std::vector<ComputationalCell3D> const& added_cells);

    /** Tell the adaptive controller that the domain changed (a box growth in
     * either mode): throughput measured before the change no longer describes
     * the workload.  The current window restarts, and a probe that ends
     * against a baseline measured before the change returns to the baseline
     * mode to re-measure it instead of comparing.  Collective in effect: call
     * it on every rank.
     */
    void NotifyDomainChanged(void);

    /** Let the simulation choose between global and individual integration.
     *
     * The controller measures the throughput (simulated time per wall
     * second) of the current mode, probes the other mode with a bounded
     * wall-time budget, and keeps the faster one with a margin; while
     * stepping globally it also bounds the possible gain of individual
     * timesteps from the per-cell CFL distribution and skips probes when
     * that bound is small.  Switches happen only at synchronized states.
     * `options` seeds the scheduler whenever individual mode is entered;
     * its time quantum is derived from the global step at that moment.
     * `RICH_INDIVIDUAL_ADAPTIVE_MODE` overrides `enabled` when set.
     */
    void SetAdaptiveIntegrationMode(
        bool enabled,
        IndividualTimeStepOptions options = IndividualTimeStepOptions());

    inline bool AdaptiveIntegrationModeEnabled(void) const {return this->adaptiveMode.enabled;};

    /** Whether SetAdaptiveIntegrationMode(requested, ...) will enable the
     * controller: `RICH_INDIVIDUAL_ADAPTIVE_MODE` overrides `requested` when
     * set.  Collective on its first use (it parses the controller options).
     */
    static bool AdaptiveIntegrationModeWillEnable(bool requested);

    /** While set, the adaptive controller postpones every decision it would
     * take on a global step, so it cannot enter individual mode while the
     * driver has a target the global step sequence must land on: a fresh
     * scheduler's quantum and first event know nothing of it.  Set it to the
     * same value on every rank before each step.
     */
    void SetAdaptiveDecisionsDeferred(bool deferred)
    {this->adaptiveDecisionsDeferred = deferred;};

    inline void SetIndividualAMR(IndividualAMRCallback callback) {this->individualAMR = std::move(callback);};

    /** Apply one collective individual-timestep AMR pass immediately when the
     * simulation is already at a synchronized individual state. Returns true if
     * executed immediately, or false if not currently at a synchronized
     * individual state. Collective under MPI.
     */
    bool ApplySynchronizedIndividualAMR(IndividualAMRCallback callback);

    /** Schedule a one-shot individual-timestep AMR pass for the next
     * synchronized individual event without overwriting any permanent callback
     * registered via SetIndividualAMR. Automatically calls
     * RequestSynchronizedIndividualEvent(). Collective under MPI.
     */
    void RequestIndividualAMR(IndividualAMRCallback callback);

    /** Run a collective, run-specific state update after all individual
     * physics steps and before the next timestep limits are evaluated.
    */
    inline void SetIndividualPostPhysics(IndividualPostPhysicsCallback callback) {this->individualPostPhysics = std::move(callback);};

    TimeIntegrationMode GetTimeIntegrationMode(void) const{return this->timeIntegrationMode;};

    inline const IndividualTimeStepScheduler *GetIndividualTimeStepScheduler(void) const {return this->individualScheduler.get();};

    IndividualTimeStepScheduler *GetIndividualTimeStepScheduler(void) {return this->individualScheduler.get();};

    inline bool IndividualEventInProgress(void) const {return this->individualEventInProgress;};


private:
    // The scheduler unit test drives the adaptive controller with synthetic
    // step walls and advances.
    friend struct AdaptiveControllerTestAccess;
    void stepIndividual(void);

    // Adaptive integration mode: measured throughput per mode, probe and
    // dwell bookkeeping, and the potential-gain bound.  Every value is
    // derived from collectively reduced quantities so all ranks decide alike.
    double individualEntryReference(void) const;
    double individualAnchorReference(void) const;

    struct AdaptiveModeState
    {
        bool enabled = false;
        IndividualTimeStepOptions individualOptions;
        bool probing = false;
        bool switchToGlobalRequested = false;
        std::string pendingReason;
        std::size_t stepsInMode = 0;
        double wallTotalInMode = 0;
        double wallMeasured = 0;
        double simMeasured = 0;
        double tauIndividual = std::numeric_limits<double>::quiet_NaN();
        double tauGlobal = std::numeric_limits<double>::quiet_NaN();
        // NotifyDomainChanged count, and the count each tau was measured at.
        std::uint64_t domainEpoch = 0;
        std::uint64_t tauIndividualEpoch = 0;
        std::uint64_t tauGlobalEpoch = 0;
        std::size_t dwellMultiplier = 1;
        double probeWallBudget = 0;
        double gainBound = std::numeric_limits<double>::quiet_NaN();
        // The bound with every step but the first per-cell one as a uniform
        // cap (radiation's grid-wide limit), logged beside gainBound.
        double gainBoundUniformCaps = std::numeric_limits<double>::quiet_NaN();
        // The latest global step's CFL/source suggestion (MPI minimum), taken
        // before its post-step callback, the reference of bin_anchor_margin;
        // 0 before any or when unavailable.  The same on every rank.
        double anchorReferenceStep = 0;
        // An individual probe was judged faster and adopted this run
        // (adaptive_stay_individual keeps individual mode from then on).
        bool individualAdopted = false;
        // A due gain bound was skipped (stale per-cell limits): the next
        // global step retries it.  Replicated, as is the count of
        // consecutive skips.
        bool gainRetry = false;
        std::size_t gainSkipStreak = 0;
        std::size_t decisions = 0;
        std::size_t switches = 0;
        // An individual probe abandoned for a stale global baseline, kept for
        // a two-block re-measurement of global in the same domain epoch.
        bool StaleProbeValid = false;
        double StaleProbeTau = 0;
        std::uint64_t StaleProbeEpoch = 0;
        int StaleBlocks = 0;
        double StaleBlockTau[2] = {0, 0};
        double StaleBlockWall = 0;
        double StaleBlockSim = 0;
        std::size_t StaleBlockSteps = 0;
    };
    AdaptiveModeState adaptiveMode;
    bool adaptiveDecisionsDeferred = false;
    double lastStepAdvance = 0;
    double lastStepSecondsMax = 0;
    void adaptiveAfterStep(TimeIntegrationMode mode);
    // After an individual AMR pass: refresh (or drop) the acceleration cache
    // of every cell whose interval opens at the current tick.  Collective.
    void refreshCurrentAccelerationCaches(void);
    void adaptiveResetWindow(void);
    void adaptiveRequestSwitch(TimeIntegrationMode target, std::string const& reason);
    void adaptiveEnterGlobal(std::string const& reason);
    // S7 continuity record: owned-cell conserved sums around a mode switch.
    void adaptiveLogSwitchState(char const* phase, char const* direction, std::size_t owned, double next_dt, double scheduler_next_dt) const;
    void adaptiveEnterIndividual(std::string const& reason);
    double adaptiveGainBound(void);
    void adaptiveLogDecision(TimeIntegrationMode mode, char const* action, double tau) const;

#ifdef RICH_MPI
    struct IndividualRebalanceResult
    {
        bool applied = false;
        double weightSkew = 1;
        unsigned long long migratedCells = 0;
        unsigned long long totalOwnedCells = 0;
        double localSeconds = 0;
        double maximumSeconds = 0;
        double currentRssBeforeKiB = -1;
        double currentRssAfterKiB = -1;
    };

    std::shared_ptr<PhysicsStep> findIndividualBalanceStep(void) const;


    IndividualRebalanceResult rebalanceCommittedIndividualState(
        std::shared_ptr<PhysicsStep> const& balanceStep,
        bool forceRebalance, double threshold,
        std::vector<double> explicitWeights = std::vector<double>(),
        std::shared_ptr<LoadBalancer<Vector3D>> exactLoadBalance = nullptr);

    // Collective, after afterLB() of an applied migration: captures face
    // adjacency on the migrated mesh and installs it as the partial-build cache.
    void afterAppliedIndividualMigration(void);

    // Collective: migrates segmented Hilbert ownership back to one
    // equal-count curve range per rank (an exact partition; a weighted
    // Rebalance would keep a segmented partition whose weights balance).
    IndividualRebalanceResult rebalanceToPositionalOwnership(std::shared_ptr<PhysicsStep> const& balanceStep);

    bool individualActiveHilbertBalanceEnabled(void) const;

    void maybeRebalanceBeforeFirstIndividualEvent(bool activeHilbertBalance);

    void maybeBalanceIndividualEventByActiveBins(IndividualStepContext& context, std::uint64_t eventTick);

#endif

    // the simulation's state, shared with the other steps
    Simulation &sim;
    Tessellation3D &tess;
    std::vector<ComputationalCell3D> &cells;
    std::vector<Conserved3D> &extensives;
    ProgressTracker &tracker;
    EquationOfState &eos;
    std::shared_ptr<TimeStepFunction3D> &tsc;
    std::map<std::string, double> &lastPhysicsTimes;
    std::map<std::string, double> &lastLocalPhysicsTimes;
    int rank, size;

    std::vector<std::shared_ptr<PhysicsStep>> physics;
    // whether the current call to step() ran an individual event, and the time to the next event
    bool ranIndividual = false;
    double nextEventDt = std::numeric_limits<double>::max();
    TimeIntegrationMode timeIntegrationMode = TimeIntegrationMode::Global;
    std::unique_ptr<IndividualTimeStepScheduler> individualScheduler;
    IndividualAMRCallback individualAMR;
    IndividualPostPhysicsCallback individualPostPhysics;
    bool individualEventInProgress = false;
    bool individualSynchronizedEventRequested = false;
#ifdef RICH_MPI
    size_t lastIndividualBalanceCheckCycle =
        std::numeric_limits<size_t>::max();
    std::uint64_t individualOwnershipEpoch = 0;
    double lastIndividualRebalanceSeconds = 0;
    MeshBuildTiming individualMeshBuildTiming;
    bool preFirstIndividualRebalanceChecked = false;
    // Cache only Hilbert cut coordinates.  Current geometry supplies the
    // convertor and indexing whenever a cached plan is validated or applied.
    std::map<std::uint64_t, std::vector<std::size_t>>
        individualActiveHilbertBoundaries;
    // Active-only rebuilds skipped because the passive-run bound proved their
    // rejection, and rebuilds actually built (diagnostics, process lifetime).
    std::uint64_t individualActiveHilbertSkippedRebuilds = 0;
    std::uint64_t individualActiveHilbertBuiltRebuilds = 0;
    // Wall seconds (max over ranks) spent planning and migrating segmented
    // Hilbert ownership (reported in RICH_ACTIVE_HILBERT_SEGMENT_DECISION).
    double individualSegmentMigrationSeconds = 0;
    // This rank's last individual event wall seconds less its AMR pass and
    // active-Hilbert decision (the segmented-ownership ledger's measure).
    double lastIndividualEventLedgerLocalSeconds = 0;
    // Segmented-ownership decision state (maybeBalanceIndividualEventByActiveBins,
    // active_hilbert_segments_per_rank > 1); every field is derived
    // from reduced quantities, so it is identical on every rank.  Events are
    // compared within classes of their active fraction (see
    // IndividualSegmentEventClass), so a partition is judged against
    // positional events of the same kind.
    struct IndividualSegmentDecisionState
    {
        static constexpr int classes = 5;
        // Positional reference: event-mesh seconds per class.
        std::array<double, classes> positional_sum{};
        std::array<std::uint64_t, classes> positional_count{};
        // Positional sample retained by a measuring revert: completes a class
        // reference that has exactly one fresh sample.
        std::array<double, classes> RetainedPositionalSeconds{};
        std::array<bool, classes> RetainedPositionalValid{};
        // Latest positional sample of each class: event-mesh seconds and the
        // event_counter value at which it was taken.
        std::array<double, classes> LastPositionalSeconds{};
        std::array<std::uint64_t, classes> LastPositionalEvent{};
        std::array<bool, classes> HasLastPositional{};
        bool HasPositionalReference(std::size_t k) const
        {
            return positional_count[k] >= 2 || (positional_count[k] == 1 && RetainedPositionalValid[k]);
        }
        // Class of the event whose mesh the next decision reads (-1: none).
        int pending_class = -1;
        // Events of the current segmented probe (since leaving positional
        // ownership; internal re-plans keep it), and since its last migration.
        std::uint64_t probe_events = 0;
        std::uint64_t events_since_migration = 0;
        // Probe events in the ledger classes, and those credited against a
        // same-class positional reference.
        std::uint64_t measured_events = 0;
        std::uint64_t credited_events = 0;
        // Wall seconds of those events: the evidence must cover most of the
        // probe's cost, not only its count of (possibly cheap) events.
        double measured_seconds = 0;
        double credited_seconds = 0;
        // Probe seconds per ledger class.
        std::array<double, classes> class_seconds{};
        double baseline_mesh = 0;
        bool baseline_pending = true;
        double debt = 0;
        double last_migration_seconds = 0;
        // Savings against the positional reference minus every migration and
        // planning cost of the period, charged once.
        double net_benefit = 0;
        int negative_windows = 0;
        std::uint64_t window_events = 0;
        std::uint64_t window_credited = 0;
        double window_measured_seconds = 0;
        double window_credited_seconds = 0;
        double window_saving = 0;
        std::uint64_t cooldown_until_event = 0;
        std::uint64_t event_counter = 0;
        // Reverts so far: each doubles the next cooldown.
        int reverts = 0;
        // Classes a measuring revert returned to positional ownership for
        // (bit per class; the positional stretch collects their references),
        // and the event from which re-adoption no longer waits for them.
        unsigned measure_mask = 0;
        // Aging of the current segmented plan: per class, the mean ledger
        // seconds of its first events after a migration, and the excess of
        // later same-class events over it (re-plans when it has paid for a
        // migration).
        std::array<double, classes> age_base_sum{};
        std::array<std::uint64_t, classes> age_base_count{};
        double age_debt = 0;
        // Consecutive events a non-safety segmented-aging replan was deferred
        // while waiting for a canonical mesh.
        std::uint64_t age_defer_events = 0;
        std::uint64_t measure_deadline_event = 0;
        // Planning seconds of a proposal awaiting its migration.
        double pending_planning_seconds = 0;
    } individualSegmentDecision;
    // Cleared (collectively) if a built rebuild ever contradicts the bound;
    // no rebuild is skipped after that.
    bool individualActiveHilbertBoundTrusted = true;
#endif // RICH_MPI
    IndividualWakeFastCache IndividualWakeCache;
};

//! \brief The simulation's IndividualStep (a step of its physics list), or null when it has none
IndividualStep *FindIndividualStep(Simulation &sim);

const IndividualStep *FindIndividualStep(const Simulation &sim);

// Driver conveniences on a simulation that may hold an IndividualStep (global behaviour when it holds none)

//! \brief Wraps the simulation's current physics steps in one IndividualStep, which becomes its only step
std::shared_ptr<IndividualStep> EnableIndividualTimeSteps(Simulation &sim,
                                                          IndividualTimeStepOptions options = IndividualTimeStepOptions());

IndividualTimeStepScheduler *GetIndividualTimeStepScheduler(Simulation &sim);

const IndividualTimeStepScheduler *GetIndividualTimeStepScheduler(const Simulation &sim);

TimeIntegrationMode GetTimeIntegrationMode(const Simulation &sim);

//! \brief Collective. The committed generator position of every owned cell, in the order of getCells()
std::vector<Vector3D> CommittedGeneratorPoints(const Simulation &sim);

//! \brief Collective
bool IndividualStateSynchronized(const Simulation &sim);

//! \brief Collective
bool StateSynchronized(const Simulation &sim);

//! \brief Collective. Advances individual events until StateSynchronized(sim) is true
void SynchronizeIndividualState(Simulation &sim);

void RequestSynchronizedIndividualEvent(Simulation &sim);

//! \brief 1-line drop-in adaptive Global/ITS mode: wraps physics steps in IndividualStep (starting Global) if needed
std::shared_ptr<IndividualStep> SetAdaptiveIntegrationMode(
    Simulation &sim, bool enabled,
    IndividualTimeStepOptions options = IndividualTimeStepOptions());

bool AdaptiveIntegrationModeEnabled(const Simulation &sim);

bool ApplySynchronizedIndividualAMR(Simulation &sim, IndividualStep::IndividualAMRCallback callback);

void RequestIndividualAMR(Simulation &sim, IndividualStep::IndividualAMRCallback callback);

void SetIndividualAMR(Simulation &sim, IndividualStep::IndividualAMRCallback callback);

void SetIndividualPostPhysics(Simulation &sim, IndividualStep::IndividualPostPhysicsCallback callback);

void NotifyDomainChanged(Simulation &sim);

#endif // INDIVIDUAL_STEP_HPP
