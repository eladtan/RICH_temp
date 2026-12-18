#ifndef INDIVIDUAL_TIME_STEP_HPP
#define INDIVIDUAL_TIME_STEP_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <unordered_map>
#include <vector>

#include "3D/elementary/Vector3D.hpp"
#include "newtonian/three_dimensional/simulation/StepDiagnostics.hpp"
#ifdef RICH_MPI
#include <mpi_utils/serialize/Serializer.hpp>
#endif

class ComputationalCell3D;
class Tessellation3D;

enum class TimeIntegrationMode
{
    Global,
    Individual
};

enum class IndividualMeshBuildPolicy
{
    FullReference,
    AutoPartial
};

struct IndividualTimeStepOptions
{
    // A non-positive value derives the quantum from the initial global step.
    double time_quantum = 0;
    std::uint8_t initial_bin = 30;
    std::uint8_t maximum_bin = 40;
    std::uint8_t maximum_neighbor_bin_difference = 1;
    // Period between global all-source wake checks, measured in widths of the
    // smallest currently occupied time bin.
    std::uint64_t full_source_sweep_interval_minimum_steps = 128;
    IndividualMeshBuildPolicy mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    double partial_build_fraction = 0.95;
    bool verify_partial_build = false;
    // Keep every owned cell on one adaptively selected shared bin.
    bool force_synchronized = false;
    // Fraction in [0, 1] of the last global step's uncapped CFL/source limit
    // used to anchor bin initial_bin when entering individual mode (0 = anchor
    // at the global step itself).
    double bin_anchor_margin = 0.85;
    // Radiation subcycling and retry policy (copied into IndividualStepContext).
    double radiation_anchor_band = 0.125;
    bool radiation_entry_probe = true;
    bool radiation_retry_limits_bins = false;
    // Individual-mode automatic load rebalancing policy.
    bool auto_rebalance = false;
    bool rebalance_before_first_event = false;
    double rebalance_threshold = 1.25;
    double rebalance_amr_threshold = 1.5;
    std::size_t rebalance_cooldown_events = 8;
    double rebalance_amortization_factor = 2.0;
    // Active-Hilbert segmented ownership policy.
    bool active_hilbert_cache = true;
    bool active_hilbert_require = false;
    bool active_hilbert_bound_check = false;
    double active_hilbert_threshold = 1.25;
    double active_hilbert_max_owned_skew = 2.0;
    int active_hilbert_segments_per_rank = 4;
    bool active_hilbert_segment_bins = true;
    bool active_hilbert_segment_revert = true;
    double active_hilbert_segment_work = 1.0;
    std::size_t active_hilbert_reference_age = 64;
    // Adaptive global/individual controller tuning parameters.
    std::size_t adaptive_dwell_min_steps = 64;
    std::size_t adaptive_minimum_samples = 6;
    std::size_t adaptive_ramp_individual_events = 12;
    std::size_t adaptive_ramp_global_steps = 2;
    std::size_t adaptive_gate_interval_steps = 16;
    std::size_t adaptive_dwell_backoff_cap = 16;
    double adaptive_probe_fraction = 0.1;
    double adaptive_margin = 1.15;
    double adaptive_gain_minimum = 1.5;
    double adaptive_dwell_wall_max_seconds = 1800.0;
    bool adaptive_stay_individual = false;
    bool adaptive_stale_recheck = true;
};

struct CellTimeState
#ifdef RICH_MPI
    : public Serializable
#endif
{
    std::size_t cell_id = 0;
    std::uint64_t begin_tick = 0;
    std::uint64_t end_tick = 0;
    std::uint64_t last_primitive_tick = 0;
    std::uint8_t time_bin = 0;
    std::uint8_t pending_neighbor_bin =
        std::numeric_limits<std::uint8_t>::max();
    Vector3D point_velocity;
    Vector3D cached_acceleration;
    bool gravity_half_kick_pending = false;
    // Conserved-change wake requested at commitEvent and applied by
    // finalizeChangeWakes at the end of the same event.  Both fields are
    // clear between events; they migrate with the state because AMR and the
    // load balance run in between.
    std::uint8_t change_wake_pending = 0;
    double change_wake_ratio = 0;
    // Gray radiation accuracy limit (seconds of code time, 0 = none) that the
    // cell's current interval exceeds by less than 2x: the radiation step
    // subcycles to it at the interval's end.
    double radiation_accuracy_limit = 0;

#ifdef RICH_MPI
    std::size_t dump(Serializer* serializer) const override;
    std::size_t load(const Serializer* serializer,
                     std::size_t byte_offset) override;
#endif
};

struct IndividualAMRChangeSet
{
    struct MergeTarget
    {
        std::size_t removed_cell_id = 0;
        std::size_t recipient_cell_id = 0;
        int source_rank = 0;
    };

    // Each entry is (new child stable ID, parent stable ID).
    std::vector<std::pair<std::size_t, std::size_t>> child_parent_ids;
    std::vector<std::size_t> removed_cell_ids;
    // Actual conservative-remap recipients for each removed cell.
    std::vector<MergeTarget> merge_targets;
    // Rebuild work performed while producing this change set.
    MeshBuildTiming mesh_build_timing;

    // Face neighbours of every owned cell on the mesh the AMR pass rebuilt, by stable ID with the owning rank, in the
    // new canonical order.  They replace the partial-build adjacency cache, whose records the pass made obsolete,
    // survivors included.  Filled only when every rank passed the capture checks; AMR3D::GetLastChangeSet does not
    // keep them.
    struct AdjacencyEntry
    {
        std::size_t cell_id = 0;
        std::vector<std::size_t> neighbor_ids;
        std::vector<int> neighbor_owners;
    };
    std::vector<AdjacencyEntry> adjacency;

    bool empty() const
    {
        return child_parent_ids.empty() && removed_cell_ids.empty() &&
            merge_targets.empty();
    }
};

struct RadiationRepairAccounting
{
    std::uint64_t repaired_cells = 0;
    std::uint64_t repaired_groups = 0;
    double cumulative_injected_energy = 0;
    double maximum_relative_deficit = 0;
    std::uint64_t representative_cell_id =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t representative_group =
        std::numeric_limits<std::uint64_t>::max();
    int representative_rank = -1;
    double representative_original_extent = 0;
    double representative_floor_extent = 0;
    double representative_injected_extent = 0;
    double maximum_global_radiation_energy = 0;
    double next_warning_fraction = 1e-4;
    std::uint64_t residual_correction_limited_groups = 0;
    double residual_correction_signed_energy_bias = 0;
    double residual_correction_absolute_energy_bias = 0;
    std::vector<double> residual_correction_signed_bias_by_group;
    std::vector<double> residual_correction_absolute_bias_by_group;
    double residual_correction_minimum_scale = 1;
    std::uint64_t positivity_rescue_events = 0;
    std::uint64_t positivity_rescue_blocks = 0;
    std::uint64_t positivity_rescue_additional_iterations = 0;
    std::uint64_t residual_positive_floor_events = 0;
    std::uint64_t residual_positive_floor_cells = 0;
    std::uint64_t residual_positive_floor_groups = 0;
    double residual_positive_floor_cumulative_injected_energy = 0;
    double residual_positive_floor_maximum_cell_injection_ratio = 0;
    double residual_positive_floor_maximum_global_injection_ratio = 0;
    double residual_positive_floor_maximum_post_true_residual_error = 0;
    // First accepted radiation solve observed by this accounting epoch.
    double residual_positive_floor_initial_global_radiation_energy = 0;
};

// Advance the persistent 1e-4, 2e-4, 4e-4, ... warning schedule after an
// accepted transaction. Returns true exactly when this event crosses one or
// more thresholds.
bool AdvanceRadiationRepairWarning(
    RadiationRepairAccounting& accounting, double injection_fraction);

// Persistent accounting for the intentionally omitted passive-side transfer
// in frozen-Dirichlet individual radiation solves. Candidate code may update
// this record only after every collective acceptance check has passed; the
// rejection counters are the sole exception and describe rolled-back work.
struct IndividualRadiationDefectAccounting
{
    long double cumulative_signed_extent = 0;
    long double cumulative_absolute_extent = 0;
    double initial_positive_global_extent = 0;
    double last_normalization_scale = 0;
    double maximum_event_absolute_fraction = 0;
    double maximum_local_fraction = 0;
    double maximum_local_tolerance_ratio = 0;
    std::uint64_t accepted_dirichlet_candidates = 0;
    std::uint64_t defect_rejections = 0;
    std::uint64_t defect_retry_substeps = 0;

    // Versioned policy snapshot. Restart retains the limits under which the
    // cumulative history was accepted.
    std::uint64_t config_version = 3;
    double local_withdrawal_limit = 1e-2;
    double local_absolute_limit = 1e-9;
    double event_absolute_target = 1e-6;
    double cumulative_signed_limit = 1e-4;
    double cumulative_absolute_limit = 1e-3;

    // Persist retry/cooldown state even though normal checkpoints are emitted
    // only at accepted event boundaries.
    std::uint64_t cooldown_accepted_candidates = 0;
    std::uint64_t cooldown_required_candidates = 8;
    double cooldown_fraction_ceiling = 1;
    bool history_complete = true;
};

struct IndividualStepContext
{
    std::uint64_t previous_event_tick = 0;
    std::uint64_t event_tick = 0;
    double time_origin = 0;
    double previous_event_time = 0;
    double event_time = 0;
    double time_quantum = 0;
    // Interval of the anchor bin (initial_bin) on this timeline.
    double anchor_time_step = 0;
    IndividualMeshBuildPolicy mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    double partial_build_fraction = 0.95;
    bool verify_partial_build = false;
    double radiation_anchor_band = 0.5;
    bool radiation_entry_probe = false;
    bool radiation_retry_limits_bins = true;
    std::vector<std::size_t> active_indices;
    std::vector<unsigned char> active_mask;
    // Actual interval applied by this event; it may be a short aligned
    // catch-up interval after a wake.
    std::vector<double> cell_time_steps;
    // Retained physical timestep bin; the actual event interval may be a
    // shorter aligned catch-up after a wake.
    std::vector<std::uint8_t> cell_time_bins;
    // Last completed hydro activation; scheduler begin_tick has the same value.
    // A face was last integrated when either endpoint last became active.
    std::vector<std::uint64_t> primitive_ticks;
    // Per canonical cell, CellTimeState::radiation_accuracy_limit: read by the
    // radiation step for its active cells and replaced for them (committed
    // back like the point velocities).
    mutable std::vector<double> radiation_accuracy_limits;
    mutable std::vector<Vector3D> point_velocities;
    mutable std::vector<Vector3D> cached_accelerations;
    mutable std::vector<unsigned char> gravity_half_kick_pending;
    // Canonical source arrays stay global even when this context is remapped
    // onto a partial mesh. Gravity providers may walk only the local targets.
    mutable std::vector<Vector3D> gravity_source_points;
    mutable std::vector<double> gravity_source_masses;
    mutable std::vector<std::uint64_t> gravity_source_ids;
    // Committed generator positions of every canonical cell at this event,
    // set by Simulation just before the individual AMR callback (empty
    // elsewhere).  AMR builds its mesh from these; gravity_source_points are
    // the cell centroids and must never serve as generators.
    std::vector<Vector3D> generator_points;
    // Shared scheduler-owned accounting. Candidate code updates it only after
    // every transactional radiation check has passed.
    RadiationRepairAccounting* radiation_repair_accounting = nullptr;
    IndividualRadiationDefectAccounting* radiation_defect_accounting = nullptr;

    bool isActive(std::size_t index) const;
    double cellTimeStep(std::size_t index) const;
    double nominalCellTimeStep(std::size_t index) const;
    double faceTimeStep(std::size_t left, std::size_t right) const;
    double hydroFaceTimeStep(std::size_t left, std::size_t right) const;
};

// Bit i is set when at least one active cell belongs to scheduler bin i.
// The scheduler limits bins to [0, 62], leaving the result portable in a
// uint64_t and suitable as a recurring-event cache key.
std::uint64_t IndividualActiveTimeBinMask(
    IndividualStepContext const& context,
    std::vector<CellTimeState> const& states);

class IndividualTimeStepScheduler;

// Record and consume exact partial-mesh fallback counts for an individual
// event (stored out-of-line by defect-accounting pointer; 0 B struct growth).
void NoteIndividualPartialMeshFallback(IndividualStepContext const& context);
std::uint64_t ConsumeIndividualPartialMeshFallbacks(
    IndividualTimeStepScheduler const& scheduler);

class IndividualTimeStepScheduler
{
public:
    explicit IndividualTimeStepScheduler(IndividualTimeStepOptions options = IndividualTimeStepOptions());
    ~IndividualTimeStepScheduler(void);
    IndividualTimeStepScheduler(IndividualTimeStepScheduler const& other);
    IndividualTimeStepScheduler& operator=(IndividualTimeStepScheduler const& other);
    IndividualTimeStepScheduler(IndividualTimeStepScheduler&& other);
    IndividualTimeStepScheduler& operator=(IndividualTimeStepScheduler&& other);

    // anchor_time_step > 0 sets the bin grid (bin initial_bin lasts
    // anchor_time_step) instead of initial_time_step; every cell's first
    // interval is then the coarsest bin not longer than initial_time_step.
    void initialize(const std::vector<ComputationalCell3D> &cells,
                    double current_time,
                    double initial_time_step,
                    double anchor_time_step = 0);

    bool initialized(void) const { return initialized_; }
    const IndividualTimeStepOptions &options(void) const { return options_; }
    // Copy non-structural runtime policy fields (radiation, rebalancing,
    // Active-Hilbert, adaptive tuning, anchor margin) without altering
    // checkpoint-restored structural fields (quantum, bins, mesh policy).
    void applyRuntimePolicyOptions(IndividualTimeStepOptions const& policy)
    {
        options_.bin_anchor_margin = policy.bin_anchor_margin;
        options_.radiation_anchor_band = policy.radiation_anchor_band;
        options_.radiation_entry_probe = policy.radiation_entry_probe;
        options_.radiation_retry_limits_bins = policy.radiation_retry_limits_bins;
        options_.auto_rebalance = policy.auto_rebalance;
        options_.rebalance_before_first_event = policy.rebalance_before_first_event;
        options_.rebalance_threshold = policy.rebalance_threshold;
        options_.rebalance_amr_threshold = policy.rebalance_amr_threshold;
        options_.rebalance_cooldown_events = policy.rebalance_cooldown_events;
        options_.rebalance_amortization_factor = policy.rebalance_amortization_factor;
        options_.active_hilbert_cache = policy.active_hilbert_cache;
        options_.active_hilbert_require = policy.active_hilbert_require;
        options_.active_hilbert_bound_check = policy.active_hilbert_bound_check;
        options_.active_hilbert_threshold = policy.active_hilbert_threshold;
        options_.active_hilbert_max_owned_skew = policy.active_hilbert_max_owned_skew;
        options_.active_hilbert_segments_per_rank = policy.active_hilbert_segments_per_rank;
        options_.active_hilbert_segment_bins = policy.active_hilbert_segment_bins;
        options_.active_hilbert_segment_revert = policy.active_hilbert_segment_revert;
        options_.active_hilbert_segment_work = policy.active_hilbert_segment_work;
        options_.active_hilbert_reference_age = policy.active_hilbert_reference_age;
        options_.adaptive_dwell_min_steps = policy.adaptive_dwell_min_steps;
        options_.adaptive_minimum_samples = policy.adaptive_minimum_samples;
        options_.adaptive_ramp_individual_events = policy.adaptive_ramp_individual_events;
        options_.adaptive_ramp_global_steps = policy.adaptive_ramp_global_steps;
        options_.adaptive_gate_interval_steps = policy.adaptive_gate_interval_steps;
        options_.adaptive_dwell_backoff_cap = policy.adaptive_dwell_backoff_cap;
        options_.adaptive_probe_fraction = policy.adaptive_probe_fraction;
        options_.adaptive_margin = policy.adaptive_margin;
        options_.adaptive_gain_minimum = policy.adaptive_gain_minimum;
        options_.adaptive_dwell_wall_max_seconds = policy.adaptive_dwell_wall_max_seconds;
        options_.adaptive_stay_individual = policy.adaptive_stay_individual;
        options_.adaptive_stale_recheck = policy.adaptive_stale_recheck;
    }
    double timeQuantum(void) const { return time_quantum_; }
    double timeOrigin(void) const { return time_origin_; }
    std::uint64_t currentTick(void) const { return current_tick_; }
    // Diagnostics that must agree with the scheduler exactly: its own
    // saturating quantization of a limit into a bin, and a bin's length.
    std::uint8_t binForTimeStep(double time_step) const
    {
        return quantizeTimeStep(time_step);
    }
    std::uint64_t binTicks(std::uint8_t bin) const { return ticksForBin(bin); }
    std::uint64_t lastFullSourceSweepTick(void) const
    {return last_full_source_sweep_tick_;}
    const std::vector<CellTimeState> &states(void) const { return states_; }

    // First-interval generator velocities of a freshly initialized timeline,
    // by stable cell ID (cells not listed keep zero).  Only before the first
    // event (tick 0).
    void setInitialPointVelocities(std::vector<std::pair<std::size_t, Vector3D> > const& velocities);
    std::vector<CellTimeState> &states(void) { return states_; }
    bool forceAllActiveLatched(void) const
    {
        return force_all_active_latched_;
    }
    void setForceAllActiveLatched(bool const value)
    {
        force_all_active_latched_ = force_all_active_latched_ || value;
    }
    RadiationRepairAccounting const& radiationRepairAccounting(void) const
    {
        return radiation_repair_accounting_;
    }
    RadiationRepairAccounting& radiationRepairAccounting(void)
    {
        return radiation_repair_accounting_;
    }
    IndividualRadiationDefectAccounting const&
    radiationDefectAccounting(void) const
    {
        return radiation_defect_accounting_;
    }
    IndividualRadiationDefectAccounting& radiationDefectAccounting(void)
    {
        return radiation_defect_accounting_;
    }

    IndividualStepContext prepareEvent(const std::vector<ComputationalCell3D> &cells) const;

    /** Prepare a collective event selected outside this rank.
     *
     * `event_tick` may precede this rank's next local cell end tick.  In that
     * case the returned context has no active cells, but still advances the
     * rank's event clock so every MPI rank enters the same physics
     * collectives.
     */
    IndividualStepContext prepareEvent(
        const std::vector<ComputationalCell3D> &cells,
        std::uint64_t event_tick) const;

    /** Prepare a collective event, optionally activating every local cell.
     *
     * Forced activation is a transient context overlay: it does not modify
     * scheduler state.  A forced cell advances from its own `begin_tick` to
     * `event_tick`, which must lie strictly after that begin tick and no later
     * than its scheduled end tick.
     */
    IndividualStepContext prepareEvent(
        const std::vector<ComputationalCell3D> &cells,
        std::uint64_t event_tick,
        bool force_all_active) const;

    /** Commit physical timestep suggestions and optional passive wake intervals.
     *
     * Each signal wake entry is a duration measured from `context.event_tick`,
     * not an absolute or bin-aligned time. It can shorten `end_tick`, but it
     * does not replace the cell's physical `time_bin`.
     */
    void commitEvent(const IndividualStepContext &context,
                     const Tessellation3D &tess,
                     const std::vector<ComputationalCell3D> &cells,
                     const std::vector<double> &time_step_limits,
                     const std::vector<double> &signal_wake_deadlines =
                         std::vector<double>(),
                     const std::vector<double> &change_wake_ratios =
                         std::vector<double>());

    /** Conservatively snap passive signal-wake end ticks onto the binary grid.
     *
     * Called right after commitEvent (before AMR and finalizeChangeWakes).
     * When event_tick lies off a wake_bin grid (e.g. during a transient fine
     * b28 dip), commitEvent sets raw_end = event_tick + 2^w, preserving the
     * fine low bit of event_tick and cascading future odd half-tick wakes
     * across coarser bins.  Snapping raw_end down to the coarsest binary grid
     * tick in [event_tick + 2^(w-1), event_tick + 2^w] guarantees:
     *   - strict causality: snapped_end <= raw_end (never wakes late);
     *   - bounded earliness: snapped_end - event_tick >= 0.5 * 2^w (never
     *     collapses a long wake into a 1-tick wake);
     *   - bit-identity when event_tick is already aligned to 2^w;
     *   - for every w >= ctz(event_tick), lsb(snapped_end) >= max(2^(ctz+1), 2^(w-1)),
     *     preventing transient sub-grid wake cascades.
     */
    void alignSignalWakeEndTicks(
        const IndividualStepContext& context,
        const std::vector<double>& signal_wake_deadlines)
    {
        if(!initialized_ || options_.force_synchronized ||
           context.event_tick == 0 || signal_wake_deadlines.empty() ||
           signal_wake_deadlines.size() != states_.size())
            return;
        std::uint64_t const max_aligned_ticks =
            context.event_tick & (~context.event_tick + std::uint64_t(1));
        if(max_aligned_ticks >= ticksForBin(options_.maximum_bin))
            return;
        for(std::size_t index = 0; index < states_.size(); ++index)
        {
            if(context.isActive(index))
                continue;
            double const wake_interval = signal_wake_deadlines[index];
            if(std::isinf(wake_interval) && wake_interval > 0)
                continue;
            std::uint8_t const wake_bin = quantizeTimeStep(wake_interval);
            if(wake_bin == 0)
                continue;
            std::uint64_t const wake_ticks = ticksForBin(wake_bin);
            std::uint64_t const rem = context.event_tick & (wake_ticks - std::uint64_t(1));
            if(rem == 0)
                continue;
            std::uint64_t const current_end = states_[index].end_tick;
            if(current_end <= context.event_tick)
                continue;
            std::uint64_t const remaining_ticks = current_end - context.event_tick;
            std::uint64_t const half_ticks = wake_ticks >> 1;
            std::uint64_t const snapped_ticks = rem <= half_ticks
                ? (wake_ticks - rem)
                : (wake_ticks - (rem - half_ticks));
            if(snapped_ticks < remaining_ticks)
            {
                std::uint64_t const old_end = current_end;
                states_[index].end_tick = context.event_tick + snapped_ticks;
                NoteScheduleChange(states_[index].time_bin, old_end, states_[index]);
            }
        }
    }

    /** Shift a freshly initialized timeline (current_tick_ == 0) forward by
     *  one collective initial interval (`shift_ticks = 2^start_bin`) while
     *  preserving the exact physical start time (`time_origin_ + current_tick_ * dt_q`).
     *  This places Event 1's end tick on an even `2^(start_bin + 1)` boundary
     *  so cells whose physical limit already allows `start_bin + 1` promote
     *  immediately at Event 1 (`2 -> 4 -> 8 -> 16`) instead of executing a
     *  redundant second all-active step solely to cross odd tick `1 -> 2`.
     */
    void alignFreshTimelineToDoublingPhase(std::uint64_t const shift_ticks)
    {
        if(!initialized_ || current_tick_ != 0 || options_.force_synchronized)
            return;
        if(options_.initial_bin >= options_.maximum_bin)
            return;
        if(shift_ticks == 0 || shift_ticks > std::numeric_limits<std::uint64_t>::max() / 2)
            return;
        if(shift_ticks >= ticksForBin(options_.maximum_bin))
            return;
        if((shift_ticks & (shift_ticks - std::uint64_t(1))) != 0)
            return;
        time_origin_ -= time_quantum_ * static_cast<double>(shift_ticks);
        current_tick_ = shift_ticks;
        last_full_source_sweep_tick_ = shift_ticks;
        for(CellTimeState& state : states_)
        {
            state.begin_tick = shift_ticks;
            state.last_primitive_tick = shift_ticks;
            state.end_tick = shift_ticks + shift_ticks;
        }
        RebuildScheduleCounts();
    }

    /** Seed per-cell equilibrium bins on a freshly initialized synchronized
     *  timeline (`current_tick_ == 0`, every cell opening at `current_tick_`),
     *  bypassing the multi-FULL startup doubling climb (`b30 -> b31 -> ...`).
     *  Collective under MPI (refreshes minimum occupied bin and spread cap).
     */
    void seedSynchronizedBins(std::vector<std::uint8_t> const& target_bins)
    {
        if(!initialized_)
            throw std::logic_error(
                "Cannot seed bins for an uninitialized individual timestep scheduler");
        if(options_.force_synchronized)
            throw std::logic_error(
                "Cannot seed heterogeneous bins when force_synchronized is enabled");
        if(current_tick_ != 0)
            throw std::logic_error(
                "Synchronized bin seeding requires a fresh timeline at tick zero");
        if(target_bins.size() != states_.size())
            throw std::logic_error(
                "Synchronized bin seeding target count differs from owned cell count");
        for(CellTimeState const& state : states_)
            if(state.begin_tick != current_tick_ ||
               state.last_primitive_tick != current_tick_)
                throw std::logic_error(
                    "Synchronized bin seeding requires every interval to open at the current tick");
        std::uint8_t const no_pending = std::numeric_limits<std::uint8_t>::max();
        for(std::size_t i = 0; i < states_.size(); ++i)
        {
            std::uint8_t const bin = std::min(target_bins[i], options_.maximum_bin);
            std::uint64_t const span = ticksForBin(bin);
            if(span > std::numeric_limits<std::uint64_t>::max() - current_tick_)
                throw std::overflow_error("Individual timestep timeline overflow during bin seeding");
            states_[i].time_bin = bin;
            states_[i].pending_neighbor_bin = no_pending;
            states_[i].end_tick = current_tick_ + span;
        }
        RebuildScheduleCounts();
        refreshMinimumOccupiedBin();
        applyBinSpreadCap(current_tick_, false);
    }

    struct ChangeWakeFinalization
    {
        // Next scheduled event over all ranks, which the wakes leave unchanged.
        std::uint64_t next_tick_before = 0;
        std::uint64_t next_tick_after = 0;
        // Rank-local unless collect_statistics was set.
        std::uint64_t applied = 0;
        std::uint64_t shortened = 0;
        // Of applied, passive AMR merge recipients.  Their change is never
        // sampled: the AMR pass resets the hydro accumulators.
        std::uint64_t merge_wakes = 0;
        double largest_ratio = 0;
        // Bin lowerings since the last finalization, per cause (0 passive
        // limit at commit, 1 neighbour closure, 2 AMR merge, 3 bin-spread
        // cap): lowered cells, cells already past the new bin's allowance,
        // and the largest (event - begin) / new allowance at lowering.
        // Rank-local unless collect_statistics was set.
        std::uint64_t lowered[4] = {0, 0, 0, 0};
        std::uint64_t lowered_overdue[4] = {0, 0, 0, 0};
        double lowered_worst_ratio[4] = {0, 0, 0, 0};
    };
    // RICH_INDIVIDUAL_MAX_BIN_SPREAD (default 2, -1 off).  Collective on first use.
    static int maximumBinSpread(void);
    // True when RICH_INDIVIDUAL_MAX_BIN_SPREAD was explicitly set in the
    // environment, locking the bin-spread cap verbatim.  Collective on first use.
    static bool maximumBinSpreadOverridden(void);
    // Effective bin-spread cap for this scheduler instance: env override if
    // explicitly set, else this instance's runtime cap (default 2).
    int effectiveMaximumBinSpread(void) const;
    // Set an instance-level runtime bin-spread cap (stored out-of-line, 0 B
    // struct growth).  Ignored when RICH_INDIVIDUAL_MAX_BIN_SPREAD is set.
    void setRuntimeMaximumBinSpread(int spread);
    // Apply the effective bin-spread cap at current_tick_ (collective when
    // refresh_minimum is true).
    void applyCurrentBinSpreadCap(bool refresh_minimum = true);
    // Global overrun cell count and worst interval/allowance ratio from the
    // most recent commitEvent() call (MPI-agreed).
    void lastCommitBinOverrunStats(std::uint64_t& overrun_cells,
                                   double& worst_ratio) const;
    /** Collective.  Ends every cell with a pending conserved-change wake (or
     * a passive AMR merge recipient) at the next scheduled event, the minimum
     * end tick over all cells and ranks, after every other endpoint of the
     * event has been set.  The deadline is an existing event, so the wakes
     * never create one and never depend on the spacing of past events.
     * Clears the requests.  collect_statistics adds the reductions for the
     * applied/shortened/largest_ratio totals. */
    ChangeWakeFinalization finalizeChangeWakes(bool collect_statistics = false);

    /** Shorten any interval crossing a terminal output tick.
     *
     * This is a one-event synchronization operation.  The resulting final
     * interval may be shorter than the cell's power-of-two bin, just like an
     * inactive-cell wake-up, and its exact duration is carried by the event
     * context.
     */
    std::size_t clampToTerminalTick(std::uint64_t terminal_tick);

    double nextEventTimeStep(void) const;
    std::uint64_t nextEventTick(void) const;
    void resetTimeOrigin(double current_time);
    void rebuildIndex(const std::vector<ComputationalCell3D> &cells);

    // Collective under MPI (rebuilds the finest occupied bin): every rank
    // calls it, including ranks with no cells.
    void restore(const std::vector<ComputationalCell3D>& cells,
                 double time_origin,
                 double time_quantum,
                 std::uint64_t current_tick,
                 std::vector<CellTimeState> states,
                 RadiationRepairAccounting repair_accounting =
                     RadiationRepairAccounting(),
                 IndividualRadiationDefectAccounting defect_accounting =
                     IndividualRadiationDefectAccounting(),
                 bool force_all_active_latched = false,
                 std::uint64_t last_full_source_sweep_tick = 0);

    void recordFullSourceSweep(std::uint64_t event_tick);

    void applyAMRChangeSet(const std::vector<ComputationalCell3D>& cells,
                           const IndividualAMRChangeSet& changes,
                           const Tessellation3D* tess = nullptr);

    void enforceNeighborBinClosure(
        const Tessellation3D& tess,
        const std::vector<ComputationalCell3D>& cells);

    // Clears cached mesh topology/ownership tables reused across neighbor-bin closures.
    void invalidateCachedClosureMesh(void);

    // Smallest bin any rank holds (collective value, see minimum_occupied_bin_).
    std::uint8_t minimumOccupiedBin(void) const
    {return minimum_occupied_bin_;}

    /** State for a cell created at a synchronized state: its interval opens
     * at the current tick and carries `bin`, it has no cached acceleration
     * and no committed point velocity.  The caller places it beside the cell
     * and rebuilds the index.
     */
    CellTimeState synchronizedCellState(std::size_t cell_id,
                                        std::uint8_t bin) const;

    /** At a synchronized state (every interval opens at the current tick),
     * shorten each cell to at most its entry of `maximum_bins`; with
     * force_synchronized every cell takes the collective minimum of its
     * current bin and its entry.  Refreshes the finest occupied bin.  Returns
     * the number of cells shortened.  Collective under MPI; throws if the state
     * is not synchronized.
     */
    std::size_t limitSynchronizedBins(
        const std::vector<std::uint8_t>& maximum_bins);

    // Every cell evaluates a fresh acceleration before its next half kick.
    void invalidateCachedAccelerations(void);

private:
    std::uint64_t ticksForBin(std::uint8_t bin) const;
    std::uint64_t nextAlignedTick(std::uint64_t event_tick,
                                  std::uint8_t bin) const;
    // End tick for a cell whose bin is being lowered to `bin` part way through
    // an interval that opened at `begin_tick`.  Aligning to the bin grid alone
    // is not enough: when the next aligned tick is the end the cell already
    // had, the bin is relabelled while the interval keeps its old, longer
    // length.  An interval must never outlast the allowance of the bin it
    // carries, so the allowance bounds it too, whenever that bound is still
    // ahead of this event.
    std::uint64_t binnedEndTick(std::uint64_t begin_tick,
                                std::uint64_t event_tick,
                                std::uint8_t bin) const;
    // Smallest bin any rank currently holds, refreshed collectively once per
    // committed event.  Ticks aligned to it already carry events, so a cell
    // that must end sooner than its own grid allows can be sent there without
    // creating a new event.
    std::uint8_t minimum_occupied_bin_ = 0;
    // RICH_INDIVIDUAL_MAX_BIN_SPREAD (collective when RefreshMinimum is true; no-op when off).
    void applyBinSpreadCap(std::uint64_t event_tick, bool RefreshMinimum = true);
    // Local finest occupied bin (matching refreshMinimumOccupiedBin without MPI reduction).
    unsigned int LocalMinimumOccupiedBin(void) const;
    // Passive merge recipients woken since the last finalizeChangeWakes.
    std::uint64_t merge_change_wakes_ = 0;
    // Bin-lowering diagnostics since the last finalizeChangeWakes (see ChangeWakeFinalization).
    std::uint64_t lowered_[4] = {0, 0, 0, 0};
    std::uint64_t lowered_overdue_[4] = {0, 0, 0, 0};
    double lowered_worst_ratio_[4] = {0, 0, 0, 0};
    void noteLowering(int cause, std::uint64_t begin_tick, std::uint64_t event_tick, std::uint8_t new_bin);
    // Collective: recompute minimum_occupied_bin_ from states_ on every rank.
    void refreshMinimumOccupiedBin(void);
    std::uint8_t quantizeTimeStep(double time_step) const;
    std::uint8_t chooseNextBin(const CellTimeState &state,
                               std::uint64_t event_tick,
                               double time_step_limit) const;
    void validateCells(const std::vector<ComputationalCell3D> &cells) const;
    void limitNeighborBins(const Tessellation3D &tess,
                           const std::vector<ComputationalCell3D> &cells,
                           std::uint64_t event_tick,
                           const std::vector<std::uint8_t>& propagation_bins,
                           bool full_closure);
    void CommitEventPostWakeFast(const Tessellation3D& Tess, const std::vector<ComputationalCell3D>& Cells,
                                 std::uint64_t EventTick, const std::vector<std::uint8_t>& PropagationBins);
#ifdef RICH_MPI
    struct CachedClosureMesh
    {
        bool Valid = false;
        Tessellation3D const* TessPtr = nullptr;
        Vector3D const* MeshPointsData = nullptr;
        std::uint64_t EventTick = 0;
        std::size_t StateCount = 0;
        std::size_t TargetCount = 0;
        std::size_t MeshSize = 0;
        std::size_t TotalFaces = 0;
        std::size_t LocalToGlobalSize = 0;
        std::size_t DuplicatedProcsSize = 0;
        int Rank = 0;
        int RankCount = 1;
        bool InvalidTarget = false;
        bool PeerExchangeSafe = false;
        std::vector<std::size_t> NeighborStart;
        std::vector<std::size_t> NeighborList;
        std::vector<std::size_t> ReverseStart;
        std::vector<std::size_t> ReverseList;
        std::vector<unsigned char> Required;
        std::vector<int> PointOwner;
        std::vector<std::size_t> MeshCanonical;
        std::vector<std::size_t> TargetCanonical;
        std::vector<int> DuplicatedProcs;
        std::vector<int> PeerIndexByRank;
        std::vector<std::vector<std::size_t> > DuplicatedCanonical;
        std::vector<std::vector<std::size_t> > GhostIndices;
        std::vector<std::size_t> MeshIds;
        std::vector<std::pair<std::size_t, std::size_t> > LocalMappings;
    };
    CachedClosureMesh ClosureMeshCache;
    bool ClosureMeshMatches(const Tessellation3D& Tess, std::uint64_t EventTick) const;
    static void SyncPeerBytes(CachedClosureMesh const& Mesh, const std::vector<std::uint8_t>& CanonicalBytes,
                              std::vector<std::uint8_t>& MeshBytes);
    static void SyncPeerBytePairs(CachedClosureMesh const& Mesh, const std::vector<std::uint8_t>& CanonicalBins,
                                  const std::vector<std::uint8_t>& CanonicalSources,
                                  std::vector<std::uint8_t>& MeshBins, std::vector<std::uint8_t>& MeshSources);
    bool EnsureCachedClosureMesh(const Tessellation3D& Tess, std::uint64_t EventTick,
                                 const std::vector<std::uint8_t>& CanonicalBins,
                                 const std::vector<std::uint8_t>* SourceBins,
                                 std::vector<std::uint8_t>& MeshBins,
                                 std::vector<std::uint8_t>* MeshSourceBins,
                                 bool AssumeCacheCold);
    void LimitNeighborBinsCommitFast(const Tessellation3D& Tess, const std::vector<ComputationalCell3D>& Cells,
                                     std::uint64_t EventTick, const std::vector<std::uint8_t>& PropagationBins,
                                     bool AssumeCacheCold = false,
                                     std::uint8_t* OutMinAppliedBin = nullptr);
    void LimitNeighborBinsSinglePassFast(const Tessellation3D& Tess, const std::vector<ComputationalCell3D>& Cells,
                                         std::uint64_t EventTick, const std::vector<std::uint8_t>& PropagationBins,
                                         bool AssumeCacheCold = false,
                                         std::uint8_t* OutMinAppliedBin = nullptr);
#endif

    // Tracked scheduler occupancy counts.  Every scheduler writer of a state's bin, end tick or change-wake flag
    // updates them; external reorders (migration, domain growth, restore) end in rebuildIndex, which rebuilds them.
    // Owned states per time bin.
    std::array<std::uint64_t, 256> BinOccupancy{};
    // Owned states per end tick; the first key is the local next event.
    std::map<std::uint64_t, std::uint64_t> EndTickOccupancy;
    // Indices of states with a pending conserved-change wake, in the order they were set.
    std::vector<std::size_t> ChangeWakeIndices;
    void RebuildScheduleCounts(void);
    // One state's bin or end tick changed from (OldBin, OldEnd) to its current values.
    void NoteScheduleChange(std::uint8_t OldBin, std::uint64_t OldEnd, CellTimeState const& State);

    IndividualTimeStepOptions options_;
    bool initialized_ = false;
    double time_quantum_ = 0;
    double time_origin_ = 0;
    std::uint64_t current_tick_ = 0;
    std::uint64_t last_full_source_sweep_tick_ = 0;
    bool force_all_active_latched_ = false;
    bool needs_full_neighbor_closure_ = true;
    std::vector<CellTimeState> states_;
    std::unordered_map<std::size_t, std::size_t> id_to_index_;
    mutable RadiationRepairAccounting radiation_repair_accounting_;
    mutable IndividualRadiationDefectAccounting radiation_defect_accounting_;
};

#endif // INDIVIDUAL_TIME_STEP_HPP
