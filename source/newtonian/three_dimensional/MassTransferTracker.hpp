/*! \file MassTransferTracker.hpp
 *  \brief Committed moving-face mass-transfer tracking, Genel et al. (2013)
 *         Monte Carlo mass-sampling tracers, transactional retry staging,
 *         sparse conservative transfer-matrix ledger with transposed
 *         back-propagation, AMR split/merge & density-floor hooks, and
 *         deterministic binary checkpoints.
 */

#ifndef MASS_TRANSFER_TRACKER_HPP
#define MASS_TRANSFER_TRACKER_HPP 1

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "3D/elementary/Vector3D.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "computational_cell.hpp"
#include "conserved_3d.hpp"
#include "utils/mpi_utils/serialize/Serializer.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

//! \brief Mutually exclusive fate partition classes (alphabetical, matching PassiveFateTracers).
enum class MassFateClass : std::uint8_t
{
	Cap = 0, //!< fate_cap (companion capture)
	Esc = 1, //!< fate_esc (sustained escape)
	Inj = 2, //!< fate_inj (later injection)
	Int = 3, //!< fate_int (initial stellar interior)
	Ret = 4, //!< fate_ret (returning to star)
	Unk = 5, //!< fate_unk (unknown / unresolved / density floor)
	Count = 6
};

//! \brief Return canonical tracer name for a MassFateClass.
char const* MassFateClassName(MassFateClass fate_class) noexcept;

//! \brief Map canonical tracer name ("fate_cap", ..., "fate_unk") to MassFateClass.
MassFateClass MassFateClassFromName(std::string const& name) noexcept;

//! \brief Lifecycle state of a Monte Carlo mass-sampling tracer.
enum class MassTracerStatus : std::uint8_t
{
	Active = 0,
	ExitedBoundary = 1
};

//! \brief Category of a recorded conservative mass transfer entry.
enum class MassTransferKind : std::uint8_t
{
	InteriorFace = 0,
	BoundaryOutflow = 1,
	BoundaryInflow = 2,
	AMRSplit = 3,
	AMRMerge = 4,
	DensityFloor = 5
};

//! \brief Category of a committed sparse mass-transfer step.
enum class MassTransferStepKind : std::uint8_t
{
	Hydro = 0,
	AMRSplit = 1,
	AMRMerge = 2,
	DensityFloor = 3
};

/*! \brief Probabilistic Lagrangian mass-sampling tracer (Genel et al. 2013, arXiv:1305.2195).
 *
 *  Lives on the MPI rank that owns `host_cell_id`. Implements RICH's alignment-safe
 *  Serializable contract (`dump`/`load`) with fixed wire size so it can migrate
 *  across MPI ranks via `MPI_Exchange_all_to_all`.
 */
struct MassTracer
{
	static constexpr bool fixed_wire_size = true;

	std::uint64_t tracer_id = 0;
	std::uint64_t parent_cell_id = 0; //!< Fork-time origin cell ID (immutable after seeding)
	std::uint64_t host_cell_id = 0;   //!< Current host cell ID (or last cell prior to boundary exit)
	double mass = 0.0;                //!< Conserved Lagrangian tracer mass
	std::uint8_t fate_class = static_cast<std::uint8_t>(MassFateClass::Unk);
	std::uint8_t status = static_cast<std::uint8_t>(MassTracerStatus::Active);
	std::uint16_t exit_boundary_tag = 0xFFFFu;
	std::uint32_t hop_count = 0;
	double exit_time = 0.0;
	Vector3D exit_position = Vector3D(0.0, 0.0, 0.0);

	std::size_t dump(Serializer* serializer) const;
	std::size_t load(const Serializer* serializer, std::size_t byte_offset);
};

/*! \brief A single conservative mass transfer event recorded on the donor cell's rank
 *         (or on the interior cell's rank for boundary inflows and density-floor additions).
 */
struct MassTransferEntry
{
	static constexpr bool fixed_wire_size = true;

	std::uint64_t donor_cell_id = 0;
	std::uint64_t receiver_cell_id = 0;
	double mass = 0.0;
	int donor_owner_rank = -1;
	int receiver_owner_rank = -1;
	std::uint8_t kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
	std::uint16_t boundary_tag = 0xFFFFu;
	Vector3D face_centroid = Vector3D(0.0, 0.0, 0.0);

	std::size_t dump(Serializer* serializer) const;
	std::size_t load(const Serializer* serializer, std::size_t byte_offset);
};

//! \brief Child descriptor for AMR cell refinement.
struct AMRSplitChild
{
	std::uint64_t child_cell_id = 0;
	double child_mass = 0.0;
	int child_owner_rank = -1; //!< -1 means same rank as parent
};

//! \brief Parent-to-children mass redistribution event for AMR cell refinement.
struct AMRSplitEvent
{
	std::uint64_t parent_cell_id = 0;
	double parent_mass = 0.0; //!< If <= 0, inferred from sum of child masses
	std::vector<AMRSplitChild> children;
};

//! \brief Receiving neighbor descriptor for AMR cell removal / merge.
struct AMRMergeNeighbor
{
	std::uint64_t neighbor_cell_id = 0;
	double received_mass = 0.0;
	int neighbor_owner_rank = -1; //!< -1 means same rank as removed cell; MPI-aware
};

//! \brief Removed-cell-to-neighbors mass redistribution event for AMR cell merging/removal.
struct AMRMergeEvent
{
	std::uint64_t removed_cell_id = 0;
	double removed_mass = 0.0; //!< If <= 0, inferred from sum of received_mass
	std::vector<AMRMergeNeighbor> neighbors;
};

//! \brief Density-floor mass addition event (credited strictly to MassFateClass::Unk).
struct DensityFloorEvent
{
	std::uint64_t cell_id = 0;
	double pre_mass = 0.0;
	double added_mass = 0.0;
	bool spawn_unknown_tracers = false;
};

//! \brief Committed sparse conservative mass-transfer operator for one substep.
struct CommittedStepMatrix
{
	std::uint64_t step_id = 0;
	std::uint64_t substep_index = 0;
	std::uint8_t kind = static_cast<std::uint8_t>(MassTransferStepKind::Hydro);
	double time = 0.0;
	double dt = 0.0;
	double stage_weight = 1.0;
	std::vector<std::pair<std::uint64_t, double>> pre_cell_masses;
	std::vector<std::pair<std::uint64_t, double>> post_cell_masses;
	std::vector<MassTransferEntry> transfers;
};

//! \brief Committed cumulative diagnostics (checkpoint-serialized; invariant under rollbacks).
struct MassTransferStats
{
	std::uint64_t committed_transactions = 0;
	std::uint64_t committed_hydro_substeps = 0;
	std::uint64_t committed_amr_splits = 0;
	std::uint64_t committed_amr_merges = 0;
	std::uint64_t committed_floor_events = 0;
	std::uint64_t local_face_hops = 0;
	std::uint64_t mpi_migrated_tracers = 0;
	std::uint64_t boundary_exit_tracer_count = 0;
	std::uint64_t capped_donor_events = 0;
	double total_interior_mass_transferred = 0.0;
	double total_boundary_outflow_mass = 0.0;
	double total_boundary_inflow_mass = 0.0;
	double total_floor_mass_added = 0.0;
	double boundary_exit_tracer_mass = 0.0;
};

//! \brief Globally reduced (across MPI ranks) total and class-resolved mass budget.
struct MassBudgetSummary
{
	static constexpr std::size_t kFateCount = static_cast<std::size_t>(MassFateClass::Count);

	std::uint64_t active_tracer_count = 0;
	std::uint64_t exited_tracer_count = 0;
	double active_tracer_mass = 0.0;
	double exited_tracer_mass = 0.0;
	double floor_mass_added = 0.0;
	double total_mass = 0.0;
	std::array<double, kFateCount> active_class_mass{};
	std::array<double, kFateCount> exited_class_mass{};
	std::array<double, kFateCount> total_class_mass{};
};

//! \brief Quantitative Step 4.4 sub-cell mixing audit metrics comparing MC tracers to exact transposed matrices.
struct SubCellMixingMetrics
{
	double total_initial_mass = 0.0;
	double matrix_weighted_mean = 0.0;
	double mc_weighted_mean = 0.0;
	double mean_abs_diff = 0.0;
	double rms_cell_diff = 0.0;
	double expected_binomial_rms = 0.0;
	double mixing_variance = 0.0;     //!< sum_i M_i f_i (1 - f_i) / sum_i M_i
	double mixing_entropy_bits = 0.0; //!< -sum_i M_i [f_i log2 f_i + (1-f_i) log2(1-f_i)] / sum_i M_i
	double mixed_mass_fraction = 0.0; //!< fraction of initial mass with threshold < f_i < 1 - threshold
};

/*! \brief Core engine for committed moving-face mass-transfer tracking and Monte Carlo
 *         mass-sampling tracers in 3D RICH.
 *
 *  Features:
 *  - Zero overhead when disabled or unattached (`DefaultExtensiveUpdater` defaults to `nullptr`).
 *  - Donor-owned recording of interior face fluxes (deduplicating MPI cross-rank faces and
 *    periodic twin faces cleanly) and interior-owned recording of outer boundary inflows/outflows.
 *  - Transactional staging (`beginTransaction` / `commitTransaction` / `rollbackTransaction`)
 *    guaranteeing 100% bitwise invariance across failed RadiationStep / hydro retries.
 *  - Genel et al. (2013) multinomial mass-sampling tracers with canonical outgoing-face ordering,
 *    stateless per-tracer SplitMix64 RNG keyed by `(seed, step_id, substep_id, tracer_id)`,
 *    safe probability capping, boundary exit tracking, and MPI migration via `MPI_Exchange_all_to_all`.
 *  - Optional sparse conservative mass-transfer matrix ledger with forward & exact transposed
 *    backward propagation for Step 4.4 sub-cell mixing audits.
 *  - Explicit APIs for AMR cell split, MPI-aware AMR cell merge/removal, density-floor additions
 *    (credited strictly to `fate_unk`), moving-mesh ownership synchronization, and exact
 *    deterministic binary checkpoint save/load.
 */
class MassTransferTracker
{
public:
	static constexpr std::uint64_t kBoundaryCellId = std::numeric_limits<std::uint64_t>::max();
	static constexpr std::uint64_t kFloorSourceCellId = std::numeric_limits<std::uint64_t>::max() - 1ULL;
	static constexpr std::size_t kFateCount = static_cast<std::size_t>(MassFateClass::Count);

	explicit MassTransferTracker(std::uint64_t rng_seed = 0x524943484d54524bull);

	// ---- Configuration ----

	void setEnabled(bool enabled) noexcept { enabled_ = enabled; }
	bool isEnabled() const noexcept { return enabled_; }

	void setRecordMatrixLedger(bool record) noexcept { record_matrix_ledger_ = record; }
	bool recordMatrixLedger() const noexcept { return record_matrix_ledger_; }

	void setAutoCommit(bool auto_commit) noexcept { auto_commit_ = auto_commit; }
	bool autoCommit() const noexcept { return auto_commit_; }

	void setRngSeed(std::uint64_t seed) noexcept { rng_seed_ = seed; }
	std::uint64_t rngSeed() const noexcept { return rng_seed_; }

	void setFloorTracerTargetMass(double target_mass) noexcept { floor_tracer_target_mass_ = target_mass; }
	double floorTracerTargetMass() const noexcept { return floor_tracer_target_mass_; }

	// ---- Deterministic helpers ----

	//! \brief Stateless high-quality uniform double in [0, 1) keyed by (seed, step_id, substep_id, tracer_id, draw_id).
	static double DeterministicUniform01(
		std::uint64_t seed,
		std::uint64_t step_id,
		std::uint64_t substep_id,
		std::uint64_t tracer_id,
		std::uint64_t draw_id = 0) noexcept;

	//! \brief Canonical boundary face direction tag in {0..5} for {-x,+x,-y,+y,-z,+z}.
	static std::uint16_t ComputeBoundaryTag(Vector3D const& outward_vec) noexcept;

	// ---- Tracer initialization ----

	//! \brief Reset all tracers, ledger, staging buffers, and statistics (preserving configuration).
	void clear();

	//! \brief Seed exactly `tracers_per_cell` tracers in each locally owned cell with rank-invariant tracer IDs.
	void seedTracersUniformPerCell(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& extensives,
		std::size_t tracers_per_cell,
		std::function<MassFateClass(std::size_t cell_idx, ComputationalCell3D const& cell, std::size_t local_k)> const&
			classifier = nullptr);

	//! \brief Seed equal-mass tracers (~M_cell / target_mass per cell, at least min_per_cell) with rank-invariant IDs.
	void seedTracersByMass(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& extensives,
		double target_tracer_mass,
		std::size_t min_per_cell = 1,
		std::function<MassFateClass(std::size_t cell_idx, ComputationalCell3D const& cell, std::size_t local_k)> const&
			classifier = nullptr);

	//! \brief Seed `tracers_per_cell` tracers per cell, assigning MassFateClass proportionally to passive fate tracers.
	void seedTracersFromFateFractions(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& extensives,
		std::size_t tracers_per_cell,
		std::array<std::size_t, kFateCount> const& fate_tracer_indices);

	//! \brief Append an explicit tracer on the local rank (must belong to a locally owned cell).
	void addTracer(MassTracer const& tracer);

	// ---- Transaction lifecycle (RadiationStep / hydro retry safety) ----

	//! \brief Open a staged candidate transaction. Subsequent recordings do not mutate committed state.
	void beginTransaction();

	//! \brief Discard all staged events in the current transaction; committed state stays 100% bitwise invariant.
	void rollbackTransaction();

	//! \brief Commit all staged events in chronological order (MPI collective: migrates cross-rank tracers).
	void commitTransaction(double time = 0.0, double dt = 0.0);

	//! \brief Commit all staged events with an explicit deterministic `step_id` (MPI collective).
	void commitTransactionWithStepId(std::uint64_t step_id, double time, double dt);

	bool inTransaction() const noexcept { return in_transaction_; }

	// ---- Recording hooks ----

	/*! \brief Record one hydro extensive-update substep (called by DefaultExtensiveUpdater).
	 *
	 *  No MPI collectives are executed inside this method unless `autoCommit()` is true
	 *  and `!inTransaction()`, in which case it commits immediately.
	 */
	void recordHydroSubstep(
		double time,
		double dt,
		double stage_weight,
		std::vector<std::pair<std::uint64_t, double>> pre_cell_masses,
		std::vector<MassTransferEntry> transfers);

	//! \brief Stage (if in transaction) or apply immediately (collective if autoCommit) AMR cell splits.
	void recordAMRSplit(std::vector<AMRSplitEvent> const& events, double time = 0.0);
	void recordAMRSplit(AMRSplitEvent const& event, double time = 0.0);

	//! \brief Stage (if in transaction) or apply immediately (collective if autoCommit) MPI-aware AMR cell merges/removals.
	void recordAMRMerge(std::vector<AMRMergeEvent> const& events, double time = 0.0);
	void recordAMRMerge(AMRMergeEvent const& event, double time = 0.0);

	//! \brief Stage (if in transaction) or apply immediately density-floor mass additions (credited strictly to fate_unk).
	void recordDensityFloor(std::vector<DensityFloorEvent> const& events, double time = 0.0);
	void recordDensityFloor(DensityFloorEvent const& event, double time = 0.0);

	// ---- Moving-mesh / load-balance MPI ownership reconciliation ----

	/*! \brief Migrate any active tracer whose `host_cell_id` moved to another MPI rank after mesh rebuild / rebalance.
	 *  MPI collective; fast-paths with a single integer allreduce when no tracers were displaced.
	 */
	void syncTracerOwnership(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells);

	// ---- Sparse mass-transfer ledger propagation (Step 4.4) ----

	std::vector<CommittedStepMatrix> const& committedSteps() const noexcept { return committed_steps_; }

	/*! \brief Exact transposed back-propagation of terminal cell labels `f^{(N)}` to initial time `f^{(0)}`.
	 *
	 *  MPI collective: gathers updates across ranks so every rank returns the complete
	 *  map `initial_cell_id -> backpropagated_label`.
	 */
	std::unordered_map<std::uint64_t, double> propagateBackward(
		std::unordered_map<std::uint64_t, double> const& terminal_cell_values,
		double boundary_value = 0.0) const;

	/*! \brief Exact forward propagation of extensive class mass `m^{(0)}` to terminal time `m^{(N)}`.
	 *
	 *  MPI collective: satisfies exact algebraic adjoint duality with `propagateBackward`.
	 */
	std::unordered_map<std::uint64_t, double> propagateForwardExtensive(
		std::unordered_map<std::uint64_t, double> const& initial_cell_class_masses,
		double boundary_inflow_fraction = 0.0,
		double floor_fraction = 0.0,
		double* boundary_outflow_mass_out = nullptr) const;

	/*! \brief Exact forward propagation of intensive mass fractions `Y^{(0)}` to terminal time `Y^{(N)}`.
	 *
	 *  MPI collective: propagates numerator (class mass) and denominator (total mass) consistently.
	 */
	std::unordered_map<std::uint64_t, double> propagateForwardIntensive(
		std::unordered_map<std::uint64_t, double> const& initial_cell_fractions,
		std::unordered_map<std::uint64_t, double> const& initial_cell_total_masses,
		double boundary_inflow_fraction = 0.0,
		double floor_fraction = 0.0) const;

	/*! \brief Quantitative Step 4.4 sub-cell mixing audit comparing MC tracers against exact transposed propagation.
	 *  MPI collective.
	 */
	SubCellMixingMetrics computeSubCellMixingMetrics(
		std::unordered_map<std::uint64_t, double> const& initial_cell_masses,
		std::unordered_map<std::uint64_t, double> const& terminal_cell_values,
		double boundary_value = 0.0,
		double mixed_threshold = 0.05) const;

	// ---- Queries & Global Diagnostics ----

	std::vector<MassTracer> const& tracers() const noexcept { return tracers_; }
	std::vector<MassTracer> const& exitedTracers() const noexcept { return exited_tracers_; }
	MassTransferStats const& stats() const noexcept { return stats_; }
	std::unordered_map<std::uint64_t, double> const& floorMassByCell() const noexcept { return floor_mass_by_cell_; }

	std::uint64_t nextStepId() const noexcept { return next_step_id_; }
	std::uint64_t committedStepCount() const noexcept { return stats_.committed_transactions; }
	std::uint64_t rollbackCount() const noexcept { return rollback_count_; }

	//! \brief Globally reduce (across MPI ranks) active, exited, floor, and class-resolved masses.
	MassBudgetSummary computeGlobalMassBudget() const;

	// ---- Exact deterministic binary checkpoints ----

	//! \brief Serialize this rank's complete committed state into a deterministic little-endian byte buffer.
	std::vector<std::uint8_t> serializeCheckpoint() const;

	//! \brief Restore this rank's complete committed state from a byte buffer (verifies magic/version/checksum).
	void deserializeCheckpoint(std::vector<std::uint8_t> const& buffer);

	void saveLocalCheckpoint(std::ostream& out) const;
	void loadLocalCheckpoint(std::istream& in);

	//! \brief MPI collective binary checkpoint write (rank 0 writes consolidated multi-rank archive with checksum).
	void saveCheckpointFile(std::string const& filepath) const;

	//! \brief MPI collective binary checkpoint restore (rank 0 reads & verifies archive, scatters exact rank states).
	void loadCheckpointFile(std::string const& filepath);

private:
	struct StagedSubstep
	{
		MassTransferStepKind kind = MassTransferStepKind::Hydro;
		double time = 0.0;
		double dt = 0.0;
		double stage_weight = 1.0;
		std::vector<std::pair<std::uint64_t, double>> pre_cell_masses;
		std::vector<MassTransferEntry> transfers;
		std::vector<AMRSplitEvent> splits;
		std::vector<AMRMergeEvent> merges;
		std::vector<DensityFloorEvent> floors;
	};

	void reconcileTracerOwnersFromSubstep(
		std::vector<std::pair<std::uint64_t, double>> const& pre_cell_masses,
		std::unordered_map<std::uint64_t, double>& effective_masses,
		bool carry_effective_mass);

	void applyHydroSubstep(
		StagedSubstep const& substep,
		std::uint64_t step_id,
		std::uint64_t substep_index,
		std::unordered_map<std::uint64_t, double>& effective_masses,
		bool carry_effective_mass);

	void applyAMRSplitSubstep(
		StagedSubstep const& substep,
		std::uint64_t step_id,
		std::uint64_t substep_index,
		std::unordered_map<std::uint64_t, double>& effective_masses);

	void applyAMRMergeSubstep(
		StagedSubstep const& substep,
		std::uint64_t step_id,
		std::uint64_t substep_index,
		std::unordered_map<std::uint64_t, double>& effective_masses);

	void applyDensityFloorSubstep(
		StagedSubstep const& substep,
		std::uint64_t step_id,
		std::uint64_t substep_index,
		std::unordered_map<std::uint64_t, double>& effective_masses);

	void canonicalizeTracerStorage();

	// Configuration
	bool enabled_ = true;
	bool record_matrix_ledger_ = false;
	bool auto_commit_ = true;
	std::uint64_t rng_seed_ = 0x524943484d54524bull;
	double floor_tracer_target_mass_ = 0.0;

	// Committed state (100% bitwise preserved by checkpoints and invariant under rollbacks)
	std::uint64_t next_step_id_ = 0;
	std::uint64_t next_floor_tracer_seq_ = 0;
	MassTransferStats stats_{};
	std::vector<MassTracer> tracers_;
	std::vector<MassTracer> exited_tracers_;
	std::unordered_map<std::uint64_t, double> floor_mass_by_cell_;
	std::vector<CommittedStepMatrix> committed_steps_;

	// Staging state (cleared on commit or rollback; never serialized)
	bool in_transaction_ = false;
	std::vector<StagedSubstep> staged_substeps_;
	std::uint64_t rollback_count_ = 0;
};

#endif // MASS_TRANSFER_TRACKER_HPP
