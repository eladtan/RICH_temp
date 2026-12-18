#ifndef HDSIM_3D_HPP
#define HDSIM_3D_HPP 1

#include <array>
#include <cassert>
#include <string>
#include <vector>
#include <chrono>
#include <limits>
#include <memory>
#include <unordered_map>
#include <MeshDecomposer3D/hilbert/HilbertOrder3D.hpp>
#include "misc/utils.hpp"
#include "computational_cell.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "conserved_3d.hpp"
#include "IndividualChangeWakeAccounting.hpp"
#include "../common/equation_of_state.hpp"
#include "point_motion_3d.hpp"
#include "time_step_function3D.hpp"
#include "flux_calculator_3d.hpp"
#include "cell_updater_3d.hpp"
#include "extensive_updater3d.hpp"
#include "SourceTerm3D.hpp"
#include "newtonian/three_dimensional/simulation/ProgressTracker.hpp"
#include "newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "newtonian/three_dimensional/simulation/StepDiagnostics.hpp"
#include "CostCalculator3D.hpp"
#include "Hllc3D.hpp"

#ifdef RICH_MPI
  #include <mpi.h>
  #include "mpi/mpi_commands.hpp"
  #include "mpi/ExchangeChain.hpp"
#endif

class SphericalShellProjector3D;
class SphericalShellGeometry3D;

// Test seam for the individual partial-mesh closure loop: attached through
// IndividualClosureTestAccess by unit tests only (null in production, where
// every hook is a pointer test and no collective is added).  With a probe
// attached, timeAdvanceIndividual builds only the event mesh from the probe's
// seeds (the context's active cells at depth zero, depth_one_seed at one,
// depth_two_seed at two) and returns, recording what the closure did.
struct IndividualClosureTestProbe
{
    std::vector<size_t> depth_one_seed;
    std::vector<size_t> depth_two_seed;
    // -1: default (closure_reexpand=true, reexpand_verify=false); 0 or 1 overrides them (same value on every rank).
    int closure_reexpand = -1;
    int reexpand_verify = -1;
    // Outputs, rank-local.
    size_t attempts = 0;
    size_t reexpansions = 0;
    size_t remote_promotions = 0;
    std::string result;
    std::string reason;
    // Every expansion of a cell: attempt, re-expansions so far, canonical index, depth.
    std::vector<std::array<size_t, 4> > expansions;
    // The remote depth promotions at each re-expansion continuation.
    std::vector<std::vector<size_t> > promoted_at_continue;
    // Local additions at each rebuild decision.
    std::vector<size_t> rebuild_local_additions;
    // Depths and target set when the closure closed globally.
    std::vector<unsigned char> final_depth;
    std::vector<size_t> final_target;
    void clearOutputs(void)
    {
        attempts = reexpansions = remote_promotions = 0;
        result.clear();
        reason.clear();
        expansions.clear();
        promoted_at_continue.clear();
        rebuild_local_additions.clear();
        final_depth.clear();
        final_target.clear();
    }
};

struct IndividualClosureTestAccess;

//! \brief Three dimensional simulation
class HDSim3D
{
public:
  /*! \brief Class constructor
    \param tess Tessellation
    \param cells Initial computational cells
    \param eos Equation of state
    \param pm Point motion scheme
    \param tsc Time step calculator
    \param fc Flux calculator
    \param cu Cell updater
    \param eu Extensive updater
    \param source Source term
    \param tsn The names of the tracers and stickers, first is the tracers and second is stickers
    \param SR Special relativity flag
  */
  HDSim3D(Tessellation3D& tess,
	  vector<ComputationalCell3D>& cells,
    vector<Conserved3D>& extensives,
	  const EquationOfState& eos,
    ProgressTracker &pt,
	  const PointMotion3D& pm,
	  TimeStepFunction3D& tsc,
	  const FluxCalculator3D& fc,
	  const CellUpdater3D& cu,
	  const ExtensiveUpdater3D& eu,
	  const	SourceTerm3D& source,
	  const pair<vector<string>, vector<string> >& tsn,
	  bool SR=false
    #ifdef RICH_MPI
      , std::shared_ptr<CostCalculator3D> cost_calc = std::make_shared<CostCalculator3D>()
    #endif // RICH_MPI  
  );

  //! \brief Class destructor
  ~HDSim3D(void);

  //! \brief True when this instance currently holds individual-timestep mesh state
  bool HasIndividualMeshState(void) const;

  //! \brief Advances the simulation in time (first order)
  void timeAdvance();
  //! \brief Advances the simulation in time (second order)
  void timeAdvance2();

  void timeAdvanceIndividual(const IndividualStepContext& context);

  bool supportsIndividualTimeSteps(void) const
  {return !special_relativity_ && spherical_shell_projector_ == nullptr &&
    eu_.SupportsIndividualTimeSteps() &&
    source_.SupportsIndividualTimeSteps() &&
    GetFullStateFluxCalculator().SupportsIndividualTimeSteps();}

  void suggestIndividualTimeSteps(const IndividualStepContext& context,
    vector<double>& time_step_limits) const;

  /*! \brief Wakes passive cells whose conserved state changed too much
    since their activation (see individual_conserved_change_).
    \param context Event context
    \param wake_deadlines Per canonical cell wake interval, reduced in place
  */
  /*! \brief Per-cell CFL limits of the current full mesh
    Valid after a global step (face velocities of this mesh are cached) until
    the mesh is rebuilt (AMR, rebalance, box growth).  Returns false when the
    timestep function cannot supply them or the cached face velocities are
    not those of the current mesh (CellTimeStepLimitsStale).
    \param limits Output, one entry per owned cell
    \return Whether limits were filled
  */
  bool CollectCellTimeStepLimits(vector<double>& limits) const;

  /*! \brief True when CollectCellTimeStepLimits could supply limits but the
    cached face velocities do not belong to the current mesh: it was rebuilt
    after the last global step set them, or they were overwritten since.
  */
  bool CellTimeStepLimitsStale(void) const;

  /*! \brief Per-cell limits of every owned cell on the current full mesh,
    before anything advances on it (after a box growth): the individual
    event's rule -- wave-speed CFL, the source term's per-cell limits times the
    source factor, and the mesh-drift guard -- with face velocities and
    closing speeds from `point_velocities` (owned cells, mesh order: the
    velocities each generator moves with through its next interval).
    `accelerations` receives the refreshed individual acceleration cache when
    the source keeps one (else stays empty).  Collective under MPI; false on
    every rank when the timestep function has no per-cell rule or the mesh
    does not hold exactly the owned cells.
  */
  bool SynchronizedTimeStepLimits(vector<Vector3D> const& point_velocities,
    vector<double>& limits, vector<Vector3D>& accelerations) const;

  /*! \brief The source's individual acceleration of every owned cell on the
    current full mesh (SourceTerm3D::RefreshIndividualAccelerations), for the
    acceleration cache.  Collective under MPI; false on every rank when the
    source keeps no acceleration cache, cannot refresh it (an acceleration
    without target evaluation), or the mesh does not hold exactly the owned
    cells.
  */
  bool RefreshIndividualAccelerations(vector<Vector3D>& accelerations) const;

  void suggestIndividualChangeWakes(const IndividualStepContext& context,
    vector<double>& change_ratios) const;

  SourceStepTiming GetLastSourceStepTiming(void) const
  {return last_source_step_timing_;}

  MeshBuildTiming GetLastMeshBuildTiming(void) const
  {return last_mesh_build_timing_;}

  /*! \brief Second order time advance with Lagrangian x-boundaries
    \param left_external Exterior state at left x-boundary (nullptr = vacuum)
    \param right_external Exterior state at right x-boundary (nullptr = vacuum)
   */
  void timeAdvanceLagrangian1D(
    const ComputationalCell3D* left_external = nullptr,
    const ComputationalCell3D* right_external = nullptr);

  /*! \brief Third order time advance
   */
  void timeAdvance3();

  /*! \brief Third order time advance
   */
  void timeAdvance32();

  /*! \brief Third order time advance
   */
  void timeAdvance33();

  /*! \brief Fourth order time advance
   */
  void timeAdvance4();

  /*! \brief Access to tessellation
    \return Tessellation
   */
  const Tessellation3D& getTessellation(void) const;

  /*! \brief Access to computational cells
    \return Computational cells
   */
  const vector<ComputationalCell3D>& getCells(void) const;
  /*! \brief Access to extensive cells
  \return Extensive cells
  */
  const vector<Conserved3D>& getExtensives(void) const;
  /*! \brief Access to tessellation
  \return Tessellation
  */
  Tessellation3D& getTessellation(void);

  /*! \brief Access to computational cells
  \return Computational cells
  */
  vector<ComputationalCell3D>& getCells(void);
  /*! \brief Access to extensive cells
  \return Extensive cells
  */
  vector<Conserved3D>& getExtensives(void);

  double getTime(void) const;

  size_t getCycle(void) const;

  double getTimeStep(void) const {return this->tsc_.GetTimeStep();}

  double suggestTimeStep(void) const {return this->tsc_.SuggestTimeStep();}

  void SetTimeStep(double dt) {this->tsc_.SetTimeStep(dt);}

  void SetSphericalShellProjector(
    std::shared_ptr<SphericalShellProjector3D> projector,
    FluxCalculator3D const& perturbation_flux_calculator);

  /*! \brief The hydro part of the step a global step would take, as of the
    latest individual time-step suggestion: the guard floor's cached smallest
    CFL/source limit over all cells.  Zero before the first suggestion.
    Identical on every rank.
  */
  double GetIndividualGlobalStepReference(void) const
  {return individual_global_step_reference_;}

  //! \brief Forget the reference (a global phase makes it stale).
  void ResetIndividualGlobalStepReference(void)
  {individual_global_step_reference_ = 0;}

  /*! \brief Seed the reference when an individual phase starts, with the step
    the last global step took, so the first event (before the first suggestion
    refreshes it) scales per-step drivers by its own interval.
  */
  // Global -> individual switch: the generator velocities a global step
  // would take next (point motion, ghost exchange, the motion fix with
  // next_time_step), kept by stable ID for the first individual intervals.
  // Without them every generator stood still through its first interval
  // while the gas moved (TDE: a thin outflow cell at |v| 33 went from
  // 5.7e-13 to 2.1e-12 in density and from 2.5e4 to 1.2e7 K in one interval,
  // and its radiation limit put the cadence 8 x below the global step).
  // Collective under MPI.
  void PrepareIndividualEntryPointVelocities(double next_time_step);
  double IndividualEntryReferenceStep(void) const {return individual_entry_reference_step_;}
  double ComputeIndividualEntryIntervalBound(void);

  bool TakeIndividualEntryPointVelocities(std::vector<std::pair<size_t, Vector3D> >& velocities)
  {
    if(individual_entry_point_velocities_.empty())
      return false;
    velocities.swap(individual_entry_point_velocities_);
    individual_entry_point_velocities_.clear();
    return true;
  }

  void SetIndividualGlobalStepReference(double reference)
  {
    individual_global_step_reference_ = std::isfinite(reference) && reference > 0 ? reference : 0;
    MarkIndividualMeshStateActive();
  }

  size_t GetSphericalPerturbationEvaluationCount(void) const
  {return spherical_perturbation_evaluation_count_;}

  void ResetIndividualMeshState(void)
  {
    individual_points_.clear();
    individual_centroids_.clear();
    DrainIndividualChangeWakeSamples();
    individual_conserved_change_.clear();
    individual_limit_at_activation_.clear();
    individual_mesh_target_ids_.clear();
    // The adjacency cache is keyed by stable ID: after AMR it is realigned to
    // the new cell order at its next use instead of being dropped.  Clearing
    // it here left every partial event after a full AMR pass unseeded (TDE
    // job 10225873: ~4900 depth-one closure additions per event, all without
    // a record, and three builds per partial mesh).
    individual_adjacency_realign_pending_ = true;
    individual_mesh_restore_pending_ = false;
    InvalidateIndividualStaticCanonicalMesh();
    ResetIndividualPartialBuildEma();
  }

  /*! \brief Replaces the partial-build adjacency cache with records captured
    on the mesh an individual AMR pass rebuilt (one per owned cell, in the new
    canonical order).  Call after ResetIndividualMeshState.  Local: a rank
    whose entries do not match its cells, slot by slot, keeps its cache, which
    is then realigned by ID as before; records only seed partial targets, and
    closure stays exact either way.
    \return true when installed
  */
  bool InstallIndividualAMRAdjacency(vector<IndividualAMRChangeSet::AdjacencyEntry>& entries)
  {
    if(entries.size() != cells_.size())
      return false;
    for(size_t i = 0; i < entries.size(); ++i)
      if(entries[i].cell_id != cells_[i].ID ||
         entries[i].neighbor_ids.size() != entries[i].neighbor_owners.size())
        return false;
    vector<IndividualAdjacencyRecord> records(entries.size());
    for(size_t i = 0; i < entries.size(); ++i)
    {
      records[i].cell_id = entries[i].cell_id;
      records[i].neighbor_ids.swap(entries[i].neighbor_ids);
      records[i].neighbor_owners.swap(entries[i].neighbor_owners);
    }
    individual_adjacency_.swap(records);
    individual_adjacency_realign_pending_ = false;
    return true;
  }

  void ReleaseIndividualPartialMeshScratch(void) noexcept
  {
    vector<size_t>().swap(individual_mesh_target_ids_);
    individual_mesh_restore_pending_ = false;
  }

  void ReleaseIndividualRebalanceScratch(void) noexcept
  {
    vector<Vector3D>().swap(point_vel_scratch_);
    vector<Vector3D>().swap(face_vel_scratch_);
    face_vel_build_generation_ = kNoFaceVelocityGeneration;
    vector<Vector3D>().swap(individual_points_);
    vector<Vector3D>().swap(individual_centroids_);
    vector<Vector3D>().swap(oldpoints_scratch_);
    vector<Vector3D>().swap(tessellation_points_scratch_);
    vector<Conserved3D>().swap(fluxes_scratch_);
    vector<Conserved3D>().swap(mid_extensives_scratch_);
    vector<Conserved3D>().swap(u1_scratch_);
    vector<Conserved3D>().swap(u2_scratch_);
    vector<Conserved3D>().swap(u3_scratch_);
    vector<size_t>().swap(hilbert_order_scratch_);
    std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >().swap(
      face_values_scratch_);
    vector<size_t>().swap(individual_mesh_target_ids_);
    vector<IndividualAdjacencyRecord>().swap(individual_adjacency_);
    individual_adjacency_realign_pending_ = false;
    // Indexed by owned cell: an ownership change misaligns it even when the
    // count survives.
    std::vector<unsigned char>().swap(individual_limit_reason_);
    // Stable-ID lookup shared with the extensive updater; rebuilt on next use.
    SharedCanonicalIdIndex().Release();
    individual_mesh_restore_pending_ = false;
    InvalidateIndividualStaticCanonicalMesh();
    vector<size_t>().swap(individual_static_canonical_mesh_ids_);
    ResetIndividualPartialBuildEma();
  }

  const vector<Vector3D>& GetIndividualGeneratorPoints(void) const
  {return individual_points_;}

  // Cadence diagnostic (see individual_limit_reason_).
  std::vector<unsigned char> const& GetIndividualLimitReasons(void) const
  {
    return individual_limit_reason_;
  }

  const vector<Vector3D>& GetIndividualCellCentroids(void) const
  {return individual_centroids_;}

  const vector<size_t>& GetIndividualMeshTargetIDs(void) const
  {return individual_mesh_target_ids_;}

  void RestoreIndividualMeshTargetIDs(vector<size_t> const& target_ids)
  {
    individual_mesh_target_ids_ = target_ids;
    individual_mesh_restore_pending_ = true;
    InvalidateIndividualStaticCanonicalMesh();
    MarkIndividualMeshStateActive();
  }

  #ifdef RICH_MPI
    const ExchangeChain &GetExchangeChain(void) const {return this->exchange_chain_;}
  #endif // RICH_MPI

  #ifdef RICH_MPI
    std::shared_ptr<CostCalculator3D> cost_calc_;
  #endif // RICH_MPI

private:
  void MarkIndividualMeshStateActive(void);
  void ResetIndividualPartialBuildEma(void) noexcept;

  void RefreshSphericalShellGeometry(
    char const* update_name,
    bool always_report = false);

  void ApplySphericalBackgroundCorrection(
    vector<ComputationalCell3D> const& stage_input_cells,
    vector<Conserved3D> const& stage_input_extensives,
    vector<Vector3D> const& face_velocities,
    vector<Vector3D> const& point_velocities,
    double time,
    double dt,
    bool source_before_extensive_update,
    vector<Conserved3D>& full_candidate,
    vector<double>* stage_energy_excess = nullptr);

  FluxCalculator3D const& GetSphericalPerturbationFluxCalculator(void) const;

  FluxCalculator3D const& GetFullStateFluxCalculator(void) const;

  Tessellation3D& tess_;
  const EquationOfState& eos_;
  vector<ComputationalCell3D> &cells_;
  vector<Conserved3D> &extensive_;
  const PointMotion3D& pm_;
  TimeStepFunction3D& tsc_;
  const FluxCalculator3D& fc_;
  const CellUpdater3D& cu_;
  const ExtensiveUpdater3D& eu_;
  const	SourceTerm3D &source_;
  const ProgressTracker &pt_;
  const bool special_relativity_;
  SourceStepTiming last_source_step_timing_;
  MeshBuildTiming last_mesh_build_timing_;
	  vector<Vector3D> point_vel_scratch_;
	  vector<Vector3D> face_vel_scratch_;
	  // Build generation of tess_ that face_vel_scratch_ belongs to: set where
	  // timeAdvance2 leaves face velocities of its final mesh, cleared
	  // wherever the scratch is reused (CollectCellTimeStepLimits).
	  static constexpr size_t kNoFaceVelocityGeneration =
		  std::numeric_limits<size_t>::max();
	  size_t face_vel_build_generation_ = kNoFaceVelocityGeneration;
	  vector<Vector3D> individual_points_;
	  vector<Vector3D> individual_centroids_;
	  // Per canonical cell since its last activation (IndividualChangeWakeAccounting.hpp).
	  mutable vector<IndividualConservedChange> individual_conserved_change_;
	  // Conserved-change wake accuracy since the last report.
	  mutable IndividualChangeWakeAccounting individual_change_wake_accounting_;
	  // Censors every outstanding wake sample before the accumulators are discarded.
	  void DrainIndividualChangeWakeSamples(void) const;
	  // Ratio above which a woken cell's change at activation is a violation (twice the wake fraction).
	  double IndividualChangeWakeRatioLimit(void) const;
	  /*! \brief Timestep limit in force when each canonical cell's current
	    interval opened, kept so that the next activation can report an
	    interval that ran longer than its own limit allowed.
	  */
	  mutable vector<double> individual_limit_at_activation_;
	  // Which hydro limit set each active cell's suggestion at its latest
	  // activation: 1 CFL/source, 2 mesh drift, 3 mass loss, 4 thermal loss.
	  mutable std::vector<unsigned char> individual_limit_reason_;
	  // Hydro/source limit of each cell at its latest activation or
	  // synchronized evaluation on this rank, by cell ID, for the guard floor.
	  // Keyed by ID so it survives AMR, which
	  // runs ResetIndividualMeshState (that keeps it).  Entries do not follow a
	  // cell that migrates to another rank; the cell counts again from its next
	  // activation there (the floor's report gives the coverage, not the age).
	  mutable std::unordered_map<size_t, double> individual_hydro_limit_by_id_;
	  // Indexed mirror of individual_hydro_limit_by_id_ aligned with cells_:
	  // avoids per-event hash lookups while keeping individual_hydro_limit_by_id_
	  // exact across AMR, migration and synchronized evaluations via
	  // FlushIndividualHydroLimitCache().
	  mutable std::vector<size_t> IndividualHydroLimitIds_;
	  mutable std::vector<double> IndividualHydroLimitValues_;
	  mutable bool IndividualHydroLimitIndexedValid_ = false;
	  void FlushIndividualHydroLimitCache(void) const
	  {
	    if(!IndividualHydroLimitIndexedValid_)
	      return;
	    for(size_t Index = 0; Index < IndividualHydroLimitIds_.size(); ++Index)
	    {
	      double const Value = IndividualHydroLimitValues_[Index];
	      if(std::isfinite(Value) && Value > 0)
	        individual_hydro_limit_by_id_[IndividualHydroLimitIds_[Index]] = Value;
	    }
	    IndividualHydroLimitIds_.clear();
	    IndividualHydroLimitValues_.clear();
	    IndividualHydroLimitIndexedValid_ = false;
	  }
	  mutable double individual_global_step_reference_ = 0;
	  // Pre-flux values the conserved-change accounting compares (timeAdvanceIndividual).
	  struct IndividualPreFluxState
	  {
	    double Mass;
	    double Energy;
	    double InternalEnergy;
	  };
	  vector<IndividualPreFluxState> individual_pre_flux_extensives_scratch_;
	  // Static-mesh reuse (!pm_.MovedPoints()): valid after a canonical full build
	  // on current generators; invalidated on reset, partial build, restore,
	  // or any tess_ build-generation change.
	  bool individual_static_canonical_mesh_valid_ = false;
	  size_t individual_static_canonical_mesh_generation_ = kNoFaceVelocityGeneration;
	  size_t individual_static_canonical_mesh_epoch_ = 0;
	  size_t individual_static_canonical_mesh_cached_epoch_ = std::numeric_limits<size_t>::max();
	  size_t individual_static_canonical_mesh_count_ = 0;
	  vector<size_t> individual_static_canonical_mesh_ids_;
	  void InvalidateIndividualStaticCanonicalMesh(void) noexcept
	  {
	    ++individual_static_canonical_mesh_epoch_;
	    individual_static_canonical_mesh_valid_ = false;
	    individual_static_canonical_mesh_generation_ = kNoFaceVelocityGeneration;
	    individual_static_canonical_mesh_cached_epoch_ = std::numeric_limits<size_t>::max();
	    individual_static_canonical_mesh_count_ = 0;
	    individual_static_canonical_mesh_ids_.clear();
	  }
	  vector<size_t> individual_mesh_target_ids_;
	  bool individual_mesh_restore_pending_ = false;
	  /*! \brief Face neighbours of a canonical cell as of the last event mesh
	    that contained it, by stable ID with the owning rank.  Seeds the
	    partial-build target with the two-cell reconstruction shell before the
	    build, so the closure check after it rarely adds cells and rebuilds.
	    A record whose ID no longer matches its slot is ignored.
	  */
	  struct IndividualAdjacencyRecord
	  {
	    size_t cell_id = std::numeric_limits<size_t>::max();
	    vector<size_t> neighbor_ids;
	    vector<int> neighbor_owners;
	  };
	  vector<IndividualAdjacencyRecord> individual_adjacency_;
	  // Set when cell order may have changed (ResetIndividualMeshState): the
	  // cache is realigned by ID before its next use.
	  bool individual_adjacency_realign_pending_ = false;
	  vector<Vector3D> oldpoints_scratch_;
  vector<Vector3D> tessellation_points_scratch_;
  vector<Conserved3D> fluxes_scratch_;
  vector<Conserved3D> mid_extensives_scratch_;
  vector<Conserved3D> u1_scratch_;
  vector<Conserved3D> u2_scratch_;
  vector<Conserved3D> u3_scratch_;
  vector<size_t> hilbert_order_scratch_;
  std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > face_values_scratch_;
  std::shared_ptr<SphericalShellGeometry3D> spherical_shell_geometry_;
  std::shared_ptr<SphericalShellProjector3D> spherical_shell_projector_;
  FluxCalculator3D const* spherical_perturbation_flux_calculator_ = nullptr;
  size_t spherical_perturbation_evaluation_count_ = 0;
  #ifdef RICH_MPI
    ExchangeChain exchange_chain_;
  #endif // RICH_MPI
  vector<std::pair<size_t, Vector3D> > individual_entry_point_velocities_;
  // Smallest individual hydro (CFL) limit over the owned cells on the switch
  // state with the entry velocities (MPI minimum; 0 when unavailable).
  double individual_entry_reference_step_ = 0;
  friend struct IndividualClosureTestAccess;
  IndividualClosureTestProbe* individual_closure_probe_ = nullptr;
};

struct IndividualClosureTestAccess
{
    static void attach(HDSim3D& sim, IndividualClosureTestProbe* probe)
    {
        sim.individual_closure_probe_ = probe;
    }
#ifdef RICH_MPI
    // Collective: compares the current mesh's geometry of `checked` (canonical
    // indices) with a full parallel build of the canonical points, with the
    // re-expansion verifier's tolerances; true when every rank agrees.
    static bool retainedMatchesFullBuild(HDSim3D& sim, std::vector<size_t> const& checked, std::uint64_t tick);
#endif
};

#endif // HDSIM_3D_HPP
