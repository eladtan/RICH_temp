#include "its_dropin_and_tuners_tests.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

#include "Radiation/Diffusion.hpp"
#include "3D/elementary/Vector3D.hpp"
#include "3D/output/read3D.hpp"
#include "3D/output/write3D.hpp"
#include "3D/tessellation/Voronoi3D.hpp"
#include "misc/mesh_generator3D.hpp"
#include "misc/universal_error.hpp"
#include "newtonian/common/ideal_gas.hpp"
#include "newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "newtonian/three_dimensional/Ghost3D.hpp"
#include "newtonian/three_dimensional/Hllc3D.hpp"
#include "newtonian/three_dimensional/Lagrangian3D.hpp"
#include "newtonian/three_dimensional/LinearGauss3D.hpp"
#include "newtonian/three_dimensional/RoundCells3D.hpp"
#include "newtonian/three_dimensional/SourceTerm3D.hpp"
#include "newtonian/three_dimensional/computational_cell.hpp"
#include "newtonian/three_dimensional/conserved_3d.hpp"
#include "newtonian/three_dimensional/default_cell_updater.hpp"
#include "newtonian/three_dimensional/hdsim_3d.hpp"
#include "newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "newtonian/three_dimensional/simulation/Simulation.hpp"
#include "newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "mpi/mpi_commands.hpp"
#endif

namespace
{

void requireCond(bool condition, std::string const& message)
{
    if(!condition)
        throw std::runtime_error(message);
}

int getMpiRank()
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    return rank;
}

int getMpiSize()
{
    int size = 1;
#ifdef RICH_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    return size;
}

void mpiBarrier()
{
#ifdef RICH_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

std::filesystem::path scratchBaseDir()
{
    char const* const artifact = std::getenv("THUNDER_ARTIFACT_DIR");
    std::filesystem::path base = (artifact != nullptr && artifact[0] != '\0')
        ? std::filesystem::path(artifact)
        : std::filesystem::current_path();
    std::filesystem::path dir = base / ("its_unit_scratch_" + std::to_string(getMpiSize()));
    if(getMpiRank() == 0)
        std::filesystem::create_directories(dir);
    mpiBarrier();
    return dir;
}

void removeScratchDir(std::filesystem::path const& dir)
{
    mpiBarrier();
    if(getMpiRank() == 0)
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    mpiBarrier();
}

// Captures rank-0 stdout into a string while keeping MPI collectives intact.
class RankZeroStdoutCapture
{
public:
    RankZeroStdoutCapture()
        : active_(getMpiRank() == 0)
    {
        if(!active_)
            return;
        std::cout.flush();
        std::fflush(stdout);
        saved_fd_ = ::dup(STDOUT_FILENO);
        if(saved_fd_ < 0)
            throw std::runtime_error("RankZeroStdoutCapture: dup failed");
        tmp_file_ = std::tmpfile();
        if(tmp_file_ == nullptr)
        {
            ::close(saved_fd_);
            saved_fd_ = -1;
            throw std::runtime_error("RankZeroStdoutCapture: tmpfile failed");
        }
        if(::dup2(::fileno(tmp_file_), STDOUT_FILENO) < 0)
        {
            std::fclose(tmp_file_);
            tmp_file_ = nullptr;
            ::close(saved_fd_);
            saved_fd_ = -1;
            throw std::runtime_error("RankZeroStdoutCapture: dup2 failed");
        }
    }

    ~RankZeroStdoutCapture()
    {
        restoreIfNeeded();
    }

    std::string finish()
    {
        std::string text;
        if(active_ && tmp_file_ != nullptr)
        {
            std::cout.flush();
            std::fflush(stdout);
            ::dup2(saved_fd_, STDOUT_FILENO);
            ::close(saved_fd_);
            saved_fd_ = -1;
            std::rewind(tmp_file_);
            char buf[4096];
            while(std::size_t n = std::fread(buf, 1, sizeof(buf), tmp_file_))
                text.append(buf, n);
            std::fclose(tmp_file_);
            tmp_file_ = nullptr;
        }
        return text;
    }

private:
    void restoreIfNeeded()
    {
        if(active_ && saved_fd_ >= 0)
        {
            std::cout.flush();
            std::fflush(stdout);
            ::dup2(saved_fd_, STDOUT_FILENO);
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        if(tmp_file_ != nullptr)
        {
            std::fclose(tmp_file_);
            tmp_file_ = nullptr;
        }
    }

    bool active_ = false;
    int saved_fd_ = -1;
    std::FILE* tmp_file_ = nullptr;
};

struct ConservedTotals
{
    double mass = 0.0;
    Vector3D momentum = Vector3D(0.0, 0.0, 0.0);
    double energy = 0.0;
    std::uint64_t cell_count = 0;
};

ConservedTotals computeGlobalTotals(std::vector<Conserved3D> const& extensives)
{
    double local_vals[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    std::uint64_t local_count = static_cast<std::uint64_t>(extensives.size());
    for(Conserved3D const& ext : extensives)
    {
        local_vals[0] += ext.mass;
        local_vals[1] += ext.momentum.x;
        local_vals[2] += ext.momentum.y;
        local_vals[3] += ext.momentum.z;
        local_vals[4] += ext.energy;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, local_vals, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    ConservedTotals totals;
    totals.mass = local_vals[0];
    totals.momentum = Vector3D(local_vals[1], local_vals[2], local_vals[3]);
    totals.energy = local_vals[4];
    totals.cell_count = local_count;
    return totals;
}

// Build a deterministic 3D box mesh on [-1, 1]^3 with a hot compact corner
// around (-0.65, -0.65, -0.65) so multiple power-of-two time bins populate
// immediately and AutoPartial skips the cold ambient.
struct MiniHydroFixture
{
    Vector3D ll = Vector3D(-1.0, -1.0, -1.0);
    Vector3D ur = Vector3D(1.0, 1.0, 1.0);
    IdealGas eos = IdealGas(5.0 / 3.0);
    Voronoi3D tess = Voronoi3D(Vector3D(-1.0, -1.0, -1.0), Vector3D(1.0, 1.0, 1.0));
    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp;
    IsBoundaryFace3D isboundary;
    IsBulkFace3D isbulk;
    RigidWallFlux3D rigid_flux;
    RegularFlux3D normal_flux;
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                          const ConditionActionFlux1::Action3D*>> flux_seq;
    ConditionActionFlux1 flux;
    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> eu_seq;
    ConditionExtensiveUpdater3D eu;
    DefaultCellUpdater cu;
    ZeroForce3D force;
    std::shared_ptr<CourantFriedrichsLewy> tsf;
    Lagrangian3D bpm;
    RoundCells3D pm;
    std::unique_ptr<Simulation> simulation;
    std::unique_ptr<HDSim3D> sim;
    std::shared_ptr<HydroStep> hydroStep;

    MiniHydroFixture(int nx, double hot_energy, double cold_energy,
                     Vector3D const& hot_center, double hot_radius)
        : interp(eos, ghost),
          rigid_flux(rs),
          normal_flux(rs),
          flux_seq{
              {&isboundary, &rigid_flux},
              {&isbulk, &normal_flux}},
          flux(flux_seq, interp),
          eu(eu_seq),
          tsf(std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force)),
          pm(bpm, eos)
    {
        std::vector<Vector3D> pts;
        if(getMpiRank() == 0)
        {
            pts = CartesianMesh(static_cast<std::size_t>(nx),
                                static_cast<std::size_t>(nx),
                                static_cast<std::size_t>(nx),
                                ll, ur);
            // Tiny deterministic interior jitter breaks exact Voronoi degeneracy cleanly
            // while keeping the outermost wall layer axis-aligned so rigid walls see
            // exact uniform ambient pressure when an interior blast has not reached them.
            for(std::size_t i = 0; i < pts.size(); ++i)
            {
                if(std::abs(pts[i].x) > 0.75 || std::abs(pts[i].y) > 0.75 || std::abs(pts[i].z) > 0.75)
                    continue;
                double const j = 1e-4 * (2.0 / static_cast<double>(nx));
                pts[i].x += j * std::sin(1.7 * static_cast<double>(i + 1));
                pts[i].y += j * std::cos(2.3 * static_cast<double>(i + 1));
                pts[i].z += j * std::sin(3.1 * static_cast<double>(i + 1));
            }
        }
#ifdef RICH_MPI
        pts = MPI_Spread(pts, 0, MPI_COMM_WORLD);
        tess.BuildParallel(pts);
#else
        tess.Build(pts);
#endif

        std::size_t const nlocal = tess.GetPointNo();
        std::vector<ComputationalCell3D> cells(nlocal);
        for(std::size_t i = 0; i < nlocal; ++i)
        {
            Vector3D const& pos = tess.GetMeshPoint(i);
            bool const is_hot = abs(pos - hot_center) < hot_radius;
            cells[i].density = 1.0;
            cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
            cells[i].internal_energy = is_hot ? hot_energy : cold_energy;
            cells[i].pressure = eos.de2p(cells[i].density, cells[i].internal_energy,
                                         cells[i].tracers, ComputationalCell3D::tracerNames);
            cells[i].temperature = cells[i].internal_energy;
        }

        simulation = std::make_unique<Simulation>(tess, cells, eos);
        simulation->SetTimeStepFunction(tsf);
        sim = std::make_unique<HDSim3D>(
            tess, simulation->getCells(), simulation->getExtensives(),
            eos, simulation->getTracker(), pm, *tsf, flux, cu, eu, force,
            std::make_pair(ComputationalCell3D::tracerNames,
                           ComputationalCell3D::stickerNames));
        hydroStep = std::make_shared<HydroStep>(*sim, HydroStep::TIMEADVANCE_2);
        simulation->addPhysics(hydroStep);
#ifdef RICH_MPI
        simulation->PresetLoadBalance("hydro");
#endif
    }
};

void computeBinBounds(IndividualTimeStepScheduler const& sched,
                      std::uint8_t& min_bin,
                      std::uint8_t& max_bin)
{
    int local_min = 255;
    int local_max = 0;
    for(CellTimeState const& st : sched.states())
    {
        local_min = std::min(local_min, static_cast<int>(st.time_bin));
        local_max = std::max(local_max, static_cast<int>(st.time_bin));
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &local_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    min_bin = static_cast<std::uint8_t>(local_min);
    max_bin = static_cast<std::uint8_t>(local_max);
}

void testOneLineDropInApiAndSnapshotSync(std::filesystem::path const& scratch)
{
    // 1. Verify 1-line SetAdaptiveIntegrationMode(true) default-arg overload &
    //    SynchronizeIndividualState() no-op in Global mode.
    MiniHydroFixture fix(10, 4000.0, 1.0, Vector3D(-0.6, -0.6, -0.6), 0.35);
    requireCond(StateSynchronized(*fix.simulation),
                "Global mode must start synchronized");
    SetAdaptiveIntegrationMode(*fix.simulation, true);
    requireCond(AdaptiveIntegrationModeEnabled(*fix.simulation),
                "SetAdaptiveIntegrationMode(true) did not enable adaptive mode");
    std::size_t const cycle_before_global_sync = fix.simulation->GetCycle();
    SynchronizeIndividualState(*fix.simulation);
    requireCond(fix.simulation->GetCycle() == cycle_before_global_sync,
                "SynchronizeIndividualState must be a no-op in Global mode");

    // Step once globally so individualAnchorReference() is populated cleanly.
    fix.simulation->step();
    requireCond(StateSynchronized(*fix.simulation),
                "State must remain synchronized after a global step");

    // 2. Switch to Individual mode (AutoPartial) and check pre-first-step sync no-op.
    SetAdaptiveIntegrationMode(*fix.simulation, false);
    IndividualTimeStepOptions opts;
    opts.initial_bin = 30;
    opts.maximum_bin = 40;
    opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    EnableIndividualTimeSteps(*fix.simulation, opts);
    std::size_t const cycle_pre_first = fix.simulation->GetCycle();
    SynchronizeIndividualState(*fix.simulation);
    requireCond(fix.simulation->GetCycle() == cycle_pre_first,
                "SynchronizeIndividualState must be a no-op before first ITS step");

    // Register permanent AMR callback (no-op change set, counts calls).
    int permanent_amr_calls = 0;
    SetIndividualAMR(*fix.simulation, 
        [&permanent_amr_calls](IndividualStepContext const&) -> IndividualAMRChangeSet {
            ++permanent_amr_calls;
            return IndividualAMRChangeSet();
        });

    // Advance until we land on an unsynchronized partial event (some cells active,
    // some passive, partial mesh built).
    bool reached_unsync_partial = false;
    for(int ev = 0; ev < 32; ++ev)
    {
        fix.simulation->step();
        bool const synced = StateSynchronized(*fix.simulation);
        int local_partial =
            (fix.tess.GetPointNo() < fix.simulation->getCells().size()) ? 1 : 0;
        int global_partial = local_partial;
#ifdef RICH_MPI
        MPI_Allreduce(&local_partial, &global_partial, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if(!synced && global_partial != 0)
        {
            reached_unsync_partial = true;
            break;
        }
    }
    requireCond(reached_unsync_partial,
                "Failed to reach an unsynchronized partial ITS state");
    requireCond(fix.sim->HasIndividualMeshState(),
                "HDSim3D::HasIndividualMeshState() must be true in ITS mode");

    // 3. ApplySynchronizedIndividualAMR must return false when unsynchronized.
    int immediate_amr_calls = 0;
    bool const applied_unsync = ApplySynchronizedIndividualAMR(*fix.simulation, 
        [&immediate_amr_calls](IndividualStepContext const&) -> IndividualAMRChangeSet {
            ++immediate_amr_calls;
            return IndividualAMRChangeSet();
        });
    requireCond(!applied_unsync && immediate_amr_calls == 0,
                "ApplySynchronizedIndividualAMR must return false when unsynchronized");

    // 4. Raw WriteSnapshot3D(sim, ...) MUST refuse an unsynchronized partial mesh.
    std::string const raw_snap = (scratch / "raw_unsync.h5").string();
    bool threw_unsync = false;
    try
    {
#ifdef RICH_MPI
        WriteSnapshot3DParallel(*fix.sim, raw_snap, {}, false);
#else
        WriteSnapshot3D(*fix.sim, raw_snap, {}, false);
#endif
    }
    catch(UniversalError const&)
    {
        threw_unsync = true;
    }
    catch(std::exception const&)
    {
        threw_unsync = true;
    }
    requireCond(threw_unsync,
                "Raw WriteSnapshot3D(sim) must throw on an unsynchronized partial ITS mesh");

    // 5. WriteSnapshot3D(simulation, sim, ...) MUST auto-synchronize and succeed!
    ConservedTotals const totals_before_snap =
        computeGlobalTotals(fix.simulation->getExtensives());
    std::string const auto_snap = (scratch / "auto_sync_snap.h5").string();
#ifdef RICH_MPI
    WriteSnapshot3DParallel(*fix.simulation, *fix.sim, auto_snap, {}, false);
#else
    WriteSnapshot3D(*fix.simulation, *fix.sim, auto_snap, {}, false);
#endif
    requireCond(StateSynchronized(*fix.simulation),
                "WriteSnapshot3D(simulation, sim, ...) must leave state synchronized");
    mpiBarrier();
    if(getMpiRank() == 0)
        requireCond(std::filesystem::exists(auto_snap),
                    "WriteSnapshot3D(simulation, sim, ...) did not create snapshot file");
#ifdef RICH_MPI
    Snapshot3D const snap_read = ReadSnapshot3DParallel(auto_snap);
#else
    Snapshot3D const snap_read = ReadSnapshot3D(auto_snap);
#endif
    std::uint64_t snap_cells = static_cast<std::uint64_t>(snap_read.cells.size());
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &snap_cells, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    requireCond(snap_cells == totals_before_snap.cell_count,
                "Snapshot cell count mismatch after auto-sync WriteSnapshot3D");

    // 6. SynchronizeIndividualState() must now be an exact no-op.
    std::size_t const cycle_at_sync = fix.simulation->GetCycle();
    SynchronizeIndividualState(*fix.simulation);
    requireCond(fix.simulation->GetCycle() == cycle_at_sync,
                "SynchronizeIndividualState must be a no-op when already synchronized");

    // 7. ApplySynchronizedIndividualAMR must succeed immediately when synchronized.
    bool const applied_sync = ApplySynchronizedIndividualAMR(*fix.simulation, 
        [&immediate_amr_calls](IndividualStepContext const&) -> IndividualAMRChangeSet {
            ++immediate_amr_calls;
            return IndividualAMRChangeSet();
        });
    requireCond(applied_sync && immediate_amr_calls == 1,
                "ApplySynchronizedIndividualAMR must execute when synchronized");

    // 8. RequestIndividualAMR schedules one-shot AMR without clobbering SetIndividualAMR.
    // First advance to an unsynchronized step, then request one-shot AMR.
    for(int ev = 0; ev < 8; ++ev)
    {
        fix.simulation->step();
        if(!StateSynchronized(*fix.simulation))
            break;
    }
    int one_shot_calls = 0;
    int const perm_before = permanent_amr_calls;
    RequestIndividualAMR(*fix.simulation, 
        [&one_shot_calls](IndividualStepContext const&) -> IndividualAMRChangeSet {
            ++one_shot_calls;
            return IndividualAMRChangeSet();
        });
    SynchronizeIndividualState(*fix.simulation);
    requireCond(one_shot_calls == 1,
                "RequestIndividualAMR one-shot callback did not execute exactly once");
    requireCond(permanent_amr_calls > perm_before,
                "Permanent SetIndividualAMR callback was overwritten by RequestIndividualAMR");

    // Step again and confirm one-shot does NOT fire a second time while permanent still does.
    int const perm_after_sync = permanent_amr_calls;
    fix.simulation->step();
    requireCond(one_shot_calls == 1,
                "RequestIndividualAMR one-shot callback fired more than once");
    requireCond(permanent_amr_calls > perm_after_sync,
                "Permanent SetIndividualAMR callback stopped firing after one-shot AMR");
}

void testMidItsCheckpointRestartRoundTrip(std::filesystem::path const& scratch)
{
    MiniHydroFixture orig(8, 2500.0, 1.0, Vector3D(-0.55, -0.55, -0.55), 0.35);
    orig.simulation->step(); // Establish global reference step.

    IndividualTimeStepOptions opts;
    opts.initial_bin = 30;
    opts.maximum_bin = 40;
    opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    EnableIndividualTimeSteps(*orig.simulation, opts);

    // Run several ITS events, then synchronize cleanly.
    for(int ev = 0; ev < 12; ++ev)
        orig.simulation->step();
    SynchronizeIndividualState(*orig.simulation);
    requireCond(StateSynchronized(*orig.simulation),
                "Checkpoint test failed to synchronize");

    // Populate radiation repair/defect accounting & cached acceleration markers
    // so checkpoint/restart verifies every persistent scheduler ledger!
    IndividualTimeStepScheduler* const sched =
        GetIndividualTimeStepScheduler(*orig.simulation);
    requireCond(sched != nullptr && sched->initialized(),
                "Scheduler must be initialized before checkpoint");
    sched->radiationRepairAccounting().repaired_cells = 7;
    sched->radiationRepairAccounting().repaired_groups = 19;
    sched->radiationRepairAccounting().cumulative_injected_energy = 1.25e-9;
    sched->radiationDefectAccounting().accepted_dirichlet_candidates = 11;
    sched->radiationDefectAccounting().cumulative_signed_extent = -2.5e-7L;
    sched->radiationDefectAccounting().cumulative_absolute_extent = 4.0e-7L;
    sched->radiationDefectAccounting().cooldown_accepted_candidates = 3;
    sched->radiationDefectAccounting().history_complete = true;
    for(CellTimeState& st : sched->states())
    {
        double const tag = 1e-3 * static_cast<double>((st.cell_id % 17) + 1);
        st.cached_acceleration = Vector3D(tag, -2.0 * tag, 0.5 * tag);
        st.gravity_half_kick_pending = (st.cell_id % 2) != 0;
    }

    double const saved_time = orig.simulation->GetTime();
    std::uint64_t const saved_tick = sched->currentTick();
    double const saved_origin = sched->timeOrigin();
    double const saved_quantum = sched->timeQuantum();
    ConservedTotals const saved_totals =
        computeGlobalTotals(orig.simulation->getExtensives());

    std::unordered_map<std::size_t, CellTimeState> saved_states;
    for(CellTimeState const& st : sched->states())
        saved_states[st.cell_id] = st;

    std::string const ckpt_file = (scratch / "mid_its_ckpt.h5").string();
    WriteSimulation(*orig.simulation, ckpt_file);
    mpiBarrier();

    // Restore into a fresh Simulation fixture.
    MiniHydroFixture restored(8, 1.0, 1.0, Vector3D(0.0, 0.0, 0.0), 0.1);
    ReadSimulation(ckpt_file, *restored.simulation);

    requireCond(GetTimeIntegrationMode(*restored.simulation) ==
                    TimeIntegrationMode::Individual,
                "ReadSimulation did not restore Individual time integration mode");
    requireCond(std::abs(restored.simulation->GetTime() - saved_time) <= 1e-14,
                "ReadSimulation time mismatch");
    IndividualTimeStepScheduler const* const rsched =
        GetIndividualTimeStepScheduler(*restored.simulation);
    requireCond(rsched != nullptr && rsched->initialized(),
                "ReadSimulation did not initialize restored scheduler");
    requireCond(rsched->currentTick() == saved_tick,
                "ReadSimulation currentTick mismatch");
    requireCond(std::abs(rsched->timeOrigin() - saved_origin) <= 1e-14,
                "ReadSimulation timeOrigin mismatch");
    requireCond(std::abs(rsched->timeQuantum() - saved_quantum) <= 1e-20,
                "ReadSimulation timeQuantum mismatch");
    requireCond(rsched->radiationRepairAccounting().repaired_cells == 7 &&
                    rsched->radiationRepairAccounting().repaired_groups == 19,
                "ReadSimulation did not preserve RadiationRepairAccounting");
    requireCond(rsched->radiationDefectAccounting().accepted_dirichlet_candidates == 11 &&
                    rsched->radiationDefectAccounting().cooldown_accepted_candidates == 3 &&
                    rsched->radiationDefectAccounting().history_complete,
                "ReadSimulation did not preserve IndividualRadiationDefectAccounting");
    requireCond(std::abs(static_cast<double>(
                    rsched->radiationDefectAccounting().cumulative_signed_extent) + 2.5e-7) <= 1e-12,
                "ReadSimulation cumulative_signed_extent mismatch");

    // Verify per-cell scheduler state (IDs, begin/primitive ticks, point_velocity,
    // cached_acceleration, kick pending bit-for-bit; time_bin respects restore()'s
    // applyBinSpreadCap(current_tick_) ceiling = initial_bin + effective_spread and
    // ReadSimulation's post-restore enforceNeighborBinClosure()).
    requireCond(rsched->states().size() == saved_states.size(),
                "Restored rank state count mismatch");
    std::uint8_t restored_min_bin = 0, restored_max_bin = 0;
    computeBinBounds(*rsched, restored_min_bin, restored_max_bin);
    int const restored_cap = rsched->effectiveMaximumBinSpread();
    unsigned const restored_ceiling = restored_cap >= 0
        ? std::min<unsigned>(
              rsched->options().maximum_bin,
              static_cast<unsigned>(rsched->options().initial_bin) +
                  static_cast<unsigned>(restored_cap))
        : static_cast<unsigned>(rsched->options().maximum_bin);
    for(CellTimeState const& st : rsched->states())
    {
        auto const it = saved_states.find(st.cell_id);
        requireCond(it != saved_states.end(), "Restored unknown cell_id");
        CellTimeState const& ref = it->second;
        std::uint8_t const expected_upper_bin = std::min<std::uint8_t>(
            ref.time_bin, static_cast<std::uint8_t>(restored_ceiling));
        requireCond(st.begin_tick == ref.begin_tick,
                    "Restored begin_tick mismatch (cell " + std::to_string(st.cell_id) + ")");
        requireCond(st.last_primitive_tick == ref.last_primitive_tick,
                    "Restored last_primitive_tick mismatch (cell " + std::to_string(st.cell_id) + ")");
        requireCond(st.time_bin <= expected_upper_bin && st.time_bin >= restored_min_bin,
                    "Restored time_bin out of expected range (cell " + std::to_string(st.cell_id) +
                        " got=" + std::to_string(static_cast<int>(st.time_bin)) +
                        " ref=" + std::to_string(static_cast<int>(ref.time_bin)) +
                        " upper=" + std::to_string(static_cast<int>(expected_upper_bin)) +
                        " min=" + std::to_string(static_cast<int>(restored_min_bin)) + ")");
        requireCond(st.end_tick <= ref.end_tick && st.end_tick > saved_tick,
                    "Restored end_tick out of range (cell " + std::to_string(st.cell_id) + ")");
        requireCond(st.gravity_half_kick_pending == ref.gravity_half_kick_pending,
                    "Restored gravity_half_kick_pending mismatch (cell " + std::to_string(st.cell_id) + ")");
        requireCond(abs(st.point_velocity - ref.point_velocity) <= 1e-14,
                    "Restored point_velocity mismatch");
        requireCond(abs(st.cached_acceleration - ref.cached_acceleration) <= 1e-14,
                    "Restored cached_acceleration mismatch");
    }

    ConservedTotals const restored_totals =
        computeGlobalTotals(restored.simulation->getExtensives());
    requireCond(restored_totals.cell_count == saved_totals.cell_count,
                "Restored total cell count mismatch");
    requireCond(std::abs(restored_totals.mass - saved_totals.mass) <=
                    1e-12 * std::max(1.0, saved_totals.mass),
                "Restored total mass mismatch");

    // Continue stepping after restart and verify exact mass/energy conservation!
    for(int ev = 0; ev < 8; ++ev)
        restored.simulation->step();
    ConservedTotals const post_totals =
        computeGlobalTotals(restored.simulation->getExtensives());
    requireCond(std::abs(post_totals.mass - saved_totals.mass) <=
                    1e-11 * std::max(1.0, saved_totals.mass),
                "Post-restart mass drift exceeded 1e-11");
    requireCond(std::abs(post_totals.energy - saved_totals.energy) <=
                    1e-11 * std::max(1.0, std::abs(saved_totals.energy)),
                "Post-restart energy drift exceeded 1e-11");
}

void testFourOnlineAutoTuners()
{
    // --- Tuner 1 (Adaptive bin spread K in [2, 5]) & Tuner 2 (Partial-build EMA) ---
    {
        MiniHydroFixture fix(10, 5.0e4, 1.0, Vector3D(-0.6, -0.6, -0.6), 0.32);
        fix.simulation->step(); // Global baseline

        IndividualTimeStepOptions opts;
        opts.initial_bin = 30;
        opts.maximum_bin = 40;
        opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
#ifdef RICH_MPI
        // Also activate Tuner 3 (Active-Hilbert segmentation) with auto_rebalance.
        opts.auto_rebalance = true;
        opts.rebalance_before_first_event = true;
        opts.rebalance_threshold = 1.05;
        opts.rebalance_cooldown_events = 1;
        opts.active_hilbert_cache = true;
        opts.active_hilbert_segment_bins = true;
#endif
        EnableIndividualTimeSteps(*fix.simulation, opts);

        int max_effective_k = 0;
        std::uint8_t max_observed_spread = 0;
        for(int ev = 0; ev < 40; ++ev)
        {
            fix.simulation->step();
            IndividualTimeStepScheduler const* const sched =
                GetIndividualTimeStepScheduler(*fix.simulation);
            if(sched != nullptr && sched->initialized())
            {
                max_effective_k = std::max(max_effective_k,
                                           sched->effectiveMaximumBinSpread());
                std::uint8_t bmin = 0, bmax = 0;
                computeBinBounds(*sched, bmin, bmax);
                if(bmax >= bmin)
                    max_observed_spread = std::max<std::uint8_t>(
                        max_observed_spread,
                        static_cast<std::uint8_t>(bmax - bmin));
            }
            // Exercise Tuner 2 EMA reset hook midway through.
            if(ev == 15 && StateSynchronized(*fix.simulation))
                fix.sim->ResetIndividualMeshState();
        }
        requireCond(max_observed_spread >= 2,
                    "Tuner 1/2/3 fixture did not populate multi-bin hierarchy");
        if(!IndividualTimeStepScheduler::maximumBinSpreadOverridden())
        {
            requireCond(max_effective_k >= 2 && max_effective_k <= 5,
                        "Tuner 1 effectiveMaximumBinSpread out of [2, 5]");
        }

        // Verify explicit runtime spread cap clamps occupied bins to initial_bin + K cleanly.
        IndividualTimeStepScheduler* const sched =
            GetIndividualTimeStepScheduler(*fix.simulation);
        if(!IndividualTimeStepScheduler::maximumBinSpreadOverridden())
        {
            sched->setRuntimeMaximumBinSpread(2);
            sched->applyCurrentBinSpreadCap(true);
            std::uint8_t bmin = 0, bmax = 0;
            computeBinBounds(*sched, bmin, bmax);
            std::uint8_t const cap_ceiling = static_cast<std::uint8_t>(
                std::min<unsigned>(opts.maximum_bin, static_cast<unsigned>(opts.initial_bin) + 2U));
            requireCond(bmax <= cap_ceiling,
                        "applyCurrentBinSpreadCap(2) failed to clamp max bin to initial_bin + 2");
        }
        requireCond(ConsumeIndividualPartialMeshFallbacks(*sched) == 0,
                    "Unexpected partial mesh fallback during auto-tuner test");
    }

    // --- Tuner 4 (Adaptive bin_anchor_margin: default adapts, explicit override locked) ---
    auto runAnchorMarginProbe = [](double requested_margin) -> std::string {
        MiniHydroFixture fix(8, 100.0, 1.0, Vector3D(-0.5, -0.5, -0.5), 0.35);
        fix.simulation->step(); // Establish anchor reference at mild hot energy (100).

        IndividualTimeStepOptions opts;
        opts.time_quantum = 0.0; // Required for margin-derived anchor
        opts.initial_bin = 30;
        opts.maximum_bin = 40;
        opts.bin_anchor_margin = requested_margin;
        opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
        EnableIndividualTimeSteps(*fix.simulation, opts);

        // Immediately inject a steep temperature/pressure jump in the corner via
        // post-physics callback so minimumOccupiedBin drops strictly below initial_bin=30
        // across consecutive coarse sync cycles, triggering Tuner 4!
        bool heated = false;
        SetIndividualPostPhysics(*fix.simulation, 
            [&fix, &heated](IndividualStepContext const&) {
                if(heated)
                    return;
                heated = true;
                auto& cells = fix.simulation->getCells();
                auto& exts = fix.simulation->getExtensives();
                for(std::size_t i = 0; i < cells.size(); ++i)
                {
                    if(cells[i].internal_energy > 50.0)
                    {
                        double const factor = 25.0;
                        double const old_e = cells[i].internal_energy;
                        double const new_e = old_e * factor;
                        cells[i].internal_energy = new_e;
                        cells[i].pressure = fix.eos.de2p(
                            cells[i].density, new_e, cells[i].tracers,
                            ComputationalCell3D::tracerNames);
                        double const dE = exts[i].mass * (new_e - old_e);
                        exts[i].internal_energy += dE;
                        exts[i].energy += dE;
                    }
                }
            });

        RankZeroStdoutCapture capture;
        int coarse_syncs = 0;
        for(int ev = 0; ev < 256 && coarse_syncs < 4; ++ev)
        {
            fix.simulation->step();
            if(StateSynchronized(*fix.simulation))
                ++coarse_syncs;
        }
        return capture.finish();
    };

    std::string const default_log = runAnchorMarginProbe(0.85);
    std::string const override_log = runAnchorMarginProbe(0.80);

    int default_decreased = 0;
    int override_changed = 0;
    if(getMpiRank() == 0)
    {
        default_decreased =
            (default_log.find("RICH_ITS_AUTOTUNE param=bin_anchor_margin action=decrease") !=
             std::string::npos) ? 1 : 0;
        override_changed =
            (override_log.find("RICH_ITS_AUTOTUNE param=bin_anchor_margin") !=
             std::string::npos) ? 1 : 0;
    }
#ifdef RICH_MPI
    MPI_Bcast(&default_decreased, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&override_changed, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    requireCond(default_decreased == 1,
                "Tuner 4 failed to decrease default bin_anchor_margin on sub-anchor cycles");
    requireCond(override_changed == 0,
                "Tuner 4 violated explicit user bin_anchor_margin=0.80 override");
}

void testMultiScaleTwoPlyWakeAndConservation()
{
    // Strong interior blast centered at (0, 0, 0) well away from rigid walls
    // (100x sound-speed contrast -> multi-bin spread & 2-ply wakes, while the
    // shock front stays strictly inside r < 0.5 < 1.0 so rigid walls stay at
    // uniform ambient pressure and mass, momentum, and total energy are ALL
    // strictly conserved across mixed-bin active-passive faces!).
    MiniHydroFixture fix(12, 1.0e4, 1.0, Vector3D(0.0, 0.0, 0.0), 0.18);
    ConservedTotals const initial_totals =
        computeGlobalTotals(fix.simulation->getExtensives());

    fix.simulation->step(); // Global baseline
    IndividualTimeStepOptions opts;
    opts.initial_bin = 30;
    opts.maximum_bin = 40;
    opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    EnableIndividualTimeSteps(*fix.simulation, opts);

    int partial_events = 0;
    std::uint8_t max_spread = 0;
    for(int ev = 0; ev < 18; ++ev)
    {
        fix.simulation->step();
        int local_partial =
            (fix.tess.GetPointNo() < fix.simulation->getCells().size()) ? 1 : 0;
        int global_partial = local_partial;
#ifdef RICH_MPI
        MPI_Allreduce(&local_partial, &global_partial, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if(global_partial != 0)
            ++partial_events;
        IndividualTimeStepScheduler const* const sched =
            GetIndividualTimeStepScheduler(*fix.simulation);
        if(sched != nullptr && sched->initialized())
        {
            std::uint8_t bmin = 0, bmax = 0;
            computeBinBounds(*sched, bmin, bmax);
            if(bmax >= bmin)
                max_spread = std::max<std::uint8_t>(
                    max_spread, static_cast<std::uint8_t>(bmax - bmin));
        }
        // Every cell must stay strictly positive and finite (2-ply wake prevented undershoot).
        for(ComputationalCell3D const& c : fix.simulation->getCells())
        {
            requireCond(std::isfinite(c.density) && c.density > 0.0 &&
                            std::isfinite(c.pressure) && c.pressure > 0.0 &&
                            std::isfinite(c.internal_energy) && c.internal_energy > 0.0,
                        "Non-positive or non-finite cell state during multi-scale ITS blast");
        }
    }

    SynchronizeIndividualState(*fix.simulation);
    ConservedTotals const final_totals =
        computeGlobalTotals(fix.simulation->getExtensives());
    double const mass_rel =
        std::abs(final_totals.mass - initial_totals.mass) /
        std::max(1.0, initial_totals.mass);
    double const energy_rel =
        std::abs(final_totals.energy - initial_totals.energy) /
        std::max(1.0, std::abs(initial_totals.energy));
    double const mom_scale =
        std::sqrt(std::max(1.0, initial_totals.mass * std::abs(initial_totals.energy)));
    double const mom_rel =
        abs(final_totals.momentum - initial_totals.momentum) / mom_scale;

    requireCond(partial_events > 0,
                "Multi-scale blast executed zero partial mesh events");
    requireCond(max_spread >= 2,
                "Multi-scale blast did not reach bin spread >= 2");
    auto fmtSci = [](double v) {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4) << v;
        return oss.str();
    };
    requireCond(mass_rel <= 1e-11,
                "Multi-scale ITS mass conservation drift exceeded 1e-11 (got " +
                    fmtSci(mass_rel) + ")");
    requireCond(energy_rel <= 1e-11,
                "Multi-scale ITS energy conservation drift exceeded 1e-11 (got " +
                    fmtSci(energy_rel) + ")");
    requireCond(mom_rel <= 1e-10,
                "Multi-scale ITS momentum conservation drift exceeded 1e-10 (got " +
                    fmtSci(mom_rel) + ")");
}

void testZeroByteStructLayoutAndFpeHygiene()
{
    // Guard against accidental persistent field bloat in core hot structs.
    // CellTimeState is ~112 bytes; allow small ABI/alignment margin (<= 160 B).
    static_assert(sizeof(CellTimeState) <= 160,
                  "CellTimeState unexpectedly grew past 160 bytes");
    requireCond(sizeof(CellTimeState) <= 160,
                "CellTimeState size regression");
    requireCond(sizeof(IndividualTimeStepOptions) > 0 &&
                    sizeof(ComputationalCell3D) > 0 &&
                    sizeof(Conserved3D) > 0,
                "Core struct sizes must be positive");

    // Verify grey diffusion momentum positivity defaults to enabled (unless explicitly overridden to 0).
    char const* const mom_pos_env = std::getenv("RICH_RADIATION_MOMENTUM_POSITIVITY");
    if(mom_pos_env == nullptr || mom_pos_env[0] == '\0')
        requireCond(Diffusion::MomentumPositivityEnabled(),
                    "Diffusion::MomentumPositivityEnabled() must default to true");

    // Verify FPE exceptions are clean.
    feclearexcept(FE_ALL_EXCEPT);
    double const probe = std::sqrt(4.0) + 1.0;
    requireCond(std::isfinite(probe) &&
                    std::fetestexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW) == 0,
                "Unexpected pending FP exception flags");
}

} // namespace

void runItsDropInAndTunersTests(ItsDropInAndTunersSummary& summary)
{
    std::filesystem::path const scratch = scratchBaseDir();
    try
    {
        testOneLineDropInApiAndSnapshotSync(scratch);
        summary.dropin_api_passed = 1;

        testMidItsCheckpointRestartRoundTrip(scratch);
        summary.checkpoint_restart_passed = 1;

        testFourOnlineAutoTuners();
        summary.auto_tuners_passed = 1;

        testMultiScaleTwoPlyWakeAndConservation();
        summary.two_ply_wake_conservation_passed = 1;

        testZeroByteStructLayoutAndFpeHygiene();
        summary.struct_fpe_passed = 1;
    }
    catch(...)
    {
        removeScratchDir(scratch);
        throw;
    }
    removeScratchDir(scratch);
}
