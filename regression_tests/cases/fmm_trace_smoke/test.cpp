#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/3D/GeometryCommon/RoundGrid3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/simple_io.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#ifndef RICH_MPI
#error "fmm_trace_smoke exercises the MPI FMM trace and needs an MPI build"
#endif
#include <mpi.h>

// Runs the production self-gravity adapter (FastMultipoleAcceleration3D with
// distributed options) for a few hydro steps on a small self-gravitating
// sphere, so that the per-solve fmm_solve_trace line and its collectives run,
// including the LET reuse diagnostics.  The default check function parses the
// trace in fmm_trace_smoke_rank0.log.  Optional RICH_INDIVIDUAL_MODE
// ('global', 'full', 'full-variable', or 'partial') and RICH_TEST_FINAL_TIME
// enable single-timestep vs individual-timestep state comparison.

namespace
{
std::size_t EnvironmentSize(char const* name, std::size_t fallback)
{
    char const* value = std::getenv(name);
    if(value == nullptr || value[0] == '\0')
        return fallback;
    std::string const text(value);
    for(char const ch : text)
        if(ch < '0' || ch > '9')
            throw std::invalid_argument(std::string("Invalid integer value for ") + name);
    std::size_t consumed = 0;
    unsigned long long const parsed = std::stoull(text, &consumed);
    if(consumed != text.size())
        throw std::invalid_argument(std::string("Invalid integer value for ") + name);
    return static_cast<std::size_t>(parsed);
}

double EnvironmentDouble(char const* name, double fallback)
{
    char const* value = std::getenv(name);
    if(value == nullptr || value[0] == '\0')
        return fallback;
    std::string const text(value);
    std::size_t consumed = 0;
    double const parsed = std::stod(text, &consumed);
    if(consumed != text.size() || !std::isfinite(parsed))
        throw std::invalid_argument(std::string("Invalid floating-point value for ") + name);
    return parsed;
}

bool EnvironmentSet(char const* name)
{
    char const* value = std::getenv(name);
    return value != nullptr && value[0] != '\0';
}

struct IndividualTerminalTarget
{
    std::uint64_t tick = 0;
    double time_origin = 0;
    double represented_time = 0;
    double time_quantum = 0;
};

bool GetIndividualTerminalTarget(Simulation& simulation, double final_time,
                                 IndividualTerminalTarget& target)
{
    IndividualTimeStepScheduler* scheduler =
        GetIndividualTimeStepScheduler(simulation);
    if(scheduler == nullptr || !scheduler->initialized())
        return false;

    long double const relative_tick =
        (static_cast<long double>(final_time) - scheduler->timeOrigin()) /
        scheduler->timeQuantum();
    if(!(std::isfinite(relative_tick) && relative_tick >= 0) ||
       relative_tick > static_cast<long double>(
           std::numeric_limits<std::uint64_t>::max()))
        throw std::runtime_error(
            "requested final time is outside the individual tick timeline");
    target.tick = static_cast<std::uint64_t>(std::round(relative_tick));
    target.time_origin = scheduler->timeOrigin();
    target.time_quantum = scheduler->timeQuantum();
    target.represented_time = target.time_origin +
        target.time_quantum * static_cast<double>(target.tick);
    return true;
}

bool PrepareIndividualTerminalEvent(
    Simulation& simulation, IndividualTerminalTarget const& target)
{
    IndividualTimeStepScheduler* scheduler =
        GetIndividualTimeStepScheduler(simulation);
    if(scheduler == nullptr || !scheduler->initialized())
        throw std::logic_error(
            "individual terminal event requires an initialized scheduler");
    if(target.tick <= scheduler->currentTick())
        return false;

    unsigned long long clamped = static_cast<unsigned long long>(
        scheduler->clampToTerminalTick(target.tick));
    MPI_Allreduce(MPI_IN_PLACE, &clamped, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
    if(clamped > 0)
    {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if(rank == 0)
            std::clog << "INDIVIDUAL_TERMINAL_EVENT_CLAMP"
                      << " terminal_tick=" << target.tick
                      << " represented_time=" << std::setprecision(17)
                      << target.represented_time
                      << " clamped_cells=" << clamped << std::endl;
    }
    return true;
}

bool IsCanonicalFullMeshGlobal(Tessellation3D const& tess,
                               std::size_t owned_count)
{
    bool identity_mesh = tess.GetPointNo() == owned_count;
    auto const& final_map = tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; identity_mesh && i < owned_count; ++i)
    {
        auto const mapped = final_map.find(i);
        identity_mesh = mapped != final_map.end() && mapped->second == i;
    }
    int ok_local = identity_mesh ? 1 : 0;
    int ok_global = 0;
    MPI_Allreduce(&ok_local, &ok_global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return ok_global != 0;
}

void RestoreCanonicalFullMeshIfNeeded(Voronoi3D& tess,
                                      Simulation const& simulation)
{
    std::size_t const final_owned_count = simulation.getExtensives().size();
    if(IsCanonicalFullMeshGlobal(tess, final_owned_count))
        return;

    std::vector<Vector3D> final_points = CommittedGeneratorPoints(simulation);
    int valid_local = final_points.size() == final_owned_count ? 1 : 0;
    int valid_global = 0;
    MPI_Allreduce(&valid_local, &valid_global, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(valid_global == 0)
        throw std::runtime_error(
            "Final partial mesh lost canonical generator positions");
    tess.BuildParallel(final_points, true, true);
}

// Plummer sphere of mass M and scale a, with P = K rho^(5/3).
double plummerDensity(double r, double M, double a)
{
    return 3.0 * M / (4.0 * M_PI * a * a * a) *
        std::pow(1.0 + r * r / (a * a), -2.5);
}

std::vector<ComputationalCell3D> makeCells(const Tessellation3D& tess,
                                           const IdealGas& eos,
                                           double M, double a, double K)
{
    std::vector<ComputationalCell3D> cells(tess.GetPointNo());
    for(std::size_t i = 0; i < cells.size(); ++i)
    {
        const double r = abs(tess.GetMeshPoint(i));
        cells[i].density = std::max(plummerDensity(r, M, a), 1e-6);
        cells[i].pressure = K * std::pow(cells[i].density, 5.0 / 3.0);
        cells[i].internal_energy = eos.dp2e(cells[i].density,
            cells[i].pressure, cells[i].tracers,
            ComputationalCell3D::tracerNames);
    }
    return cells;
}

struct StateSummary
{
    double total_mass = 0.0;
    double total_internal_energy = 0.0;
    double total_kinetic_energy = 0.0;
    double total_energy = 0.0;
    double density_l2 = 0.0;
    double plummer_l1 = 0.0;
    double plummer_l2 = 0.0;
    bool all_finite = true;
};

StateSummary computeStateSummary(const Tessellation3D& tess,
                                 const Simulation& simulation,
                                 double M, double a)
{
    const std::size_t owned = tess.GetPointNo();
    const auto& cells = simulation.getCells();
    const auto& extensives = simulation.getExtensives();
    if(owned > cells.size() || owned > extensives.size())
        throw std::logic_error(
            "fmm_trace_smoke: owned mesh points exceed cell/extensive storage");

    double local[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int local_finite = 1;
    for(std::size_t i = 0; i < owned; ++i)
    {
        const double vol = tess.GetVolume(i);
        const double r = abs(tess.GetCellCM(i));
        const double rho = cells[i].density;
        const double rho0 = std::max(plummerDensity(r, M, a), 1e-6);
        const double diff = rho - rho0;
        const double mass = extensives[i].mass;
        const double uint_e = extensives[i].internal_energy;
        const double v2 = ScalarProd(cells[i].velocity, cells[i].velocity);
        const double ekin = 0.5 * mass * v2;
        const double etot = extensives[i].energy;
        if(!std::isfinite(vol) || !std::isfinite(rho) || !std::isfinite(mass) ||
           !std::isfinite(uint_e) || !std::isfinite(ekin) || !std::isfinite(etot))
            local_finite = 0;
        local[0] += mass;
        local[1] += uint_e;
        local[2] += ekin;
        local[3] += etot;
        local[4] += vol * rho * rho;
        local[5] += vol * std::abs(diff);
        local[6] += vol * diff * diff;
    }

    double global[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int global_finite = 0;
    MPI_Allreduce(local, global, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_finite, &global_finite, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);

    StateSummary summary;
    summary.total_mass = global[0];
    summary.total_internal_energy = global[1];
    summary.total_kinetic_energy = global[2];
    summary.total_energy = global[3];
    summary.density_l2 = global[4] > 0.0 ? std::sqrt(global[4]) : 0.0;
    summary.plummer_l1 = global[5];
    summary.plummer_l2 = global[6] > 0.0 ? std::sqrt(global[6]) : 0.0;
    summary.all_finite = global_finite != 0 &&
        std::isfinite(summary.total_mass) &&
        std::isfinite(summary.total_energy) &&
        std::isfinite(summary.density_l2);
    return summary;
}
}

int main(void)
{
    MPI_Init(NULL, NULL);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const double G = 1.0;
    const double M = 1.0;
    const double a = 1.0;
    const double K = 0.3;
    const double width = 8.0;
    const std::size_t pointCount =
        EnvironmentSize("RICH_TEST_POINT_COUNT", 20000);
    const int steps = static_cast<int>(EnvironmentSize("RICH_TEST_STEPS", 3));
    const double initial_dt = EnvironmentDouble("RICH_TEST_INITIAL_DT", 1.0);
    if(!(initial_dt > 0.0))
        throw std::invalid_argument("RICH_TEST_INITIAL_DT must be positive");

    const bool has_custom_final_time = EnvironmentSet("RICH_TEST_FINAL_TIME");
    char const* individual_mode_env = std::getenv("RICH_INDIVIDUAL_MODE");
    std::string mode_name =
        (individual_mode_env != nullptr && individual_mode_env[0] != '\0') ?
        std::string(individual_mode_env) : std::string("global");
    bool const individual_enabled = mode_name != "global";
    if(individual_enabled && mode_name != "full" &&
       mode_name != "full-variable" && mode_name != "partial")
        throw std::invalid_argument(
            "RICH_INDIVIDUAL_MODE must be 'global', 'full', 'full-variable', or 'partial'");

    bool const use_final_time = individual_enabled || has_custom_final_time;
    double const final_time = has_custom_final_time ?
        EnvironmentDouble("RICH_TEST_FINAL_TIME", 0.1) : 0.1;
    if(use_final_time && !(final_time > 0.0))
        throw std::invalid_argument("RICH_TEST_FINAL_TIME must be positive");
    std::size_t const max_cycles = EnvironmentSize(
        "RICH_TEST_MAX_CYCLES", std::numeric_limits<std::size_t>::max());

    const Vector3D ll(-width, -width, -width), ur(width, width, width);
    Voronoi3D tess(ll, ur);
    std::vector<Vector3D> points;
    if(rank == 0)
    {
        points = RandSphereR(pointCount * 3 / 4, ll, ur, 0, 2.0 * a);
        const std::vector<Vector3D> outer =
            RandSphereR2(pointCount - points.size(), ll, ur, 2.0 * a, 0.9 * width);
        points.insert(points.end(), outer.begin(), outer.end());
    }
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
    points = RoundGrid3D(points, ll, ur, 10);
    tess.BuildParallel(points);

    IdealGas eos(5.0 / 3.0);
    std::vector<ComputationalCell3D> initial = makeCells(tess, eos, M, a, K);

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);
    Lagrangian3D bpm;
    RoundCells3D pm(bpm, eos);
    DefaultCellUpdater cu;
    RigidWallFlux3D rigidflux(rs);
    RegularFlux3D regularFlux(rs);
    IsBoundaryFace3D boundaryFace;
    IsBulkFace3D bulkFace;
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                          const ConditionActionFlux1::Action3D*>> fluxes;
    fluxes.push_back(std::make_pair(&boundaryFace, &rigidflux));
    fluxes.push_back(std::make_pair(&bulkFace, &regularFlux));
    ConditionActionFlux1 fc(fluxes, interp);
    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> updates;
    ConditionExtensiveUpdater3D eu(updates);

    // The production settings of the TDE runs.  The three-argument adapter
    // turns the trace on (emitSolveTrace) without RICH_FMM_TRACE.
    FmmGravityOptions fmmOptions;
    fmmOptions.expansionOrder = 2;
    fmmOptions.thetaCritical = 1.0;
    fmmOptions.leafCapacity = 64;
    FmmDistributedOptions distributed;
    distributed.emitSolveTrace = true;
    distributed.letStalenessDiagnostics = true;
    // The staleness diagnostics require the persistent local tree (the
    // default); stated here because the test depends on it.
    distributed.persistentLocalTreeTopology = true;
    FastMultipoleAcceleration3D acc(fmmOptions, distributed, G);
    ConservativeForce3D force(acc);

    auto tsf = std::make_shared<CourantFriedrichsLewy>(
        0.25, 1, force, std::vector<std::string>(), false);
    Simulation simulation(tess, initial, eos);
    simulation.SetTimeStepFunction(tsf);
    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
                simulation.getTracker(), pm, *tsf, fc, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames,
                               ComputationalCell3D::stickerNames));
    auto hydroStep = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    simulation.addPhysics(hydroStep);
    // An upper bound on the first step; without it the CFL function returns
    // its unset value, -1, and the first step runs backwards in time.
    simulation.SetTimeStep(use_final_time ? std::min(initial_dt, final_time) : initial_dt);

    if(individual_enabled)
    {
        IndividualTimeStepOptions options;
        bool const synchronized = mode_name == "full";
        bool const auto_partial = mode_name == "partial";
        constexpr std::uint8_t kStartBin = 16;
        double const start_dt = std::min(initial_dt, final_time);
        options.maximum_bin = 60;
        options.initial_bin = options.maximum_bin;
        options.maximum_neighbor_bin_difference = 1;
        options.time_quantum = std::ldexp(
            start_dt, -static_cast<int>(kStartBin));
        options.force_synchronized = synchronized;
        options.mesh_build_policy = auto_partial ?
            IndividualMeshBuildPolicy::AutoPartial :
            IndividualMeshBuildPolicy::FullReference;
        char const* verify_env = std::getenv("RICH_VERIFY_PARTIAL_BUILD");
        options.verify_partial_build = verify_env != nullptr &&
            verify_env[0] != '\0' && std::string(verify_env) != "0";
        EnableIndividualTimeSteps(simulation, options);

        char const* sparse_env = std::getenv("RICH_TEST_SPARSE_INITIAL_BIN");
        if(sparse_env != nullptr && sparse_env[0] != '\0' &&
           std::string(sparse_env) != "0")
        {
            if(synchronized)
                throw std::invalid_argument(
                    "RICH_TEST_SPARSE_INITIAL_BIN requires variable individual timesteps");
            IndividualTimeStepScheduler* scheduler =
                GetIndividualTimeStepScheduler(simulation);
            scheduler->initialize(simulation.getCells(), simulation.GetTime(),
                                  simulation.GetTimeStep());
            std::vector<CellTimeState>& states = scheduler->states();
            if(states.empty())
                throw std::logic_error(
                    "RICH_TEST_SPARSE_INITIAL_BIN requires at least one cell");
            CellTimeState& sparse_state = states[states.size() / 2];
            if(sparse_state.time_bin < 2)
                throw std::invalid_argument(
                    "RICH_TEST_SPARSE_INITIAL_BIN requires initial time bin >= 2");
            sparse_state.time_bin = static_cast<std::uint8_t>(
                sparse_state.time_bin - 2);
            sparse_state.end_tick = std::uint64_t(1) << sparse_state.time_bin;
        }
    }

    simulation.PresetLoadBalance("hydro");

    char const* artifact_dir = std::getenv("THUNDER_ARTIFACT_DIR");
    std::string const output_dir =
        (artifact_dir != nullptr && artifact_dir[0] != '\0') ?
        std::string(artifact_dir) : std::string(".");
    std::string const log_path = output_dir + "/fmm_trace_smoke_rank0.log";
    std::string const metrics_path = output_dir + "/fmm_trace_smoke_metrics.txt";

    // Rank 0 writes the trace.  Its standard output goes to a file of its own
    // for the steps, so no other rank's output can split a trace record.
    std::ofstream rankZeroLog;
    std::streambuf* standardOutput = nullptr;
    if(rank == 0)
    {
        rankZeroLog.open(log_path);
        standardOutput = std::cout.rdbuf(rankZeroLog.rdbuf());
    }

    int completed = 0;
    double const final_time_tolerance = 1e-12 * std::max(final_time, 1.0);
    IndividualTerminalTarget terminal_target;
    bool has_terminal_target = false;

    auto keep_stepping = [&]() -> bool
    {
        if(!use_final_time)
            return completed < steps;
        if(simulation.GetCycle() >= max_cycles)
            return false;
        if(!individual_enabled)
            return simulation.GetTime() + final_time_tolerance < final_time;
        if(!has_terminal_target)
            has_terminal_target = GetIndividualTerminalTarget(
                simulation, final_time, terminal_target);
        IndividualTimeStepScheduler const* scheduler =
            GetIndividualTimeStepScheduler(simulation);
        if(has_terminal_target && scheduler != nullptr && scheduler->initialized())
            return scheduler->currentTick() < terminal_target.tick;
        return simulation.GetTime() + final_time_tolerance < final_time;
    };

    while(keep_stepping())
    {
        if(use_final_time)
        {
            if(!individual_enabled)
            {
                double const remaining = final_time - simulation.GetTime();
                if(simulation.GetTimeStep() > remaining)
                    simulation.SetTimeStep(remaining);
            }
            else
            {
                IndividualTimeStepScheduler* scheduler =
                    GetIndividualTimeStepScheduler(simulation);
                if(scheduler != nullptr && scheduler->initialized())
                {
                    if(!has_terminal_target)
                        has_terminal_target = GetIndividualTerminalTarget(
                            simulation, final_time, terminal_target);
                    if(has_terminal_target &&
                       !PrepareIndividualTerminalEvent(simulation, terminal_target))
                        break;
                }
            }
        }
        try
        {
            simulation.step();
            ++completed;
        }
        catch(const UniversalError& error)
        {
            if(rank == 0)
                std::cout.rdbuf(standardOutput);
            reportError(error);
            throw;
        }
        if(rank == 0)
            std::cout << "Cycle " << simulation.GetCycle() << " Time "
                      << simulation.GetTime() << std::endl;
    }
    if(rank == 0)
    {
        std::cout.rdbuf(standardOutput);
        rankZeroLog.close();
    }

    if(individual_enabled)
        RestoreCanonicalFullMeshIfNeeded(tess, simulation);

    StateSummary const summary = computeStateSummary(tess, simulation, M, a);
    bool const reached_target = !use_final_time ? (completed == steps) :
        (simulation.GetCycle() >= max_cycles ||
         simulation.GetTime() + final_time_tolerance >= final_time ||
         (has_terminal_target &&
          GetIndividualTimeStepScheduler(simulation) != nullptr &&
          GetIndividualTimeStepScheduler(simulation)->currentTick() >=
              terminal_target.tick));
    bool const pass = completed > 0 && reached_target && summary.all_finite;

    if(rank == 0)
    {
        std::ofstream out(metrics_path);
        out.precision(17);
        out << "steps " << completed << "\n";
        out << "time " << simulation.GetTime() << "\n";
        out << "pass " << (pass ? 1 : 0) << "\n";
        out << "mode " << mode_name << "\n";
        out << "total_mass " << summary.total_mass << "\n";
        out << "total_internal_energy " << summary.total_internal_energy << "\n";
        out << "total_kinetic_energy " << summary.total_kinetic_energy << "\n";
        out << "total_energy " << summary.total_energy << "\n";
        out << "density_l2 " << summary.density_l2 << "\n";
        out << "plummer_l1 " << summary.plummer_l1 << "\n";
        out << "plummer_l2 " << summary.plummer_l2 << "\n";

        std::cout << std::setprecision(17)
                  << "FMM_TRACE_SMOKE_SUMMARY mode=" << mode_name
                  << " steps=" << completed
                  << " time=" << simulation.GetTime()
                  << " mass=" << summary.total_mass
                  << " energy=" << summary.total_energy
                  << " internal_energy=" << summary.total_internal_energy
                  << " kinetic_energy=" << summary.total_kinetic_energy
                  << " density_l2=" << summary.density_l2
                  << " plummer_l1=" << summary.plummer_l1
                  << " plummer_l2=" << summary.plummer_l2
                  << " pass=" << (pass ? 1 : 0) << std::endl;
    }
    MPI_Finalize();
    return 0;
}
