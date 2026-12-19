#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/3D/GeometryCommon/RoundGrid3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"

namespace
{
size_t EnvironmentSize(char const* name, size_t fallback)
{
    char const* value = std::getenv(name);
    if(value == nullptr || value[0] == '\0')
        return fallback;
    char* end = nullptr;
    unsigned long long const parsed = std::strtoull(value, &end, 10);
    if(end == value || *end != '\0')
        throw std::invalid_argument(std::string("Invalid integer in ") + name);
    return static_cast<size_t>(parsed);
}

struct IndividualTerminalTarget
{
    std::uint64_t tick = 0;
    double time_origin = 0;
    double represented_time = 0;
    double time_quantum = 0;
};

double ComputeInitialIndividualDt(
    CourantFriedrichsLewy const& tsf,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    EquationOfState const& eos,
    double final_time)
{
    std::vector<Vector3D> const zero_face_vel(tess.GetTotalFacesNumber(), Vector3D());
    std::vector<double> limits;
    tsf.CellTimeSteps(tess, cells, eos, zero_face_vel, limits, false);
    double local_min = std::numeric_limits<double>::max();
    for(double const limit : limits)
        if(std::isfinite(limit) && limit > 0.0)
            local_min = std::min(local_min, limit);
    double global_min = local_min;
#ifdef RICH_MPI
    MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
    if(!(std::isfinite(global_min) && global_min > 0.0 &&
         global_min < std::numeric_limits<double>::max()))
        throw std::runtime_error("Failed to compute positive initial individual timestep");
    return std::min(global_min, 0.5 * final_time);
}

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
       relative_tick > static_cast<long double>(std::numeric_limits<std::uint64_t>::max()))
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
        return true;
    if(target.tick <= scheduler->currentTick())
        return false;
    scheduler->clampToTerminalTick(target.tick);
    return true;
}

void RestoreCanonicalMeshIfNeeded(Voronoi3D& tess, Simulation const& simulation)
{
    if(GetTimeIntegrationMode(simulation) != TimeIntegrationMode::Individual)
        return;
    std::size_t const owned_count = simulation.getExtensives().size();
    bool identity_mesh = tess.GetPointNo() == owned_count;
    auto const& index_map = tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; identity_mesh && i < owned_count; ++i)
    {
        auto const entry = index_map.find(i);
        identity_mesh = entry != index_map.end() && entry->second == i;
    }
    int needs_restore = identity_mesh ? 0 : 1;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &needs_restore, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if(needs_restore == 0)
        return;
    std::vector<Vector3D> points = CommittedGeneratorPoints(simulation);
    int valid = points.size() == owned_count ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if(valid == 0)
        throw std::runtime_error("Final partial mesh lost canonical generator positions");
#ifdef RICH_MPI
    tess.BuildParallel(points, true, true);
#else
    tess.Build(points);
#endif
}
} // namespace

int main(void)
{
    Vector3D ll(-1, -1, -1), ur(1, 1, 1);
    int rank = 0;
    int world_size = 1;
#ifdef RICH_MPI
    MPI_Init(NULL, NULL);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif
    size_t const Np = EnvironmentSize("RICH_TEST_POINT_COUNT",
        (world_size > 1) ? static_cast<size_t>(5e6) : static_cast<size_t>(1e5));

    std::vector<Vector3D> points;
    if(rank == 0) {
        points = RandRectangular(Np, ll, ur);
    }
#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
    try {
        points = RoundGrid3D(points, ll, ur, 10);
    }
    catch(UniversalError const& e) {
        reportError(e);
        throw;
    }

    Voronoi3D tess(ll, ur);
    try {
#ifdef RICH_MPI
        tess.BuildParallel(points);
#else
        tess.Build(points);
#endif
    } catch (UniversalError const& eo) {
        reportError(eo);
        throw;
    }

    IdealGas eos(5. / 3.);
    size_t const Nlocal = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(Nlocal);
    ComputationalCell3D inner_cell, outer_cell;
    inner_cell.velocity = Vector3D(0, 0, 0);
    inner_cell.density = 1;
    inner_cell.internal_energy = 8e5;
    inner_cell.pressure = eos.de2p(inner_cell.density, inner_cell.internal_energy, inner_cell.tracers, ComputationalCell3D::tracerNames);
    outer_cell.velocity = Vector3D(0, 0, 0);
    outer_cell.density = 1;
    outer_cell.internal_energy = 0.1;
    outer_cell.pressure = eos.de2p(outer_cell.density, outer_cell.internal_energy, outer_cell.tracers, ComputationalCell3D::tracerNames);
    for(size_t i = 0; i < Nlocal; ++i) {
        if(abs(tess.GetMeshPoint(i)) < 0.1) {
            cells[i] = inner_cell;
        }
        else {
            cells[i] = outer_cell;
        }
    }

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);

    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*> > sequence;
    ConditionActionFlux1::Condition3D* isbulk = new IsBulkFace3D();
    ConditionActionFlux1::Condition3D* isboundary = new IsBoundaryFace3D();
    ConditionActionFlux1::Action3D* normal_flux = new RegularFlux3D(rs);
    ConditionActionFlux1::Action3D* rigid_flux = new RigidWallFlux3D(rs);
    sequence.push_back(std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>(isboundary, rigid_flux));
    sequence.push_back(std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>(isbulk, normal_flux));
    ConditionActionFlux1 flux(sequence, interp);

    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*, const ConditionExtensiveUpdater3D::Action3D*> > eu_sequence;
    ConditionExtensiveUpdater3D eu(eu_sequence);
    DefaultCellUpdater cu;
    ZeroForce3D force;
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.3, 1.0, force);
    Lagrangian3D bpm;
    RoundCells3D pm(bpm, eos);

    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);
    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos, simulation.getTracker(), pm, *tsf, flux, cu, eu, force, std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

    auto hydroStep = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    simulation.addPhysics(hydroStep);
    simulation.SetTimeStep(1.0);

    double const tf = 0.0075;
    bool individual_enabled = false;
    char const* individual_mode = std::getenv("RICH_INDIVIDUAL_MODE");
    if(individual_mode != nullptr && individual_mode[0] != '\0')
    {
        std::string const mode(individual_mode);
        if(mode != "global")
        {
            bool const synchronized = mode == "full";
            bool const auto_partial = mode == "partial";
            if(!synchronized && !auto_partial && mode != "full-variable")
                throw std::invalid_argument(
                    "RICH_INDIVIDUAL_MODE must be 'global', 'full', 'full-variable', or 'partial'");
            double const initial_dt = ComputeInitialIndividualDt(
                *tsf, tess, simulation.getCells(), eos, tf);
            simulation.SetTimeStep(initial_dt);
            constexpr int kStartBin = 12;
            IndividualTimeStepOptions options;
            options.maximum_bin = 44;
            options.initial_bin = options.maximum_bin;
            options.maximum_neighbor_bin_difference = 1;
            options.time_quantum = std::ldexp(initial_dt, -kStartBin);
            options.force_synchronized = synchronized;
            options.mesh_build_policy = auto_partial ?
                IndividualMeshBuildPolicy::AutoPartial :
                IndividualMeshBuildPolicy::FullReference;
            char const* verify_env = std::getenv("RICH_VERIFY_PARTIAL_BUILD");
            options.verify_partial_build = verify_env != nullptr &&
                verify_env[0] != '\0' && std::string(verify_env) != "0";
            EnableIndividualTimeSteps(simulation, options);
            individual_enabled = true;
        }
    }
#ifdef RICH_MPI
    simulation.PresetLoadBalance("hydro");
#endif

    size_t const max_cycles = EnvironmentSize("RICH_TEST_MAX_CYCLES",
        std::numeric_limits<size_t>::max());
    IndividualTerminalTarget terminal_target;
    bool has_terminal_target = false;
    auto evolution_pending = [&]() {
        if(simulation.GetCycle() >= max_cycles)
            return false;
        if(!individual_enabled)
            return simulation.GetTime() < tf;
        if(!has_terminal_target)
            has_terminal_target = GetIndividualTerminalTarget(
                simulation, tf, terminal_target);
        if(!has_terminal_target)
            return simulation.GetTime() < tf;
        IndividualTimeStepScheduler const* scheduler =
            GetIndividualTimeStepScheduler(simulation);
        return scheduler->currentTick() < terminal_target.tick;
    };

    double old_time = simulation.GetTime();
    while(evolution_pending()) {
        if(individual_enabled && has_terminal_target)
            PrepareIndividualTerminalEvent(simulation, terminal_target);
        try {
            if(rank == 0) {
                std::cout << "Cycle " << simulation.GetCycle()
                          << " dt " << simulation.GetTime() - old_time
                          << " time " << simulation.GetTime() << std::endl;
            }
            old_time = simulation.GetTime();
            simulation.step();
        }
        catch(UniversalError const& eo) {
            reportError(eo);
            throw;
        }
    }

    RestoreCanonicalMeshIfNeeded(tess, simulation);

    size_t const nbins = 500;
    std::vector<double> r_sum(nbins, 0.0);
    std::vector<double> density_sum(nbins, 0.0);
    std::vector<double> pressure_sum(nbins, 0.0);
    std::vector<double> vr_sum(nbins, 0.0);
    std::vector<double> volume_sum(nbins, 0.0);

    double rmax_local = 0.0;
    for(size_t i = 0; i < tess.GetPointNo(); ++i) {
        double const r = abs(tess.GetCellCM(i));
        rmax_local = std::max(rmax_local, r);
    }
    double rmax = rmax_local;
#ifdef RICH_MPI
    MPI_Allreduce(&rmax_local, &rmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    if(rmax <= 0.0) {
        rmax = 1.0;
    }

    auto const& final_cells = simulation.getCells();
    for(size_t i = 0; i < tess.GetPointNo(); ++i) {
        Vector3D const cm = tess.GetCellCM(i);
        double const r = abs(cm);
        double vr = 0.0;
        if(r > 0.0) {
            Vector3D const v = final_cells[i].velocity;
            vr = (v.x * cm.x + v.y * cm.y + v.z * cm.z) / r;
        }
        size_t bin = static_cast<size_t>((r / rmax) * static_cast<double>(nbins));
        if(bin >= nbins) {
            bin = nbins - 1;
        }
        double const cell_volume = tess.GetVolume(i);
        r_sum[bin] += r * cell_volume;
        density_sum[bin] += final_cells[i].density * cell_volume;
        pressure_sum[bin] += final_cells[i].pressure * cell_volume;
        vr_sum[bin] += vr * cell_volume;
        volume_sum[bin] += cell_volume;
    }

#ifdef RICH_MPI
    std::vector<double> r_sum_global(nbins, 0.0);
    std::vector<double> density_sum_global(nbins, 0.0);
    std::vector<double> pressure_sum_global(nbins, 0.0);
    std::vector<double> vr_sum_global(nbins, 0.0);
    std::vector<double> volume_sum_global(nbins, 0.0);
    MPI_Reduce(r_sum.data(), r_sum_global.data(), static_cast<int>(nbins), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(density_sum.data(), density_sum_global.data(), static_cast<int>(nbins), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(pressure_sum.data(), pressure_sum_global.data(), static_cast<int>(nbins), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(vr_sum.data(), vr_sum_global.data(), static_cast<int>(nbins), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(volume_sum.data(), volume_sum_global.data(), static_cast<int>(nbins), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if(rank == 0) {
        std::ofstream out("sedov_profile.txt");
        for(size_t b = 0; b < nbins; ++b) {
            if(volume_sum_global[b] <= 0.0) {
                continue;
            }
            double const inv = 1.0 / volume_sum_global[b];
            out << r_sum_global[b] * inv << " "
                << density_sum_global[b] * inv << " "
                << pressure_sum_global[b] * inv << " "
                << vr_sum_global[b] * inv << "\n";
        }
        out.close();
    }
#else
    std::ofstream out("sedov_profile.txt");
    for(size_t b = 0; b < nbins; ++b) {
        if(volume_sum[b] <= 0.0) {
            continue;
        }
        double const inv = 1.0 / volume_sum[b];
        out << r_sum[b] * inv << " "
            << density_sum[b] * inv << " "
            << pressure_sum[b] * inv << " "
            << vr_sum[b] * inv << "\n";
    }
    out.close();
#endif

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return 0;
}
