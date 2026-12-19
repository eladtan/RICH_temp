#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <fenv.h>
#include <libgen.h>
#include <string.h>

// Gresho vortex test — Eulerian mesh
// Domain: [-0.5, 0.5]^2 x [0, dz], Cartesian 50x50x1
// gamma = 5/3, t_end = 5

namespace {

double azimuthal_velocity(double r)
{
    if (r < 0.2)
        return 5.0 * r;
    else if (r > 0.4)
        return 0.0;
    else
        return 2.0 - 5.0 * r;
}

double calc_pressure(double r)
{
    if (r < 0.2)
        return 5.0 + 12.5 * r * r;
    else if (r > 0.4)
        return 3.0 + 4.0 * std::log(2.0);
    else
        return 9.0 + 12.5 * r * r - 20.0 * r + 4.0 * std::log(r / 0.2);
}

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
    feclearexcept(FE_ALL_EXCEPT);
    feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);

    IdealGas eos(5.0 / 3.0);

    size_t const Nx = 50;
    size_t const Ny = 50;
    double const dz = 1.0 / Ny;
    Vector3D ll(-0.5, -0.5, 0), ur(0.5, 0.5, dz);
    Voronoi3D tess(ll, ur);

    std::vector<Vector3D> points = CartesianMesh(Nx, Ny, 1, ll, ur);
    try {
        tess.Build(points);
    } catch (UniversalError const& eo) {
        reportError(eo);
        throw;
    }

    std::vector<ComputationalCell3D> cells(tess.GetPointNo());
    for (size_t i = 0; i < tess.GetPointNo(); ++i)
    {
        Vector3D const& pos = tess.GetMeshPoint(i);
        double const r = std::sqrt(pos.x * pos.x + pos.y * pos.y);
        double const vtheta = azimuthal_velocity(r);

        cells[i].density = 1.0;
        cells[i].pressure = calc_pressure(r);
        cells[i].internal_energy = eos.dp2e(cells[i].density, cells[i].pressure,
            cells[i].tracers, ComputationalCell3D::tracerNames);

        if (r > 1e-10)
        {
            cells[i].velocity.x = -vtheta * pos.y / r;
            cells[i].velocity.y = vtheta * pos.x / r;
        }
        else
        {
            cells[i].velocity.x = 0;
            cells[i].velocity.y = 0;
        }
        cells[i].velocity.z = 0;
    }

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);
    Eulerian3D pm;

    ZeroForce3D force;
    DefaultCellUpdater cu;

    RigidWallFlux3D rigidflux(rs);
    RegularFlux3D *regular_flux = new RegularFlux3D(rs);
    IsBoundaryFace3D *boundary_face = new IsBoundaryFace3D();
    IsBulkFace3D *bulk_face = new IsBulkFace3D();
    std::vector<std::pair<const ConditionActionFlux1::Condition3D *,
        const ConditionActionFlux1::Action3D *>> flux_vector;
    flux_vector.push_back({boundary_face, &rigidflux});
    flux_vector.push_back({bulk_face, regular_flux});
    ConditionActionFlux1 fc(flux_vector, interp);

    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D *,
        const ConditionExtensiveUpdater3D::Action3D *>> eu_sequence;
    ConditionExtensiveUpdater3D eu(eu_sequence);

    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.3, 1, force);

    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);
    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos, simulation.getTracker(), pm, *tsf, fc, cu, eu, force,
        std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

    auto hydroStep = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    simulation.addPhysics(hydroStep);
    simulation.SetTimeStep(1.0);

    double const tf = 5.0;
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
            IndividualTimeStepOptions options;
            options.initial_bin = 12;
            options.maximum_bin = 44;
            options.maximum_neighbor_bin_difference = 1;
            options.time_quantum = std::ldexp(initial_dt,
                -static_cast<int>(options.initial_bin));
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
    auto evolution_pending = [&]()
    {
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
    while (evolution_pending())
    {
        if(individual_enabled && has_terminal_target)
            PrepareIndividualTerminalEvent(simulation, terminal_target);
        try
        {
            simulation.step();
        }
        catch (UniversalError const& eo)
        {
            reportError(eo);
            throw;
        }

        std::cout << "\nCycle " << simulation.GetCycle() << " Time " << simulation.GetTime()
            << " dt " << simulation.GetTimeStep() << "\n" << std::endl;
    }

    RestoreCanonicalMeshIfNeeded(tess, simulation);

    char file_buf[4096];
    const char *artifact_dir = getenv("THUNDER_ARTIFACT_DIR");
    std::string dir_path;
    if(artifact_dir && artifact_dir[0] != '\0')
    {
        dir_path = artifact_dir;
    }
    else
    {
        getcwd(file_buf, sizeof(file_buf));
        dir_path = file_buf;
    }

    {
        auto const& final_cells = simulation.getCells();
        size_t const N = tess.GetPointNo();
        std::ofstream out(dir_path + "/gresho_profile.txt");
        out << std::scientific << std::setprecision(12);
        for (size_t i = 0; i < N; ++i)
        {
            out << tess.GetCellCM(i).x << " "
                << tess.GetCellCM(i).y << " "
                << tess.GetVolume(i) << " "
                << final_cells[i].pressure << " "
                << final_cells[i].velocity.x << " "
                << final_cells[i].velocity.y << "\n";
        }
    }

    {
        std::ofstream tf_file(dir_path + "/test_type.txt");
        tf_file << "euler\n";
    }

    std::cout << "Done" << std::endl;
    return 0;
}
