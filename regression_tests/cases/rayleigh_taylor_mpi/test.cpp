#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../lib/voronoi_subdomains.hpp"
#include "utils/MPIInitializer.hpp"
#include "source/3D/GeometryCommon/RoundGrid3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/3D/tessellation/Cartesian3D.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"

static const double GAMMA = 5.0 / 3.0;
static const double RHO_LIGHT = 1.0;
static const double RHO_HEAVY = 2.0;
static const double GRAVITY = 0.5;
static const double Z_MID = 1.0;
static const double P0 = 10.0;
static const double PERTURBATION_AMP = 0.03;
static const double T_END = 3.0;
static const int LOG_INTERVAL = 10;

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

bool IsCanonicalMeshEverywhere(Tessellation3D const& tess, std::size_t owned_count)
{
    bool identity_mesh = tess.GetPointNo() == owned_count;
    auto const& index_map = tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; identity_mesh && i < owned_count; ++i)
    {
        auto const entry = index_map.find(i);
        identity_mesh = entry != index_map.end() && entry->second == i;
    }
    int canonical = identity_mesh ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &canonical, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    return canonical != 0;
}

void RestoreCanonicalMeshIfNeeded(Tessellation3D& tess, Simulation const& simulation)
{
    if(GetTimeIntegrationMode(simulation) != TimeIntegrationMode::Individual)
        return;
    Voronoi3D* const voronoi = dynamic_cast<Voronoi3D*>(&tess);
    if(voronoi == nullptr)
        return;
    std::size_t const owned_count = simulation.getExtensives().size();
    if(IsCanonicalMeshEverywhere(*voronoi, owned_count))
        return;
    std::vector<Vector3D> points = CommittedGeneratorPoints(simulation);
    int valid = points.size() == owned_count ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if(valid == 0)
        throw std::runtime_error("Final partial mesh lost canonical generator positions");
#ifdef RICH_MPI
    voronoi->BuildParallel(points, true, true);
#else
    voronoi->Build(points);
#endif
}

// Benchmark settings from the environment; unset, the test runs as before:
//   RT_SUBDOMAINS   Voronoi thread subdomains per rank (a number, or "auto" for one per thread)
//   RT_MAX_CYCLES   stop after this many cycles, before T_END
//   RT_MESH         "voronoi" (moving Voronoi cells), or "cartesian": a static Cartesian mesh of the same cells with
//                   Eulerian points, so a step has no mesh build
std::string EnvOr(const char *name, const std::string &fallback)
{
    const char *value = std::getenv(name);
    return value != nullptr ? std::string(value) : fallback;
}
} // namespace
int main(void)
{
    Vector3D ll(0, 0, 0), ur(1, 1, 2);
    int rank = 0;
    int world_size = 1;
#ifdef RICH_MPI
    MPI_Init(NULL, NULL);
    // Created before any Kokkos initializer, so MPI is finalized after Kokkos at exit
    MPIInitializer::Instance();
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif

    const size_t nx = 80, ny = 80, nz = 156;
    const bool cartesian = EnvOr("RT_MESH", "voronoi") == "cartesian";
    std::unique_ptr<Tessellation3D> mesh;
    try {
        if (cartesian) {
            auto grid = std::make_unique<Cartesian3D>(ll, ur, nx, ny, nz);
#ifdef RICH_MPI
            grid->BuildParallel(std::vector<double>(nx * ny * nz, 1.0));
#endif
            mesh = std::move(grid);
        } else {
            std::vector<Vector3D> points;
            if (rank == 0) {
                points = CartesianMesh(nx, ny, nz, ll, ur);
            }
#ifdef RICH_MPI
            points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
            auto voronoi = std::make_unique<Voronoi3D>(ll, ur);
            const size_t subdomains = ParseVoronoiSubdomains(EnvOr("RT_SUBDOMAINS", "0"));
            voronoi->SetThreadSubdomains(subdomains);
            if (rank == 0 && subdomains > 0) {
                std::cout << "Voronoi thread subdomains per rank: " << subdomains << std::endl;
            }
#ifdef RICH_MPI
            voronoi->BuildParallel(points);
#else
            voronoi->Build(points);
#endif
            mesh = std::move(voronoi);
        }
    } catch (UniversalError const& eo) {
        reportError(eo);
        throw;
    }
    Tessellation3D &tess = *mesh;

    IdealGas eos(GAMMA);
    size_t const Nlocal = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(Nlocal);

    for (size_t i = 0; i < Nlocal; ++i) {
        Vector3D const& pos = tess.GetCellCM(i);
        double const x = pos.x;
        double const y = pos.y;
        double const z = pos.z;

        double rho, pressure;
        if (z < Z_MID) {
            rho = RHO_LIGHT;
            pressure = P0 - RHO_LIGHT * GRAVITY * z;
        } else {
            rho = RHO_HEAVY;
            double p_at_interface = P0 - RHO_LIGHT * GRAVITY * Z_MID;
            pressure = p_at_interface - RHO_HEAVY * GRAVITY * (z - Z_MID);
        }

        double vz_pert = PERTURBATION_AMP
            * (std::cos(2.0 * M_PI * x) + std::cos(2.0 * M_PI * y))
            * std::exp(-((z - Z_MID) * (z - Z_MID)) / 0.04);

        cells[i].density = rho;
        cells[i].pressure = pressure;
        cells[i].internal_energy = pressure / (rho * (GAMMA - 1.0));
        cells[i].velocity = Vector3D(0, 0, vz_pert);
    }

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);

    std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                          const ConditionActionFlux1::Action3D*>> sequence;
    ConditionActionFlux1::Condition3D* isboundary = new IsBoundaryFace3D();
    ConditionActionFlux1::Condition3D* isbulk = new IsBulkFace3D();
    ConditionActionFlux1::Action3D* rigid_flux = new RigidWallFlux3D(rs);
    ConditionActionFlux1::Action3D* normal_flux = new RegularFlux3D(rs);
    sequence.push_back(std::make_pair(isboundary, rigid_flux));
    sequence.push_back(std::make_pair(isbulk, normal_flux));
    ConditionActionFlux1 flux(sequence, interp);

    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> eu_sequence;
    ConditionExtensiveUpdater3D eu(eu_sequence);
    DefaultCellUpdater cu;

    ConstantAcceleration3D acc(Vector3D(0, 0, -GRAVITY));
    ConservativeForce3D force(acc, false);
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.3, 1.0, force);

    Lagrangian3D bpm;
    RoundCells3D roundCells(bpm, eos);
    Eulerian3D eulerian;
    PointMotion3D &pm = cartesian ? static_cast<PointMotion3D&>(eulerian) : roundCells;

    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);
    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos, simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames,
                               ComputationalCell3D::stickerNames));

    auto hydroStep = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    simulation.addPhysics(hydroStep);
    simulation.SetTimeStep(1.0);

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
                *tsf, tess, simulation.getCells(), eos, T_END);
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

    std::ofstream ek_file;
    if (rank == 0) {
        ek_file.open("rt_kinetic_energy.txt");
    }

    bool logged_any_ek = false;
    double last_logged_ek_time = -1.0;
    auto log_kinetic_energy = [&]() {
        double local_ekz = 0.0;
        size_t const Nloc = sim.getTessellation().GetPointNo();
        for (size_t i = 0; i < Nloc; ++i) {
            double vz = sim.getCells()[i].velocity.z;
            double rho = sim.getCells()[i].density;
            double vol = sim.getTessellation().GetVolume(i);
            local_ekz += 0.5 * rho * vol * vz * vz;
        }
        double global_ekz = local_ekz;
#ifdef RICH_MPI
        MPI_Allreduce(&local_ekz, &global_ekz, 1, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
#endif
        if (rank == 0) {
            ek_file << simulation.GetTime() << " " << global_ekz << "\n";
            ek_file.flush();
        }
        logged_any_ek = true;
        last_logged_ek_time = simulation.GetTime();
    };

    size_t const rt_max_cycles_raw = EnvironmentSize("RT_MAX_CYCLES", 0);
    size_t const rt_max_cycles = rt_max_cycles_raw > 0 ?
        rt_max_cycles_raw : std::numeric_limits<size_t>::max();
    size_t const test_max_cycles = EnvironmentSize("RICH_TEST_MAX_CYCLES",
        std::numeric_limits<size_t>::max());
    size_t const max_cycles = std::min(rt_max_cycles, test_max_cycles);
    size_t const first_cycle = simulation.GetCycle();
    IndividualTerminalTarget terminal_target;
    bool has_terminal_target = false;
    auto evolution_pending = [&]() {
        if(simulation.GetCycle() - first_cycle >= max_cycles)
            return false;
        if(!individual_enabled)
            return simulation.GetTime() < T_END;
        if(!has_terminal_target)
            has_terminal_target = GetIndividualTerminalTarget(
                simulation, T_END, terminal_target);
        if(!has_terminal_target)
            return simulation.GetTime() < T_END;
        IndividualTimeStepScheduler const* scheduler =
            GetIndividualTimeStepScheduler(simulation);
        return scheduler->currentTick() < terminal_target.tick;
    };

    double old_time = simulation.GetTime();
    auto const loop_start = std::chrono::steady_clock::now();
    while (evolution_pending()) {
        try {
            if (!individual_enabled) {
                if (simulation.GetCycle() % LOG_INTERVAL == 0) {
                    log_kinetic_energy();
                }
            } else if ((!logged_any_ek || simulation.GetTime() - last_logged_ek_time >= 0.01) &&
                       IsCanonicalMeshEverywhere(tess, simulation.getExtensives().size())) {
                log_kinetic_energy();
            }

            if (individual_enabled && has_terminal_target) {
                PrepareIndividualTerminalEvent(simulation, terminal_target);
            }

            if (rank == 0) {
                std::cout << "Cycle " << simulation.GetCycle()
                          << " dt " << simulation.GetTime() - old_time
                          << " time " << simulation.GetTime()
                          << " T_end " << T_END << "\n" << std::endl;
            }
            old_time = simulation.GetTime();
            simulation.step();
        } catch (UniversalError const& eo) {
            reportError(eo);
            throw;
        }
    }

#ifdef RICH_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    double const loop_wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - loop_start).count();

    RestoreCanonicalMeshIfNeeded(tess, simulation);
    if (individual_enabled && (!logged_any_ek || simulation.GetTime() > last_logged_ek_time)) {
        log_kinetic_energy();
    }

    if (rank == 0) {
        size_t const cycles = simulation.GetCycle() - first_cycle;
        std::cout << "RT timing: cycles=" << cycles << " wall=" << loop_wall << " s per_cycle="
                  << (cycles > 0 ? loop_wall / cycles : 0.0) << " s" << std::endl;
        ek_file.close();
    }

    // Density slice: cells near y = 0.5
    double const slice_half_width = 0.8 * (ur.y - ll.y) / static_cast<double>(ny);
    size_t const Nfinal = sim.getTessellation().GetPointNo();
    std::vector<double> local_x, local_z, local_rho;
    for (size_t i = 0; i < Nfinal; ++i) {
        Vector3D const cm = sim.getTessellation().GetCellCM(i);
        if (std::abs(cm.y - 0.5) < slice_half_width) {
            local_x.push_back(cm.x);
            local_z.push_back(cm.z);
            local_rho.push_back(sim.getCells()[i].density);
        }
    }

#ifdef RICH_MPI
    int local_count = static_cast<int>(local_x.size());
    std::vector<int> all_counts(world_size, 0);
    MPI_Gather(&local_count, 1, MPI_INT,
               all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> displacements(world_size, 0);
    int total_count = 0;
    if (rank == 0) {
        for (int r = 0; r < world_size; ++r) {
            displacements[r] = total_count;
            total_count += all_counts[r];
        }
    }

    std::vector<double> all_x, all_z, all_rho;
    if (rank == 0) {
        all_x.resize(total_count);
        all_z.resize(total_count);
        all_rho.resize(total_count);
    }
    MPI_Gatherv(local_x.data(), local_count, MPI_DOUBLE,
                all_x.data(), all_counts.data(), displacements.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_z.data(), local_count, MPI_DOUBLE,
                all_z.data(), all_counts.data(), displacements.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_rho.data(), local_count, MPI_DOUBLE,
                all_rho.data(), all_counts.data(), displacements.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::ofstream slice_out("rt_density_slice.txt");
        for (int i = 0; i < total_count; ++i) {
            slice_out << all_x[i] << " " << all_z[i] << " "
                      << all_rho[i] << "\n";
        }
        slice_out.close();
    }
#else
    std::ofstream slice_out("rt_density_slice.txt");
    for (size_t i = 0; i < local_x.size(); ++i) {
        slice_out << local_x[i] << " " << local_z[i] << " "
                  << local_rho[i] << "\n";
    }
    slice_out.close();
#endif

    WriteSnapshot3D(sim, "rt_final.h5");
    return 0;
}
