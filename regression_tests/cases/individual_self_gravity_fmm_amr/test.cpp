#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "source/3D/GeometryCommon/RoundGrid3D.hpp"
#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/output/read3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/simple_io.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/AMR3D.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

int mpiRank()
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    return rank;
}

int mpiSize()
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

std::size_t envSize(char const* name, std::size_t fallback)
{
    char const* const val = std::getenv(name);
    if(val == nullptr || val[0] == '\0')
        return fallback;
    char* end = nullptr;
    unsigned long long const parsed = std::strtoull(val, &end, 10);
    if(end == val || *end != '\0' || parsed == 0)
        throw std::invalid_argument(std::string("Invalid positive integer for ") + name);
    return static_cast<std::size_t>(parsed);
}

void requireCheck(bool cond, std::string const& msg)
{
    if(!cond)
        throw std::runtime_error(msg);
}

struct LaneEmdenProfile
{
    std::vector<double> xsi;
    std::vector<double> theta;
    double n = 1.5;
    double alpha = 0.0;
    double rho_c = 0.0;
    double K = 0.0;
    double R = 1.0;

    LaneEmdenProfile(double M, double R_star, double G)
        : R(R_star)
    {
        xsi = read_vector("../../../data/xsi32.txt");
        theta = read_vector("../../../data/theta32.txt");
        xsi[0] = 0.0;
        double const endfactor = 2.714;
        alpha = R / xsi.back();
        rho_c = M / (4.0 * M_PI * alpha * alpha * alpha * endfactor);
        K = G * alpha * alpha * 4.0 * M_PI /
            ((n + 1.0) * std::pow(rho_c, 1.0 / n - 1.0));
    }

    double densityAt(double r) const
    {
        if(r < R)
        {
            double const t = LinearInterpolation(xsi, theta, r / alpha);
            return std::max(rho_c * std::pow(std::max(0.0, t), n), 1e-5 * rho_c);
        }
        return 1e-5 * rho_c;
    }

    double pressureAt(double r) const
    {
        double const rho = densityAt(r);
        double const p_star = K * std::pow(rho, 1.0 + 1.0 / n);
        // Keep low ambient sound speed in outer atmosphere so CFL spans many bins!
        double const p_floor = 1e-4 * K * std::pow(rho_c, 1.0 + 1.0 / n) * 1e-3;
        return std::max(p_star, p_floor);
    }
};

// Generate centrally condensed graded mesh inside [-2, 2]^3:
// 25% dense core (r < 0.4), 45% polytrope mantle (0.4 <= r < 1.05),
// 30% coarse outer envelope ([-2, 2]^3) so CFL naturally spans >= 3-4 bins.
std::vector<Vector3D> generatePolytropePoints(
    std::size_t total_points,
    Vector3D const& ll,
    Vector3D const& ur)
{
    std::vector<Vector3D> pts;
    if(mpiRank() == 0)
    {
        pts.reserve(total_points);
        std::mt19937_64 rng(20261219ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> um11(-1.0, 1.0);

        auto pushSpherical = [&](std::size_t count, double r_lo, double r_hi, double power) {
            for(std::size_t k = 0; k < count; ++k)
            {
                double const cos_t = um11(rng);
                double const sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
                double const phi = 2.0 * M_PI * u01(rng);
                double const r = r_lo + (r_hi - r_lo) * std::pow(u01(rng), power);
                pts.emplace_back(r * sin_t * std::cos(phi),
                                 r * sin_t * std::sin(phi),
                                 r * cos_t);
            }
        };

        std::size_t const n_core = (total_points * 25) / 100;
        std::size_t const n_mantle = (total_points * 45) / 100;
        pushSpherical(n_core, 0.01, 0.40, 0.55);
        pushSpherical(n_mantle, 0.40, 1.05, 0.85);
        while(pts.size() < total_points)
        {
            Vector3D p(
                ll.x + (ur.x - ll.x) * (1e-3 + 0.998 * u01(rng)),
                ll.y + (ur.y - ll.y) * (1e-3 + 0.998 * u01(rng)),
                ll.z + (ur.z - ll.z) * (1e-3 + 0.998 * u01(rng)));
            if(abs(p) >= 1.02)
                pts.push_back(p);
        }
    }
#ifdef RICH_MPI
    pts = MPI_Spread(pts, 0, MPI_COMM_WORLD);
#endif
    pts = RoundGrid3D(pts, ll, ur, 5);
    return pts;
}

std::vector<ComputationalCell3D> buildPolytropeCells(
    Tessellation3D const& tess,
    IdealGas const& eos,
    LaneEmdenProfile const& prof)
{
    std::size_t const n = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(n);
    for(std::size_t i = 0; i < n; ++i)
    {
        Vector3D const& cm = tess.GetCellCM(i);
        double const r = abs(cm);
        cells[i].density = prof.densityAt(r);
        cells[i].pressure = prof.pressureAt(r);
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].internal_energy = eos.dp2e(
            cells[i].density, cells[i].pressure,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].temperature = cells[i].internal_energy;
    }
    return cells;
}

// Controlled deterministic refinement/derefinement criteria:
// only active when enabled_ is set by the test driver, with strict per-rank caps
// so cell count stays bounded while exercising BOTH refinement & derefinement.
class ControlledCoreRefine : public CellsToRefine3D
{
public:
    bool enabled = false;
    std::size_t max_per_rank = 6;
    double core_radius = 0.35;

    std::pair<std::vector<std::size_t>, std::vector<Vector3D>> ToRefine(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<std::size_t> indices;
        std::vector<Vector3D> dirs;
        if(!enabled)
            return {indices, dirs};
        std::size_t const n = tess.GetPointNo();
        for(std::size_t i = 0; i < n && indices.size() < max_per_rank; ++i)
        {
            if(abs(tess.GetCellCM(i)) < core_radius && cells[i].density > 0.1)
                indices.push_back(i);
        }
        return {indices, dirs};
    }
};

class ControlledEnvelopeRemove : public CellsToRemove3D
{
public:
    bool enabled = false;
    std::size_t max_per_rank = 4;
    double min_radius = 1.25;
    double max_radius = 1.75;

    std::pair<std::vector<std::size_t>, std::vector<double>> ToRemove(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<std::size_t> indices;
        std::vector<double> merits;
        if(!enabled)
            return {indices, merits};
        std::size_t const n = tess.GetPointNo();
        for(std::size_t i = 0; i < n && indices.size() < max_per_rank; ++i)
        {
            double const r = abs(tess.GetCellCM(i));
            if(r > min_radius && r < max_radius && cells[i].density < 1e-2)
            {
                indices.push_back(i);
                merits.push_back(1.0 / std::max(1e-12, tess.GetVolume(i)));
            }
        }
        return {indices, merits};
    }
};

// Direct O(N_sample * N_total) gravity verification across MPI ranks without
// gathering all particles to rank 0.
double verifyCachedGravityAgainstDirectSum(
    Simulation const& sim,
    Tessellation3D const& tess,
    double G,
    std::size_t max_samples)
{
    IndividualTimeStepScheduler const* const sched =
        GetIndividualTimeStepScheduler(sim);
    requireCheck(sched != nullptr && sched->initialized(),
                 "Direct-sum check requires initialized ITS scheduler");
    std::vector<ComputationalCell3D> const& cells = sim.getCells();
    std::vector<Conserved3D> const& exts = sim.getExtensives();
    std::vector<CellTimeState> const& states = sched->states();
    std::size_t const n = cells.size();
    requireCheck(tess.GetPointNo() == n && exts.size() == n && states.size() == n,
                 "Direct-sum check requires synchronized full mesh");

    // Pick evenly spaced local sample targets (about max_samples globally).
    std::size_t const local_cap = std::max<std::size_t>(
        1, (max_samples + static_cast<std::size_t>(mpiSize()) - 1) /
               static_cast<std::size_t>(mpiSize()));
    struct TargetSample
    {
        double pos[3];
        double acc[3];
        std::uint64_t id;
    };
    std::vector<TargetSample> local_targets;
    if(n > 0)
    {
        std::size_t const stride = std::max<std::size_t>(1, n / local_cap);
        for(std::size_t i = 0; i < n && local_targets.size() < local_cap; i += stride)
        {
            Vector3D const cm = tess.GetCellCM(i);
            Vector3D const ca = states[i].cached_acceleration;
            TargetSample s;
            s.pos[0] = cm.x;
            s.pos[1] = cm.y;
            s.pos[2] = cm.z;
            s.acc[0] = ca.x;
            s.acc[1] = ca.y;
            s.acc[2] = ca.z;
            s.id = static_cast<std::uint64_t>(cells[i].ID);
            local_targets.push_back(s);
        }
    }

    std::vector<TargetSample> all_targets;
#ifdef RICH_MPI
    int const local_count = static_cast<int>(local_targets.size());
    std::vector<int> counts(static_cast<std::size_t>(mpiSize()), 0);
    MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> byte_counts(counts.size(), 0);
    std::vector<int> byte_displs(counts.size(), 0);
    int total_targets = 0;
    for(std::size_t r = 0; r < counts.size(); ++r)
    {
        byte_displs[r] = total_targets * static_cast<int>(sizeof(TargetSample));
        byte_counts[r] = counts[r] * static_cast<int>(sizeof(TargetSample));
        total_targets += counts[r];
    }
    all_targets.resize(static_cast<std::size_t>(total_targets));
    MPI_Allgatherv(local_targets.data(),
                   local_count * static_cast<int>(sizeof(TargetSample)), MPI_BYTE,
                   all_targets.data(), byte_counts.data(), byte_displs.data(), MPI_BYTE,
                   MPI_COMM_WORLD);
#else
    all_targets = local_targets;
#endif
    requireCheck(!all_targets.empty(), "No gravity samples gathered");

    std::size_t const nt = all_targets.size();
    std::vector<double> accum(nt * 4, 0.0); // [ax, ay, az, force_scale]
    for(std::size_t t = 0; t < nt; ++t)
    {
        double ax = 0.0, ay = 0.0, az = 0.0, scale = 0.0;
        double const tx = all_targets[t].pos[0];
        double const ty = all_targets[t].pos[1];
        double const tz = all_targets[t].pos[2];
        std::uint64_t const tid = all_targets[t].id;
        for(std::size_t j = 0; j < n; ++j)
        {
            if(static_cast<std::uint64_t>(cells[j].ID) == tid)
                continue;
            Vector3D const cm = tess.GetCellCM(j);
            double const dx = cm.x - tx;
            double const dy = cm.y - ty;
            double const dz = cm.z - tz;
            double const r2 = dx * dx + dy * dy + dz * dz;
            if(r2 <= 0.0)
                continue;
            double const inv_r = 1.0 / std::sqrt(r2);
            double const inv_r2 = inv_r * inv_r;
            double const gm_r2 = G * exts[j].mass * inv_r2;
            double const gm_r3 = gm_r2 * inv_r;
            ax += gm_r3 * dx;
            ay += gm_r3 * dy;
            az += gm_r3 * dz;
            scale += gm_r2;
        }
        accum[4 * t + 0] = ax;
        accum[4 * t + 1] = ay;
        accum[4 * t + 2] = az;
        accum[4 * t + 3] = scale;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, accum.data(), static_cast<int>(accum.size()),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    double max_rel_err = 0.0;
    for(std::size_t t = 0; t < nt; ++t)
    {
        Vector3D const direct(accum[4 * t + 0], accum[4 * t + 1], accum[4 * t + 2]);
        Vector3D const cached(all_targets[t].acc[0], all_targets[t].acc[1], all_targets[t].acc[2]);
        double const scale = std::max(accum[4 * t + 3], abs(direct));
        if(scale > 0.0)
            max_rel_err = std::max(max_rel_err, abs(cached - direct) / scale);
    }
    return max_rel_err;
}

struct GravityTotals
{
    double mass = 0.0;
    double e_kin = 0.0;
    double e_int = 0.0;
    double equilibrium_l1 = 0.0;
    double max_density = 0.0;
    std::uint64_t cells = 0;
};

GravityTotals computeGravityTotals(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<Conserved3D> const& exts,
    LaneEmdenProfile const& prof)
{
    double vals[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; // mass, e_kin, e_int, eq_num, eq_vol
    double local_max_rho = 0.0;
    std::uint64_t count = static_cast<std::uint64_t>(cells.size());
    std::size_t const n = tess.GetPointNo();
    for(std::size_t i = 0; i < n; ++i)
    {
        vals[0] += exts[i].mass;
        vals[1] += 0.5 * exts[i].mass * ScalarProd(cells[i].velocity, cells[i].velocity);
        vals[2] += exts[i].internal_energy;
        local_max_rho = std::max(local_max_rho, cells[i].density);
        if(cells[i].density > 1e-2)
        {
            double const r = abs(tess.GetCellCM(i));
            double const vol = tess.GetVolume(i);
            vals[3] += vol * std::abs(cells[i].density - prof.densityAt(r));
            vals[4] += vol;
        }
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, vals, 5, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_rho, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    GravityTotals g;
    g.mass = vals[0];
    g.e_kin = vals[1];
    g.e_int = vals[2];
    g.equilibrium_l1 = vals[4] > 0.0 ? (vals[3] / vals[4]) : 0.0;
    g.max_density = local_max_rho;
    g.cells = count;
    return g;
}

class TrackingFmmAcceleration3D : public FastMultipoleAcceleration3D
{
public:
    using FastMultipoleAcceleration3D::FastMultipoleAcceleration3D;
    mutable std::uint64_t individual_target_evals = 0;
    mutable std::uint64_t subset_target_evals = 0;

    void EvaluateIndividualTargets(
        std::pair<Vector3D, Vector3D> const& bounds,
        vector<Vector3D> const& source_points,
        vector<double> const& source_masses,
        vector<std::uint64_t> const& source_ids,
        vector<Vector3D> const& target_points,
        vector<ComputationalCell3D> const& target_cells,
        double time,
        vector<Vector3D>& acc) const override
    {
        ++individual_target_evals;
        if(target_points.size() < source_points.size())
            ++subset_target_evals;
        FastMultipoleAcceleration3D::EvaluateIndividualTargets(
            bounds, source_points, source_masses, source_ids,
            target_points, target_cells, time, acc);
    }
};

struct GravityApp
{
    Voronoi3D tess;
    IdealGas eos = IdealGas(5.0 / 3.0, 1.0, 1.0, 0.0);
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
    TrackingFmmAcceleration3D acc;
    ConservativeForce3D force;
    std::shared_ptr<CourantFriedrichsLewy> tsf;
    Lagrangian3D bpm;
    RoundCells3D pm;
    ControlledCoreRefine refine;
    ControlledEnvelopeRemove remove;
    AMR3D amr;
    std::unique_ptr<Simulation> simulation;
    std::unique_ptr<HDSim3D> sim;
    std::shared_ptr<HydroStep> hydroStep;

    static FmmGravityOptions makeFmmOptions()
    {
        FmmGravityOptions o;
        o.expansionOrder = 4;
        o.thetaCritical = 0.5;
        o.leafCapacity = 64;
        return o;
    }

    GravityApp(Vector3D const& ll, Vector3D const& ur,
               std::vector<Vector3D> const& pts,
               LaneEmdenProfile const& prof, double G)
        : tess(ll, ur),
          interp(eos, ghost),
          rigid_flux(rs),
          normal_flux(rs),
          flux_seq{{&isboundary, &rigid_flux}, {&isbulk, &normal_flux}},
          flux(flux_seq, interp),
          eu(eu_seq),
          acc(makeFmmOptions(), G),
          force(acc, false),
          tsf(std::make_shared<CourantFriedrichsLewy>(0.25, 0.25, force)),
          pm(bpm, eos),
          amr(eos, refine, remove, interp)
    {
#ifdef RICH_MPI
        tess.BuildParallel(pts);
#else
        tess.Build(pts);
#endif
        std::vector<ComputationalCell3D> cells = buildPolytropeCells(tess, eos, prof);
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

void clampTerminal(Simulation& simulation, double tf)
{
    IndividualTimeStepScheduler* const sched =
        GetIndividualTimeStepScheduler(simulation);
    if(sched == nullptr || !sched->initialized())
        return;
    long double const rel =
        (static_cast<long double>(tf) - sched->timeOrigin()) / sched->timeQuantum();
    if(rel <= 0.0L)
        return;
    std::uint64_t const target = static_cast<std::uint64_t>(std::round(rel));
    if(target > sched->currentTick())
        sched->clampToTerminalTick(target);
}

} // namespace

int main(int argc, char* argv[])
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#else
    (void)argc;
    (void)argv;
#endif
    feclearexcept(FE_ALL_EXCEPT);
    feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);

    int status = 0;
    std::string failure;

    try
    {
        double const M_star = 1.0;
        double const R_star = 1.0;
        double const G = 1.0;
        double const t_cmp = 0.22;
        Vector3D const ll(-2.0, -2.0, -2.0);
        Vector3D const ur(2.0, 2.0, 2.0);

        std::size_t const default_np =
#ifdef RICH_MPI
            80000;
#else
            5000;
#endif
        std::size_t const np = envSize("RICH_TEST_POINT_COUNT", default_np);
        LaneEmdenProfile const prof(M_star, R_star, G);

        if(mpiRank() == 0)
            std::cout << "individual_self_gravity_fmm_amr: np=" << np
                      << " ranks=" << mpiSize() << " t_cmp=" << t_cmp << std::endl;

        std::vector<Vector3D> const initial_points =
            generatePolytropePoints(np, ll, ur);

        // 1. Global Reference Run to t_cmp.
        GravityTotals global_init;
        GravityTotals global_final;
        std::size_t global_cycles = 0;
        {
            GravityApp gapp(ll, ur, initial_points, prof, G);
            global_init = computeGravityTotals(
                gapp.tess, gapp.simulation->getCells(),
                gapp.simulation->getExtensives(), prof);
            while(gapp.simulation->GetTime() < t_cmp - 1e-12)
            {
                gapp.simulation->step();
                if(gapp.simulation->GetTime() + gapp.simulation->GetTimeStep() > t_cmp)
                    gapp.simulation->SetTimeStep(
                        std::max(1e-10, t_cmp - gapp.simulation->GetTime()));
            }
            global_final = computeGravityTotals(
                gapp.tess, gapp.simulation->getCells(),
                gapp.simulation->getExtensives(), prof);
            global_cycles = gapp.simulation->GetCycle();
        }

        // 2. Adaptive 1-Line Drop-In ITS + FMM Micro-LET + AMR + One-Shot AMR + Gravity Box Growth.
        GravityApp iapp(ll, ur, initial_points, prof, G);
        GravityTotals const its_init = computeGravityTotals(
            iapp.tess, iapp.simulation->getCells(),
            iapp.simulation->getExtensives(), prof);

        // Configure 1-line adaptive mode so the controller automatically transitions
        // from Global -> Individual after a brief warmup and stays in ITS.
        IndividualTimeStepOptions opts;
        opts.time_quantum = 0.0;
        opts.initial_bin = 30;
        opts.maximum_bin = 40;
        opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
        opts.adaptive_dwell_min_steps = 4;
        opts.adaptive_minimum_samples = 3;
        opts.adaptive_ramp_global_steps = 1;
        opts.adaptive_ramp_individual_events = 2;
        opts.adaptive_gate_interval_steps = 2;
        opts.adaptive_gain_minimum = 1.15;
        opts.adaptive_margin = 1.05;
        opts.adaptive_stay_individual = true;
#ifdef RICH_MPI
        opts.auto_rebalance = true;
        opts.rebalance_before_first_event = false;
        opts.rebalance_threshold = 1.35;
        opts.rebalance_cooldown_events = 8;
        opts.active_hilbert_cache = true;
        opts.active_hilbert_segment_bins = true;
#endif
        SetAdaptiveIntegrationMode(*iapp.simulation, true, opts);

        // Permanent AMR callback: triggers once at t >= 0.35 * t_cmp on an all-active
        // synchronized event so both core refinements and outer-envelope removals execute.
        bool perm_amr_requested = false;
        bool perm_amr_done = false;
        std::uint64_t total_refined = 0;
        std::uint64_t total_removed = 0;
        int perm_amr_calls = 0;
        SetIndividualAMR(*iapp.simulation, 
            [&](IndividualStepContext const& ctx) -> IndividualAMRChangeSet {
                ++perm_amr_calls;
                if(perm_amr_done || ctx.event_time < 0.35 * t_cmp)
                    return IndividualAMRChangeSet();
                int loc_all = (ctx.active_indices.size() == iapp.simulation->getCells().size()) ? 1 : 0;
                int glob_all = loc_all;
#ifdef RICH_MPI
                MPI_Allreduce(&loc_all, &glob_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
                if(glob_all == 0)
                    return IndividualAMRChangeSet();
                perm_amr_done = true;
                iapp.refine.enabled = true;
                iapp.remove.enabled = true;
                IndividualAMRChangeSet ch = iapp.amr.ApplyIndividual(*iapp.simulation, ctx);
                iapp.refine.enabled = false;
                iapp.remove.enabled = false;
                std::uint64_t loc[2] = {
                    static_cast<std::uint64_t>(ch.child_parent_ids.size()),
                    static_cast<std::uint64_t>(ch.removed_cell_ids.size())};
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, loc, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
                total_refined += loc[0];
                total_removed += loc[1];
                return ch;
            });

        int entered_individual_adaptively = 0;
        bool one_shot_amr_requested = false;
        int one_shot_amr_executed = 0;
        std::uint64_t its_events = 0;
        std::uint64_t partial_events = 0;
        std::uint64_t fmm_target_pruned_solves = 0;
        std::uint64_t warm_fmm_solves = 0;
        std::uint64_t warm_let_rebuilds = 0;
        std::uint8_t max_bin_spread = 0;
        double min_active_frac = 1.0;
        double direct_err_post_amr = 1.0;
        bool post_amr_checked = false;
        std::uint64_t events_since_topology_change = 0;

        while(iapp.simulation->GetTime() < t_cmp - 1e-12)
        {
            bool const in_its_before =
                GetTimeIntegrationMode(*iapp.simulation) == TimeIntegrationMode::Individual;
            if(in_its_before)
            {
                clampTerminal(*iapp.simulation, t_cmp);
                if(!perm_amr_done && !perm_amr_requested &&
                   iapp.simulation->GetTime() >= 0.35 * t_cmp)
                {
                    perm_amr_requested = true;
                    RequestSynchronizedIndividualEvent(*iapp.simulation);
                }
                // Schedule one-shot RequestIndividualAMR at t >= 0.65 * t_cmp.
                if(perm_amr_done && !one_shot_amr_requested &&
                   iapp.simulation->GetTime() >= 0.65 * t_cmp)
                {
                    one_shot_amr_requested = true;
                    RequestIndividualAMR(*iapp.simulation, 
                        [&](IndividualStepContext const& ctx) -> IndividualAMRChangeSet {
                            ++one_shot_amr_executed;
                            iapp.refine.enabled = true;
                            iapp.refine.max_per_rank = 3;
                            iapp.remove.enabled = false;
                            IndividualAMRChangeSet ch =
                                iapp.amr.ApplyIndividual(*iapp.simulation, ctx);
                            iapp.refine.enabled = false;
                            std::uint64_t loc_add =
                                static_cast<std::uint64_t>(ch.child_parent_ids.size());
#ifdef RICH_MPI
                            MPI_Allreduce(MPI_IN_PLACE, &loc_add, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
                            total_refined += loc_add;
                            return ch;
                        });
                }
            }
            else if(iapp.simulation->GetTime() + iapp.simulation->GetTimeStep() > t_cmp)
            {
                iapp.simulation->SetTimeStep(
                    std::max(1e-10, t_cmp - iapp.simulation->GetTime()));
            }

            std::uint64_t const refined_before = total_refined;
            std::uint64_t const removed_before = total_removed;
            iapp.simulation->step();

            if(GetTimeIntegrationMode(*iapp.simulation) == TimeIntegrationMode::Individual)
            {
                entered_individual_adaptively = 1;
                ++its_events;
                bool const amr_happened =
                    (total_refined != refined_before) || (total_removed != removed_before);
                if(amr_happened)
                    events_since_topology_change = 0;
                else
                    ++events_since_topology_change;

                int local_partial =
                    (iapp.tess.GetPointNo() < iapp.simulation->getCells().size()) ? 1 : 0;
                int global_partial = local_partial;
#ifdef RICH_MPI
                MPI_Allreduce(&local_partial, &global_partial, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(global_partial != 0)
                    ++partial_events;

                // Inspect FMM target pruning and warm micro-LET behavior.
                FmmSolveStats const& st = iapp.acc.getLastStats();
                std::uint64_t fmm_counts[2] = {
                    st.targetParticleCount,
                    static_cast<std::uint64_t>(st.particleCount)};
                int fmm_flags[2] = {
                    st.targetPruneActive ? 1 : 0,
                    st.letTopologyRebuilt ? 1 : 0};
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, fmm_counts, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, fmm_flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(fmm_flags[0] != 0 && fmm_counts[0] < fmm_counts[1])
                    ++fmm_target_pruned_solves;
                // Count warm ITS solves well away from initial entry / AMR / splitter resamples.
                int fmm_reorg[2] = {
                    st.gravitySplittersResampled ? 1 : 0,
                    st.processTopologyRebuilt ? 1 : 0};
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, fmm_reorg, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(fmm_reorg[0] != 0 || fmm_reorg[1] != 0)
                    events_since_topology_change = 0;
                if(events_since_topology_change >= 3 && global_partial != 0)
                {
                    ++warm_fmm_solves;
                    if(fmm_flags[1] != 0)
                        ++warm_let_rebuilds;
                }

                IndividualTimeStepScheduler const* const sched =
                    GetIndividualTimeStepScheduler(*iapp.simulation);
                if(sched != nullptr && sched->initialized())
                {
                    std::uint64_t const cur_tick = sched->currentTick();
                    std::uint64_t loc_act = 0;
                    int bmin = 255, bmax = 0;
                    for(CellTimeState const& cs : sched->states())
                    {
                        if(cs.begin_tick == cur_tick)
                            ++loc_act;
                        bmin = std::min(bmin, static_cast<int>(cs.time_bin));
                        bmax = std::max(bmax, static_cast<int>(cs.time_bin));
                    }
                    std::uint64_t g_act = loc_act;
                    std::uint64_t g_own = static_cast<std::uint64_t>(sched->states().size());
#ifdef RICH_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &g_act, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &g_own, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &bmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &bmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                    if(g_own > 0 && g_act > 0)
                        min_active_frac = std::min(
                            min_active_frac,
                            static_cast<double>(g_act) / static_cast<double>(g_own));
                    if(bmax >= bmin)
                        max_bin_spread = std::max<std::uint8_t>(
                            max_bin_spread, static_cast<std::uint8_t>(bmax - bmin));
                }

                // Direct-sum gravity spot-check right after AMR at a synchronized state!
                if(perm_amr_done && !post_amr_checked && StateSynchronized(*iapp.simulation))
                {
                    direct_err_post_amr =
                        verifyCachedGravityAgainstDirectSum(*iapp.simulation, iapp.tess, G, 64);
                    post_amr_checked = true;
                }
            }
        }

        SynchronizeIndividualState(*iapp.simulation);
        if(!post_amr_checked)
        {
            direct_err_post_amr =
                verifyCachedGravityAgainstDirectSum(*iapp.simulation, iapp.tess, G, 64);
            post_amr_checked = true;
        }

        GravityTotals const its_final = computeGravityTotals(
            iapp.tess, iapp.simulation->getCells(),
            iapp.simulation->getExtensives(), prof);

        double const mass_rel_drift =
            std::abs(its_final.mass - its_init.mass) / std::max(1e-12, its_init.mass);
        double const eq_l1_diff =
            std::abs(its_final.equilibrium_l1 - global_final.equilibrium_l1);
        double const max_rho_rel_diff =
            std::abs(its_final.max_density - global_final.max_density) /
            std::max(1e-12, global_final.max_density);

        // 3. Gravity Box Growth under ITS (GrowDomainAtSynchronizedIndividualState)
        //    + verify refreshed FMM acceleration cache against direct sum + post-growth stepping!
        Vector3D const new_ll(-2.35, -2.35, -2.35);
        Vector3D const new_ur(2.35, 2.35, 2.35);
        std::vector<Vector3D> added_pts;
        std::vector<ComputationalCell3D> added_cells;
        unsigned long long global_max_id =
            static_cast<unsigned long long>(iapp.simulation->GetMaxID());
        for(ComputationalCell3D const& c : iapp.simulation->getCells())
            global_max_id = std::max(global_max_id, static_cast<unsigned long long>(c.ID));
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &global_max_id, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
        if(mpiRank() == 0)
        {
            std::mt19937_64 rng(99887766ULL);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            std::size_t const n_add =
#ifdef RICH_MPI
                1024;
#else
                256;
#endif
            ComputationalCell3D amb;
            amb.density = prof.densityAt(2.2);
            amb.pressure = prof.pressureAt(2.2);
            amb.velocity = Vector3D(0.0, 0.0, 0.0);
            amb.internal_energy = iapp.eos.dp2e(
                amb.density, amb.pressure, amb.tracers, ComputationalCell3D::tracerNames);
            amb.temperature = amb.internal_energy;

            std::size_t next_id = static_cast<std::size_t>(global_max_id) + 1;
            while(added_pts.size() < n_add)
            {
                Vector3D p(
                    new_ll.x + (new_ur.x - new_ll.x) * (1e-3 + 0.998 * u01(rng)),
                    new_ll.y + (new_ur.y - new_ll.y) * (1e-3 + 0.998 * u01(rng)),
                    new_ll.z + (new_ur.z - new_ll.z) * (1e-3 + 0.998 * u01(rng)));
                bool const outside_old =
                    (std::abs(p.x) > 2.02) || (std::abs(p.y) > 2.02) || (std::abs(p.z) > 2.02);
                if(outside_old)
                {
                    added_pts.push_back(p);
                    ComputationalCell3D c = amb;
                    c.ID = next_id++;
                    added_cells.push_back(c);
                }
            }
        }
        IndividualStep::DomainGrowthReport const growth_report =
            FindIndividualStep(*iapp.simulation)->GrowDomainAtSynchronizedIndividualState(
                new_ll, new_ur, added_pts, added_cells);
        requireCheck(growth_report.added_cells > 0 &&
                         growth_report.cells_after == growth_report.cells_before + growth_report.added_cells,
                     "Gravity box growth did not add expected cells");
        requireCheck(growth_report.accelerations_refreshed,
                     "Gravity box growth did not refresh FMM acceleration cache");
        int local_all_pending = 1;
        for(CellTimeState const& cs : GetIndividualTimeStepScheduler(*iapp.simulation)->states())
            if(!cs.gravity_half_kick_pending)
                local_all_pending = 0;
        int global_all_pending = local_all_pending;
#ifdef RICH_MPI
        MPI_Allreduce(&local_all_pending, &global_all_pending, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        requireCheck(global_all_pending == 1,
                     "Not all cells marked gravity_half_kick_pending after gravity box growth");

        double const direct_err_post_growth =
            verifyCachedGravityAgainstDirectSum(*iapp.simulation, iapp.tess, G, 64);

        // Advance 4 post-growth ITS events (first event kicks from refreshed cache!).
        for(int k = 0; k < 4; ++k)
            iapp.simulation->step();
        SynchronizeIndividualState(*iapp.simulation);
        GravityTotals const post_growth = computeGravityTotals(
            iapp.tess, iapp.simulation->getCells(),
            iapp.simulation->getExtensives(), prof);
        double const post_growth_mass_drift =
            std::abs(post_growth.mass - growth_report.mass_after) /
            std::max(1e-12, growth_report.mass_after);

        std::uint64_t fmm_subset_target_evals = iapp.acc.subset_target_evals;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &fmm_subset_target_evals, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
#endif

        if(mpiRank() == 0)
            std::cout << "individual_self_gravity_fmm_amr METRICS:"
                      << " adaptive=" << entered_individual_adaptively
                      << " its_events=" << its_events
                      << " partial=" << partial_events
                      << " spread=" << static_cast<int>(max_bin_spread)
                      << " min_act=" << min_active_frac
                      << " amr=+" << total_refined << "/-" << total_removed
                      << " one_shot=" << one_shot_amr_executed
                      << " subset_fmm=" << fmm_subset_target_evals
                      << " pruned_fmm=" << fmm_target_pruned_solves
                      << " warm_let=" << warm_let_rebuilds << "/" << warm_fmm_solves
                      << " err_amr=" << direct_err_post_amr
                      << " err_growth=" << direct_err_post_growth
                      << " mass_d=" << mass_rel_drift
                      << " post_mass_d=" << post_growth_mass_drift
                      << " eq_l1=" << its_final.equilibrium_l1
                      << " eq_diff=" << eq_l1_diff
                      << " rho_diff=" << max_rho_rel_diff << std::endl;

        // Core assertions.
        requireCheck(entered_individual_adaptively == 1,
                     "SetAdaptiveIntegrationMode(true) failed to transition Global -> Individual");
        requireCheck(partial_events > 0, "Expected partial_events > 0");
        requireCheck(max_bin_spread >= 2, "Expected multi-bin spread >= 2");
        requireCheck(total_refined > 0 && total_removed > 0,
                     "Expected both AMR refinements and derefinements");
        requireCheck(one_shot_amr_executed == 1,
                     "One-shot RequestIndividualAMR did not execute exactly once");
        requireCheck(fmm_subset_target_evals > 0,
                     "Expected EvaluateIndividualTargets subset evaluations > 0");
#ifdef RICH_MPI
        requireCheck(fmm_target_pruned_solves > 0,
                     "Expected incremental distributed FMM target-pruned solves > 0");
#endif
        requireCheck(direct_err_post_amr <= 0.05,
                     "Post-AMR cached FMM acceleration error vs direct sum > 0.05");
        requireCheck(direct_err_post_growth <= 0.05,
                     "Post-growth cached FMM acceleration error vs direct sum > 0.05");
        requireCheck(mass_rel_drift <= 1e-10,
                     "Pre-growth ITS mass conservation drift > 1e-10");
        requireCheck(post_growth_mass_drift <= 1e-10,
                     "Post-growth ITS mass conservation drift > 1e-10");
        requireCheck(its_final.equilibrium_l1 <= 0.08,
                     "ITS Lane-Emden equilibrium density L1 error > 0.08");
        requireCheck(eq_l1_diff <= 0.04,
                     "ITS vs Global equilibrium density L1 diff > 0.04");
        requireCheck(max_rho_rel_diff <= 0.15,
                     "ITS vs Global peak central density diff > 15%");

        if(mpiRank() == 0)
        {
            std::ofstream out("individual_self_gravity_fmm_amr_metrics.txt");
            out << std::setprecision(12)
#ifdef RICH_MPI
                << "mode mpi\n"
#else
                << "mode serial\n"
#endif
                << "pass 1\n"
                << "np " << np << "\n"
                << "ranks " << mpiSize() << "\n"
                << "global_cycles " << global_cycles << "\n"
                << "entered_individual_adaptively " << entered_individual_adaptively << "\n"
                << "its_events " << its_events << "\n"
                << "partial_events " << partial_events << "\n"
                << "max_bin_spread " << static_cast<int>(max_bin_spread) << "\n"
                << "min_active_frac " << min_active_frac << "\n"
                << "total_refined " << total_refined << "\n"
                << "total_removed " << total_removed << "\n"
                << "perm_amr_calls " << perm_amr_calls << "\n"
                << "one_shot_amr_executed " << one_shot_amr_executed << "\n"
                << "fmm_subset_target_evals " << fmm_subset_target_evals << "\n"
                << "fmm_target_pruned_solves " << fmm_target_pruned_solves << "\n"
                << "warm_fmm_solves " << warm_fmm_solves << "\n"
                << "warm_let_rebuilds " << warm_let_rebuilds << "\n"
                << "direct_err_post_amr " << direct_err_post_amr << "\n"
                << "direct_err_post_growth " << direct_err_post_growth << "\n"
                << "growth_added_cells " << growth_report.added_cells << "\n"
                << "growth_accelerations_refreshed " << (growth_report.accelerations_refreshed ? 1 : 0) << "\n"
                << "mass_rel_drift " << mass_rel_drift << "\n"
                << "post_growth_mass_drift " << post_growth_mass_drift << "\n"
                << "global_equilibrium_l1 " << global_final.equilibrium_l1 << "\n"
                << "its_equilibrium_l1 " << its_final.equilibrium_l1 << "\n"
                << "eq_l1_diff " << eq_l1_diff << "\n"
                << "max_rho_rel_diff " << max_rho_rel_diff << "\n";
            std::cout << "individual_self_gravity_fmm_amr PASS:"
                      << " its_events=" << its_events
                      << " pruned_fmm=" << fmm_target_pruned_solves
                      << " warm_let_rebuilds=" << warm_let_rebuilds
                      << " refined=" << total_refined
                      << " removed=" << total_removed
                      << " direct_err_amr=" << direct_err_post_amr
                      << " direct_err_growth=" << direct_err_post_growth
                      << " eq_l1=" << its_final.equilibrium_l1 << std::endl;
        }
    }
    catch(UniversalError const& eo)
    {
        status = 1;
        failure = eo.getErrorMessage();
        reportError(eo);
    }
    catch(std::exception const& ex)
    {
        status = 1;
        failure = ex.what();
    }

#ifdef RICH_MPI
    int global_status = status;
    MPI_Allreduce(&status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    status = global_status;
#endif
    if(status != 0 && mpiRank() == 0)
        std::cerr << "individual_self_gravity_fmm_amr FAILED: " << failure << std::endl;
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return status;
}
