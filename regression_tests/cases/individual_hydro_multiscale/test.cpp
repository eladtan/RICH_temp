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
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/SourceTerm3D.hpp"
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

struct HydroTotals
{
    double mass = 0.0;
    Vector3D momentum = Vector3D(0.0, 0.0, 0.0);
    double energy = 0.0;
    double tracer = 0.0;
    std::uint64_t cells = 0;
};

HydroTotals computeTotals(std::vector<Conserved3D> const& exts)
{
    double vals[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::uint64_t count = static_cast<std::uint64_t>(exts.size());
    for(Conserved3D const& e : exts)
    {
        vals[0] += e.mass;
        vals[1] += e.momentum.x;
        vals[2] += e.momentum.y;
        vals[3] += e.momentum.z;
        vals[4] += e.energy;
        vals[5] += e.tracers[0];
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, vals, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    HydroTotals t;
    t.mass = vals[0];
    t.momentum = Vector3D(vals[1], vals[2], vals[3]);
    t.energy = vals[4];
    t.tracer = vals[5];
    t.cells = count;
    return t;
}

struct RadialProfile
{
    static constexpr std::size_t kBins = 32;
    static constexpr double kRMax = 0.65;
    std::array<double, kBins> rho{};
    std::array<double, kBins> pressure{};
    std::array<double, kBins> volume{};
    double shock_radius = 0.0;
};

RadialProfile computeRadialProfile(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    Vector3D const& center)
{
    std::array<double, RadialProfile::kBins> mass_sum{};
    std::array<double, RadialProfile::kBins> pv_sum{};
    std::array<double, RadialProfile::kBins> vol_sum{};
    double const dr = RadialProfile::kRMax / static_cast<double>(RadialProfile::kBins);
    std::size_t const n = tess.GetPointNo();
    for(std::size_t i = 0; i < n; ++i)
    {
        double const r = abs(tess.GetCellCM(i) - center);
        if(r >= RadialProfile::kRMax)
            continue;
        std::size_t const b = std::min<std::size_t>(
            RadialProfile::kBins - 1, static_cast<std::size_t>(r / dr));
        double const v = tess.GetVolume(i);
        mass_sum[b] += cells[i].density * v;
        pv_sum[b] += cells[i].pressure * v;
        vol_sum[b] += v;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, mass_sum.data(), static_cast<int>(RadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, pv_sum.data(), static_cast<int>(RadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, vol_sum.data(), static_cast<int>(RadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    RadialProfile prof;
    double peak_rho = -1.0;
    std::size_t peak_bin = 0;
    for(std::size_t b = 0; b < RadialProfile::kBins; ++b)
    {
        prof.volume[b] = vol_sum[b];
        if(vol_sum[b] > 0.0)
        {
            prof.rho[b] = mass_sum[b] / vol_sum[b];
            prof.pressure[b] = pv_sum[b] / vol_sum[b];
            if(prof.rho[b] > peak_rho)
            {
                peak_rho = prof.rho[b];
                peak_bin = b;
            }
        }
    }
    prof.shock_radius = (static_cast<double>(peak_bin) + 0.5) * dr;
    return prof;
}

double profileRelativeL1(std::array<double, RadialProfile::kBins> const& ref,
                         std::array<double, RadialProfile::kBins> const& test,
                         std::array<double, RadialProfile::kBins> const& vol)
{
    double num = 0.0;
    double den = 0.0;
    for(std::size_t b = 0; b < RadialProfile::kBins; ++b)
    {
        if(vol[b] <= 0.0)
            continue;
        num += vol[b] * std::abs(test[b] - ref[b]);
        den += vol[b] * std::abs(ref[b]);
    }
    return den > 0.0 ? (num / den) : 0.0;
}

// Generate deterministic graded 3D points on [-1, 1]^3:
// 35% clustered in a dense core around blast_center (r <= 0.45) to create
// a genuine multi-scale spatial & acoustic CFL hierarchy spanning 4-5+ bins,
// and 65% filling the surrounding ambient box.
std::vector<Vector3D> generateGradedPoints(
    std::size_t total_points,
    Vector3D const& ll,
    Vector3D const& ur,
    Vector3D const& center)
{
    std::vector<Vector3D> pts;
    if(mpiRank() == 0)
    {
        pts.reserve(total_points);
        std::mt19937_64 rng(20261218ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> um11(-1.0, 1.0);

        std::size_t const core_points = (total_points * 35) / 100;
        double const core_rmax = 0.45;
        while(pts.size() < core_points)
        {
            double const cos_t = um11(rng);
            double const sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            double const phi = 2.0 * M_PI * u01(rng);
            // Skewed radial density ~ r^-1.2 so inner blast cells are ~5x finer than ambient.
            double const r = core_rmax * std::pow(u01(rng), 0.55);
            Vector3D p(center.x + r * sin_t * std::cos(phi),
                       center.y + r * sin_t * std::sin(phi),
                       center.z + r * cos_t);
            if(p.x > ll.x + 1e-4 && p.x < ur.x - 1e-4 &&
               p.y > ll.y + 1e-4 && p.y < ur.y - 1e-4 &&
               p.z > ll.z + 1e-4 && p.z < ur.z - 1e-4)
            {
                pts.push_back(p);
            }
        }
        while(pts.size() < total_points)
        {
            pts.emplace_back(
                ll.x + (ur.x - ll.x) * (1e-4 + (1.0 - 2e-4) * u01(rng)),
                ll.y + (ur.y - ll.y) * (1e-4 + (1.0 - 2e-4) * u01(rng)),
                ll.z + (ur.z - ll.z) * (1e-4 + (1.0 - 2e-4) * u01(rng)));
        }
    }
#ifdef RICH_MPI
    pts = MPI_Spread(pts, 0, MPI_COMM_WORLD);
#endif
    pts = RoundGrid3D(pts, ll, ur, 5);
    return pts;
}

std::vector<ComputationalCell3D> buildInitialCells(
    Tessellation3D const& tess,
    IdealGas const& eos,
    Vector3D const& center,
    double blast_radius,
    double blast_energy)
{
    std::size_t const n = tess.GetPointNo();
    double local_blast_vol = 0.0;
    for(std::size_t i = 0; i < n; ++i)
        if(abs(tess.GetCellCM(i) - center) < blast_radius)
            local_blast_vol += tess.GetVolume(i);
    double global_blast_vol = local_blast_vol;
#ifdef RICH_MPI
    MPI_Allreduce(&local_blast_vol, &global_blast_vol, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    requireCheck(global_blast_vol > 0.0, "No cells fell inside initial Sedov blast core");
    double const inner_e = blast_energy / global_blast_vol; // rho_0 = 1.0
    double const outer_p = 1e-5;
    double const outer_e = outer_p / ((5.0 / 3.0 - 1.0) * 1.0);

    std::vector<ComputationalCell3D> cells(n);
    for(std::size_t i = 0; i < n; ++i)
    {
        Vector3D const d = tess.GetCellCM(i) - center;
        double const r = abs(d);
        cells[i].density = 1.0;
        // Localized divergence-free azimuthal-like shear around the blast center
        // that decays smoothly to zero well before the box walls (tests shear CFL
        // without introducing boundary momentum transfer).
        double const env = std::exp(-(r * r) / (0.14 * 0.14));
        cells[i].velocity = Vector3D(-0.25 * d.y * env, 0.25 * d.x * env, 0.0);
        if(r < blast_radius)
        {
            cells[i].internal_energy = inner_e;
            cells[i].tracers[0] = 1.0;
        }
        else
        {
            cells[i].internal_energy = outer_e;
            cells[i].tracers[0] = 0.0;
        }
        cells[i].pressure = eos.de2p(cells[i].density, cells[i].internal_energy,
                                     cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].temperature = cells[i].internal_energy;
    }
    return cells;
}

struct HydroApp
{
    Voronoi3D tess;
    IdealGas eos = IdealGas(5.0 / 3.0);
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

    HydroApp(Vector3D const& ll, Vector3D const& ur,
             std::vector<Vector3D> const& pts,
             Vector3D const& center, double blast_radius, double blast_energy)
        : tess(ll, ur),
          interp(eos, ghost),
          rigid_flux(rs),
          normal_flux(rs),
          flux_seq{{&isboundary, &rigid_flux}, {&isbulk, &normal_flux}},
          flux(flux_seq, interp),
          eu(eu_seq),
          tsf(std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force)),
          pm(bpm, eos)
    {
#ifdef RICH_MPI
        tess.BuildParallel(pts);
#else
        tess.Build(pts);
#endif
        std::vector<ComputationalCell3D> cells =
            buildInitialCells(tess, eos, center, blast_radius, blast_energy);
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

void runVerifyPartialBuildSpotCheck(Vector3D const& ll, Vector3D const& ur,
                                    Vector3D const& center)
{
    std::size_t const n_small = (mpiSize() > 1)
        ? static_cast<std::size_t>(std::max<int>(2000, mpiSize() * 64))
        : 1500;
    std::vector<Vector3D> pts = generateGradedPoints(n_small, ll, ur, center);
    HydroApp app(ll, ur, pts, center, 0.12, 1.0);
    app.simulation->step();
    IndividualTimeStepOptions opts;
    opts.initial_bin = 30;
    opts.maximum_bin = 40;
    opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    opts.verify_partial_build = true;
    EnableIndividualTimeSteps(*app.simulation, opts);
    for(int ev = 0; ev < 6; ++ev)
        app.simulation->step();
    SynchronizeIndividualState(*app.simulation);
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
        ComputationalCell3D::tracerNames = {"blast_dye"};
        Vector3D const ll(-1.0, -1.0, -1.0);
        Vector3D const ur(1.0, 1.0, 1.0);
        Vector3D const blast_center(0.20, -0.15, 0.10);
        double const blast_radius = 0.08;
        double const blast_energy = 1.0;
        double const tf = 0.05;

        std::size_t const default_np =
#ifdef RICH_MPI
            100000;
#else
            8000;
#endif
        std::size_t const np = envSize("RICH_TEST_POINT_COUNT", default_np);

        if(mpiRank() == 0)
            std::cout << "individual_hydro_multiscale: np=" << np
                      << " ranks=" << mpiSize() << " tf=" << tf << std::endl;

        // 0. Quick AutoPartial vs FullReference geometry parity spot-check.
        runVerifyPartialBuildSpotCheck(ll, ur, blast_center);
        int const verify_partial_build_ok = 1;

        // Build identical initial point cloud for Global and ITS runs.
        std::vector<Vector3D> const initial_points =
            generateGradedPoints(np, ll, ur, blast_center);

        // 1. Global Reference Run
        RadialProfile global_profile;
        HydroTotals global_initial;
        HydroTotals global_final;
        std::size_t global_cycles = 0;
        {
            HydroApp global_app(ll, ur, initial_points,
                                blast_center, blast_radius, blast_energy);
            global_initial = computeTotals(global_app.simulation->getExtensives());
            while(global_app.simulation->GetTime() < tf)
            {
                double const rem = tf - global_app.simulation->GetTime();
                if(rem <= 1e-14)
                    break;
                global_app.simulation->step();
                if(global_app.simulation->GetTime() +
                       global_app.simulation->GetTimeStep() > tf)
                    global_app.simulation->SetTimeStep(
                        std::max(1e-12, tf - global_app.simulation->GetTime()));
            }
            global_final = computeTotals(global_app.simulation->getExtensives());
            global_profile = computeRadialProfile(
                global_app.tess, global_app.simulation->getCells(), blast_center);
            global_cycles = global_app.simulation->GetCycle();
        }

        // 2. Variable AutoPartial ITS Run (with Active-Hilbert auto-rebalance,
        //    online auto-tuners, mid-run auto-sync WriteSnapshot3D, and
        //    mid-run WriteSimulation/ReadSimulation checkpoint restart!)
        char const* const art = std::getenv("THUNDER_ARTIFACT_DIR");
        std::filesystem::path scratch =
            ((art != nullptr && art[0] != '\0') ? std::filesystem::path(art)
                                                : std::filesystem::current_path()) /
            ("hydro_multiscale_tmp_" + std::to_string(mpiSize()));
        if(mpiRank() == 0)
            std::filesystem::create_directories(scratch);
        mpiBarrier();

        std::uint64_t its_events = 0;
        std::uint64_t partial_mesh_events = 0;
        std::uint64_t partial_fallbacks = 0;
        std::uint64_t zero_active_rank_events = 0;
        std::uint8_t max_bin_spread = 0;
        int max_effective_k = 0;
        double min_active_fraction = 1.0;
        int snapshot_autosync_ok = 0;
        int restart_verified = 0;

        HydroTotals its_initial;
        HydroTotals its_final;
        RadialProfile its_profile;

        auto observeStep = [&](HydroApp& app) {
            ++its_events;
            std::size_t const owned_total = app.simulation->getCells().size();
            std::size_t const mesh_pts = app.tess.GetPointNo();
            int local_partial = (mesh_pts < owned_total) ? 1 : 0;
            int global_partial = local_partial;
#ifdef RICH_MPI
            MPI_Allreduce(&local_partial, &global_partial, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(global_partial != 0)
                ++partial_mesh_events;

            IndividualTimeStepScheduler const* const sched =
                GetIndividualTimeStepScheduler(*app.simulation);
            if(sched != nullptr && sched->initialized())
            {
                max_effective_k = std::max(max_effective_k,
                                           sched->effectiveMaximumBinSpread());
                std::uint64_t const cur_tick = sched->currentTick();
                std::uint64_t local_active = 0;
                int local_bmin = 255;
                int local_bmax = 0;
                for(CellTimeState const& st : sched->states())
                {
                    if(st.begin_tick == cur_tick)
                        ++local_active;
                    local_bmin = std::min(local_bmin, static_cast<int>(st.time_bin));
                    local_bmax = std::max(local_bmax, static_cast<int>(st.time_bin));
                }
                std::uint64_t global_active = local_active;
                std::uint64_t global_owned = static_cast<std::uint64_t>(owned_total);
                int local_zero_active = (owned_total > 0 && local_active == 0) ? 1 : 0;
                int any_zero_active = local_zero_active;
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, &global_active, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &global_owned, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &local_bmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &local_bmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                MPI_Allreduce(&local_zero_active, &any_zero_active, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(any_zero_active != 0)
                    ++zero_active_rank_events;
                if(global_owned > 0 && global_active > 0)
                {
                    double const frac = static_cast<double>(global_active) /
                                        static_cast<double>(global_owned);
                    min_active_fraction = std::min(min_active_fraction, frac);
                }
                if(local_bmax >= local_bmin)
                    max_bin_spread = std::max<std::uint8_t>(
                        max_bin_spread, static_cast<std::uint8_t>(local_bmax - local_bmin));
                partial_fallbacks += ConsumeIndividualPartialMeshFallbacks(*sched);
            }
            for(ComputationalCell3D const& c : app.simulation->getCells())
            {
                requireCheck(std::isfinite(c.density) && c.density > 0.0 &&
                                 std::isfinite(c.pressure) && c.pressure > 0.0 &&
                                 std::isfinite(c.internal_energy) && c.internal_energy > 0.0,
                             "Non-positive or non-finite cell during ITS hydro");
            }
        };

        std::string const ckpt_file = (scratch / "hydro_mid_ckpt.h5").string();
        std::string const snap_file = (scratch / "hydro_mid_snap.h5").string();
        double ckpt_time = 0.0;
        std::uint64_t ckpt_tick = 0;
        HydroTotals ckpt_totals;

        // First half: t = 0 -> 0.45 * tf, auto-sync snapshot + checkpoint.
        {
            HydroApp its_app(ll, ur, initial_points,
                             blast_center, blast_radius, blast_energy);
            its_initial = computeTotals(its_app.simulation->getExtensives());

            // 1 Global step to seed anchor reference, then enter AutoPartial ITS.
            its_app.simulation->step();
            IndividualTimeStepOptions opts;
            opts.time_quantum = 0.0; // margin-derived anchor
            opts.initial_bin = 30;
            opts.maximum_bin = 40;
            opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
#ifdef RICH_MPI
            opts.auto_rebalance = true;
            opts.rebalance_before_first_event = true;
            opts.rebalance_threshold = 1.15;
            opts.rebalance_cooldown_events = 4;
            opts.active_hilbert_cache = true;
            opts.active_hilbert_segment_bins = true;
#endif
            EnableIndividualTimeSteps(*its_app.simulation, opts);

            double const t_mid = 0.45 * tf;
            while(its_app.simulation->GetTime() < t_mid)
            {
                its_app.simulation->step();
                observeStep(its_app);
            }
            // Test 1-line WriteSnapshot3D auto-sync from possibly unsynchronized ITS state.
#ifdef RICH_MPI
            WriteSnapshot3DParallel(*its_app.simulation, *its_app.sim, snap_file, {}, false);
#else
            WriteSnapshot3D(*its_app.simulation, *its_app.sim, snap_file, {}, false);
#endif
            requireCheck(StateSynchronized(*its_app.simulation),
                         "WriteSnapshot3D failed to synchronize ITS state");
            snapshot_autosync_ok = 1;

            ckpt_time = its_app.simulation->GetTime();
            ckpt_tick = GetIndividualTimeStepScheduler(*its_app.simulation)->currentTick();
            ckpt_totals = computeTotals(its_app.simulation->getExtensives());
            WriteSimulation(*its_app.simulation, ckpt_file);
            mpiBarrier();
        }

        // Second half: restore from checkpoint and evolve to tf!
        {
            HydroApp resumed(ll, ur, initial_points,
                             blast_center, blast_radius, blast_energy);
            ReadSimulation(ckpt_file, *resumed.simulation);
            HydroTotals const resumed_totals =
                computeTotals(resumed.simulation->getExtensives());
            requireCheck(GetTimeIntegrationMode(*resumed.simulation) ==
                             TimeIntegrationMode::Individual,
                         "Restored hydro simulation not in Individual mode");
            requireCheck(std::abs(resumed.simulation->GetTime() - ckpt_time) <= 1e-14 &&
                             GetIndividualTimeStepScheduler(*resumed.simulation)->currentTick() == ckpt_tick,
                         "Restored hydro simulation time/tick mismatch");
            requireCheck(resumed_totals.cells == ckpt_totals.cells &&
                             std::abs(resumed_totals.mass - ckpt_totals.mass) <= 1e-12 * ckpt_totals.mass &&
                             std::abs(resumed_totals.energy - ckpt_totals.energy) <= 1e-12 * std::abs(ckpt_totals.energy),
                         "Restored hydro simulation conserved totals mismatch");
            restart_verified = 1;

            while(resumed.simulation->GetTime() < tf - 1e-12)
            {
                clampTerminal(*resumed.simulation, tf);
                resumed.simulation->step();
                observeStep(resumed);
            }
            SynchronizeIndividualState(*resumed.simulation);
            its_final = computeTotals(resumed.simulation->getExtensives());
            its_profile = computeRadialProfile(
                resumed.tess, resumed.simulation->getCells(), blast_center);
        }

        mpiBarrier();
        if(mpiRank() == 0)
        {
            std::error_code ec;
            std::filesystem::remove_all(scratch, ec);
        }

        // Compute conservation & physics parity metrics.
        double const mass_rel_drift =
            std::abs(its_final.mass - its_initial.mass) / std::max(1.0, its_initial.mass);
        double const energy_rel_drift =
            std::abs(its_final.energy - its_initial.energy) / std::max(1.0, std::abs(its_initial.energy));
        double const mom_scale =
            std::sqrt(std::max(1.0, its_initial.mass * std::abs(its_initial.energy)));
        double const momentum_rel_drift =
            abs(its_final.momentum - its_initial.momentum) / mom_scale;
        double const momentum_global_vs_its_diff =
            abs(its_final.momentum - global_final.momentum) / mom_scale;
        double const tracer_rel_drift =
            std::abs(its_final.tracer - its_initial.tracer) / std::max(1e-12, its_initial.tracer);
        double const shock_radius_rel_diff =
            std::abs(its_profile.shock_radius - global_profile.shock_radius) /
            std::max(1e-6, global_profile.shock_radius);
        double const rho_l1_rel_diff =
            profileRelativeL1(global_profile.rho, its_profile.rho, global_profile.volume);
        double const p_l1_rel_diff =
            profileRelativeL1(global_profile.pressure, its_profile.pressure, global_profile.volume);
        double const global_vs_its_energy_diff =
            std::abs(its_final.energy - global_final.energy) /
            std::max(1.0, std::abs(global_final.energy));

        if(mpiRank() == 0)
            std::cout << "individual_hydro_multiscale METRICS:"
                      << " its_events=" << its_events
                      << " partial=" << partial_mesh_events
                      << " spread=" << static_cast<int>(max_bin_spread)
                      << " min_active_frac=" << min_active_fraction
                      << " mass_drift=" << mass_rel_drift
                      << " energy_drift=" << energy_rel_drift
                      << " tracer_drift=" << tracer_rel_drift
                      << " mom_drift=" << momentum_rel_drift
                      << " mom_vs_global=" << momentum_global_vs_its_diff
                      << " rho_L1=" << rho_l1_rel_diff
                      << " p_L1=" << p_l1_rel_diff
                      << " r_diff=" << shock_radius_rel_diff << std::endl;

        // Assertions.
        requireCheck(partial_mesh_events > 0, "Expected partial_mesh_events > 0");
        requireCheck(partial_fallbacks == 0, "Expected zero partial mesh fallbacks");
        requireCheck(max_bin_spread >= 3, "Expected multi-bin spread >= 3");
        requireCheck(min_active_fraction < 0.50,
                     "Expected sparse partial steps with active fraction < 0.50");
#ifdef RICH_MPI
        if(mpiSize() >= 8)
            requireCheck(zero_active_rank_events > 0,
                         "Expected at least one event with a zero-active MPI rank");
#endif
        requireCheck(mass_rel_drift <= 1e-11, "Mass conservation drift > 1e-11");
        requireCheck(energy_rel_drift <= 1e-11, "Energy conservation drift > 1e-11");
        requireCheck(tracer_rel_drift <= 1e-11, "Passive tracer conservation drift > 1e-11");
        requireCheck(momentum_global_vs_its_diff <= 1e-2,
                     "Momentum parity vs Global > 1e-2");
        requireCheck(shock_radius_rel_diff <= 0.10, "Shock radius parity vs Global > 10%");
        requireCheck(rho_l1_rel_diff <= 0.10, "Density radial profile L1 diff vs Global > 10%");
        requireCheck(p_l1_rel_diff <= 0.15, "Pressure radial profile L1 diff vs Global > 15%");

        if(mpiRank() == 0)
        {
            std::ofstream out("individual_hydro_multiscale_metrics.txt");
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
                << "its_events " << its_events << "\n"
                << "partial_mesh_events " << partial_mesh_events << "\n"
                << "partial_fallbacks " << partial_fallbacks << "\n"
                << "max_bin_spread " << static_cast<int>(max_bin_spread) << "\n"
                << "max_effective_k " << max_effective_k << "\n"
                << "min_active_fraction " << min_active_fraction << "\n"
                << "zero_active_rank_events " << zero_active_rank_events << "\n"
                << "verify_partial_build_ok " << verify_partial_build_ok << "\n"
                << "snapshot_autosync_ok " << snapshot_autosync_ok << "\n"
                << "restart_verified " << restart_verified << "\n"
                << "mass_rel_drift " << mass_rel_drift << "\n"
                << "momentum_rel_drift " << momentum_rel_drift << "\n"
                << "momentum_global_vs_its_diff " << momentum_global_vs_its_diff << "\n"
                << "energy_rel_drift " << energy_rel_drift << "\n"
                << "tracer_rel_drift " << tracer_rel_drift << "\n"
                << "global_vs_its_energy_diff " << global_vs_its_energy_diff << "\n"
                << "shock_radius_global " << global_profile.shock_radius << "\n"
                << "shock_radius_its " << its_profile.shock_radius << "\n"
                << "shock_radius_rel_diff " << shock_radius_rel_diff << "\n"
                << "rho_profile_l1_rel_diff " << rho_l1_rel_diff << "\n"
                << "p_profile_l1_rel_diff " << p_l1_rel_diff << "\n";
            std::cout << "individual_hydro_multiscale PASS:"
                      << " its_events=" << its_events
                      << " partial=" << partial_mesh_events
                      << " spread=" << static_cast<int>(max_bin_spread)
                      << " min_active_frac=" << min_active_fraction
                      << " rho_L1=" << rho_l1_rel_diff
                      << " mass_drift=" << mass_rel_drift << std::endl;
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
        std::cerr << "individual_hydro_multiscale FAILED: " << failure << std::endl;
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return status;
}
