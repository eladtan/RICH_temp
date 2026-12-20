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
#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/DiffusionForce.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/AMR3D.hpp"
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
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

constexpr double kEv = 1.602176634e-12;
constexpr double kKev = 1e3 * kEv;
constexpr double kEvK = kEv / CG::boltzmann_constant;
constexpr double kKevK = 1e3 * kEvK;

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

// Grey + Compton opacity for Stage A (Grey Diffusion + Directed DiffusionForce).
class GreyRadHydroOpacity : public OpacityCalculator
{
public:
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        return CalcDiffusionCoefficientAtTemperature(cell, cell.temperature);
    }

    double CalcDiffusionCoefficientAtTemperature(
        ComputationalCell3D const& cell, double T) const
    {
        double const sigma_a = CalcPlanckOpacityAtTemperature(cell, T);
        double const sigma_s = CalcScatteringOpacity(cell);
        return CG::speed_of_light / (3.0 * std::max(1e-30, sigma_a + sigma_s));
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
    }

    double CalcPlanckOpacityAtTemperature(
        ComputationalCell3D const& cell, double T) const override
    {
        double const T_clamped = std::max(1e4, T);
        // Smooth Kramers-like free-free absorption in CGS (~0.1 cm^-1 at 1 keV, rho=1).
        double const t_kev = T_clamped / kKevK;
        return 0.15 * cell.density * cell.density * std::pow(t_kev, -2.5);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    {
        return 0.4 * cell.density;
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double /*energy*/) const override
    {
        return CalcDiffusionCoefficient(cell);
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double /*energy*/) const override
    {
        return CalcPlanckOpacity(cell);
    }
};

// Off-center graded 3D point cloud inside [-L, L]^3 so core cells are ~3.5x finer
// than ambient cells, producing a genuine multi-bin rad-hydro hierarchy & empty-active MPI ranks.
std::vector<Vector3D> generateRadPoints(
    std::size_t total_points,
    Vector3D const& ll,
    Vector3D const& ur,
    Vector3D const& center,
    double core_rmax)
{
    std::vector<Vector3D> pts;
    if(mpiRank() == 0)
    {
        pts.reserve(total_points);
        std::mt19937_64 rng(20261220ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::uniform_real_distribution<double> um11(-1.0, 1.0);

        std::size_t const n_core = (total_points * 35) / 100;
        while(pts.size() < n_core)
        {
            double const cos_t = um11(rng);
            double const sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            double const phi = 2.0 * M_PI * u01(rng);
            double const r = core_rmax * std::pow(u01(rng), 0.58);
            Vector3D p(center.x + r * sin_t * std::cos(phi),
                       center.y + r * sin_t * std::sin(phi),
                       center.z + r * cos_t);
            if(p.x > ll.x + 1e-2 && p.x < ur.x - 1e-2 &&
               p.y > ll.y + 1e-2 && p.y < ur.y - 1e-2 &&
               p.z > ll.z + 1e-2 && p.z < ur.z - 1e-2)
                pts.push_back(p);
        }
        while(pts.size() < total_points)
        {
            pts.emplace_back(
                ll.x + (ur.x - ll.x) * (1e-3 + 0.998 * u01(rng)),
                ll.y + (ur.y - ll.y) * (1e-3 + 0.998 * u01(rng)),
                ll.z + (ur.z - ll.z) * (1e-3 + 0.998 * u01(rng)));
        }
    }
#ifdef RICH_MPI
    pts = MPI_Spread(pts, 0, MPI_COMM_WORLD);
#endif
    pts = RoundGrid3D(pts, ll, ur, 4);
    return pts;
}

struct RadTotals
{
    double mass = 0.0;
    double e_gas = 0.0;
    double e_rad = 0.0;
    double e_tot = 0.0;
    std::array<double, ENERGY_GROUPS_NUM> spectrum{};
    double high_energy_frac = 0.0;
    std::uint64_t cells = 0;
};

RadTotals computeRadTotals(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<Conserved3D> const& exts,
    std::vector<double> const& group_centers,
    bool multigroup)
{
    double vals[3] = {0.0, 0.0, 0.0}; // mass, e_gas (total hydro), e_rad
    std::array<double, ENERGY_GROUPS_NUM> spec{};
    std::uint64_t count = static_cast<std::uint64_t>(cells.size());
    std::size_t const n = tess.GetPointNo();
    for(std::size_t i = 0; i < n; ++i)
    {
        vals[0] += exts[i].mass;
        vals[1] += exts[i].energy;
        vals[2] += exts[i].Erad;
        if(multigroup)
        {
            for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                spec[g] += exts[i].Eg[g];
        }
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, vals, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if(multigroup)
        MPI_Allreduce(MPI_IN_PLACE, spec.data(), static_cast<int>(ENERGY_GROUPS_NUM),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    RadTotals t;
    t.mass = vals[0];
    t.e_gas = vals[1];
    t.e_rad = vals[2];
    t.e_tot = vals[1] + vals[2];
    t.spectrum = spec;
    t.cells = count;
    if(multigroup)
    {
        double sum_all = 0.0;
        double sum_hi = 0.0;
        for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        {
            sum_all += spec[g];
            if(group_centers[g] >= 3.0 * kKev)
                sum_hi += spec[g];
        }
        t.high_energy_frac = sum_all > 0.0 ? (sum_hi / sum_all) : 0.0;
    }
    return t;
}

struct RadRadialProfile
{
    static constexpr std::size_t kBins = 24;
    double r_max = 8.0;
    std::array<double, kBins> T_gas{};
    std::array<double, kBins> T_rad{};
    std::array<double, kBins> vol{};
};

RadRadialProfile computeRadProfile(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    Vector3D const& center,
    double r_max)
{
    std::array<double, RadRadialProfile::kBins> tg_sum{};
    std::array<double, RadRadialProfile::kBins> er_sum{};
    std::array<double, RadRadialProfile::kBins> v_sum{};
    double const dr = r_max / static_cast<double>(RadRadialProfile::kBins);
    std::size_t const n = tess.GetPointNo();
    for(std::size_t i = 0; i < n; ++i)
    {
        double const r = abs(tess.GetCellCM(i) - center);
        if(r >= r_max)
            continue;
        std::size_t const b = std::min<std::size_t>(
            RadRadialProfile::kBins - 1, static_cast<std::size_t>(r / dr));
        double const v = tess.GetVolume(i);
        tg_sum[b] += cells[i].temperature * v;
        er_sum[b] += std::max(0.0, cells[i].Erad * cells[i].density) * v;
        v_sum[b] += v;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, tg_sum.data(), static_cast<int>(RadRadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, er_sum.data(), static_cast<int>(RadRadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, v_sum.data(), static_cast<int>(RadRadialProfile::kBins),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    RadRadialProfile p;
    p.r_max = r_max;
    for(std::size_t b = 0; b < RadRadialProfile::kBins; ++b)
    {
        p.vol[b] = v_sum[b];
        if(v_sum[b] > 0.0)
        {
            p.T_gas[b] = tg_sum[b] / v_sum[b];
            double const er_avg = er_sum[b] / v_sum[b];
            p.T_rad[b] = std::pow(std::max(0.0, er_avg) / CG::radiation_constant, 0.25);
        }
    }
    return p;
}

double radProfileRelL1(
    std::array<double, RadRadialProfile::kBins> const& ref,
    std::array<double, RadRadialProfile::kBins> const& test,
    std::array<double, RadRadialProfile::kBins> const& vol)
{
    double num = 0.0, den = 0.0;
    for(std::size_t b = 0; b < RadRadialProfile::kBins; ++b)
    {
        if(vol[b] <= 0.0)
            continue;
        num += vol[b] * std::abs(test[b] - ref[b]);
        den += vol[b] * std::abs(ref[b]);
    }
    return den > 0.0 ? (num / den) : 0.0;
}

double spectrumRelL1(
    std::array<double, ENERGY_GROUPS_NUM> const& ref,
    std::array<double, ENERGY_GROUPS_NUM> const& test)
{
    double num = 0.0, den = 0.0;
    for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
    {
        num += std::abs(test[g] - ref[g]);
        den += std::abs(ref[g]);
    }
    return den > 0.0 ? (num / den) : 0.0;
}

std::vector<ComputationalCell3D> buildInitialRadCells(
    Tessellation3D const& tess,
    IdealGas const& eos,
    Vector3D const& center,
    double core_r,
    std::vector<double> const& group_bounds,
    bool multigroup)
{
    std::size_t const n = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(n);
    double const T_amb = 0.15 * kKevK;
    double const T_hot_gas = 3.5 * kKevK;
    double const T_hot_rad = 0.9 * kKevK; // Optically thick non-equilibrium (y ~ 1.3) -> clean Compton upscattering!
    for(std::size_t i = 0; i < n; ++i)
    {
        Vector3D const d = tess.GetCellCM(i) - center;
        double const r = abs(d);
        double const core_w = std::exp(-(r * r) / (core_r * core_r));
        cells[i].density = 10.0;
        cells[i].temperature = T_amb + (T_hot_gas - T_amb) * core_w;
        cells[i].internal_energy = eos.dT2e(
            cells[i].density, cells[i].temperature,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].pressure = eos.de2p(
            cells[i].density, cells[i].internal_energy,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        // Smooth radial expansion up to ~0.01 c in the hot core, zero near box walls.
        double const v_env = (r > 1e-12)
            ? (3.0e8 * (r / core_r) * std::exp(-(r * r) / (2.2 * core_r * core_r)))
            : 0.0;
        cells[i].velocity = (r > 1e-12) ? (d * (v_env / r)) : Vector3D(0.0, 0.0, 0.0);

        double const T_rad = T_amb + (T_hot_rad - T_amb) * core_w;
        double const Er_vol = CG::radiation_constant * std::pow(T_rad, 4);
        cells[i].Erad = Er_vol / cells[i].density;
        if(multigroup)
        {
            double sum_eg = 0.0;
            for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            {
                double const eg_vol = planck_integral::planck_energy_density_group_integral(
                    group_bounds[g], group_bounds[g + 1], T_rad);
                cells[i].Eg[g] = std::max(eg_vol / cells[i].density, cells[i].Erad * 1e-9);
                sum_eg += cells[i].Eg[g];
            }
            cells[i].Erad = sum_eg;
        }
    }
    return cells;
}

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

// Controlled AMR for Stage B (refines a few hot-front cells, derefines a few cold outer cells).
class RadControlledRefine : public CellsToRefine3D
{
public:
    bool enabled = false;
    Vector3D center = Vector3D(0.0, 0.0, 0.0);
    std::size_t max_per_rank = 4;

    std::pair<std::vector<std::size_t>, std::vector<Vector3D>> ToRefine(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<std::size_t> idx;
        std::vector<Vector3D> dirs;
        if(!enabled)
            return {idx, dirs};
        std::size_t const n = tess.GetPointNo();
        for(std::size_t i = 0; i < n && idx.size() < max_per_rank; ++i)
        {
            if(abs(tess.GetCellCM(i) - center) < 13.0 && cells[i].temperature > 1.0 * kKevK)
                idx.push_back(i);
        }
        return {idx, dirs};
    }
};

class RadControlledRemove : public CellsToRemove3D
{
public:
    bool enabled = false;
    Vector3D center = Vector3D(0.0, 0.0, 0.0);
    std::size_t max_per_rank = 3;

    std::pair<std::vector<std::size_t>, std::vector<double>> ToRemove(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        double /*time*/) const override
    {
        std::vector<std::size_t> idx;
        std::vector<double> merits;
        if(!enabled)
            return {idx, merits};
        std::size_t const n = tess.GetPointNo();
        for(std::size_t i = 0; i < n && idx.size() < max_per_rank; ++i)
        {
            double const r = abs(tess.GetCellCM(i) - center);
            if(r > 38.0 && r < 54.0 && cells[i].temperature < 0.3 * kKevK)
            {
                idx.push_back(i);
                merits.push_back(1.0 / std::max(1e-12, tess.GetVolume(i)));
            }
        }
        return {idx, merits};
    }
};

// Stage A fixture: Grey FLD Diffusion + Directed DiffusionForce + Moving-Mesh Hydro + Grey Compton.
struct GreyRadApp
{
    Voronoi3D tess;
    IdealGas eos = IdealGas(5.0 / 3.0, 1.0e8, 1.0, 0.0);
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
    GreyRadHydroOpacity opacity;
    DiffusionClosedBox rad_bc;
    Diffusion diffusion;
    DiffusionForce diff_force;
    DefaultCellUpdater cu;
    std::shared_ptr<CourantFriedrichsLewy> tsf;
    Lagrangian3D bpm;
    RoundCells3D pm;
    std::unique_ptr<Simulation> simulation;
    std::unique_ptr<HDSim3D> sim;
    std::shared_ptr<HydroStep> hydroStep;
    std::shared_ptr<RadiationStep> radStep;

    GreyRadApp(Vector3D const& ll, Vector3D const& ur,
               std::vector<Vector3D> const& pts,
               Vector3D const& center, double core_r,
               std::vector<double> const& group_bounds)
        : tess(ll, ur),
          interp(eos, ghost),
          rigid_flux(rs),
          normal_flux(rs),
          flux_seq{{&isboundary, &rigid_flux}, {&isbulk, &normal_flux}},
          flux(flux_seq, interp),
          eu(eu_seq),
          diffusion(opacity, rad_bc, eos, std::vector<std::string>(),
                    /*flux_limiter=*/true, /*hydro_on=*/true,
                    /*compton_on=*/true, /*cooling_time_limiter_on=*/false),
          diff_force(diffusion, eos, /*momentum_limit=*/true),
          cu(false, 0.0, true, 1e3, &diffusion),
          tsf(std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, diff_force)),
          pm(bpm, eos)
    {
#ifdef RICH_MPI
        tess.BuildParallel(pts);
#else
        tess.Build(pts);
#endif
        std::vector<ComputationalCell3D> cells =
            buildInitialRadCells(tess, eos, center, core_r, group_bounds, false);
        simulation = std::make_unique<Simulation>(tess, cells, eos);
        simulation->SetTimeStepFunction(tsf);
        sim = std::make_unique<HDSim3D>(
            tess, simulation->getCells(), simulation->getExtensives(),
            eos, simulation->getTracker(), pm, *tsf, flux, cu, eu, diff_force,
            std::make_pair(ComputationalCell3D::tracerNames,
                           ComputationalCell3D::stickerNames));
        hydroStep = std::make_shared<HydroStep>(*sim, HydroStep::TIMEADVANCE_2);
        radStep = std::make_shared<RadiationStep>(
            tess, simulation->getCells(), simulation->getExtensives(),
            simulation->getTracker(),
#ifdef RICH_MPI
            nullptr,
#endif
            diffusion, /*no_hydro=*/false);
        simulation->addPhysics(hydroStep);
        simulation->addPhysics(radStep);
#ifdef RICH_MPI
        simulation->PresetLoadBalance("hydro");
#endif
    }
};

// Stage B fixture: 16-Group MultigroupDiffusion (MACE Compton + Superbee Doppler + Free-Free)
// + Moving-Mesh Hydro + Controlled AMR.
struct MgRadApp
{
    Voronoi3D tess;
    IdealGas eos = IdealGas(5.0 / 3.0, 1.0e8, 1.0, 0.0);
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
    FreeFreeAbsorptionOpacityMultigroup opacity;
    MultigroupDiffusionClosedBoundary rad_bc;
    MultigroupDiffusion diffusion;
    ZeroForce3D force;
    DefaultCellUpdater cu;
    std::shared_ptr<CourantFriedrichsLewy> tsf;
    Lagrangian3D bpm;
    RoundCells3D pm;
    RadControlledRefine refine;
    RadControlledRemove remove;
    AMR3D amr;
    std::unique_ptr<Simulation> simulation;
    std::unique_ptr<HDSim3D> sim;
    std::shared_ptr<HydroStep> hydroStep;
    std::shared_ptr<RadiationStep> radStep;

    MgRadApp(Vector3D const& ll, Vector3D const& ur,
             std::vector<Vector3D> const& pts,
             Vector3D const& center, double core_r,
             std::vector<double> const& group_centers,
             std::vector<double> const& group_bounds)
        : tess(ll, ur),
          interp(eos, ghost),
          rigid_flux(rs),
          normal_flux(rs),
          flux_seq{{&isboundary, &rigid_flux}, {&isbulk, &normal_flux}},
          flux(flux_seq, interp),
          eu(eu_seq),
          opacity(1.0, group_centers, group_bounds),
          diffusion(group_centers, group_bounds, opacity, rad_bc, eos,
                    std::vector<std::string>(),
                    /*flux_limiter=*/true, /*hydro_on=*/true,
                    /*compton_on=*/true, /*doppler_on=*/true,
                    /*minimum_temperature=*/1e3, /*protections_on=*/true,
                    /*cooling_time_limiter_on=*/false,
                    CG::PreconditionerKind::CellBlockJacobi),
          cu(false, 0.0, true, 1e3, &diffusion),
          tsf(std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force)),
          pm(bpm, eos),
          amr(eos, refine, remove, interp)
    {
        refine.center = center;
        remove.center = center;
#ifdef RICH_MPI
        tess.BuildParallel(pts);
#else
        tess.Build(pts);
#endif
        std::vector<ComputationalCell3D> cells =
            buildInitialRadCells(tess, eos, center, core_r, group_bounds, true);
        simulation = std::make_unique<Simulation>(tess, cells, eos);
        simulation->SetTimeStepFunction(tsf);
        sim = std::make_unique<HDSim3D>(
            tess, simulation->getCells(), simulation->getExtensives(),
            eos, simulation->getTracker(), pm, *tsf, flux, cu, eu, force,
            std::make_pair(ComputationalCell3D::tracerNames,
                           ComputationalCell3D::stickerNames));
        hydroStep = std::make_shared<HydroStep>(*sim, HydroStep::TIMEADVANCE_2);
        radStep = std::make_shared<RadiationStep>(
            tess, simulation->getCells(), simulation->getExtensives(),
            simulation->getTracker(),
#ifdef RICH_MPI
            nullptr,
#endif
            diffusion, /*no_hydro=*/false);
        simulation->addPhysics(hydroStep);
        simulation->addPhysics(radStep);
#ifdef RICH_MPI
        simulation->PresetLoadBalance("hydro");
#endif
    }
};

void validateRadCellsPositive(std::vector<ComputationalCell3D> const& cells, bool multigroup)
{
    for(ComputationalCell3D const& c : cells)
    {
        requireCheck(std::isfinite(c.density) && c.density > 0.0 &&
                         std::isfinite(c.temperature) && c.temperature > 0.0 &&
                         std::isfinite(c.pressure) && c.pressure > 0.0 &&
                         std::isfinite(c.Erad) && c.Erad > 0.0,
                     "Non-positive or non-finite rad-hydro state");
        if(multigroup)
        {
            for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                requireCheck(std::isfinite(c.Eg[g]) && c.Eg[g] > 0.0,
                             "Non-positive or non-finite multigroup Eg");
        }
    }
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
        static_assert(ENERGY_GROUPS_NUM >= 8,
                      "individual_radhydro_multigroup requires ENERGY_GROUPS_NUM >= 8");

        // 16 log-spaced groups spanning 1 eV .. 1 MeV (matches MACE master table range).
        std::size_t const G = ENERGY_GROUPS_NUM;
        std::vector<double> group_bounds(G + 1);
        std::vector<double> group_centers(G);
        double const e_min = 1.0 * kEv;
        double const e_max = 1.0e6 * kEv;
        group_bounds[0] = e_min;
        for(std::size_t g = 0; g < G; ++g)
        {
            group_bounds[g + 1] = group_bounds[g] * std::pow(e_max / e_min, 1.0 / static_cast<double>(G));
            group_centers[g] = 0.5 * (group_bounds[g] + group_bounds[g + 1]);
        }
        for(std::size_t g = 0; g <= G; ++g)
            ComputationalCell3D::energyBoundaries[g] = group_bounds[g];

        double const L = 60.0;
        Vector3D const ll(-L, -L, -L);
        Vector3D const ur(L, L, L);
        Vector3D const center(12.0, -9.0, 6.0);
        double const core_r = 11.0;

        std::size_t const default_np =
#ifdef RICH_MPI
            16384;
#else
            1500;
#endif
        std::size_t const np = envSize("RICH_TEST_POINT_COUNT", default_np);
        double const dt0 = 3.0e-12;
        double const tf_grey = 3.0e-10;
        double const tf_mg = 4.0e-10;

        if(mpiRank() == 0)
            std::cout << "individual_radhydro_multigroup: np=" << np
                      << " ranks=" << mpiSize()
                      << " groups=" << G << std::endl;

        std::vector<Vector3D> const initial_points =
            generateRadPoints(np, ll, ur, center, 24.0);

        // =====================================================================
        // STAGE A: Grey FLD Diffusion + Directed DiffusionForce + Moving Hydro
        //          + Grey Compton under AutoPartial ITS vs Global
        // =====================================================================
        RadRadialProfile grey_global_prof;
        RadTotals grey_global_final;
        {
            GreyRadApp gapp(ll, ur, initial_points, center, core_r, group_bounds);
            gapp.simulation->SetTimeStep(dt0);
            while(gapp.simulation->GetTime() < tf_grey - 1e-18)
            {
                double const rem = tf_grey - gapp.simulation->GetTime();
                if(gapp.simulation->GetTimeStep() > rem)
                    gapp.simulation->SetTimeStep(rem);
                gapp.simulation->step();
            }
            validateRadCellsPositive(gapp.simulation->getCells(), false);
            grey_global_final = computeRadTotals(
                gapp.tess, gapp.simulation->getCells(),
                gapp.simulation->getExtensives(), group_centers, false);
            grey_global_prof = computeRadProfile(
                gapp.tess, gapp.simulation->getCells(), center, 48.0);
        }

        std::uint64_t grey_its_events = 0;
        std::uint64_t grey_partial_events = 0;
        std::uint64_t grey_dirichlet_accepted = 0;
        std::uint8_t grey_max_spread = 0;
        RadTotals grey_its_init;
        RadTotals grey_its_final;
        RadRadialProfile grey_its_prof;
        {
            GreyRadApp iapp(ll, ur, initial_points, center, core_r, group_bounds);
            grey_its_init = computeRadTotals(
                iapp.tess, iapp.simulation->getCells(),
                iapp.simulation->getExtensives(), group_centers, false);
            iapp.simulation->SetTimeStep(dt0);
            iapp.simulation->step(); // Global anchor step

            IndividualTimeStepOptions opts;
            opts.time_quantum = 0.0;
            opts.initial_bin = 30;
            opts.maximum_bin = 40;
            opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
            opts.radiation_entry_probe = true;
            opts.radiation_anchor_band = 0.125;
            EnableIndividualTimeSteps(*iapp.simulation, opts);

            while(iapp.simulation->GetTime() < tf_grey - 1e-18)
            {
                clampTerminal(*iapp.simulation, tf_grey);
                iapp.simulation->step();
                ++grey_its_events;
                int loc_p = (iapp.tess.GetPointNo() < iapp.simulation->getCells().size()) ? 1 : 0;
                int glob_p = loc_p;
#ifdef RICH_MPI
                MPI_Allreduce(&loc_p, &glob_p, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(glob_p != 0)
                    ++grey_partial_events;
                IndividualTimeStepScheduler const* const sc =
                    GetIndividualTimeStepScheduler(*iapp.simulation);
                if(sc != nullptr && sc->initialized())
                {
                    int bmin = 255, bmax = 0;
                    for(CellTimeState const& cs : sc->states())
                    {
                        bmin = std::min(bmin, static_cast<int>(cs.time_bin));
                        bmax = std::max(bmax, static_cast<int>(cs.time_bin));
                    }
#ifdef RICH_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &bmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &bmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                    if(bmax >= bmin)
                        grey_max_spread = std::max<std::uint8_t>(
                            grey_max_spread, static_cast<std::uint8_t>(bmax - bmin));
                }
            }
            SynchronizeIndividualState(*iapp.simulation);
            validateRadCellsPositive(iapp.simulation->getCells(), false);
            grey_dirichlet_accepted =
                GetIndividualTimeStepScheduler(*iapp.simulation)
                    ->radiationDefectAccounting().accepted_dirichlet_candidates;
            grey_its_final = computeRadTotals(
                iapp.tess, iapp.simulation->getCells(),
                iapp.simulation->getExtensives(), group_centers, false);
            grey_its_prof = computeRadProfile(
                iapp.tess, iapp.simulation->getCells(), center, 48.0);
        }

        double const grey_tg_l1 = radProfileRelL1(
            grey_global_prof.T_gas, grey_its_prof.T_gas, grey_global_prof.vol);
        double const grey_tr_l1 = radProfileRelL1(
            grey_global_prof.T_rad, grey_its_prof.T_rad, grey_global_prof.vol);
        double const grey_mass_drift =
            std::abs(grey_its_final.mass - grey_its_init.mass) /
            std::max(1e-12, grey_its_init.mass);
        double const grey_etot_drift =
            std::abs(grey_its_final.e_tot - grey_its_init.e_tot) /
            std::max(1e-12, std::abs(grey_its_init.e_tot));

        // =====================================================================
        // STAGE B: 16-Group MultigroupDiffusion + MACE Compton + Superbee Doppler
        //          + Moving-Mesh Hydro + Controlled AMR + Dirichlet Ledger
        //          + Mid-Run Checkpoint/Restart under AutoPartial ITS vs Global
        // =====================================================================
        RadTotals mg_init_totals;
        RadTotals mg_global_final;
        RadRadialProfile mg_global_prof;
        {
            MgRadApp gapp(ll, ur, initial_points, center, core_r, group_centers, group_bounds);
            mg_init_totals = computeRadTotals(
                gapp.tess, gapp.simulation->getCells(),
                gapp.simulation->getExtensives(), group_centers, true);
            gapp.simulation->SetTimeStep(dt0);
            while(gapp.simulation->GetTime() < tf_mg - 1e-18)
            {
                double const rem = tf_mg - gapp.simulation->GetTime();
                if(gapp.simulation->GetTimeStep() > rem)
                    gapp.simulation->SetTimeStep(rem);
                gapp.simulation->step();
            }
            validateRadCellsPositive(gapp.simulation->getCells(), true);
            mg_global_final = computeRadTotals(
                gapp.tess, gapp.simulation->getCells(),
                gapp.simulation->getExtensives(), group_centers, true);
            mg_global_prof = computeRadProfile(
                gapp.tess, gapp.simulation->getCells(), center, 48.0);
        }

        char const* const art = std::getenv("THUNDER_ARTIFACT_DIR");
        std::filesystem::path scratch =
            ((art != nullptr && art[0] != '\0') ? std::filesystem::path(art)
                                                : std::filesystem::current_path()) /
            ("radhydro_mg_tmp_" + std::to_string(mpiSize()));
        if(mpiRank() == 0)
            std::filesystem::create_directories(scratch);
        mpiBarrier();
        std::string const ckpt_file = (scratch / "mg_its_ckpt.h5").string();

        std::uint64_t mg_its_events = 0;
        std::uint64_t mg_partial_events = 0;
        std::uint64_t mg_zero_active_rank_events = 0;
        std::uint64_t mg_all_active_post_amr_events = 0;
        std::uint64_t mg_refined = 0;
        std::uint64_t mg_removed = 0;
        std::uint8_t mg_max_spread = 0;
        int mg_restart_verified = 0;
        RadTotals mg_its_init;
        RadTotals mg_its_final;
        RadRadialProfile mg_its_prof;
        IndividualRadiationDefectAccounting mg_defect_final;
        RadiationRepairAccounting mg_repair_final;

        auto observeMgStep = [&](MgRadApp& app, bool after_amr) {
            ++mg_its_events;
            std::size_t const owned_total = app.simulation->getCells().size();
            int loc_p = (app.tess.GetPointNo() < owned_total) ? 1 : 0;
            int glob_p = loc_p;
#ifdef RICH_MPI
            MPI_Allreduce(&loc_p, &glob_p, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(glob_p != 0)
                ++mg_partial_events;
            IndividualTimeStepScheduler const* const sc =
                GetIndividualTimeStepScheduler(*app.simulation);
            if(sc != nullptr && sc->initialized())
            {
                std::uint64_t const cur_tick = sc->currentTick();
                std::uint64_t loc_act = 0;
                int bmin = 255, bmax = 0;
                for(CellTimeState const& cs : sc->states())
                {
                    if(cs.begin_tick == cur_tick)
                        ++loc_act;
                    bmin = std::min(bmin, static_cast<int>(cs.time_bin));
                    bmax = std::max(bmax, static_cast<int>(cs.time_bin));
                }
                int loc_zero = (owned_total > 0 && loc_act == 0) ? 1 : 0;
                int any_zero = loc_zero;
                std::uint64_t g_act = loc_act;
                std::uint64_t g_own = static_cast<std::uint64_t>(owned_total);
#ifdef RICH_MPI
                MPI_Allreduce(&loc_zero, &any_zero, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &g_act, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &g_own, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &bmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &bmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(any_zero != 0)
                    ++mg_zero_active_rank_events;
                if(after_amr && g_act == g_own)
                    ++mg_all_active_post_amr_events;
                if(bmax >= bmin)
                    mg_max_spread = std::max<std::uint8_t>(
                        mg_max_spread, static_cast<std::uint8_t>(bmax - bmin));
            }
            validateRadCellsPositive(app.simulation->getCells(), true);
        };

        std::uint64_t saved_dirichlet_accepted = 0;
        double saved_signed_defect = 0.0;
        std::uint64_t saved_repaired_cells = 0;
        double saved_mg_time = 0.0;
        RadTotals saved_mg_totals;

        // First half of Stage B: t = 0 -> 0.50 * tf_mg (with controlled AMR + post-AMR all-active + checkpoint)
        {
            MgRadApp iapp(ll, ur, initial_points, center, core_r, group_centers, group_bounds);
            mg_its_init = computeRadTotals(
                iapp.tess, iapp.simulation->getCells(),
                iapp.simulation->getExtensives(), group_centers, true);
            iapp.simulation->SetTimeStep(dt0);
            iapp.simulation->step(); // Global anchor step

            IndividualTimeStepOptions opts;
            opts.time_quantum = 0.0;
            opts.initial_bin = 30;
            opts.maximum_bin = 40;
            opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
            opts.radiation_entry_probe = true;
            opts.radiation_anchor_band = 0.125;
            EnableIndividualTimeSteps(*iapp.simulation, opts);

            bool amr_requested = false;
            bool amr_done = false;
            SetIndividualAMR(*iapp.simulation, 
                [&](IndividualStepContext const& ctx) -> IndividualAMRChangeSet {
                    if(amr_done || ctx.event_time < 0.30 * tf_mg)
                        return IndividualAMRChangeSet();
                    int loc_all = (ctx.active_indices.size() == iapp.simulation->getCells().size()) ? 1 : 0;
                    int glob_all = loc_all;
#ifdef RICH_MPI
                    MPI_Allreduce(&loc_all, &glob_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
                    if(glob_all == 0)
                        return IndividualAMRChangeSet();
                    amr_done = true;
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
                    mg_refined += loc[0];
                    mg_removed += loc[1];
                    return ch;
                });

            bool post_amr_sync_triggered = false;
            double const t_mid = 0.50 * tf_mg;
            while(iapp.simulation->GetTime() < t_mid)
            {
                if(!amr_done && !amr_requested && iapp.simulation->GetTime() >= 0.30 * tf_mg)
                {
                    amr_requested = true;
                    RequestSynchronizedIndividualEvent(*iapp.simulation);
                }
                else if(amr_done && !post_amr_sync_triggered)
                {
                    // Explicitly exercise the post-AMR all-active MG fast path!
                    RequestSynchronizedIndividualEvent(*iapp.simulation);
                    post_amr_sync_triggered = true;
                }
                iapp.simulation->step();
                observeMgStep(iapp, amr_done);
            }
            SynchronizeIndividualState(*iapp.simulation);
            IndividualTimeStepScheduler const* const sc =
                GetIndividualTimeStepScheduler(*iapp.simulation);
            saved_dirichlet_accepted =
                sc->radiationDefectAccounting().accepted_dirichlet_candidates;
            saved_signed_defect =
                static_cast<double>(sc->radiationDefectAccounting().cumulative_signed_extent);
            saved_repaired_cells = sc->radiationRepairAccounting().repaired_cells;
            saved_mg_time = iapp.simulation->GetTime();
            saved_mg_totals = computeRadTotals(
                iapp.tess, iapp.simulation->getCells(),
                iapp.simulation->getExtensives(), group_centers, true);

            WriteSimulation(*iapp.simulation, ckpt_file);
            mpiBarrier();
        }

        // Second half of Stage B: restore via ReadSimulation and finish to tf_mg!
        {
            MgRadApp resumed(ll, ur, initial_points, center, core_r, group_centers, group_bounds);
            ReadSimulation(ckpt_file, *resumed.simulation);
            IndividualTimeStepScheduler const* const rsc =
                GetIndividualTimeStepScheduler(*resumed.simulation);
            requireCheck(GetTimeIntegrationMode(*resumed.simulation) ==
                             TimeIntegrationMode::Individual,
                         "MG restart did not restore Individual mode");
            requireCheck(std::abs(resumed.simulation->GetTime() - saved_mg_time) <= 1e-22,
                         "MG restart time mismatch");
            requireCheck(rsc->radiationDefectAccounting().accepted_dirichlet_candidates ==
                             saved_dirichlet_accepted &&
                         rsc->radiationRepairAccounting().repaired_cells ==
                             saved_repaired_cells &&
                         std::abs(static_cast<double>(
                             rsc->radiationDefectAccounting().cumulative_signed_extent) -
                             saved_signed_defect) <= 1e-12 * std::max(1.0, std::abs(saved_signed_defect)),
                         "MG restart did not preserve radiation repair/defect ledgers");
            RadTotals const resumed_totals = computeRadTotals(
                resumed.tess, resumed.simulation->getCells(),
                resumed.simulation->getExtensives(), group_centers, true);
            requireCheck(resumed_totals.cells == saved_mg_totals.cells &&
                             std::abs(resumed_totals.mass - saved_mg_totals.mass) <=
                                 1e-12 * std::max(1.0, saved_mg_totals.mass) &&
                             std::abs(resumed_totals.e_rad - saved_mg_totals.e_rad) <=
                                 1e-12 * std::max(1.0, saved_mg_totals.e_rad),
                         "MG restart conserved mass/Erad mismatch");
            mg_restart_verified = 1;

            while(resumed.simulation->GetTime() < tf_mg - 1e-18)
            {
                clampTerminal(*resumed.simulation, tf_mg);
                resumed.simulation->step();
                observeMgStep(resumed, true);
            }
            SynchronizeIndividualState(*resumed.simulation);
            mg_defect_final = rsc->radiationDefectAccounting();
            mg_repair_final = rsc->radiationRepairAccounting();
            mg_its_final = computeRadTotals(
                resumed.tess, resumed.simulation->getCells(),
                resumed.simulation->getExtensives(), group_centers, true);
            mg_its_prof = computeRadProfile(
                resumed.tess, resumed.simulation->getCells(), center, 48.0);
        }

        mpiBarrier();
        if(mpiRank() == 0)
        {
            std::error_code ec;
            std::filesystem::remove_all(scratch, ec);
        }

        double const mg_tg_l1 = radProfileRelL1(
            mg_global_prof.T_gas, mg_its_prof.T_gas, mg_global_prof.vol);
        double const mg_tr_l1 = radProfileRelL1(
            mg_global_prof.T_rad, mg_its_prof.T_rad, mg_global_prof.vol);
        double const mg_spec_l1 =
            spectrumRelL1(mg_global_final.spectrum, mg_its_final.spectrum);
        double const mg_mass_drift =
            std::abs(mg_its_final.mass - mg_its_init.mass) /
            std::max(1e-12, mg_its_init.mass);
        double const mg_etot_drift =
            std::abs(mg_its_final.e_tot - mg_its_init.e_tot) /
            std::max(1e-12, std::abs(mg_its_init.e_tot));
        double const compton_hi_growth =
            mg_its_final.high_energy_frac - mg_init_totals.high_energy_frac;

        double const mg_erad_rel =
            std::abs(mg_its_final.e_rad - mg_global_final.e_rad) /
            std::max(1e-12, std::abs(mg_global_final.e_rad));

        if(mpiRank() == 0)
            std::cout << std::setprecision(6)
                      << "individual_radhydro_multigroup METRICS:"
                      << " grey_partial=" << grey_partial_events
                      << " grey_tg_l1=" << grey_tg_l1
                      << " grey_tr_l1=" << grey_tr_l1
                      << " grey_etot=" << grey_etot_drift
                      << " mg_partial=" << mg_partial_events
                      << " mg_spread=" << static_cast<int>(mg_max_spread)
                      << " mg_amr=+" << mg_refined << "/-" << mg_removed
                      << " mg_post_amr=" << mg_all_active_post_amr_events
                      << " mg_dir=" << mg_defect_final.accepted_dirichlet_candidates
                      << " compton_hi=" << compton_hi_growth
                      << " mg_tg_l1=" << mg_tg_l1
                      << " mg_tr_l1=" << mg_tr_l1
                      << " mg_spec_l1=" << mg_spec_l1
                      << " mg_erad_rel=" << mg_erad_rel
                      << " mg_etot=" << mg_etot_drift << std::endl;

        // Stage A assertions.
        requireCheck(grey_partial_events > 0, "Stage A Grey ITS executed zero partial events");
        requireCheck(grey_mass_drift <= 1e-10, "Stage A Grey ITS mass drift > 1e-10");
        requireCheck(grey_etot_drift <= 5e-3, "Stage A Grey ITS total energy drift > 5e-3");
        requireCheck(grey_tg_l1 <= 0.08, "Stage A Grey ITS T_gas L1 vs Global > 8%");
        requireCheck(grey_tr_l1 <= 0.08, "Stage A Grey ITS T_rad L1 vs Global > 8%");

        // Stage B assertions.
        requireCheck(mg_partial_events > 0, "Stage B MG ITS executed zero partial events");
        requireCheck(mg_max_spread >= 2, "Stage B MG ITS bin spread < 2");
        requireCheck(mg_refined > 0 && mg_removed > 0,
                     "Stage B MG ITS did not execute both AMR refine and remove");
        requireCheck(mg_all_active_post_amr_events > 0,
                     "Stage B MG ITS did not exercise post-AMR all-active fast path");
        requireCheck(mg_defect_final.accepted_dirichlet_candidates > 0,
                     "Stage B MG ITS had zero accepted Dirichlet candidates");
        requireCheck(mg_defect_final.history_complete,
                     "Stage B MG ITS Dirichlet defect history_complete was false");
        requireCheck(compton_hi_growth > 1e-4,
                     "Stage B Compton upscattering produced negligible high-energy spectral growth");
        requireCheck(mg_mass_drift <= 1e-10, "Stage B MG ITS mass drift > 1e-10");
        requireCheck(mg_etot_drift <= 5e-3, "Stage B MG ITS total gas+rad energy drift > 5e-3");
        requireCheck(mg_tg_l1 <= 0.08, "Stage B MG ITS T_gas L1 vs Global > 8%");
        requireCheck(mg_tr_l1 <= 0.08, "Stage B MG ITS T_rad L1 vs Global > 8%");
        requireCheck(mg_spec_l1 <= 0.08, "Stage B MG ITS 16-group spectrum L1 vs Global > 8%");

        if(mpiRank() == 0)
        {
            std::ofstream out("individual_radhydro_multigroup_metrics.txt");
            out << std::setprecision(12)
#ifdef RICH_MPI
                << "mode mpi\n"
#else
                << "mode serial\n"
#endif
                << "pass 1\n"
                << "np " << np << "\n"
                << "ranks " << mpiSize() << "\n"
                << "groups " << G << "\n"
                << "grey_its_events " << grey_its_events << "\n"
                << "grey_partial_events " << grey_partial_events << "\n"
                << "grey_max_spread " << static_cast<int>(grey_max_spread) << "\n"
                << "grey_dirichlet_accepted " << grey_dirichlet_accepted << "\n"
                << "grey_mass_drift " << grey_mass_drift << "\n"
                << "grey_etot_drift " << grey_etot_drift << "\n"
                << "grey_tg_l1 " << grey_tg_l1 << "\n"
                << "grey_tr_l1 " << grey_tr_l1 << "\n"
                << "mg_its_events " << mg_its_events << "\n"
                << "mg_partial_events " << mg_partial_events << "\n"
                << "mg_max_spread " << static_cast<int>(mg_max_spread) << "\n"
                << "mg_zero_active_rank_events " << mg_zero_active_rank_events << "\n"
                << "mg_all_active_post_amr_events " << mg_all_active_post_amr_events << "\n"
                << "mg_refined " << mg_refined << "\n"
                << "mg_removed " << mg_removed << "\n"
                << "mg_restart_verified " << mg_restart_verified << "\n"
                << "mg_dirichlet_accepted " << mg_defect_final.accepted_dirichlet_candidates << "\n"
                << "mg_dirichlet_rejections " << mg_defect_final.defect_rejections << "\n"
                << "mg_history_complete " << (mg_defect_final.history_complete ? 1 : 0) << "\n"
                << "mg_max_event_defect_frac " << mg_defect_final.maximum_event_absolute_fraction << "\n"
                << "mg_repaired_cells " << mg_repair_final.repaired_cells << "\n"
                << "compton_hi_init_frac " << mg_init_totals.high_energy_frac << "\n"
                << "compton_hi_final_frac " << mg_its_final.high_energy_frac << "\n"
                << "compton_hi_growth " << compton_hi_growth << "\n"
                << "mg_mass_drift " << mg_mass_drift << "\n"
                << "mg_etot_drift " << mg_etot_drift << "\n"
                << "mg_tg_l1 " << mg_tg_l1 << "\n"
                << "mg_tr_l1 " << mg_tr_l1 << "\n"
                << "mg_spec_l1 " << mg_spec_l1 << "\n";
            std::cout << "individual_radhydro_multigroup PASS:"
                      << " grey_tg_l1=" << grey_tg_l1
                      << " mg_tg_l1=" << mg_tg_l1
                      << " mg_tr_l1=" << mg_tr_l1
                      << " mg_spec_l1=" << mg_spec_l1
                      << " compton_hi_growth=" << compton_hi_growth
                      << " dirichlet_acc=" << mg_defect_final.accepted_dirichlet_candidates
                      << std::endl;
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
        std::cerr << "individual_radhydro_multigroup FAILED: " << failure << std::endl;
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return status;
}
