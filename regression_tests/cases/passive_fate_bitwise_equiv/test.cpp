#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/utils.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/DiffusionForce.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/STAgreyOpacity.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{
static_assert(MAX_TRACERS >= 8, "passive_fate_bitwise_equiv requires MAX_TRACERS >= 8");

bool SameDoubleBits(double a, double b)
{
    std::uint64_t ua = 0;
    std::uint64_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool SameVecBits(Vector3D const& a, Vector3D const& b)
{
    return SameDoubleBits(a.x, b.x) && SameDoubleBits(a.y, b.y) && SameDoubleBits(a.z, b.z);
}

void AssertTrue(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error("ASSERTION FAILED: " + msg);
}

struct RunSnapshot
{
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    std::size_t n_owned = 0;
    double final_time = 0.0;
    std::size_t final_cycle = 0;
};

class ConstantGreyOpacity final : public OpacityCalculator
{
public:
    explicit ConstantGreyOpacity(double kappa_a) : kappa_a_(kappa_a) {}

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return kappa_a_ * cell.density;
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double /*temperature*/) const override
    {
        return kappa_a_ * cell.density;
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        return CG::speed_of_light / (3.0 * std::max(kappa_a_ * cell.density, 1e-30));
    }

private:
    double kappa_a_;
};

void PopulateInitialFateFractions(
    Vector3D const& pos,
    Vector3D const& ll,
    Vector3D const& ur,
    ComputationalCell3D& cell,
    std::vector<std::string> const& tracer_names)
{
    double const u = std::clamp((pos.x - ll.x) / (ur.x - ll.x), 0.0, 1.0);
    double const v = std::clamp((pos.y - ll.y) / (ur.y - ll.y), 0.0, 1.0);
    double const w = std::clamp((pos.z - ll.z) / (ur.z - ll.z), 0.0, 1.0);

    std::array<double, 6> raw{
        0.05 + 0.15 * w,
        0.10 + 0.40 * u,
        0.05 + 0.10 * (1.0 - w),
        0.05 + 0.20 * v,
        0.10 + 0.40 * (1.0 - u),
        0.02 + 0.08 * (1.0 - v)
    };
    double sum = 0.0;
    for (double val : raw)
        sum += val;

    std::array<std::string, 6> const names{
        "fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"
    };
    for (std::size_t k = 0; k < 6; ++k)
    {
        auto it = binary_find(tracer_names.begin(), tracer_names.end(), names[k]);
        AssertTrue(it != tracer_names.end(), "Missing fate tracer " + names[k]);
        std::size_t const idx = static_cast<std::size_t>(it - tracer_names.begin());
        cell.tracers[idx] = raw[k] / sum;
    }
}

RunSnapshot RunRadHydroCase(
    bool with_fate_labels,
    bool use_individual_steps,
    bool moving_mesh,
    int rank)
{
    std::vector<std::string> const base_tracers{"Entropy", "X_H"};
    std::vector<std::string> const fate_tracers{
        "fate_ret", "fate_esc", "fate_cap", "fate_int", "fate_inj", "fate_unk"
    };

    if (with_fate_labels)
    {
        ComputationalCell3D::tracerNames =
            PassiveFateTracers::BuildSortedTracerNames(base_tracers, fate_tracers);
        PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
    }
    else
    {
        ComputationalCell3D::tracerNames = base_tracers;
        PassiveFateTracers::Reset();
    }
    ComputationalCell3D::stickerNames.clear();

    // Verify sorted order and binary_find("Entropy")
    AssertTrue(std::is_sorted(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end()),
               "tracerNames must remain sorted");
    auto ent_it = binary_find(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end(),
                              std::string("Entropy"));
    AssertTrue(ent_it != ComputationalCell3D::tracerNames.end(), "binary_find(Entropy) failed");
    std::size_t const entropy_idx = static_cast<std::size_t>(
        ent_it - ComputationalCell3D::tracerNames.begin());
    auto xh_it = binary_find(ComputationalCell3D::tracerNames.begin(),
                             ComputationalCell3D::tracerNames.end(),
                             std::string("X_H"));
    AssertTrue(xh_it != ComputationalCell3D::tracerNames.end(), "binary_find(X_H) failed");
    std::size_t const xh_idx = static_cast<std::size_t>(
        xh_it - ComputationalCell3D::tracerNames.begin());

    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(1.0e12, 5.0e11, 5.0e11);
    std::vector<Vector3D> points;
    if (rank == 0)
        points = CartesianMesh(8, 4, 4, ll, ur);
#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif

    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(points);
#else
    tess.Build(points);
#endif

    std::size_t const G = ENERGY_GROUPS_NUM;
    std::vector<double> energy_groups_center(G);
    std::vector<double> energy_groups_boundary(G + 1);
    double const Emin = 1e-4 * 1e3 * 1.602176634e-12;
    double const Emax = 1e3 * 1e3 * 1.602176634e-12;
    energy_groups_boundary[0] = Emin;
    for (std::size_t g = 0; g < G; ++g)
    {
        energy_groups_boundary[g + 1] =
            std::pow(Emax / Emin, 1.0 / static_cast<double>(G)) * energy_groups_boundary[g];
        energy_groups_center[g] = 0.5 * (energy_groups_boundary[g + 1] + energy_groups_boundary[g]);
    }

    IdealGas eos(5.0 / 3.0, CG::boltzmann_constant / (1.67e-24 * (5.0 / 3.0 - 1.0)), 1, 0);
    std::vector<ComputationalCell3D> cells(tess.GetPointNo());
    for (std::size_t i = 0; i < cells.size(); ++i)
    {
        Vector3D const p = tess.GetMeshPoint(i);
        double const ux = (p.x - ll.x) / (ur.x - ll.x);
        double const uy = (p.y - ll.y) / (ur.y - ll.y);
        bool const left_side = ux < 0.5;

        cells[i].density = left_side ? 2.0e-12 : 8.0e-13;
        cells[i].temperature = left_side ? 1.5e5 : 6.0e4;
        cells[i].velocity = Vector3D(left_side ? 3.0e7 : -1.5e7, 4.0e6 * (uy - 0.5), 0.0);
        cells[i].tracers.fill(0.0);
        cells[i].tracers[xh_idx] = 0.65 + 0.2 * ux;
        if (with_fate_labels)
            PopulateInitialFateFractions(p, ll, ur, cells[i], ComputationalCell3D::tracerNames);

        cells[i].internal_energy = eos.dT2e(cells[i].density, cells[i].temperature,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].pressure = eos.de2p(cells[i].density, cells[i].internal_energy,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].tracers[entropy_idx] = eos.dp2s(cells[i].density, cells[i].pressure,
            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].Erad = CG::radiation_constant * std::pow(cells[i].temperature, 4) / cells[i].density;
        for (std::size_t g = 0; g < G; ++g)
        {
            double const eg = planck_integral::planck_energy_density_group_integral(
                energy_groups_boundary[g], energy_groups_boundary[g + 1], cells[i].temperature) / cells[i].density;
            cells[i].Eg[g] = std::max(eg, cells[i].Erad * 1e-8);
        }
    }

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    // Include both physical and (when enabled) fate tracers in reconstruction slopes
    std::vector<std::string> calc_tracers{"X_H"};
    if (with_fate_labels)
    {
        for (std::string const& fn : fate_tracers)
            calc_tracers.push_back(fn);
    }
    LinearGauss3D interp(eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers);

    IsBoundaryFace3D is_boundary;
    IsBulkFace3D is_bulk;
    RegularFlux3D normal_flux(rs);
    RigidWallFlux3D rigid_flux(rs);
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>> sequence{
        {&is_boundary, &rigid_flux},
        {&is_bulk, &normal_flux}
    };
    ConditionActionFlux1 flux(sequence, interp);

    DefaultExtensiveUpdater eu;
    FreeFreeAbsorptionOpacityMultigroup opacity(1.0, energy_groups_center, energy_groups_boundary);
    MultigroupDiffusionClosedBoundary diffusion_boundary;
    MultigroupDiffusion diffusion(
        energy_groups_center, energy_groups_boundary, opacity, diffusion_boundary, eos,
        std::vector<std::string>(), true, true, false, false, -1, false, false);

    DefaultCellUpdater cu(false, 0.0, true, 0.0, &diffusion);
    ZeroForce3D force;
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
    Lagrangian3D lag_pm;
    Eulerian3D eul_pm;
    PointMotion3D& pm = moving_mesh ? static_cast<PointMotion3D&>(lag_pm) : static_cast<PointMotion3D&>(eul_pm);

    Simulation simulation(tess, cells, eos);
    simulation.SetTimeStepFunction(tsf);
    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
        simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
        std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
    auto hydro_step = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    auto rad_step = std::make_shared<RadiationStep>(tess, simulation.getCells(), simulation.getExtensives(),
        simulation.getTracker(),
#ifdef RICH_MPI
        nullptr,
#endif
        diffusion, false);
    simulation.addPhysics(hydro_step);
    simulation.addPhysics(rad_step);
    simulation.SetTimeStep(1.0);

    if (use_individual_steps)
    {
        IndividualTimeStepOptions options;
        options.maximum_bin = 30;
        options.initial_bin = 30;
        options.force_synchronized = false;
        options.time_quantum = 1.0 / static_cast<double>(1ULL << 10);
        options.mesh_build_policy = IndividualMeshBuildPolicy::FullReference;
        EnableIndividualTimeSteps(simulation, options);
    }

    std::size_t const n_steps = use_individual_steps ? 8 : 10;
    for (std::size_t step = 0; step < n_steps; ++step)
        simulation.step();

    RunSnapshot snap;
    snap.cells = simulation.getCells();
    snap.extensives = simulation.getExtensives();
    snap.n_owned = tess.GetPointNo();
    snap.final_time = simulation.GetTime();
    snap.final_cycle = simulation.GetCycle();
    return snap;
}

void VerifyBitwiseEquivalenceAndSimplex(
    RunSnapshot const& ctrl,
    RunSnapshot const& lab,
    std::string const& label)
{
    AssertTrue(ctrl.n_owned == lab.n_owned, label + ": owned cell count mismatch");
    AssertTrue(ctrl.cells.size() == lab.cells.size(), label + ": cell count mismatch");
    AssertTrue(ctrl.extensives.size() == lab.extensives.size(), label + ": extensive count mismatch");
    AssertTrue(ctrl.cells.size() >= ctrl.n_owned, label + ": cells vector smaller than owned count");
    AssertTrue(ctrl.extensives.size() == ctrl.n_owned, label + ": extensives size != owned count");
    AssertTrue(SameDoubleBits(ctrl.final_time, lab.final_time), label + ": final_time bitwise mismatch");
    AssertTrue(ctrl.final_cycle == lab.final_cycle, label + ": final_cycle mismatch");

    // In both runs, "Entropy" is index 0 and "X_H" is index 1 (alphabetically before "fate_*")
    double max_simplex_err = 0.0;
    double max_ext_simplex_err = 0.0;
    double min_fate_val = std::numeric_limits<double>::infinity();
    long double sum_total_mass = 0.0;
    long double sum_fate_mass = 0.0;

    auto const& fate_state = PassiveFateTracers::GetState();
    AssertTrue(fate_state.fate_count == 6, label + ": expected 6 fate slots");

    for (std::size_t i = 0; i < ctrl.n_owned; ++i)
    {
        ComputationalCell3D const& c0 = ctrl.cells[i];
        ComputationalCell3D const& c1 = lab.cells[i];
        Conserved3D const& e0 = ctrl.extensives[i];
        Conserved3D const& e1 = lab.extensives[i];

        AssertTrue(c0.ID == c1.ID, label + ": cell ID mismatch at i=" + std::to_string(i));
        AssertTrue(SameDoubleBits(c0.density, c1.density), label + ": density bitwise mismatch");
        AssertTrue(SameDoubleBits(c0.pressure, c1.pressure), label + ": pressure bitwise mismatch");
        AssertTrue(SameDoubleBits(c0.temperature, c1.temperature), label + ": temperature bitwise mismatch");
        AssertTrue(SameDoubleBits(c0.internal_energy, c1.internal_energy), label + ": internal_energy bitwise mismatch");
        AssertTrue(SameVecBits(c0.velocity, c1.velocity), label + ": velocity bitwise mismatch");
        AssertTrue(SameDoubleBits(c0.Erad, c1.Erad), label + ": Erad bitwise mismatch");
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        {
            AssertTrue(SameDoubleBits(c0.Eg[g], c1.Eg[g]), label + ": cell Eg bitwise mismatch");
            AssertTrue(SameDoubleBits(e0.Eg[g], e1.Eg[g]), label + ": extensive Eg bitwise mismatch");
        }
        AssertTrue(SameDoubleBits(c0.tracers[0], c1.tracers[0]), label + ": Entropy tracer bitwise mismatch");
        AssertTrue(SameDoubleBits(c0.tracers[1], c1.tracers[1]), label + ": X_H tracer bitwise mismatch");
        AssertTrue(SameDoubleBits(e0.tracers[0], e1.tracers[0]), label + ": extensive Entropy bitwise mismatch");
        AssertTrue(SameDoubleBits(e0.tracers[1], e1.tracers[1]), label + ": extensive X_H bitwise mismatch");

        AssertTrue(SameDoubleBits(e0.mass, e1.mass), label + ": extensive mass bitwise mismatch");
        AssertTrue(SameVecBits(e0.momentum, e1.momentum), label + ": extensive momentum bitwise mismatch");
        AssertTrue(SameDoubleBits(e0.energy, e1.energy), label + ": extensive energy bitwise mismatch");
        AssertTrue(SameDoubleBits(e0.internal_energy, e1.internal_energy), label + ": extensive internal_energy bitwise mismatch");
        AssertTrue(SameDoubleBits(e0.Erad, e1.Erad), label + ": extensive Erad bitwise mismatch");

        double y_sum = 0.0;
        double m_sum = 0.0;
        for (std::size_t k = 0; k < fate_state.fate_count; ++k)
        {
            std::size_t const slot = fate_state.fate_indices[k];
            double const yk = c1.tracers[slot];
            double const mk = e1.tracers[slot];
            min_fate_val = std::min(min_fate_val, yk);
            AssertTrue(yk >= 0.0 && std::isfinite(yk), label + ": negative/nonfinite fate fraction");
            AssertTrue(mk >= 0.0 && std::isfinite(mk), label + ": negative/nonfinite fate extensive mass");
            y_sum += yk;
            m_sum += mk;
        }
        max_simplex_err = std::max(max_simplex_err, std::abs(y_sum - 1.0));
        max_ext_simplex_err = std::max(max_ext_simplex_err, std::abs(m_sum - e1.mass) / std::max(e1.mass, 1e-300));
        sum_total_mass += e1.mass;
        sum_fate_mass += m_sum;
    }

    std::size_t global_owned = ctrl.n_owned;
    int comm_size = 1;
#ifdef RICH_MPI
    double global_max_simplex_err = max_simplex_err;
    double global_max_ext_err = max_ext_simplex_err;
    double global_min_fate_val = min_fate_val;
    double global_total_mass = static_cast<double>(sum_total_mass);
    double global_fate_mass = static_cast<double>(sum_fate_mass);
    unsigned long long local_owned_ull = static_cast<unsigned long long>(ctrl.n_owned);
    unsigned long long global_owned_ull = 0;
    MPI_Allreduce(MPI_IN_PLACE, &global_max_simplex_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &global_max_ext_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &global_min_fate_val, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &global_total_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &global_fate_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_owned_ull, &global_owned_ull, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    max_simplex_err = global_max_simplex_err;
    max_ext_simplex_err = global_max_ext_err;
    min_fate_val = global_min_fate_val;
    sum_total_mass = static_cast<long double>(global_total_mass);
    sum_fate_mass = static_cast<long double>(global_fate_mass);
    global_owned = static_cast<std::size_t>(global_owned_ull);
#endif

    AssertTrue(global_owned == 128, label + ": expected 128 global owned cells");
    AssertTrue(max_simplex_err < 1e-14, label + ": simplex error exceeded 1e-14");
    AssertTrue(max_ext_simplex_err < 1e-14, label + ": extensive simplex error exceeded 1e-14");
    double const rel_mass_err = static_cast<double>(
        std::abs(sum_fate_mass - sum_total_mass) / std::max<long double>(sum_total_mass, 1e-300L));
    AssertTrue(rel_mass_err < 1e-13, label + ": total fate mass conservation error");

    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    if (rank == 0)
    {
        std::cout << "[PASS] " << label
                  << " | ranks=" << comm_size
                  << " | owned=" << global_owned
                  << " | bitwise_equiv=EXACT (0 bit diffs)"
                  << " | max|sum(Y)-1|=" << std::scientific << max_simplex_err
                  << " | max|sum(M_fate)/M-1|=" << max_ext_simplex_err
                  << " | rel_mass_err=" << rel_mass_err
                  << " | min(Y)=" << min_fate_val << std::endl;
    }
}

void VerifyDensityFloorAndDiffusionForce(int rank)
{
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(1.0e11, 1.0e11, 1.0e11);
    std::vector<Vector3D> points;
    if (rank == 0)
        points = CartesianMesh(4, 4, 4, ll, ur);
#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(points);
#else
    tess.Build(points);
#endif

    IdealGas eos(5.0 / 3.0, CG::boltzmann_constant / (1.67e-24 * (5.0 / 3.0 - 1.0)), 1, 0);
    ConstantGreyOpacity grey_op(0.4);
    DiffusionOpenBoundary grey_bc;
    Diffusion grey_diff(grey_op, grey_bc, eos, std::vector<std::string>(), true, true, false, false);
    DiffusionForce diff_force(grey_diff, eos, true);

    auto run_floor_and_force = [&](bool with_fate) -> std::pair<std::vector<ComputationalCell3D>, std::vector<Conserved3D>>
    {
        std::vector<std::string> const base{"Entropy", "X_H"};
        std::vector<std::string> const fates{"fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"};
        if (with_fate)
        {
            ComputationalCell3D::tracerNames = PassiveFateTracers::BuildSortedTracerNames(base, fates);
            PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
        }
        else
        {
            ComputationalCell3D::tracerNames = base;
            PassiveFateTracers::Reset();
        }
        ComputationalCell3D::stickerNames.clear();

        std::size_t const n = tess.GetPointNo();
        std::vector<ComputationalCell3D> cells(n);
        std::vector<Conserved3D> extensives(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            double const vol = tess.GetVolume(i);
            cells[i].ID = static_cast<std::size_t>(rank) * 10000 + i;
            // Cell 0 triggers the 2e-21 density floor (d_factor = 4.0)
            cells[i].density = (i == 0) ? 5.0e-22 : 1.0e-12;
            cells[i].temperature = 2.0e4;
            cells[i].velocity = Vector3D(1.0e6, 0.0, 0.0);
            cells[i].tracers.fill(0.0);
            cells[i].tracers[1] = 0.75; // X_H
            if (with_fate)
            {
                // fate_cap=2, fate_esc=3, fate_inj=4, fate_int=5, fate_ret=6, fate_unk=7
                cells[i].tracers[3] = 0.30; // fate_esc
                cells[i].tracers[6] = 0.70; // fate_ret
                cells[i].tracers[7] = 0.00; // fate_unk
            }
            cells[i].internal_energy = eos.dT2e(cells[i].density, cells[i].temperature,
                cells[i].tracers, ComputationalCell3D::tracerNames);
            cells[i].pressure = eos.de2p(cells[i].density, cells[i].internal_energy,
                cells[i].tracers, ComputationalCell3D::tracerNames);
            cells[i].tracers[0] = eos.dp2s(cells[i].density, cells[i].pressure,
                cells[i].tracers, ComputationalCell3D::tracerNames);
            cells[i].Erad = CG::radiation_constant * std::pow(cells[i].temperature, 4) / cells[i].density;

            extensives[i].mass = cells[i].density * vol;
            extensives[i].momentum = cells[i].velocity * extensives[i].mass;
            extensives[i].internal_energy = cells[i].internal_energy * extensives[i].mass;
            extensives[i].energy = extensives[i].internal_energy +
                0.5 * ScalarProd(cells[i].velocity, cells[i].velocity) * extensives[i].mass;
            extensives[i].Erad = cells[i].Erad * extensives[i].mass;
            for (std::size_t tr = 0; tr < ComputationalCell3D::tracerNames.size(); ++tr)
                extensives[i].tracers[tr] = cells[i].tracers[tr] * extensives[i].mass;
        }

        // First test DefaultCellUpdater::ApplyDensityFloor on cell 0
        DefaultCellUpdater cu(false, 0.0, true, 0.0, nullptr);
        cu(cells, eos, tess, extensives);

        if (with_fate && n > 0)
        {
            // d_factor = 4.0 => old fate_ret (0.70) becomes 0.70/4 = 0.175,
            // old fate_esc (0.30) becomes 0.30/4 = 0.075, and 0.75 goes to fate_unk!
            AssertTrue(std::abs(cells[0].density - 2.0e-21) < 1e-34, "density floor target mismatch");
            AssertTrue(std::abs(cells[0].tracers[1] - 0.75) < 1e-14, "X_H should remain 0.75 under density floor");
            AssertTrue(std::abs(cells[0].tracers[6] - 0.175) < 1e-14, "fate_ret must NOT scale with floor mass");
            AssertTrue(std::abs(cells[0].tracers[3] - 0.075) < 1e-14, "fate_esc must NOT scale with floor mass");
            AssertTrue(std::abs(cells[0].tracers[7] - 0.750) < 1e-14, "density-floor mass must route 100% to fate_unk");
            double const ysum = cells[0].tracers[2] + cells[0].tracers[3] + cells[0].tracers[4] +
                                cells[0].tracers[5] + cells[0].tracers[6] + cells[0].tracers[7];
            AssertTrue(std::abs(ysum - 1.0) < 1e-14, "density-floor cell simplex sum != 1");
        }

        // Next perturb ONLY passive fate tracers in extensives and invoke DiffusionForce::operator()
        if (with_fate)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                extensives[i].tracers[3] = 0.10 * extensives[i].mass;
                extensives[i].tracers[6] = 0.90 * extensives[i].mass;
                extensives[i].tracers[7] = 0.0;
            }
        }
#ifdef RICH_MPI
        MPI_exchange_data(tess, cells, true);
#endif
        std::vector<Conserved3D> dummy_fluxes;
        std::vector<Vector3D> dummy_vel(n, Vector3D(0.0, 0.0, 0.0));
        diff_force(tess, cells, dummy_fluxes, dummy_vel, 0.0, 1.0e-3, extensives);
        return {cells, extensives};
    };

    auto const ctrl = run_floor_and_force(false);
    auto const lab = run_floor_and_force(true);

    std::size_t const n_owned = tess.GetPointNo();
    AssertTrue(ctrl.first.size() == lab.first.size(), "floor/force cells size mismatch");
    AssertTrue(ctrl.second.size() == n_owned && lab.second.size() == n_owned, "floor/force extensives size != owned");
    AssertTrue(ctrl.first.size() >= n_owned, "floor/force cells size < owned");
    for (std::size_t i = 0; i < n_owned; ++i)
    {
        AssertTrue(SameDoubleBits(ctrl.first[i].density, lab.first[i].density), "floor density bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.first[i].pressure, lab.first[i].pressure), "floor pressure bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.first[i].temperature, lab.first[i].temperature), "floor T bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.first[i].tracers[0], lab.first[i].tracers[0]), "floor Entropy bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.first[i].tracers[1], lab.first[i].tracers[1]), "floor X_H bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.second[i].mass, lab.second[i].mass), "DiffusionForce mass bitwise mismatch");
        AssertTrue(SameVecBits(ctrl.second[i].momentum, lab.second[i].momentum), "DiffusionForce momentum bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.second[i].energy, lab.second[i].energy), "DiffusionForce energy bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.second[i].internal_energy, lab.second[i].internal_energy), "DiffusionForce ie bitwise mismatch");
        AssertTrue(SameDoubleBits(ctrl.second[i].Erad, lab.second[i].Erad), "DiffusionForce Erad bitwise mismatch");
    }
    std::size_t global_owned = n_owned;
    int comm_size = 1;
#ifdef RICH_MPI
    unsigned long long local_owned_ull = static_cast<unsigned long long>(n_owned);
    unsigned long long global_owned_ull = 0;
    MPI_Allreduce(&local_owned_ull, &global_owned_ull, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    global_owned = static_cast<std::size_t>(global_owned_ull);
#endif
    AssertTrue(global_owned == 64, "floor/force expected 64 global owned cells");
    if (rank == 0)
    {
        std::cout << "[PASS] DensityFloor + DiffusionForce passive isolation"
                  << " | ranks=" << comm_size
                  << " | owned=" << global_owned
                  << " | floor->fate_unk=100% | bitwise_equiv=EXACT" << std::endl;
    }
}
} // namespace

int main(int argc, char** argv)
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#else
    (void)argc;
    (void)argv;
#endif

    try
    {
        // 1. Global RK2 moving-mesh 3D hydro + 4-group MultigroupDiffusion
        {
            RunSnapshot const ctrl = RunRadHydroCase(false, false, true, rank);
            RunSnapshot const lab = RunRadHydroCase(true, false, true, rank);
            VerifyBitwiseEquivalenceAndSimplex(ctrl, lab, "GlobalRK2_MovingMesh_MG4");
        }

        // 2. Individual timesteps (ITS + SoundSpeedTracers cache) 3D hydro + 4-group MultigroupDiffusion
        {
            RunSnapshot const ctrl = RunRadHydroCase(false, true, false, rank);
            RunSnapshot const lab = RunRadHydroCase(true, true, false, rank);
            VerifyBitwiseEquivalenceAndSimplex(ctrl, lab, "IndividualStep_MG4");
        }

        // 3. Density-floor routing into fate_unk + DiffusionForce passive tracer masking
        VerifyDensityFloorAndDiffusionForce(rank);

        if (rank == 0)
            std::cout << "ALL PASSIVE FATE BITWISE EQUIVALENCE CHECKS PASSED." << std::endl;
    }
    catch (UniversalError const& eo)
    {
        reportError(eo);
#ifdef RICH_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
    catch (std::exception const& ex)
    {
        std::cerr << "Rank " << rank << " FAILED: " << ex.what() << std::endl;
#ifdef RICH_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return 0;
}
