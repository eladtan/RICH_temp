// Focused Phase 0 Gravity & Coupling Bug-Fix Verification Suite.
// Self-contained (zero external data files), serial + MPI compatible.
//
// Verifies ONLY the kept must-have bug fixes (including #36 audit fixes):
//   1. RK2 free-fall zero spurious heating (|Delta e_int| / e_int < 1e-13) across
//      ConditionExtensiveUpdater3D (mf=F/T), DefaultExtensiveUpdater (mf=F/T),
//      and LagrangianExtensiveUpdater3D.
//   2. RK2 exact hydrostatic balance (mf=F/T) across ConditionExtensiveUpdater3D
//      AND DefaultExtensiveUpdater (#36 Critical #1), ApplyDensityFloor energy scaling,
//      non-zero mass-flux self-gravity N3L & RK2 2nd-order convergence (#36 Critical #2),
//      and ApplyIndividual FirstHalf with mass_flux=true (#36 Critical #4).
//   3. MPI Barnes-Hut asymmetric dense-core + huge-halo rank pruning (np=4, empty rank,
//      FPE trap), off-origin zero-mass nodes, (0,0,0) non-clobbering, negative-mass
//      collective rejection (#36 Critical #3), off-center theta=0.7 root counterexample
//      (#36 Moderate #1), and empty-source non-empty-query rejection (#36 Moderate #2).
//   4. Radial MonopoleSelfGravity3D (M==0, r==Rmax, analytic uniform sphere, r~0/subnormal
//      at h=0 per #36 Moderate #6) and QuadrupoleGravity3D (M==0, r==0, off-center CMtot,
//      analytic l=0+2, res=0, h<0, and 10x box growth per #36 Moderate #5).
//   5. BoundingBox::intersects / furthestPoint and OctTree::removeLeaf unit checks.

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) && defined(__GLIBC__)
#include <fenv.h>
#endif

#ifdef RICH_MPI
#include <mpi.h>
#endif

#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/gravity/GravityTree.hpp"
#ifdef RICH_MPI
#include "source/3D/gravity/DistributedGravityCalculator.hpp"
#endif
#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/LagrangianHLLC3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/GravityAcc3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LagrangianExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/MonopoleSelfGravity3D.hpp"
#include "source/newtonian/three_dimensional/PCM3D.hpp"
#include "source/newtonian/three_dimensional/QuadrupoleGravity3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/ProgressTracker.hpp"
#include "source/utils/spatial_ds/OctTree/OctTree.hpp"
#include "source/utils/spatial_ds/utils/BoundingBox.hpp"

namespace
{

constexpr double kPi = 3.14159265358979323846;

int MpiRank()
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    return rank;
}

int MpiSize()
{
    int size = 1;
#ifdef RICH_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    return size;
}

double GlobalMax(double local_val)
{
    double global_val = local_val;
#ifdef RICH_MPI
    MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    return global_val;
}

double GlobalSum(double local_val)
{
    double global_val = local_val;
#ifdef RICH_MPI
    MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    return global_val;
}

std::size_t GlobalSumSize(std::size_t local_val)
{
    unsigned long long local_u = static_cast<unsigned long long>(local_val);
    unsigned long long global_u = local_u;
#ifdef RICH_MPI
    MPI_Allreduce(&local_u, &global_u, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    return static_cast<std::size_t>(global_u);
}

void RequireAll(bool local_cond, std::string const& message)
{
    int local_ok = local_cond ? 1 : 0;
    int global_ok = local_ok;
#ifdef RICH_MPI
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
#endif
    if (global_ok == 0)
        throw std::runtime_error(message);
}

class ScopedFpeTrap
{
public:
    ScopedFpeTrap()
    {
#if defined(__linux__) && defined(__GLIBC__)
        feclearexcept(FE_ALL_EXCEPT);
        prev_ = feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);
#endif
    }

    ~ScopedFpeTrap()
    {
#if defined(__linux__) && defined(__GLIBC__)
        fedisableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);
        if (prev_ > 0)
            feenableexcept(prev_);
        feclearexcept(FE_ALL_EXCEPT);
#endif
    }

    ScopedFpeTrap(ScopedFpeTrap const&) = delete;
    ScopedFpeTrap& operator=(ScopedFpeTrap const&) = delete;

private:
#if defined(__linux__) && defined(__GLIBC__)
    int prev_ = 0;
#endif
};

std::vector<Vector3D> MakeRegularGrid(
    Vector3D const& ll,
    Vector3D const& ur,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz)
{
    std::vector<Vector3D> pts;
    pts.reserve(nx * ny * nz);
    double const dx = (ur.x - ll.x) / static_cast<double>(nx);
    double const dy = (ur.y - ll.y) / static_cast<double>(ny);
    double const dz = (ur.z - ll.z) / static_cast<double>(nz);
    for (std::size_t ix = 0; ix < nx; ++ix)
        for (std::size_t iy = 0; iy < ny; ++iy)
            for (std::size_t iz = 0; iz < nz; ++iz)
                pts.emplace_back(
                    ll.x + (static_cast<double>(ix) + 0.5) * dx,
                    ll.y + (static_cast<double>(iy) + 0.5) * dy,
                    ll.z + (static_cast<double>(iz) + 0.5) * dz);
    return pts;
}

void BuildTessellation(Voronoi3D& tess, std::vector<Vector3D> const& global_points)
{
#ifdef RICH_MPI
    int const rank = MpiRank();
    int const size = MpiSize();
    std::size_t const total = global_points.size();
    std::size_t const begin = (total * static_cast<std::size_t>(rank)) / static_cast<std::size_t>(size);
    std::size_t const end = (total * static_cast<std::size_t>(rank + 1)) / static_cast<std::size_t>(size);
    std::vector<Vector3D> local_points(
        global_points.begin() + static_cast<std::ptrdiff_t>(begin),
        global_points.begin() + static_cast<std::ptrdiff_t>(end));
    tess.BuildParallel(local_points);
#else
    tess.Build(global_points);
#endif
}

std::size_t ComputeRankIdOffset(std::size_t local_count)
{
    unsigned long long offset = 0;
#ifdef RICH_MPI
    unsigned long long local_u = static_cast<unsigned long long>(local_count);
    MPI_Exscan(&local_u, &offset, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (MpiRank() == 0)
        offset = 0;
#else
    (void)local_count;
#endif
    return static_cast<std::size_t>(offset);
}

struct DirectBody
{
    Vector3D pos;
    double mass = 0.0;
    std::uint64_t id = 0;
};

std::vector<DirectBody> GatherAllBodies(std::vector<DirectBody> const& local)
{
#ifndef RICH_MPI
    return local;
#else
    int const size = MpiSize();
    std::vector<double> packed;
    packed.reserve(local.size() * 5);
    for (DirectBody const& b : local)
    {
        packed.push_back(b.pos.x);
        packed.push_back(b.pos.y);
        packed.push_back(b.pos.z);
        packed.push_back(b.mass);
        packed.push_back(static_cast<double>(b.id));
    }
    int const local_cnt = static_cast<int>(packed.size());
    std::vector<int> counts(static_cast<std::size_t>(size), 0);
    MPI_Allgather(&local_cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> displs(static_cast<std::size_t>(size), 0);
    int total_cnt = 0;
    for (int r = 0; r < size; ++r)
    {
        displs[static_cast<std::size_t>(r)] = total_cnt;
        total_cnt += counts[static_cast<std::size_t>(r)];
    }
    std::vector<double> all_packed(static_cast<std::size_t>(total_cnt), 0.0);
    MPI_Allgatherv(
        packed.empty() ? nullptr : packed.data(),
        local_cnt,
        MPI_DOUBLE,
        all_packed.empty() ? nullptr : all_packed.data(),
        counts.data(),
        displs.data(),
        MPI_DOUBLE,
        MPI_COMM_WORLD);
    std::vector<DirectBody> res(static_cast<std::size_t>(total_cnt / 5));
    for (std::size_t i = 0; i < res.size(); ++i)
    {
        res[i].pos = Vector3D(all_packed[5 * i], all_packed[5 * i + 1], all_packed[5 * i + 2]);
        res[i].mass = all_packed[5 * i + 3];
        res[i].id = static_cast<std::uint64_t>(std::llround(all_packed[5 * i + 4]));
    }
    return res;
#endif
}

std::vector<Vector3D> DirectNewtonianReference(
    std::vector<DirectBody> const& targets,
    std::vector<DirectBody> const& sources)
{
    std::vector<Vector3D> acc_out(targets.size(), Vector3D(0.0, 0.0, 0.0));
    for (std::size_t i = 0; i < targets.size(); ++i)
    {
        Vector3D a(0.0, 0.0, 0.0);
        for (std::size_t j = 0; j < sources.size(); ++j)
        {
            if (sources[j].id == targets[i].id)
                continue;
            Vector3D const dr = sources[j].pos - targets[i].pos;
            double const r2 = ScalarProd(dr, dr);
            if (r2 > 0.0)
            {
                double const inv_r = 1.0 / std::sqrt(r2);
                a += dr * (sources[j].mass * inv_r / r2);
            }
        }
        acc_out[i] = a;
    }
    return acc_out;
}

class EulerianLagrangianCriteria3D : public LagrangianFlux3D::LagrangianCriteria3D
{
public:
    bool operator()(
        const size_t /*index*/,
        const Tessellation3D& /*tess*/,
        const Vector3D& /*edge_velocity*/,
        const vector<ComputationalCell3D>& /*cells*/,
        const EquationOfState& /*eos*/,
        const bool /*aux*/,
        const pair<ComputationalCell3D, ComputationalCell3D>& /*edge_values*/,
        double /*time*/) const override
    {
        return false;
    }

    bool ThreadSafe(void) const override { return true; }
};

class LinearHydrostaticGhost3D : public Ghost3D
{
public:
    LinearHydrostaticGhost3D(double rho0, double g0, EquationOfState const& eos)
        : rho0_(rho0), g0_(g0), eos_(eos)
    {}

    void operator()(
        const Tessellation3D& tess,
        const vector<ComputationalCell3D>& cells,
        double /*time*/,
        boost::container::flat_map<size_t, ComputationalCell3D>& res) const override
    {
        this->BuildGhostCells(
            tess, cells,
            [&](size_t ghost_index, size_t real_index)
            {
                return MakeGhost(tess.GetMeshPoint(ghost_index), tess.GetCellCM(real_index), cells[real_index]);
            },
            res, false);
    }

    Slope3D GetGhostGradient(
        const Tessellation3D& /*tess*/,
        const vector<ComputationalCell3D>& /*cells*/,
        const vector<Slope3D>& gradients,
        size_t /*ghost_index*/,
        double /*time*/,
        size_t /*face_index*/) const override
    {
        if (!gradients.empty())
            return gradients[0];
        return Slope3D();
    }

    ComputationalCell3D GetGhostCell(
        const Tessellation3D& tess,
        const vector<ComputationalCell3D>& cells,
        size_t real_index,
        size_t ghost_index,
        double /*time*/,
        size_t /*face_index*/) const override
    {
        return MakeGhost(tess.GetMeshPoint(ghost_index), tess.GetCellCM(real_index), cells[real_index]);
    }

private:
    ComputationalCell3D MakeGhost(
        Vector3D const& ghost_pos,
        Vector3D const& real_pos,
        ComputationalCell3D const& real_cell) const
    {
        ComputationalCell3D g = real_cell;
        g.density = rho0_;
        g.pressure = real_cell.pressure - rho0_ * g0_ * (ghost_pos.z - real_pos.z);
        g.internal_energy = eos_.dp2e(g.density, g.pressure);
        return g;
    }

    double rho0_;
    double g0_;
    EquationOfState const& eos_;
};

// ============================================================================
// GATE 1: 100-Step RK2 Uniform Constant-g Free Fall (Zero Spurious Heating)
// ============================================================================
enum class ExtensiveUpdaterKind
{
    ConditionNoMassFlux,
    ConditionMassFlux,
    DefaultNoMassFlux,
    DefaultMassFlux,
    Lagrangian
};

void RunSingleFreeFallCase(std::string const& label, ExtensiveUpdaterKind updater_kind)
{
    double const gamma = 5.0 / 3.0;
    IdealGas eos(gamma);
    Vector3D const ll(-1.0, -1.0, -1.0);
    Vector3D const ur(1.0, 1.0, 1.0);
    Voronoi3D tess(ll, ur);
    BuildTessellation(tess, MakeRegularGrid(ll, ur, 4, 4, 4));

    std::size_t const N = tess.GetPointNo();
    std::size_t const id_offset = ComputeRankIdOffset(N);
    double const rho0 = 1.0;
    double const P0 = 1.0;
    double const e0 = static_cast<EquationOfState const&>(eos).dp2e(rho0, P0); // 1.5
    Vector3D const v0(0.35, -0.25, 0.15);
    // Strong g: unfixed RK2 would inject ~0.3%/step (>30% over 100 steps) into e_int.
    Vector3D const g(5.0, -3.0, 2.0);

    std::vector<ComputationalCell3D> cells(N);
    for (std::size_t i = 0; i < N; ++i)
    {
        cells[i].density = rho0;
        cells[i].pressure = P0;
        cells[i].internal_energy = e0;
        cells[i].velocity = v0;
        cells[i].ID = id_offset + i;
    }

    FreeFlowGenerator3D ghost;
    PCM3D interp(ghost);
    Hllc3D rs;
    LagrangianHLLC3D lrs_no_mf(false);
    LagrangianHLLC3D lrs_mf(true);
    EulerianLagrangianCriteria3D lag_criteria;
    LagrangianFlux3D lag_flux(lrs_no_mf, lrs_mf, lag_criteria);

    IsBoundaryFace3D boundary_cond;
    IsBulkFace3D bulk_cond;
    FreeFlowFlux3D ff_flux(rs);
    FreeFlowFlux3D ff_lag_flux(lrs_mf);
    RegularFlux3D reg_flux(rs);

    std::unique_ptr<ConditionActionFlux1> fc;
    if (updater_kind == ExtensiveUpdaterKind::Lagrangian)
    {
        fc = std::make_unique<ConditionActionFlux1>(
            std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                                  const ConditionActionFlux1::Action3D*>>{
                {&boundary_cond, &ff_lag_flux}, {&bulk_cond, &lag_flux}},
            interp);
    }
    else
    {
        fc = std::make_unique<ConditionActionFlux1>(
            std::vector<std::pair<const ConditionActionFlux1::Condition3D*,
                                  const ConditionActionFlux1::Action3D*>>{
                {&boundary_cond, &ff_flux}, {&bulk_cond, &reg_flux}},
            interp);
    }

    Eulerian3D pm;
    DefaultCellUpdater cu(false, 0.0, false, 0.0);
    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> no_actions;
    ConditionExtensiveUpdater3D cond_eu(no_actions);
    DefaultExtensiveUpdater def_eu;
    LagrangianExtensiveUpdater3D lag_eu(lag_flux, no_actions);

    ExtensiveUpdater3D* eu_ptr = &cond_eu;
    if (updater_kind == ExtensiveUpdaterKind::DefaultNoMassFlux ||
        updater_kind == ExtensiveUpdaterKind::DefaultMassFlux)
        eu_ptr = &def_eu;
    else if (updater_kind == ExtensiveUpdaterKind::Lagrangian)
        eu_ptr = &lag_eu;

    bool const mass_flux =
        (updater_kind == ExtensiveUpdaterKind::ConditionMassFlux ||
         updater_kind == ExtensiveUpdaterKind::DefaultMassFlux);
    ConstantAcceleration3D acc_provider(g);
    ConservativeForce3D force(acc_provider, mass_flux);
    CourantFriedrichsLewy cfl(0.25, 0.25, force);

    std::vector<Conserved3D> extensives;
    ProgressTracker tracker;
    HDSim3D sim(
        tess, cells, extensives, eos, tracker, pm, cfl, *fc, cu, *eu_ptr, force,
        std::make_pair(std::vector<std::string>{}, std::vector<std::string>{}));

    double t_total = 0.0;
    for (int step = 0; step < 100; ++step)
    {
        cfl.SetTimeStep(0.015);
        sim.timeAdvance2();
        double const dt_used = cfl.GetTimeStep();
        RequireAll(dt_used > 0.0 && std::isfinite(dt_used), label + ": invalid dt_used");
        tracker.updateTime(dt_used);
        tracker.updateCycle();
        t_total += dt_used;
    }

    Vector3D const v_expected = v0 + g * t_total;
    double const v_scale = std::max(1.0, abs(v_expected));
    double max_e_rel = 0.0;
    double max_v_rel = 0.0;
    for (std::size_t i = 0; i < tess.GetPointNo(); ++i)
    {
        max_e_rel = std::max(max_e_rel, std::abs(cells[i].internal_energy - e0) / e0);
        max_v_rel = std::max(max_v_rel, abs(cells[i].velocity - v_expected) / v_scale);
    }
    max_e_rel = GlobalMax(max_e_rel);
    max_v_rel = GlobalMax(max_v_rel);

    if (MpiRank() == 0)
    {
        std::cout << "  [Gate 1] " << label
                  << ": t=" << std::setprecision(4) << t_total
                  << " max|de/e|=" << std::scientific << max_e_rel
                  << " max|dv/v|=" << max_v_rel << std::defaultfloat << std::endl;
    }

    RequireAll(max_e_rel < 1e-13, label + ": free-fall internal energy drift >= 1e-13 (" + std::to_string(max_e_rel) + ")");
    RequireAll(max_v_rel < 1e-12, label + ": free-fall velocity error >= 1e-12 (" + std::to_string(max_v_rel) + ")");
}

void TestGate1_FreeFall()
{
    RunSingleFreeFallCase("RK2 + ConditionEU (mass_flux=false)", ExtensiveUpdaterKind::ConditionNoMassFlux);
    RunSingleFreeFallCase("RK2 + ConditionEU (mass_flux=true)", ExtensiveUpdaterKind::ConditionMassFlux);
    RunSingleFreeFallCase("RK2 + DefaultEU (mass_flux=false)", ExtensiveUpdaterKind::DefaultNoMassFlux);
    RunSingleFreeFallCase("RK2 + DefaultEU (mass_flux=true)", ExtensiveUpdaterKind::DefaultMassFlux);
    RunSingleFreeFallCase("RK2 + LagrangianEU", ExtensiveUpdaterKind::Lagrangian);
}

// ============================================================================
// GATE 2: RK2 Hydrostatic Balance (ConditionEU & DefaultEU, mf=F/T),
//         ApplyDensityFloor, Mass-Flux N3L + RK2 Order, & Individual FirstHalf
// ============================================================================
class FixedTimeStep3D : public TimeStepFunction3D
{
public:
    explicit FixedTimeStep3D(double dt) : dt_(dt) {}
    double operator()(const Tessellation3D&, const vector<ComputationalCell3D>&,
        const EquationOfState&, const vector<Vector3D>&, const double) override { return dt_; }
    void SetTimeStep(double dt) override { dt_ = dt; }
    double GetTimeStep(void) const override { return dt_; }
    double SuggestTimeStep(void) const override { return dt_; }
private:
    double dt_;
};

class ExpTimeAcceleration3D : public Acceleration3D
{
public:
    ExpTimeAcceleration3D(double gz0, double rate) : gz0_(gz0), rate_(rate) {}
    void operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>&,
        const vector<Conserved3D>&, const double time, vector<Vector3D>& acc) const override
    {
        double const gz = gz0_ * std::exp(rate_ * time);
        acc.assign(tess.GetPointNo(), Vector3D(0.0, 0.0, gz));
    }
private:
    double gz0_;
    double rate_;
};

class LinearDensityAdvectionGhost3D : public Ghost3D
{
public:
    LinearDensityAdvectionGhost3D(double drho_dx, double p0, EquationOfState const& eos)
        : drho_dx_(drho_dx), p0_(p0), eos_(eos)
    {}

    void operator()(
        const Tessellation3D& tess,
        const vector<ComputationalCell3D>& cells,
        double /*time*/,
        boost::container::flat_map<size_t, ComputationalCell3D>& res) const override
    {
        this->BuildGhostCells(
            tess, cells,
            [&](size_t ghost_index, size_t real_index)
            {
                return MakeGhost(tess.GetMeshPoint(ghost_index), tess.GetCellCM(real_index), cells[real_index]);
            },
            res, false);
    }

    Slope3D GetGhostGradient(
        const Tessellation3D& /*tess*/,
        const vector<ComputationalCell3D>& /*cells*/,
        const vector<Slope3D>& gradients,
        size_t /*ghost_index*/,
        double /*time*/,
        size_t /*face_index*/) const override
    {
        if (!gradients.empty())
            return gradients[0];
        return Slope3D();
    }

    ComputationalCell3D GetGhostCell(
        const Tessellation3D& tess,
        const vector<ComputationalCell3D>& cells,
        size_t real_index,
        size_t ghost_index,
        double /*time*/,
        size_t /*face_index*/) const override
    {
        return MakeGhost(tess.GetMeshPoint(ghost_index), tess.GetCellCM(real_index), cells[real_index]);
    }

private:
    ComputationalCell3D MakeGhost(
        Vector3D const& ghost_pos,
        Vector3D const& real_pos,
        ComputationalCell3D const& real_cell) const
    {
        ComputationalCell3D g = real_cell;
        g.density = std::max(0.05, real_cell.density + drho_dx_ * (ghost_pos.x - real_pos.x));
        g.pressure = p0_;
        g.internal_energy = eos_.dp2e(g.density, g.pressure);
        return g;
    }

    double drho_dx_;
    double p0_;
    EquationOfState const& eos_;
};

void RunSingleHydrostaticCase(std::string const& label, bool mass_flux, bool use_default_eu)
{
    double const gamma = 5.0 / 3.0;
    IdealGas eos(gamma);
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(1.0, 1.0, 1.0);
    Voronoi3D tess(ll, ur);
    BuildTessellation(tess, MakeRegularGrid(ll, ur, 2, 2, 16));

    double const rho0 = 1.0;
    double const g0 = 2.0;
    double const P0 = 10.0;
    Vector3D const g(0.0, 0.0, -g0);

    std::size_t const N = tess.GetPointNo();
    std::size_t const id_offset = ComputeRankIdOffset(N);
    std::vector<ComputationalCell3D> cells(N);
    std::vector<double> e_init(N, 0.0);
    double local_eth_init = 0.0;
    for (std::size_t i = 0; i < N; ++i)
    {
        double const z = tess.GetCellCM(i).z;
        double const p = P0 - rho0 * g0 * z;
        double const e = static_cast<EquationOfState const&>(eos).dp2e(rho0, p);
        cells[i].density = rho0;
        cells[i].pressure = p;
        cells[i].internal_energy = e;
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].ID = id_offset + i;
        e_init[i] = e;
        local_eth_init += rho0 * tess.GetVolume(i) * e;
    }
    double const eth_init = GlobalSum(local_eth_init);

    LinearHydrostaticGhost3D ghost(rho0, g0, eos);
    LinearGauss3D interp(eos, ghost, /*slf=*/false);
    Hllc3D rs;
    IsBoundaryFace3D boundary_cond;
    IsBulkFace3D bulk_cond;
    FreeFlowFlux3D ff_flux(rs);
    RegularFlux3D reg_flux(rs);
    ConditionActionFlux1 fc({{&boundary_cond, &ff_flux}, {&bulk_cond, &reg_flux}}, interp);

    Eulerian3D pm;
    DefaultCellUpdater cu(false, 0.0, false, 0.0);
    std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                          const ConditionExtensiveUpdater3D::Action3D*>> no_actions;
    ConditionExtensiveUpdater3D cond_eu(no_actions);
    DefaultExtensiveUpdater def_eu;
    ExtensiveUpdater3D& eu = use_default_eu
        ? static_cast<ExtensiveUpdater3D&>(def_eu)
        : static_cast<ExtensiveUpdater3D&>(cond_eu);

    ConstantAcceleration3D acc_provider(g);
    ConservativeForce3D force(acc_provider, mass_flux);
    CourantFriedrichsLewy cfl(0.2, 0.2, force);

    std::vector<Conserved3D> extensives;
    ProgressTracker tracker;
    HDSim3D sim(
        tess, cells, extensives, eos, tracker, pm, cfl, fc, cu, eu, force,
        std::make_pair(std::vector<std::string>{}, std::vector<std::string>{}));

    for (int step = 0; step < 50; ++step)
    {
        cfl.SetTimeStep(0.005);
        sim.timeAdvance2();
        tracker.updateTime(cfl.GetTimeStep());
        tracker.updateCycle();
    }

    double max_e_rel = 0.0;
    double max_v = 0.0;
    double local_eth_final = 0.0;
    for (std::size_t i = 0; i < tess.GetPointNo(); ++i)
    {
        max_e_rel = std::max(max_e_rel, std::abs(cells[i].internal_energy - e_init[i]) / e_init[i]);
        max_v = std::max(max_v, abs(cells[i].velocity));
        local_eth_final += cells[i].density * tess.GetVolume(i) * cells[i].internal_energy;
    }
    max_e_rel = GlobalMax(max_e_rel);
    max_v = GlobalMax(max_v);
    double const eth_rel = std::abs(GlobalSum(local_eth_final) - eth_init) / eth_init;

    if (MpiRank() == 0)
    {
        std::cout << "  [Gate 2a] " << label
                  << ": max|de/e|=" << std::scientific << max_e_rel
                  << " |dEth/Eth|=" << eth_rel
                  << " max|v|=" << max_v << std::defaultfloat << std::endl;
    }

    RequireAll(max_e_rel < 1e-11, label + ": hydrostatic per-cell thermal drift too large");
    RequireAll(eth_rel < 1e-12, label + ": hydrostatic global thermal drift too large");
    RequireAll(max_v < 1e-11, label + ": hydrostatic spurious velocity too large");
}

void TestGate2_HydrostaticAndDensityFloor()
{
    RunSingleHydrostaticCase("Hydrostatic RK2 ConditionEU (mf=false)", false, false);
    RunSingleHydrostaticCase("Hydrostatic RK2 ConditionEU (mf=true)", true, false);
    RunSingleHydrostaticCase("Hydrostatic RK2 DefaultEU (mf=false)", false, true);
    RunSingleHydrostaticCase("Hydrostatic RK2 DefaultEU (mf=true)", true, true);

    // Gate 2b: DefaultCellUpdater ApplyDensityFloor must scale extensive.energy by d_factor!
    {
        IdealGas eos(5.0 / 3.0);
        Vector3D const ll(0.0, 0.0, 0.0);
        Vector3D const ur(1.0, 1.0, 1.0);
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, MakeRegularGrid(ll, ur, 2, 2, 2));

        std::size_t const N = tess.GetPointNo();
        ComputationalCell3D::tracerNames.clear();
        ComputationalCell3D::stickerNames.clear();
        std::vector<ComputationalCell3D> cells(N);
        std::vector<Conserved3D> extensives(N);
        Vector3D const v_init(3.0, -4.0, 1.0);
        double const e_int_init = 2.5;
        double const rho_tiny = 1.0e-22; // strictly below 2e-21 floor => d_factor = 20.0

        for (std::size_t i = 0; i < N; ++i)
        {
            double const vol = tess.GetVolume(i);
            double const m = rho_tiny * vol;
            cells[i].density = rho_tiny;
            cells[i].internal_energy = e_int_init;
            cells[i].pressure = static_cast<EquationOfState const&>(eos).de2p(rho_tiny, e_int_init);
            cells[i].velocity = v_init;
            cells[i].ID = i;

            extensives[i].mass = m;
            extensives[i].momentum = v_init * m;
            extensives[i].internal_energy = e_int_init * m;
            extensives[i].energy = m * (e_int_init + 0.5 * ScalarProd(v_init, v_init));
        }

        DefaultCellUpdater cu(false, 0.0, false, 0.0);
        cu(cells, eos, tess, extensives);

        double max_energy_consistency_err = 0.0;
        bool mass_floor_ok = true;
        for (std::size_t i = 0; i < N; ++i)
        {
            double const expected_mass = 2.0e-21 * tess.GetVolume(i);
            double const Ek = 0.5 * ScalarProd(extensives[i].momentum, extensives[i].momentum) / extensives[i].mass;
            double const expected_E = extensives[i].internal_energy + Ek;
            if (std::abs(extensives[i].mass - expected_mass) / expected_mass >= 1e-13)
                mass_floor_ok = false;
            double const rel_err = std::abs(extensives[i].energy - expected_E) / expected_E;
            max_energy_consistency_err = std::max(max_energy_consistency_err, rel_err);
        }
        RequireAll(mass_floor_ok, "Gate 2b: ApplyDensityFloor mass did not floor to 2e-21 * V");
        max_energy_consistency_err = GlobalMax(max_energy_consistency_err);
        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 2b] ApplyDensityFloor energy scaling err=" << std::scientific
                      << max_energy_consistency_err << std::defaultfloat << std::endl;
        }
        RequireAll(max_energy_consistency_err < 1e-13,
                   "Gate 2b: ApplyDensityFloor failed to scale extensive.energy by d_factor");
    }

    // Gate 2c (#36 Critical #2): Self-gravity Newton's 3rd law with nonzero mass flux
    // (extensive.mass != rho*V) + RK2 2nd-order convergence with nonzero mass flux.
    {
        // 2c-1: Self-gravity N3L when extensive.mass != m_src = rho * V
        Vector3D const ll(-1.0, -1.0, -1.0);
        Vector3D const ur(1.0, 1.0, 1.0);
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, MakeRegularGrid(ll, ur, 3, 3, 3));

        std::size_t const N = tess.GetPointNo();
        std::size_t const id_offset = ComputeRankIdOffset(N);
        std::vector<ComputationalCell3D> cells(N);
        std::vector<Conserved3D> extensives(N);
        std::vector<Vector3D> p_before(N);
        for (std::size_t i = 0; i < N; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const rho = 1.0 + 0.4 * cm.x - 0.25 * cm.y + 0.15 * cm.z * cm.z;
            double const m_src = rho * tess.GetVolume(i);
            // Simulate post-flux mass m_post != m_src (breaks N3L if dp uses extensive.mass!)
            double const m_post = m_src * (1.0 + 0.2 * std::sin(static_cast<double>(id_offset + i) + 0.7));
            cells[i].density = rho;
            cells[i].pressure = 2.0;
            cells[i].internal_energy = 3.0;
            cells[i].velocity = Vector3D(0.1, -0.2, 0.05);
            cells[i].ID = id_offset + i;
            extensives[i].mass = m_post;
            extensives[i].momentum = cells[i].velocity * m_post;
            extensives[i].internal_energy = cells[i].internal_energy * m_post;
            extensives[i].energy = extensives[i].internal_energy +
                0.5 * ScalarProd(extensives[i].momentum, extensives[i].momentum) / m_post;
            p_before[i] = extensives[i].momentum;
        }
        std::vector<Conserved3D> zero_fluxes(tess.GetTotalFacesNumber());
        std::vector<Vector3D> zero_pvel(N, Vector3D(0.0, 0.0, 0.0));
        GravityAcceleration3D grav_acc(1e-6, false, 1.0);
        ConservativeForce3D force(grav_acc, false);
        force(tess, cells, zero_fluxes, zero_pvel, 0.0, 0.05, extensives);

        double local_dp_x = 0.0, local_dp_y = 0.0, local_dp_z = 0.0, local_abs_dp = 0.0;
        for (std::size_t i = 0; i < N; ++i)
        {
            Vector3D const dp = extensives[i].momentum - p_before[i];
            local_dp_x += dp.x;
            local_dp_y += dp.y;
            local_dp_z += dp.z;
            local_abs_dp += abs(dp);
        }
        Vector3D const sum_dp(GlobalSum(local_dp_x), GlobalSum(local_dp_y), GlobalSum(local_dp_z));
        double const sum_abs_dp = GlobalSum(local_abs_dp);
        double const n3l_rel = abs(sum_dp) / std::max(1e-30, sum_abs_dp);

        // 2c-2: RK2 2nd-order temporal convergence with nonzero mass flux:
        // linear rho(x)=1+0.3*x advecting at vx=1 (grad P=0) under g_z(t)=-2*exp(3*t).
        // Exact v_z(T) = (-2/3)*(exp(3*T)-1). Fixed m_src yields pure O(dt^2) (~7.5e-5 at dt=0.01,
        // ratio ~4.0 on halving dt); old m_post bug adds O(dt) error ~2.2e-3 (ratio ~2.0).
        auto run_advect_grav = [&](int nsteps, double dt) -> double
        {
            IdealGas eos(5.0 / 3.0);
            Vector3D const box_ll(0.0, 0.0, 0.0);
            Vector3D const box_ur(4.0, 1.0, 1.0);
            Voronoi3D adv_tess(box_ll, box_ur);
            BuildTessellation(adv_tess, MakeRegularGrid(box_ll, box_ur, 8, 2, 2));

            std::size_t const Na = adv_tess.GetPointNo();
            std::size_t const off = ComputeRankIdOffset(Na);
            double const drho_dx = 0.3;
            double const p0 = 10.0;
            Vector3D const v0(1.0, 0.0, 0.0);
            double const gz0 = -2.0;
            double const rate = 3.0;
            std::vector<ComputationalCell3D> acells(Na);
            for (std::size_t i = 0; i < Na; ++i)
            {
                double const x = adv_tess.GetCellCM(i).x;
                acells[i].density = 1.0 + drho_dx * x;
                acells[i].pressure = p0;
                acells[i].internal_energy = static_cast<EquationOfState const&>(eos).dp2e(acells[i].density, p0);
                acells[i].velocity = v0;
                acells[i].ID = off + i;
            }
            LinearDensityAdvectionGhost3D aghost(drho_dx, p0, eos);
            LinearGauss3D ainterp(eos, aghost, /*slf=*/false);
            Hllc3D ars;
            IsBoundaryFace3D bcond;
            IsBulkFace3D icond;
            FreeFlowFlux3D fflux(ars);
            RegularFlux3D rflux(ars);
            ConditionActionFlux1 afc({{&bcond, &fflux}, {&icond, &rflux}}, ainterp);
            Eulerian3D apm;
            DefaultCellUpdater acu(false, 0.0, false, 0.0);
            std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                                  const ConditionExtensiveUpdater3D::Action3D*>> no_act;
            ConditionExtensiveUpdater3D aeu(no_act);
            ExpTimeAcceleration3D aacc(gz0, rate);
            ConservativeForce3D aforce(aacc, false);
            FixedTimeStep3D atsf(dt);
            std::vector<Conserved3D> aext;
            ProgressTracker atracker;
            HDSim3D asim(
                adv_tess, acells, aext, eos, atracker, apm, atsf, afc, acu, aeu, aforce,
                std::make_pair(std::vector<std::string>{}, std::vector<std::string>{}));
            double t_sum = 0.0;
            for (int s = 0; s < nsteps; ++s)
            {
                asim.timeAdvance2();
                atracker.updateTime(dt);
                atracker.updateCycle();
                t_sum += dt;
            }
            double const vz_exact = (gz0 / rate) * (std::exp(rate * t_sum) - 1.0);
            double local_max_err = 0.0;
            for (std::size_t i = 0; i < adv_tess.GetPointNo(); ++i)
            {
                double const x = adv_tess.GetCellCM(i).x;
                if (x > 1.0 && x < 3.0)
                    local_max_err = std::max(local_max_err, std::abs(acells[i].velocity.z - vz_exact) / std::abs(vz_exact));
            }
            return GlobalMax(local_max_err);
        };
        double const err_dt = run_advect_grav(8, 0.01);
        double const err_half = run_advect_grav(16, 0.005);
        double const order_ratio = err_dt / std::max(1e-30, err_half);

        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 2c] Mass-flux N3L err=" << std::scientific << n3l_rel
                      << " RK2(dt=0.01)=" << err_dt << " RK2(dt=0.005)=" << err_half
                      << " ratio=" << std::fixed << std::setprecision(2) << order_ratio
                      << std::defaultfloat << std::endl;
        }
        RequireAll(n3l_rel < 1e-13, "Gate 2c: self-gravity N3L violated with nonzero mass flux");
        RequireAll(err_dt < 2e-4, "Gate 2c: RK2 error with nonzero mass flux too large (1st-order regression?)");
        RequireAll(order_ratio > 3.8, "Gate 2c: RK2 failed 2nd-order convergence with nonzero mass flux");
    }

    // Gate 2d (#36 Critical #4): ApplyIndividual FirstHalf with mass_flux=true and zero fluxes
    // must NOT corrupt extensive.internal_energy.
    {
        IdealGas eos(5.0 / 3.0);
        Vector3D const ll(0.0, 0.0, 0.0);
        Vector3D const ur(1.0, 1.0, 1.0);
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, MakeRegularGrid(ll, ur, 2, 2, 2));

        std::size_t const N = tess.GetPointNo();
        std::size_t const off = ComputeRankIdOffset(N);
        std::vector<ComputationalCell3D> cells(N);
        std::vector<Conserved3D> extensives(N);
        Vector3D const v_init(2.0, -1.5, 0.5);
        Vector3D const g(0.0, 0.0, -3.0);
        double const e_int_init = 7.5;
        double const dt_ind = 0.05;

        IndividualStepContext ctx;
        ctx.active_indices.resize(N);
        ctx.active_mask.assign(N, 1);
        ctx.cell_time_steps.assign(N, dt_ind);
        ctx.cell_time_bins.assign(N, 0);
        ctx.primitive_ticks.assign(N, 0);
        ctx.point_velocities.assign(N, Vector3D(0.0, 0.0, 0.0));
        ctx.cached_accelerations.assign(N, Vector3D(0.0, 0.0, 0.0));
        ctx.gravity_half_kick_pending.assign(N, 0);
        ctx.gravity_source_points.resize(N);
        ctx.gravity_source_masses.resize(N);
        ctx.gravity_source_ids.resize(N);

        std::vector<double> eint_before(N), E_before(N);
        std::vector<Vector3D> p_before(N);
        for (std::size_t i = 0; i < N; ++i)
        {
            double const vol = tess.GetVolume(i);
            double const m = 1.0 * vol;
            cells[i].density = 1.0;
            cells[i].internal_energy = e_int_init;
            cells[i].pressure = static_cast<EquationOfState const&>(eos).de2p(1.0, e_int_init);
            cells[i].velocity = v_init;
            cells[i].ID = off + i;

            extensives[i].mass = m;
            extensives[i].momentum = v_init * m;
            extensives[i].internal_energy = e_int_init * m;
            extensives[i].energy = extensives[i].internal_energy + 0.5 * m * ScalarProd(v_init, v_init);

            eint_before[i] = extensives[i].internal_energy;
            E_before[i] = extensives[i].energy;
            p_before[i] = extensives[i].momentum;
            ctx.active_indices[i] = i;
            ctx.gravity_source_points[i] = tess.GetCellCM(i);
            ctx.gravity_source_masses[i] = m;
            ctx.gravity_source_ids[i] = cells[i].ID;
        }

        std::vector<Conserved3D> zero_fluxes(tess.GetTotalFacesNumber());
        ConstantAcceleration3D acc_provider(g);
        ConservativeForce3D force(acc_provider, /*mass_flux=*/true);
        force.ApplyIndividual(
            tess, cells, zero_fluxes, ctx.point_velocities, 0.0, ctx,
            IndividualSourcePhase::FirstHalf, extensives);

        double max_eint_err = 0.0;
        double max_E_err = 0.0;
        double max_p_err = 0.0;
        for (std::size_t i = 0; i < N; ++i)
        {
            double const m = extensives[i].mass;
            Vector3D const dp_exp = (0.5 * dt_ind * m) * g;
            double const dEk_exp = ScalarProd(p_before[i] + 0.5 * dp_exp, dp_exp) / m;
            max_eint_err = std::max(max_eint_err, std::abs(extensives[i].internal_energy - eint_before[i]) / eint_before[i]);
            max_E_err = std::max(max_E_err, std::abs((extensives[i].energy - E_before[i]) - dEk_exp) / E_before[i]);
            max_p_err = std::max(max_p_err, abs((extensives[i].momentum - p_before[i]) - dp_exp) / abs(dp_exp));
        }
        max_eint_err = GlobalMax(max_eint_err);
        max_E_err = GlobalMax(max_E_err);
        max_p_err = GlobalMax(max_p_err);
        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 2d] ApplyIndividual FirstHalf (mf=true): eint_err=" << std::scientific
                      << max_eint_err << " E_err=" << max_E_err << " p_err=" << max_p_err
                      << std::defaultfloat << std::endl;
        }
        RequireAll(max_eint_err < 1e-14, "Gate 2d: ApplyIndividual FirstHalf (mf=true) corrupted internal_energy");
        RequireAll(max_E_err < 1e-13, "Gate 2d: ApplyIndividual FirstHalf (mf=true) energy mismatch");
        RequireAll(max_p_err < 1e-13, "Gate 2d: ApplyIndividual FirstHalf (mf=true) momentum mismatch");
    }
}

// ============================================================================
// GATE 3: Asymmetric Dense-Core + Huge-Halo MPI Barnes-Hut + Empty Rank + FPE
// ============================================================================
void TestGate3_MpiBarnesHutCoreHalo()
{
    ScopedFpeTrap fpe_trap;

    int const rank = MpiRank();
    int const size = MpiSize();
    Vector3D const ll(-100.0, -100.0, -100.0);
    Vector3D const ur(100.0, 100.0, 100.0);

    // Group 0 (dense core):  40 pts in [-0.2, 0.2]^3 (W_core ~ 0.4)
    // Group 1 (huge halo):   40 pts in [1.5, 85] x [-75, 75]^2 (W_halo ~ 150)
    // Group 2 (medium side): 30 pts in [-45, -2.5] x [-25, 25]^2
    // On np >= 4: rank 0=core, rank 1=halo, rank 2=side, rank >= 3 STRICTLY EMPTY (N == 0)!
    std::vector<DirectBody> group0, group1, group2;
    std::uint64_t next_id = 1;
    for (int i = 0; i < 40; ++i)
    {
        double const fx = -0.18 + 0.36 * static_cast<double>(i % 5) / 4.0;
        double const fy = -0.17 + 0.34 * static_cast<double>((i / 5) % 4) / 3.0;
        double const fz = -0.16 + 0.32 * static_cast<double>(i / 20) + 0.007 * static_cast<double>(i % 3);
        group0.push_back({Vector3D(fx, fy, fz), 1.0 + 0.1 * static_cast<double>(i % 7), next_id++});
    }
    for (int i = 0; i < 40; ++i)
    {
        double const fx = 1.5 + 80.0 * static_cast<double>(i % 5) / 4.0 + 0.31 * static_cast<double>(i / 5);
        double const fy = -70.0 + 140.0 * static_cast<double>((i / 5) % 4) / 3.0 + 1.1 * static_cast<double>(i % 3);
        double const fz = -65.0 + 130.0 * static_cast<double>(i / 20) + 2.3 * static_cast<double>(i % 4);
        group1.push_back({Vector3D(fx, fy, fz), 5.0 + 0.5 * static_cast<double>(i % 5), next_id++});
    }
    for (int i = 0; i < 30; ++i)
    {
        double const fx = -42.0 + 38.0 * static_cast<double>(i % 5) / 4.0;
        double const fy = -22.0 + 44.0 * static_cast<double>((i / 5) % 3) / 2.0 + 0.4 * static_cast<double>(i % 2);
        double const fz = -20.0 + 40.0 * static_cast<double>(i / 15) + 0.9 * static_cast<double>(i % 5);
        group2.push_back({Vector3D(fx, fy, fz), 2.5 + 0.2 * static_cast<double>(i % 6), next_id++});
    }

    std::vector<DirectBody> local_bodies;
    if (size == 1)
    {
        local_bodies.insert(local_bodies.end(), group0.begin(), group0.end());
        local_bodies.insert(local_bodies.end(), group1.begin(), group1.end());
        local_bodies.insert(local_bodies.end(), group2.begin(), group2.end());
    }
    else if (size == 2)
    {
        if (rank == 0)
            local_bodies = group0;
        else
        {
            local_bodies.insert(local_bodies.end(), group1.begin(), group1.end());
            local_bodies.insert(local_bodies.end(), group2.begin(), group2.end());
        }
    }
    else
    {
        if (rank == 0)
            local_bodies = group0;
        else if (rank == 1)
            local_bodies = group1;
        else if (rank == 2)
            local_bodies = group2;
        // rank >= 3 intentionally EMPTY (N == 0)
    }

    std::vector<DirectBody> const all_bodies = GatherAllBodies(local_bodies);
    std::vector<Vector3D> const ref_acc = DirectNewtonianReference(local_bodies, all_bodies);

    std::vector<Vector3D> local_pts(local_bodies.size());
    std::vector<double> local_m(local_bodies.size());
    for (std::size_t i = 0; i < local_bodies.size(); ++i)
    {
        local_pts[i] = local_bodies[i].pos;
        local_m[i] = local_bodies[i].mass;
    }

    auto evaluate_bh = [&](double theta, bool quad) -> std::vector<Vector3D>
    {
#ifdef RICH_MPI
        DistributedGravityCalculator calc(local_pts, local_m, ll, ur, theta, quad, MPI_COMM_WORLD);
        return calc.getAcceleration(local_pts);
#else
        GravityTree<Vector3D> tree(ll, ur, theta, quad);
        std::vector<MassedPoint<Vector3D>> mpts;
        mpts.reserve(local_pts.size());
        for (std::size_t i = 0; i < local_pts.size(); ++i)
            mpts.emplace_back(local_pts[i], local_m[i]);
        tree.build(mpts);
        std::vector<Vector3D> out(local_pts.size());
        for (std::size_t i = 0; i < local_pts.size(); ++i)
            out[i] = tree.gravity(local_pts[i]);
        return out;
#endif
    };

    // 1. Ultra-small theta => exact O(N^2) match < 1e-12
    std::vector<Vector3D> const acc_exact = evaluate_bh(1e-6, false);
    RequireAll(acc_exact.size() == local_pts.size(), "Gate 3: wrong output size at theta=1e-6");
    double max_rel_exact = 0.0;
    for (std::size_t i = 0; i < local_pts.size(); ++i)
    {
        double const denom = std::max(1e-12, abs(ref_acc[i]));
        max_rel_exact = std::max(max_rel_exact, abs(acc_exact[i] - ref_acc[i]) / denom);
    }
    max_rel_exact = GlobalMax(max_rel_exact);

    // 2. theta = 0.5 (monopole & quadrupole): directly catches backwards asymmetric rank pruning!
    std::vector<Vector3D> const acc_mono = evaluate_bh(0.5, false);
    std::vector<Vector3D> const acc_quad = evaluate_bh(0.5, true);
    double max_rel_mono = 0.0;
    double max_rel_quad = 0.0;
    for (std::size_t i = 0; i < local_pts.size(); ++i)
    {
        double const denom = std::max(1e-12, abs(ref_acc[i]));
        max_rel_mono = std::max(max_rel_mono, abs(acc_mono[i] - ref_acc[i]) / denom);
        max_rel_quad = std::max(max_rel_quad, abs(acc_quad[i] - ref_acc[i]) / denom);
    }
    max_rel_mono = GlobalMax(max_rel_mono);
    max_rel_quad = GlobalMax(max_rel_quad);

    // 3. Zero-mass particles under FE_INVALID trap (exercises 0/0 combineChildren & updateData guard)
    std::vector<double> const zero_m(local_pts.size(), 0.0);
    {
#ifdef RICH_MPI
        DistributedGravityCalculator zero_calc(local_pts, zero_m, ll, ur, 0.5, true, MPI_COMM_WORLD);
        std::vector<Vector3D> const zero_acc = zero_calc.getAcceleration(local_pts);
#else
        GravityTree<Vector3D> zero_tree(ll, ur, 0.5, true);
        std::vector<MassedPoint<Vector3D>> zpts;
        for (std::size_t i = 0; i < local_pts.size(); ++i)
            zpts.emplace_back(local_pts[i], 0.0);
        zero_tree.build(zpts);
        std::vector<Vector3D> zero_acc(local_pts.size());
        for (std::size_t i = 0; i < local_pts.size(); ++i)
            zero_acc[i] = zero_tree.gravity(local_pts[i]);
#endif
        bool all_zero = true;
        for (Vector3D const& a : zero_acc)
        {
            if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || abs(a) > 1e-15)
                all_zero = false;
        }
        RequireAll(all_zero, "Gate 3: zero-mass BH produced non-zero or non-finite acceleration");
    }

    if (rank == 0)
    {
        std::cout << "  [Gate 3] BH core+halo (np=" << size
                  << ", FPE trap ON): exact_err=" << std::scientific << max_rel_exact
                  << " theta=0.5 mono_err=" << max_rel_mono
                  << " quad_err=" << max_rel_quad << std::defaultfloat << std::endl;
    }

    RequireAll(max_rel_exact < 1e-12, "Gate 3: BH theta=1e-6 vs direct sum error >= 1e-12");
    RequireAll(max_rel_mono < 5e-2, "Gate 3: BH theta=0.5 monopole error too large (backwards pruning?)");
    RequireAll(max_rel_quad < 1.5e-2, "Gate 3: BH theta=0.5 quadrupole error too large (backwards pruning?)");

    // Gate 3b (#36 Critical #3, Moderate #1, Moderate #2):
    //   1) Off-origin domain [100, 120]^3 with zero-mass rank/nodes (no SpatialDsError!)
    //   2) Zero-mass non-clobbering of massive particle at (0,0,0)
    //   3) Negative mass collective rejection (MPI)
    //   4) Reviewer's off-center theta=0.7 root counterexample (getSendList children, MPI)
    //   5) Empty-source rank querying non-empty points collective rejection (MPI)
    {
        // 3b-1: Off-origin [100, 120]^3 with zero-mass nodes & zero-mass rank
        Vector3D const off_ll(100.0, 100.0, 100.0);
        Vector3D const off_ur(120.0, 120.0, 120.0);
        std::vector<DirectBody> off_local;
        if (size == 1 || rank == 0)
        {
            off_local.push_back({Vector3D(102.0, 103.0, 104.0), 3.0, 1});
            off_local.push_back({Vector3D(104.5, 101.5, 106.0), 0.0, 2});
            off_local.push_back({Vector3D(103.0, 105.0, 102.0), 2.0, 3});
        }
        if (size == 1 || rank == 1)
        {
            // Entire rank with zero-mass particles in off-origin domain!
            off_local.push_back({Vector3D(115.0, 114.0, 116.0), 0.0, 4});
            off_local.push_back({Vector3D(117.0, 112.0, 118.0), 0.0, 5});
        }
        if (size == 1 || rank == 2)
        {
            off_local.push_back({Vector3D(110.0, 115.0, 108.0), 4.0, 6});
        }
        std::vector<DirectBody> const off_all = GatherAllBodies(off_local);
        std::vector<Vector3D> const off_ref = DirectNewtonianReference(off_local, off_all);
        std::vector<Vector3D> off_pts(off_local.size());
        std::vector<double> off_m(off_local.size());
        for (std::size_t i = 0; i < off_local.size(); ++i)
        {
            off_pts[i] = off_local[i].pos;
            off_m[i] = off_local[i].mass;
        }
        std::vector<Vector3D> off_acc;
#ifdef RICH_MPI
        {
            DistributedGravityCalculator calc(off_pts, off_m, off_ll, off_ur, 1e-6, true, MPI_COMM_WORLD);
            off_acc = calc.getAcceleration(off_pts);
        }
#else
        {
            GravityTree<Vector3D> tree(off_ll, off_ur, 1e-6, true);
            std::vector<MassedPoint<Vector3D>> mp;
            for (std::size_t i = 0; i < off_pts.size(); ++i)
                mp.emplace_back(off_pts[i], off_m[i]);
            tree.build(mp);
            off_acc.resize(off_pts.size());
            for (std::size_t i = 0; i < off_pts.size(); ++i)
                off_acc[i] = tree.gravity(off_pts[i]);
        }
#endif
        double off_err = 0.0;
        for (std::size_t i = 0; i < off_pts.size(); ++i)
            off_err = std::max(off_err, abs(off_acc[i] - off_ref[i]) / std::max(1e-12, abs(off_ref[i])));
        off_err = GlobalMax(off_err);

        // 3b-2: Massive particle at (0,0,0) must NOT be clobbered by zero-mass summaries
        Vector3D const o_ll(-10.0, -10.0, -10.0);
        Vector3D const o_ur(10.0, 10.0, 10.0);
        std::vector<DirectBody> org_local;
        if (size == 1 || rank == 0)
        {
            // Zero-mass rank 0 (processed first in remoteTree insertion!)
            org_local.push_back({Vector3D(-6.0, -6.0, -6.0), 0.0, 10});
            org_local.push_back({Vector3D(-5.0, -7.0, -5.0), 0.0, 11});
        }
        if (size == 1 || rank == 1)
        {
            org_local.push_back({Vector3D(0.0, 0.0, 0.0), 10.0, 12});
            org_local.push_back({Vector3D(2.0, 0.0, 0.0), 1.0, 13});
        }
        if (size == 1 || rank == 2)
        {
            org_local.push_back({Vector3D(0.0, 3.0, 0.0), 1.0, 14});
        }
        std::vector<DirectBody> const org_all = GatherAllBodies(org_local);
        std::vector<Vector3D> const org_ref = DirectNewtonianReference(org_local, org_all);
        std::vector<Vector3D> org_pts(org_local.size());
        std::vector<double> org_m(org_local.size());
        for (std::size_t i = 0; i < org_local.size(); ++i)
        {
            org_pts[i] = org_local[i].pos;
            org_m[i] = org_local[i].mass;
        }
        std::vector<Vector3D> org_acc;
#ifdef RICH_MPI
        {
            DistributedGravityCalculator calc(org_pts, org_m, o_ll, o_ur, 1e-6, false, MPI_COMM_WORLD);
            org_acc = calc.getAcceleration(org_pts);
        }
#else
        {
            GravityTree<Vector3D> tree(o_ll, o_ur, 1e-6, false);
            std::vector<MassedPoint<Vector3D>> mp;
            for (std::size_t i = 0; i < org_pts.size(); ++i)
                mp.emplace_back(org_pts[i], org_m[i]);
            tree.build(mp);
            org_acc.resize(org_pts.size());
            for (std::size_t i = 0; i < org_pts.size(); ++i)
                org_acc[i] = tree.gravity(org_pts[i]);
        }
#endif
        double org_err = 0.0;
        for (std::size_t i = 0; i < org_pts.size(); ++i)
            org_err = std::max(org_err, abs(org_acc[i] - org_ref[i]) / std::max(1e-12, abs(org_ref[i])));
        org_err = GlobalMax(org_err);

        double root_ce_err = 0.0;
        bool neg_rejected = true;
        bool empty_src_query_rejected = true;
#ifdef RICH_MPI
        if (size >= 2)
        {
            // 3b-3: Collective negative-mass rejection
            neg_rejected = false;
            try
            {
                std::vector<Vector3D> bad_pts;
                std::vector<double> bad_m;
                if (rank == 0)
                {
                    bad_pts.emplace_back(0.0, 0.0, 0.0);
                    bad_m.push_back(-1.0);
                }
                DistributedGravityCalculator bad_calc(bad_pts, bad_m, o_ll, o_ur, 0.5, false, MPI_COMM_WORLD);
                (void)bad_calc;
            }
            catch (UniversalError const&)
            {
                neg_rejected = true;
            }

            // 3b-4 (#36 Moderate #1): Reviewer's off-center theta=0.7 root counterexample
            {
                Vector3D const r_ll(0.0, 0.0, 0.0);
                Vector3D const r_ur(1.1, 1.1, 1.1);
                std::vector<DirectBody> ce_local;
                if (rank == 0)
                {
                    ce_local.push_back({Vector3D(0.01, 0.01, 0.01), 1.0e6, 100});
                    ce_local.push_back({Vector3D(0.990, 0.990, 0.990), 1.0, 101});
                    ce_local.push_back({Vector3D(0.992, 0.991, 0.989), 1.0, 102});
                    ce_local.push_back({Vector3D(0.988, 0.993, 0.991), 1.0, 103});
                    ce_local.push_back({Vector3D(0.991, 0.988, 0.992), 1.0, 104});
                }
                else if (rank == 1)
                {
                    ce_local.push_back({Vector3D(1.012, 1.012, 1.012), 1e-6, 200});
                    ce_local.push_back({Vector3D(1.018, 1.015, 1.016), 1e-6, 201});
                }
                std::vector<DirectBody> const ce_all = GatherAllBodies(ce_local);
                std::vector<Vector3D> const ce_ref = DirectNewtonianReference(ce_local, ce_all);
                std::vector<Vector3D> ce_pts(ce_local.size());
                std::vector<double> ce_m(ce_local.size());
                for (std::size_t i = 0; i < ce_local.size(); ++i)
                {
                    ce_pts[i] = ce_local[i].pos;
                    ce_m[i] = ce_local[i].mass;
                }
                DistributedGravityCalculator ce_calc(ce_pts, ce_m, r_ll, r_ur, 0.7, false, MPI_COMM_WORLD);
                std::vector<Vector3D> const ce_acc = ce_calc.getAcceleration(ce_pts);
                for (std::size_t i = 0; i < ce_pts.size(); ++i)
                    root_ce_err = std::max(root_ce_err, abs(ce_acc[i] - ce_ref[i]) / std::max(1e-12, abs(ce_ref[i])));
                root_ce_err = GlobalMax(root_ce_err);
            }

            // 3b-5 (#36 Moderate #2): Empty-source rank querying non-empty points must collectively throw
            empty_src_query_rejected = false;
            try
            {
                std::vector<Vector3D> src_pts;
                std::vector<double> src_m;
                std::vector<Vector3D> q_pts;
                if (rank == 0)
                {
                    src_pts.emplace_back(1.0, 0.0, 0.0);
                    src_m.push_back(2.0);
                    q_pts = src_pts;
                }
                else if (rank == 1)
                {
                    // No sources on rank 1, but non-empty query!
                    q_pts.emplace_back(-1.0, 0.0, 0.0);
                }
                DistributedGravityCalculator calc(src_pts, src_m, o_ll, o_ur, 0.5, false, MPI_COMM_WORLD);
                std::vector<Vector3D> const res = calc.getAcceleration(q_pts);
                (void)res;
            }
            catch (UniversalError const&)
            {
                empty_src_query_rejected = true;
            }
        }
#endif
        if (rank == 0)
        {
            std::cout << "  [Gate 3b] BH #36 checks: off_origin_err=" << std::scientific << off_err
                      << " origin_nonclobber_err=" << org_err
                      << " root_theta0.7_err=" << root_ce_err
                      << " neg_rej=" << neg_rejected
                      << " empty_q_rej=" << empty_src_query_rejected << std::defaultfloat << std::endl;
        }
        RequireAll(off_err < 1e-12, "Gate 3b: off-origin zero-mass BH error >= 1e-12");
        RequireAll(org_err < 1e-12, "Gate 3b: (0,0,0) zero-mass clobbered massive particle");
        RequireAll(neg_rejected, "Gate 3b: negative mass was not collectively rejected");
        RequireAll(root_ce_err < 5e-2, "Gate 3b: off-center theta=0.7 getSendList root counterexample failed");
        RequireAll(empty_src_query_rejected, "Gate 3b: empty-source non-empty-query was not collectively rejected");
    }
}

// ============================================================================
// GATE 4: Radial MonopoleSelfGravity3D & QuadrupoleGravity3D
// ============================================================================
void TestGate4_RadialSolvers()
{
    // 4a. MonopoleSelfGravity3D: M==0, r==Rmax boundary cell, analytic uniform sphere
    {
        Vector3D const ll(-2.0, -2.0, -2.0);
        Vector3D const ur(2.0, 2.0, 2.0);
        std::vector<Vector3D> pts = MakeRegularGrid(ll, ur, 16, 16, 16);
        // Add corner point right next to box corner to exercise r == Rmax clamping!
        pts.push_back(Vector3D(1.9999999, 1.9999999, 1.9999999));
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, pts);

        std::size_t const N = tess.GetPointNo();
        std::vector<Conserved3D> empty_fluxes;
        MonopoleSelfGravity3D mono(128, 1e-4);

        // M == 0 check under FPE trap
        std::vector<ComputationalCell3D> zero_cells(N);
        std::vector<Vector3D> zacc;
        {
            ScopedFpeTrap fpe_trap;
            mono(tess, zero_cells, empty_fluxes, 0.0, zacc);
        }
        bool z_ok = (zacc.size() == N);
        for (std::size_t i = 0; i < N && z_ok; ++i)
            if (abs(zacc[i]) != 0.0)
                z_ok = false;
        RequireAll(z_ok, "Gate 4a: MonopoleSelfGravity3D M==0 failed");

        // Analytic uniform sphere: rho = 1.0 for r < R_sphere = 1.2, 0 outside
        double const R_sphere = 1.2;
        double const rho0 = 1.0;
        std::vector<ComputationalCell3D> cells(N);
        double local_m = 0.0;
        for (std::size_t i = 0; i < N; ++i)
        {
            double const r = abs(tess.GetCellCM(i));
            cells[i].density = (r < R_sphere) ? rho0 : 0.0;
            cells[i].ID = i;
            local_m += cells[i].density * tess.GetVolume(i);
        }
        double const M_tot = GlobalSum(local_m);

        std::vector<Vector3D> acc;
        {
            ScopedFpeTrap fpe_trap;
            mono(tess, cells, empty_fluxes, 0.0, acc);
        }
        RequireAll(acc.size() == N, "Gate 4a: Monopole output size mismatch");

        double max_ext_g_err = 0.0;
        double max_int_g_err = 0.0;
        bool all_finite = true;
        for (std::size_t i = 0; i < N; ++i)
        {
            Vector3D const pos = tess.GetCellCM(i);
            double const r = abs(pos);
            if (!std::isfinite(acc[i].x) || !std::isfinite(acc[i].y) || !std::isfinite(acc[i].z))
                all_finite = false;
            if (r > 1.5)
            {
                Vector3D const g_an = pos * (-M_tot / (r * r * r));
                max_ext_g_err = std::max(max_ext_g_err, abs(acc[i] - g_an) / abs(g_an));
            }
            else if (r > 0.75 && r < 1.05)
            {
                Vector3D const g_an = pos * (-(4.0 / 3.0) * kPi * rho0);
                max_int_g_err = std::max(max_int_g_err, abs(acc[i] - g_an) / abs(g_an));
            }
        }
        RequireAll(all_finite, "Gate 4a: Monopole produced non-finite acceleration");
        max_ext_g_err = GlobalMax(max_ext_g_err);
        max_int_g_err = GlobalMax(max_int_g_err);

        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 4a] MonopoleSelfGravity3D: ext_g=" << std::scientific << max_ext_g_err
                      << " int_g=" << max_int_g_err << std::defaultfloat << std::endl;
        }
        RequireAll(max_ext_g_err < 1e-12, "Gate 4a: Monopole exterior g(r) error too large");
        RequireAll(max_int_g_err < 0.10, "Gate 4a: Monopole interior g(r) error too large");
    }

    // 4b. QuadrupoleGravity3D: M==0, r==0, off-center CMtot, and analytic l=0+2 quadrupole field
    {
        // Shift box asymmetrically around center C = (0.5, -0.5, 0.25) so CMtot != (0,0,0)
        // AND local CM != CMtot across MPI ranks, while cell center still lands strictly on C (r == 0)!
        Vector3D const C(0.5, -0.5, 0.25);
        Vector3D const ll(C.x - 4.0, C.y - 4.0, C.z - 4.0);
        Vector3D const ur(C.x + 4.0, C.y + 4.0, C.z + 4.0);
        std::vector<Vector3D> pts = MakeRegularGrid(ll, ur, 5, 5, 5);
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, pts);

        std::size_t const N = tess.GetPointNo();
        std::vector<Conserved3D> empty_fluxes;
        QuadrupoleGravity3D quad(64, 1e-4, /*output=*/true);

        // M == 0 check under FPE trap
        std::vector<ComputationalCell3D> zero_cells(N);
        std::vector<Vector3D> zacc;
        {
            ScopedFpeTrap fpe_trap;
            quad(tess, zero_cells, empty_fluxes, 0.0, zacc);
        }
        bool z_ok = (zacc.size() == N);
        for (std::size_t i = 0; i < N && z_ok; ++i)
            if (!std::isfinite(zacc[i].x) || !std::isfinite(zacc[i].y) || !std::isfinite(zacc[i].z) || abs(zacc[i]) != 0.0)
                z_ok = false;
        RequireAll(z_ok, "Gate 4b: QuadrupoleGravity3D M==0 failed");

        // Equal masses at C + (0, 0, +-a) with a = 1.6, evaluated at C (r==0), C + (0,0,R), C + (R,0,0) with R = 3.2
        double const a = 1.6;
        double const R = 3.2;
        std::vector<ComputationalCell3D> cells(N);
        double local_m = 0.0;
        for (std::size_t i = 0; i < N; ++i)
        {
            Vector3D const rel = tess.GetCellCM(i) - C;
            bool const is_pole =
                (std::abs(rel.x) < 1e-6 && std::abs(rel.y) < 1e-6 && std::abs(std::abs(rel.z) - a) < 1e-6);
            cells[i].density = is_pole ? 1.0 : 0.0;
            cells[i].ID = i;
            local_m += cells[i].density * tess.GetVolume(i);
        }
        double const M_tot = GlobalSum(local_m);

        std::vector<Vector3D> acc;
        {
            ScopedFpeTrap fpe_trap;
            quad(tess, cells, empty_fluxes, 0.0, acc);
        }
        RequireAll(acc.size() == N, "Gate 4b: Quadrupole output size mismatch");

        double const gz_analytic = -(M_tot / (R * R)) * (1.0 + 3.0 * (a * a) / (R * R));
        double const gx_analytic = -(M_tot / (R * R)) * (1.0 - 1.5 * (a * a) / (R * R));

        double max_pole_err = 0.0;
        double max_eq_err = 0.0;
        double origin_acc_mag = 0.0;
        bool quad_all_finite = true;
        std::size_t local_found_origin = 0, local_found_z = 0, local_found_x = 0;
        for (std::size_t i = 0; i < N; ++i)
        {
            Vector3D const rel = tess.GetCellCM(i) - C;
            if (!std::isfinite(acc[i].x) || !std::isfinite(acc[i].y) || !std::isfinite(acc[i].z))
                quad_all_finite = false;
            if (abs(rel) < 1e-6)
            {
                local_found_origin = 1;
                origin_acc_mag = std::max(origin_acc_mag, abs(acc[i]));
            }
            if (std::abs(rel.x) < 1e-6 && std::abs(rel.y) < 1e-6 && std::abs(rel.z - R) < 1e-6)
            {
                local_found_z = 1;
                max_pole_err = std::max(max_pole_err, std::abs(acc[i].z - gz_analytic) / std::abs(gz_analytic));
            }
            if (std::abs(rel.x - R) < 1e-6 && std::abs(rel.y) < 1e-6 && std::abs(rel.z) < 1e-6)
            {
                local_found_x = 1;
                max_eq_err = std::max(max_eq_err, std::abs(acc[i].x - gx_analytic) / std::abs(gx_analytic));
            }
        }
        RequireAll(quad_all_finite, "Gate 4b: QuadrupoleGravity3D produced non-finite acceleration");
        max_pole_err = GlobalMax(max_pole_err);
        max_eq_err = GlobalMax(max_eq_err);
        origin_acc_mag = GlobalMax(origin_acc_mag);

        RequireAll(GlobalSumSize(local_found_origin) >= 1, "Gate 4b: r==0 origin cell missing");
        RequireAll(GlobalSumSize(local_found_z) >= 1, "Gate 4b: z-axis test cell missing");
        RequireAll(GlobalSumSize(local_found_x) >= 1, "Gate 4b: x-axis test cell missing");

        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 4b] QuadrupoleGravity3D (r==0, off-center CMtot, Y20): origin|g|="
                      << std::scientific << origin_acc_mag
                      << " z_pole_err=" << max_pole_err
                      << " x_eq_err=" << max_eq_err << std::defaultfloat << std::endl;
        }
        RequireAll(origin_acc_mag < 1e-10, "Gate 4b: Quadrupole origin acceleration should vanish by symmetry");
        RequireAll(max_pole_err < 0.08, "Gate 4b: Quadrupole axial (0,0,R) error too large");
        RequireAll(max_eq_err < 0.08, "Gate 4b: Quadrupole equatorial (R,0,0) error too large");
    }

    // 4c (#36 Moderate #5 & #6):
    //   - MonopoleSelfGravity3D at smoothlength=0 with r ~ 1e-15 & subnormal r = 1e-120 (no 1/r blowup or FPE!)
    //   - QuadrupoleGravity3D with res=0, smoothlength=-1.0, and 10x box growth on same instance
    {
        // Monopole h=0 near-origin & subnormal check
        Vector3D const ll(-2.0, -2.0, -2.0);
        Vector3D const ur(2.0, 2.0, 2.0);
        std::vector<Vector3D> pts = MakeRegularGrid(ll, ur, 5, 5, 5);
        // Perturb exact center point to r = 1e-120 (subnormal r^3 == 0) in symmetric grid
        for (Vector3D& p : pts)
        {
            if (abs(p) < 1e-9)
                p = Vector3D(1e-120, 0.0, 0.0);
        }
        Voronoi3D tess(ll, ur);
        BuildTessellation(tess, pts);
        std::size_t const N = tess.GetPointNo();
        std::vector<ComputationalCell3D> cells(N);
        for (std::size_t i = 0; i < N; ++i)
        {
            cells[i].density = 1.0;
            cells[i].ID = i;
        }
        std::vector<Conserved3D> empty_fluxes;
        MonopoleSelfGravity3D mono_h0(64, 0.0);
        std::vector<Vector3D> acc_h0;
        {
            ScopedFpeTrap fpe_trap;
            mono_h0(tess, cells, empty_fluxes, 0.0, acc_h0);
        }
        bool mono_h0_finite = (acc_h0.size() == N);
        double center_g = 0.0;
        for (std::size_t i = 0; i < N; ++i)
        {
            if (!std::isfinite(acc_h0[i].x) || !std::isfinite(acc_h0[i].y) || !std::isfinite(acc_h0[i].z))
                mono_h0_finite = false;
            if (abs(tess.GetCellCM(i)) < 1e-6)
                center_g = std::max(center_g, abs(acc_h0[i]));
        }
        center_g = GlobalMax(center_g);
        RequireAll(mono_h0_finite, "Gate 4c: Monopole h=0 produced non-finite acceleration near origin");
        RequireAll(center_g < 1e-8, "Gate 4c: Monopole h=0 had near-origin 1/r blowup");

        // Quadrupole res=0, smoothlength=-1.0, and 10x box growth on the SAME solver instance
        QuadrupoleGravity3D q_grow(/*resolution=*/0, /*smoothlength=*/-1.0, /*output=*/false);
        {
            Vector3D const s_ll(-1.0, -1.0, -1.0);
            Vector3D const s_ur(1.0, 1.0, 1.0);
            Voronoi3D s_tess(s_ll, s_ur);
            BuildTessellation(s_tess, MakeRegularGrid(s_ll, s_ur, 5, 5, 5));
            std::size_t const Ns = s_tess.GetPointNo();
            std::vector<ComputationalCell3D> scells(Ns);
            for (std::size_t i = 0; i < Ns; ++i)
                scells[i].density = (abs(s_tess.GetCellCM(i)) < 0.3) ? 1.0 : 0.0;
            std::vector<Vector3D> sacc;
            {
                ScopedFpeTrap fpe_trap;
                q_grow(s_tess, scells, empty_fluxes, 0.0, sacc);
            }
            bool ok = (sacc.size() == Ns);
            for (Vector3D const& a : sacc)
                if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z))
                    ok = false;
            RequireAll(ok, "Gate 4c: Quadrupole res=0/h<0 small box failed");
        }
        double grow_ext_err = 0.0;
        {
            Vector3D const b_ll(-10.0, -10.0, -10.0);
            Vector3D const b_ur(10.0, 10.0, 10.0);
            Voronoi3D b_tess(b_ll, b_ur);
            BuildTessellation(b_tess, MakeRegularGrid(b_ll, b_ur, 5, 5, 5));
            std::size_t const Nb = b_tess.GetPointNo();
            std::vector<ComputationalCell3D> bcells(Nb);
            double local_m = 0.0;
            for (std::size_t i = 0; i < Nb; ++i)
            {
                bcells[i].density = (abs(b_tess.GetCellCM(i)) < 1.0) ? 1.0 : 0.0;
                local_m += bcells[i].density * b_tess.GetVolume(i);
            }
            double const M_tot = GlobalSum(local_m);
            std::vector<Vector3D> bacc;
            {
                ScopedFpeTrap fpe_trap;
                q_grow(b_tess, bcells, empty_fluxes, 0.0, bacc);
            }
            bool ok = (bacc.size() == Nb);
            for (std::size_t i = 0; i < Nb; ++i)
            {
                if (!std::isfinite(bacc[i].x) || !std::isfinite(bacc[i].y) || !std::isfinite(bacc[i].z))
                    ok = false;
                Vector3D const pos = b_tess.GetCellCM(i);
                double const r = abs(pos);
                if (r > 7.5)
                {
                    Vector3D const g_an = pos * (-M_tot / (r * r * r));
                    grow_ext_err = std::max(grow_ext_err, abs(bacc[i] - g_an) / abs(g_an));
                }
            }
            RequireAll(ok, "Gate 4c: Quadrupole 10x box growth produced non-finite acceleration");
            grow_ext_err = GlobalMax(grow_ext_err);
        }
        if (MpiRank() == 0)
        {
            std::cout << "  [Gate 4c] Radial #36 checks: mono_h0_center|g|=" << std::scientific << center_g
                      << " quad_10x_grow_ext_err=" << grow_ext_err << std::defaultfloat << std::endl;
        }
        RequireAll(grow_ext_err < 1e-6, "Gate 4c: Quadrupole 10x box growth exterior error >= 1e-6");
    }
}

// ============================================================================
// GATE 5: BoundingBox::intersects / furthestPoint and OctTree::removeLeaf
// ============================================================================
void TestGate5_SpatialDs()
{
    // 5a. BoundingBox::intersects
    {
        BoundingBox<Vector3D> const slab_x(Vector3D(0.0, 4.0, 4.0), Vector3D(10.0, 6.0, 6.0));
        BoundingBox<Vector3D> const slab_y(Vector3D(4.0, 0.0, 4.0), Vector3D(6.0, 10.0, 6.0));
        RequireAll(slab_x.intersects(slab_y), "Gate 5a: cross-slab intersects() must be true");
        RequireAll(slab_y.intersects(slab_x), "Gate 5a: intersects() must be symmetric");

        BoundingBox<Vector3D> const a(Vector3D(0.0, 0.0, 0.0), Vector3D(1.0, 1.0, 1.0));
        BoundingBox<Vector3D> const touch(Vector3D(1.0, 0.0, 0.0), Vector3D(2.0, 1.0, 1.0));
        RequireAll(a.intersects(touch), "Gate 5a: touching boxes must intersect");

        BoundingBox<Vector3D> const disj_x(Vector3D(1.5, 0.0, 0.0), Vector3D(2.5, 1.0, 1.0));
        BoundingBox<Vector3D> const disj_y(Vector3D(0.0, 1.5, 0.0), Vector3D(1.0, 2.5, 1.0));
        BoundingBox<Vector3D> const disj_z(Vector3D(0.0, 0.0, 1.5), Vector3D(1.0, 1.0, 2.5));
        RequireAll(!a.intersects(disj_x) && !disj_x.intersects(a), "Gate 5a: x-disjoint must not intersect");
        RequireAll(!a.intersects(disj_y) && !disj_y.intersects(a), "Gate 5a: y-disjoint must not intersect");
        RequireAll(!a.intersects(disj_z) && !disj_z.intersects(a), "Gate 5a: z-disjoint must not intersect");

        BoundingBox<Vector3D> const inner(Vector3D(0.2, 0.2, 0.2), Vector3D(0.8, 0.8, 0.8));
        RequireAll(a.intersects(inner) && inner.intersects(a), "Gate 5a: nested boxes must intersect");
    }

    // 5b. BoundingBox::furthestPoint
    {
        BoundingBox<Vector3D> const box(Vector3D(0.0, -1.0, 1.0), Vector3D(2.0, 3.0, 5.0));
        std::array<Vector3D, 8> corners;
        std::size_t idx = 0;
        for (int ix = 0; ix < 2; ++ix)
            for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 2; ++iz)
                    corners[idx++] = Vector3D(
                        ix == 0 ? 0.0 : 2.0,
                        iy == 0 ? -1.0 : 3.0,
                        iz == 0 ? 1.0 : 5.0);

        std::vector<Vector3D> const queries = {
            Vector3D(0.2, -0.5, 1.5),
            Vector3D(1.8, 2.5, 4.5),
            Vector3D(-5.0, 10.0, 0.0),
            Vector3D(0.0, -1.0, 1.0),
            Vector3D(1.1, 0.9, 3.1)
        };
        for (Vector3D const& q : queries)
        {
            Vector3D const fp = box.furthestPoint(q);
            double const d_fp = abs(fp - q);
            double d_max = 0.0;
            for (Vector3D const& c : corners)
                d_max = std::max(d_max, abs(c - q));
            RequireAll(std::abs(d_fp - d_max) < 1e-12,
                       "Gate 5b: BoundingBox::furthestPoint did not return maximum-distance corner");
        }
    }

    // 5c. OctTree::removeLeaf
    {
        OctTree<Vector3D> tree(Vector3D(-10.0, -10.0, -10.0), Vector3D(10.0, 10.0, 10.0));
        std::vector<Vector3D> pts;
        for (int i = 0; i < 23; ++i)
        {
            double const x = -8.0 + 16.0 * static_cast<double>((i * 7) % 23) / 22.0;
            double const y = -7.5 + 15.0 * static_cast<double>((i * 11) % 23) / 22.0;
            double const z = -7.0 + 14.0 * static_cast<double>((i * 13) % 23) / 22.0;
            pts.emplace_back(x, y, z);
            RequireAll(tree.insert(pts.back()), "Gate 5c: OctTree::insert failed");
        }
        RequireAll(tree.getSize() == pts.size(), "Gate 5c: OctTree size mismatch after insert");

        for (std::size_t rem = 0; rem < pts.size(); ++rem)
        {
            RequireAll(tree.remove(pts[rem]), "Gate 5c: OctTree::remove failed");
            RequireAll(tree.getSize() == pts.size() - rem - 1, "Gate 5c: OctTree size mismatch after remove");
            RequireAll(!tree.find(pts[rem]), "Gate 5c: removed point still found");
            for (std::size_t keep = rem + 1; keep < pts.size(); ++keep)
            {
                RequireAll(tree.find(pts[keep]),
                           "Gate 5c: surviving point lost during OctTree::removeLeaf");
            }
        }
        RequireAll(tree.getSize() == 0, "Gate 5c: OctTree not empty after removing all points");
    }

    if (MpiRank() == 0)
        std::cout << "  [Gate 5] BoundingBox::intersects/furthestPoint & OctTree::removeLeaf PASS" << std::endl;
}

} // namespace

int main(int argc, char** argv)
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#else
    (void)argc;
    (void)argv;
#endif

    int exit_code = 0;
    try
    {
        if (MpiRank() == 0)
            std::cout << "=== gravity_phase01_verify (np=" << MpiSize() << ") ===" << std::endl;

        TestGate1_FreeFall();
        TestGate2_HydrostaticAndDensityFloor();
        TestGate3_MpiBarnesHutCoreHalo();
        TestGate4_RadialSolvers();
        TestGate5_SpatialDs();

        if (MpiRank() == 0)
            std::cout << "=== ALL 5 PHASE 0 BUG-FIX GATES PASSED ===" << std::endl;
    }
    catch (UniversalError const& err)
    {
        std::cerr << "[Rank " << MpiRank() << "] UniversalError: " << err.getErrorMessage() << std::endl;
        exit_code = 1;
    }
    catch (std::exception const& ex)
    {
        std::cerr << "[Rank " << MpiRank() << "] Exception: " << ex.what() << std::endl;
        exit_code = 1;
    }

#ifdef RICH_MPI
    int global_exit = 0;
    MPI_Allreduce(&exit_code, &global_exit, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return global_exit;
#else
    return exit_code;
#endif
}
