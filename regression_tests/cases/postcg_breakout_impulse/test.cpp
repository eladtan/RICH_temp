#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

void Require(bool const condition, std::string const& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

double GlobalMax(double local_value)
{
#ifdef RICH_MPI
    double global_value = local_value;
    MPI_Allreduce(&local_value, &global_value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global_value;
#else
    return local_value;
#endif
}

double GlobalSum(double local_value)
{
#ifdef RICH_MPI
    double global_value = local_value;
    MPI_Allreduce(&local_value, &global_value, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global_value;
#else
    return local_value;
#endif
}

double ExactLevermorePomraningCodeLambda(double const grad_mag,
                                         double const D,
                                         double const E)
{
    double const R = std::max(
        3.0 * grad_mag * D / (E * CG::speed_of_light + 1e-200),
        1e-200);
    if (R < 1e-2)
        return 1.0 - R * R / 15.0 + 2.0 * R * R * R * R / 315.0;
    return 3.0 * (1.0 / std::tanh(R) - 1.0 / R) / R;
}

// Optically thin CSM opacity with constant Rosseland transport opacity and
// optional override of CalcFluxForceMultiplier.
class BreakoutThinCsmOpacity : public OpacityCalculator
{
public:
    BreakoutThinCsmOpacity(std::vector<double> const& group_centers,
                           std::vector<double> const& group_boundaries,
                           double const kappa_rosseland_cgs,
                           double const sigma_absorption_cgs)
        : kappa_rosseland_(kappa_rosseland_cgs),
          sigma_absorption_(sigma_absorption_cgs)
    {
        energy_groups_center = group_centers;
        energy_groups_boundary = group_boundaries;
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell,
                                    double /*energy*/) const override
    {
        double const sigma_R = std::max(cell.density * kappa_rosseland_, 1e-300);
        return CG::speed_of_light / (3.0 * sigma_R);
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell,
                                 double energy) const override
    {
        return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& /*cell*/,
                                              double /*energy*/,
                                              double /*temperature*/) const override
    {
        return sigma_absorption_;
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell,
                                 double energy) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& /*cell*/,
                                              double /*energy*/,
                                              double /*temperature*/) const override
    {
        return 0.0;
    }

private:
    double kappa_rosseland_;
    double sigma_absorption_;
};

class LineForceScaledOpacity final : public BreakoutThinCsmOpacity
{
public:
    LineForceScaledOpacity(std::vector<double> const& group_centers,
                           std::vector<double> const& group_boundaries,
                           double const kappa_rosseland_cgs,
                           double const sigma_absorption_cgs,
                           std::vector<double> group_multipliers)
        : BreakoutThinCsmOpacity(group_centers,
                                 group_boundaries,
                                 kappa_rosseland_cgs,
                                 sigma_absorption_cgs),
          group_multipliers_(std::move(group_multipliers))
    {}

    double CalcFluxForceMultiplier(ComputationalCell3D const& /*cell*/,
                                   double const energy) const override
    {
        std::size_t const g = findGroup(energy);
        return (g < group_multipliers_.size()) ? group_multipliers_[g] : 1.0;
    }

private:
    std::vector<double> group_multipliers_;
};

// Left-x hot UV shock-breakout flash boundary, right-x open vacuum, y/z closed.
class BreakoutFlashBoundary final : public MultigroupDiffusionBoundaryCalculator
{
public:
    BreakoutFlashBoundary(double const flash_temperature,
                          std::vector<double> const& group_centers,
                          std::vector<double> const& group_boundaries)
        : MultigroupDiffusionBoundaryCalculator(group_centers, group_boundaries),
          left_flash_(flash_temperature, group_centers, group_boundaries)
    {}

    void setBoundaryValuesGroup(std::size_t const group,
                                Tessellation3D const& tess,
                                std::size_t const index,
                                std::size_t const outside_point,
                                double const dt,
                                std::vector<ComputationalCell3D> const& cells,
                                double const Area,
                                double& A,
                                double& b,
                                std::size_t const face_index) const override
    {
        int const x_side = ClassifyXBoundary(tess, index, outside_point);
        if (x_side < 0)
            left_flash_.setBoundaryValuesGroup(group, tess, index, outside_point, dt, cells, Area, A, b, face_index);
        else if (x_side > 0)
            right_open_.setBoundaryValuesGroup(group, tess, index, outside_point, dt, cells, Area, A, b, face_index);
        else
            yz_closed_.setBoundaryValuesGroup(group, tess, index, outside_point, dt, cells, Area, A, b, face_index);
    }

    void getOutsideValuesGroup(std::size_t const group,
                               Tessellation3D const& tess,
                               std::size_t const index,
                               std::size_t const outside_point,
                               std::vector<ComputationalCell3D> const& cells,
                               double const Eg_i,
                               double& Eg_outside,
                               Vector3D& v_outside) const override
    {
        int const x_side = ClassifyXBoundary(tess, index, outside_point);
        if (x_side < 0)
            left_flash_.getOutsideValuesGroup(group, tess, index, outside_point, cells, Eg_i, Eg_outside, v_outside);
        else if (x_side > 0)
            right_open_.getOutsideValuesGroup(group, tess, index, outside_point, cells, Eg_i, Eg_outside, v_outside);
        else
            yz_closed_.getOutsideValuesGroup(group, tess, index, outside_point, cells, Eg_i, Eg_outside, v_outside);
    }

private:
    static int ClassifyXBoundary(Tessellation3D const& tess,
                                 std::size_t const index,
                                 std::size_t const outside_point)
    {
        double const R = tess.GetWidth(index);
        double const dx = tess.GetMeshPoint(index).x - tess.GetMeshPoint(outside_point).x;
        if (dx > R * 1e-4)
            return -1; // left x boundary
        if (dx < -R * 1e-4)
            return +1; // right x boundary
        return 0;      // y/z side walls
    }

    MultigroupDiffusionSideBoundary left_flash_;
    MultigroupDiffusionOpenBoundary right_open_;
    MultigroupDiffusionClosedBoundary yz_closed_;
};

struct StepOutcome
{
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    std::vector<double> new_Eg;
    std::vector<ComputationalCell3D> cells_cgs;
    CG::mat matrix_A;
    CG::size_t_mat matrix_idx;
    std::vector<double> rhs_b;
    std::vector<double> init_x0;
    int iters = 0;
};

void BuildEnergyGroups(std::vector<double>& centers,
                       std::vector<double>& boundaries)
{
    std::size_t const G = ENERGY_GROUPS_NUM;
    centers.resize(G);
    boundaries.resize(G + 1);
    double constexpr eV_to_erg = 1.602176634e-12;
    if (G == 4) {
        // IR/optical, NUV/Balmer, Lyman-HeI UV, HeII EUV (eV)
        std::array<double, 5> const edges_eV = {{0.1, 4.0, 13.6, 54.4, 200.0}};
        for (std::size_t g = 0; g <= G; ++g)
            boundaries[g] = edges_eV[g] * eV_to_erg;
    } else {
        double const E_min = 0.1 * eV_to_erg;
        double const E_max = 200.0 * eV_to_erg;
        double const ratio = std::pow(E_max / E_min, 1.0 / static_cast<double>(G));
        boundaries[0] = E_min;
        for (std::size_t g = 0; g < G; ++g)
            boundaries[g + 1] = boundaries[g] * ratio;
    }
    for (std::size_t g = 0; g < G; ++g)
        centers[g] = std::sqrt(boundaries[g] * boundaries[g + 1]);
}

void BuildColdCsmState(Tessellation3D const& tess,
                       IdealGas const& eos,
                       double const dx_code,
                       double const rho_code,
                       double const T_cold,
                       double const Eg_vol_cgs_floor,
                       double const length_scale,
                       double const time_scale,
                       double const mass_scale,
                       std::vector<ComputationalCell3D>& cells,
                       std::vector<Conserved3D>& extensives)
{
    std::size_t const N = tess.GetPointNo();
    cells.assign(N, ComputationalCell3D());
    extensives.assign(N, Conserved3D());
    double const rho_cgs = rho_code * mass_scale / (length_scale * length_scale * length_scale);
    double const spec_energy_to_code = (time_scale * time_scale) / (length_scale * length_scale);
    double const Eg_spec_code = (Eg_vol_cgs_floor / rho_cgs) * spec_energy_to_code;

    for (std::size_t i = 0; i < N; ++i) {
        ComputationalCell3D& c = cells[i];
        c.ID = static_cast<std::size_t>(std::llround(tess.GetMeshPoint(i).x / dx_code - 0.5));
        c.density = rho_code;
        c.temperature = T_cold;
        c.velocity = Vector3D(0.0, 0.0, 0.0);
        c.internal_energy = eos.dT2e(c.density, c.temperature, c.tracers, ComputationalCell3D::tracerNames);
        c.pressure = eos.de2p(c.density, c.internal_energy, c.tracers, ComputationalCell3D::tracerNames);
        double erad_sum = 0.0;
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            c.Eg[g] = Eg_spec_code;
            erad_sum += Eg_spec_code;
        }
        c.Erad = erad_sum;
        PrimitiveToConserved(c, tess.GetVolume(i), extensives[i]);
    }
}

StepOutcome RunSingleRadiationStep(Voronoi3D const& tess,
                                   IdealGas const& eos,
                                   std::vector<double> const& group_centers,
                                   std::vector<double> const& group_boundaries,
                                   OpacityCalculator const& opacity,
                                   MultigroupDiffusionBoundaryCalculator const& boundary,
                                   std::vector<ComputationalCell3D> const& initial_cells,
                                   std::vector<Conserved3D> const& initial_extensives,
                                   double const dt,
                                   bool const flux_limiter,
                                   bool const use_prestep_limiter,
                                   double const length_scale = 1.0,
                                   double const time_scale = 1.0,
                                   double const mass_scale = 1.0,
                                   bool const capture_matrix = false)
{
    StepOutcome out;
    out.cells = initial_cells;
    out.extensives = initial_extensives;

    MultigroupDiffusion driver(
        group_centers,
        group_boundaries,
        opacity,
        boundary,
        eos,
        std::vector<std::string>(),
        flux_limiter,
        /*hydro_on=*/true,
        /*compton_on=*/false,
        /*doppler_on=*/false,
        /*minimum_temperature=*/-1.0,
        /*protections_on=*/false,
        /*cooling_time_limiter_on=*/false);
    driver.length_scale_ = length_scale;
    driver.time_scale_ = time_scale;
    driver.mass_scale_ = mass_scale;
    if (use_prestep_limiter)
        driver.setUsePreStepMomentumLimiter(true);

    Require(driver.getUsePreStepMomentumLimiter() == use_prestep_limiter,
            "use_prestep_momentum_limiter_ toggle did not match expected state");

    Require(driver.prestep(tess, out.cells), "MultigroupDiffusion::prestep failed");
    bool const ok = driver.step(1e-11, out.iters, tess, out.cells, out.extensives, dt, 0.0);
    Require(ok, std::string("MultigroupDiffusion::step failed: ") + driver.getLastStepFailureReason());

    out.new_Eg = driver.new_Eg;
    out.cells_cgs = driver.cells_cgs;
    if (capture_matrix)
        driver.BuildMatrix(tess, out.matrix_A, out.matrix_idx, initial_cells, dt, out.rhs_b, out.init_x0, 0.0);

    Require(driver.poststep(), "MultigroupDiffusion::poststep failed");
    return out;
}

void ComputeAnalyticPostStepDiagnostics(Voronoi3D const& tess,
                                        MultigroupDiffusionBoundaryCalculator const& boundary,
                                        OpacityCalculator const& opacity,
                                        std::vector<double> const& group_centers,
                                        StepOutcome const& run,
                                        double const dt,
                                        bool const flux_limiter,
                                        double const length_scale,
                                        double const time_scale,
                                        double const mass_scale,
                                        double& max_analytic_rel_err,
                                        double& max_flux_over_cE,
                                        double& max_force_over_fs_bound,
                                        double& max_R_new,
                                        double& total_dPx_cgs)
{
    std::size_t const N = tess.GetPointNo();
    double const dt_cgs = dt * time_scale;
    double const mom_to_cgs = mass_scale * length_scale / time_scale;
    double const eg_floor = std::numeric_limits<double>::min() * 1e100;

    std::vector<std::size_t> neighbors;
    face_vec faces;
    max_analytic_rel_err = 0.0;
    max_flux_over_cE = 0.0;
    max_force_over_fs_bound = 0.0;
    max_R_new = 0.0;
    total_dPx_cgs = 0.0;

    for (std::size_t i = 0; i < N; ++i) {
        double const volume = tess.GetVolume(i) * length_scale * length_scale * length_scale;
        Vector3D const r_i = tess.GetMeshPoint(i);
        tess.GetNeighbors(i, neighbors);
        faces = tess.GetCellFaces(i);

        Vector3D dP_analytic_cgs(0.0, 0.0, 0.0);
        double fs_force_bound_cgs = 0.0;

        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            Vector3D gradEg_new(0.0, 0.0, 0.0);
            double const Eg_i_new = std::max(run.new_Eg[i * ENERGY_GROUPS_NUM + g], eg_floor);

            for (std::size_t j = 0; j < neighbors.size(); ++j) {
                std::size_t const nb = neighbors[j];
                Vector3D const r_ij = normalize(r_i - tess.GetMeshPoint(nb));
                double const A_ij = tess.GetArea(faces[j]) * length_scale * length_scale;
                if (!tess.IsPointOutsideBox(nb)) {
                    double const Eg_nb_new = std::max(run.new_Eg[nb * ENERGY_GROUPS_NUM + g], eg_floor);
                    gradEg_new += A_ij * 0.5 * (Eg_i_new + Eg_nb_new) * r_ij;
                } else {
                    double Eg_out = 0.0;
                    Vector3D dummy_v(0.0, 0.0, 0.0);
                    boundary.getOutsideValuesGroup(g, tess, i, nb, run.cells_cgs, Eg_i_new, Eg_out, dummy_v);
                    gradEg_new += A_ij * 0.5 * (Eg_i_new + Eg_out) * r_ij;
                }
            }

            Vector3D const gradEg_new_density = gradEg_new * (1.0 / volume);
            double const grad_mag = abs(gradEg_new_density);
            double const D = opacity.CalcDiffusionCoefficient(run.cells_cgs[i], group_centers[g]);
            double const sigma_R = CG::speed_of_light / (3.0 * D);

            double const R_new = 3.0 * grad_mag * D / (Eg_i_new * CG::speed_of_light + 1e-200);
            max_R_new = std::max(max_R_new, R_new);

            double const lambda_code = flux_limiter
                ? ExactLevermorePomraningCodeLambda(grad_mag, D, Eg_i_new)
                : 1.0;

            double const flux_mag = lambda_code * D * grad_mag;
            double const cE = CG::speed_of_light * Eg_i_new;
            if (cE > 0.0)
                max_flux_over_cE = std::max(max_flux_over_cE, flux_mag / cE);

            double const raw_mult = opacity.CalcFluxForceMultiplier(run.cells_cgs[i], group_centers[g]);
            double const force_mult = (std::isfinite(raw_mult) && raw_mult >= 0.0) ? raw_mult : 0.0;

            dP_analytic_cgs += force_mult * (lambda_code / 3.0) * gradEg_new * dt_cgs;
            fs_force_bound_cgs += force_mult * volume * sigma_R * Eg_i_new;
        }

        Vector3D const dP_actual_cgs = run.extensives[i].momentum * mom_to_cgs;
        total_dPx_cgs += dP_actual_cgs.x;

        double const denom = std::max(abs(dP_analytic_cgs), 1e-300);
        double const rel_err = abs(dP_actual_cgs - dP_analytic_cgs) / denom;
        max_analytic_rel_err = std::max(max_analytic_rel_err, rel_err);

        if (fs_force_bound_cgs > 0.0) {
            double const force_mag_cgs = abs(dP_actual_cgs) / dt_cgs;
            max_force_over_fs_bound = std::max(max_force_over_fs_bound, force_mag_cgs / fs_force_bound_cgs);
        }
    }

    max_analytic_rel_err = GlobalMax(max_analytic_rel_err);
    max_flux_over_cE = GlobalMax(max_flux_over_cE);
    max_force_over_fs_bound = GlobalMax(max_force_over_fs_bound);
    max_R_new = GlobalMax(max_R_new);
    total_dPx_cgs = GlobalSum(total_dPx_cgs);
}

void CompareMatricesBitwise(CG::mat const& A1,
                            CG::size_t_mat const& idx1,
                            std::vector<double> const& b1,
                            std::vector<double> const& x01,
                            CG::mat const& A2,
                            CG::size_t_mat const& idx2,
                            std::vector<double> const& b2,
                            std::vector<double> const& x02,
                            double& max_A_diff,
                            double& max_b_diff,
                            double& max_x0_diff)
{
    Require(A1.size() == A2.size() && idx1.size() == idx2.size() &&
            b1.size() == b2.size() && x01.size() == x02.size(),
            "BuildMatrix output sizes differ when changing CalcFluxForceMultiplier");
    max_A_diff = 0.0;
    max_b_diff = 0.0;
    max_x0_diff = 0.0;
    for (std::size_t r = 0; r < A1.size(); ++r) {
        Require(A1[r].size() == A2[r].size() && idx1[r].size() == idx2[r].size(),
                "BuildMatrix row sparsity differs when changing CalcFluxForceMultiplier");
        for (std::size_t k = 0; k < A1[r].size(); ++k) {
            Require(idx1[r][k] == idx2[r][k],
                    "BuildMatrix column index differs when changing CalcFluxForceMultiplier");
            max_A_diff = std::max(max_A_diff, std::abs(A1[r][k] - A2[r][k]));
        }
        max_b_diff = std::max(max_b_diff, std::abs(b1[r] - b2[r]));
    }
    for (std::size_t k = 0; k < x01.size(); ++k)
        max_x0_diff = std::max(max_x0_diff, std::abs(x01[k] - x02[k]));

    max_A_diff = GlobalMax(max_A_diff);
    max_b_diff = GlobalMax(max_b_diff);
    max_x0_diff = GlobalMax(max_x0_diff);
}

} // namespace

int main(int argc, char** argv)
{
    int rank = 0;
    int nprocs = 1;
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#else
    (void)argc;
    (void)argv;
#endif

    int status = 0;
    try {
        std::size_t constexpr Nx = 32;
        double constexpr L_x = 3.2e14; // 3.2e14 cm (RSG CSM scale)
        double constexpr dx = L_x / static_cast<double>(Nx); // 1e13 cm
        Vector3D const ll(0.0, 0.0, 0.0);
        Vector3D const ur(L_x, dx, dx);

        std::vector<Vector3D> points;
        if (rank == 0)
            points = CartesianMesh(Nx, 1, 1, ll, ur);
#ifdef RICH_MPI
        points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif

        Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
        tess.BuildParallel(points);
#else
        tess.Build(points);
#endif

        std::vector<double> group_centers;
        std::vector<double> group_boundaries;
        BuildEnergyGroups(group_centers, group_boundaries);

        // Cold optically thin RSG CSM: rho = 1e-15 g/cm^3, kappa_es = 0.34 cm^2/g -> tau_cell = 3.4e-3 << 1.
        double constexpr rho_cgs = 1e-15;
        double constexpr T_cold = 3000.0;
        double constexpr T_flash = 3.0e4;
        double constexpr kappa_es = 0.34;
        double constexpr sigma_abs = 1e-22;
        double constexpr Eg_floor_cgs = 1e-18;
        double constexpr dt_cgs = 500.0;

        IdealGas eos(5.0 / 3.0, CG::boltzmann_constant / (1.67e-24 * (5.0 / 3.0 - 1.0)), 1.0, 0.0);

        std::vector<ComputationalCell3D> init_cells;
        std::vector<Conserved3D> init_extensives;
        BuildColdCsmState(tess, eos, dx, rho_cgs, T_cold, Eg_floor_cgs,
                          1.0, 1.0, 1.0, init_cells, init_extensives);

        BreakoutThinCsmOpacity opacity_default(group_centers, group_boundaries, kappa_es, sigma_abs);
        BreakoutFlashBoundary boundary(T_flash, group_centers, group_boundaries);

        // =====================================================================
        // Test 1: Pre-step (legacy) vs Post-step (fixed default) breakout flash
        // =====================================================================
        StepOutcome const run_prestep = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_default, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/true);

        StepOutcome const run_poststep = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_default, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/false,
            1.0, 1.0, 1.0, /*capture_matrix=*/true);

        double max_Eg_pre_vs_post_rel = 0.0;
        double max_prestep_force_over_fs = 0.0;
        double total_dPx_prestep = 0.0;
        std::size_t const N = tess.GetPointNo();
        for (std::size_t i = 0; i < N; ++i) {
            double const volume = tess.GetVolume(i);
            double fs_bound = 0.0;
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                double const e_pre = run_prestep.cells[i].Eg[g] * run_prestep.cells[i].density;
                double const e_post = run_poststep.cells[i].Eg[g] * run_poststep.cells[i].density;
                max_Eg_pre_vs_post_rel = std::max(
                    max_Eg_pre_vs_post_rel,
                    std::abs(e_pre - e_post) / std::max(std::abs(e_post), 1e-300));

                double const D = opacity_default.CalcDiffusionCoefficient(run_poststep.cells_cgs[i], group_centers[g]);
                double const sigma_R = CG::speed_of_light / (3.0 * D);
                double const Eg_i_new = std::max(
                    run_prestep.new_Eg[i * ENERGY_GROUPS_NUM + g],
                    std::numeric_limits<double>::min() * 1e100);
                fs_bound += volume * sigma_R * Eg_i_new;
            }
            double const force_pre = abs(run_prestep.extensives[i].momentum) / dt_cgs;
            max_prestep_force_over_fs = std::max(max_prestep_force_over_fs, force_pre / fs_bound);
            total_dPx_prestep += run_prestep.extensives[i].momentum.x;
        }
        max_Eg_pre_vs_post_rel = GlobalMax(max_Eg_pre_vs_post_rel);
        max_prestep_force_over_fs = GlobalMax(max_prestep_force_over_fs);
        total_dPx_prestep = GlobalSum(total_dPx_prestep);

        double max_post_analytic_rel_err = 0.0;
        double max_post_flux_over_cE = 0.0;
        double max_post_force_over_fs = 0.0;
        double max_post_R_new = 0.0;
        double total_dPx_poststep = 0.0;
        ComputeAnalyticPostStepDiagnostics(
            tess, boundary, opacity_default, group_centers, run_poststep,
            dt_cgs, /*flux_limiter=*/true, 1.0, 1.0, 1.0,
            max_post_analytic_rel_err, max_post_flux_over_cE,
            max_post_force_over_fs, max_post_R_new, total_dPx_poststep);

        Require(max_Eg_pre_vs_post_rel < 1e-14,
                "PostCG limiter toggle altered solved Eg_new");
        Require(max_post_R_new > 10.0,
                "Test regime is not strongly optically thin (R_new <= 10)");
        Require(max_prestep_force_over_fs > 5.0,
                "Pre-step limiter did not demonstrate expected super-free-streaming over-acceleration");
        Require(max_post_flux_over_cE > 0.5 && max_post_flux_over_cE < 1.0,
                "Post-step flux limiter failed free-streaming bound |F_g| < c E_{g,new}");
        Require(max_post_force_over_fs > 0.5 && max_post_force_over_fs < 1.0,
                "Post-step momentum impulse violated free-streaming force bound V*sigma_R*Eg_new");
        Require(max_post_analytic_rel_err < 1e-12,
                "Post-step momentum impulse did not match exact Levermore-Pomraning formula");
        Require(total_dPx_poststep > 0.0 && total_dPx_prestep > total_dPx_poststep,
                "Expected positive outward impulse with pre-step > post-step");

        // =====================================================================
        // Test 2: Line-force opacity multiplier M_{F,g} = 2.5 vs 1.0 & group-selective
        // =====================================================================
        double constexpr mult_uniform = 2.5;
        std::vector<double> const mults_2p5(ENERGY_GROUPS_NUM, mult_uniform);
        LineForceScaledOpacity opacity_2p5(
            group_centers, group_boundaries, kappa_es, sigma_abs, mults_2p5);

        StepOutcome const run_2p5 = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_2p5, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/false,
            1.0, 1.0, 1.0, /*capture_matrix=*/true);

        double max_A_diff_2p5 = 0.0, max_b_diff_2p5 = 0.0, max_x0_diff_2p5 = 0.0;
        CompareMatricesBitwise(
            run_poststep.matrix_A, run_poststep.matrix_idx, run_poststep.rhs_b, run_poststep.init_x0,
            run_2p5.matrix_A, run_2p5.matrix_idx, run_2p5.rhs_b, run_2p5.init_x0,
            max_A_diff_2p5, max_b_diff_2p5, max_x0_diff_2p5);

        double max_Eg_diff_2p5 = 0.0;
        double max_dP_scale_rel_err = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                double const e1 = run_poststep.cells[i].Eg[g] * run_poststep.cells[i].density;
                double const e2 = run_2p5.cells[i].Eg[g] * run_2p5.cells[i].density;
                max_Eg_diff_2p5 = std::max(
                    max_Eg_diff_2p5,
                    std::abs(e2 - e1) / std::max(std::abs(e1), 1e-300));
            }
            Vector3D const expected_dP = run_poststep.extensives[i].momentum * mult_uniform;
            double const rel_err = abs(run_2p5.extensives[i].momentum - expected_dP) /
                std::max(abs(expected_dP), 1e-300);
            max_dP_scale_rel_err = std::max(max_dP_scale_rel_err, rel_err);
        }
        max_Eg_diff_2p5 = GlobalMax(max_Eg_diff_2p5);
        max_dP_scale_rel_err = GlobalMax(max_dP_scale_rel_err);

        Require(max_A_diff_2p5 == 0.0 && max_b_diff_2p5 == 0.0 && max_x0_diff_2p5 == 0.0,
                "CalcFluxForceMultiplier modified BuildMatrix transport operator D_g / A / b");
        Require(max_Eg_diff_2p5 < 1e-14,
                "CalcFluxForceMultiplier modified post-step radiation energy Eg_new");
        Require(max_dP_scale_rel_err < 1e-12,
                "Momentum impulse did not scale by exact factor 2.5");

        // Group-selective UV line-force multipliers: verify per-group energy lookup works
        std::vector<double> mults_uv(ENERGY_GROUPS_NUM, 1.0);
        if (ENERGY_GROUPS_NUM >= 4) {
            mults_uv[0] = 1.0;
            mults_uv[1] = 2.5;
            mults_uv[2] = 4.0;
            mults_uv[3] = 1.5;
        } else {
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                mults_uv[g] = 1.0 + 0.75 * static_cast<double>(g);
        }
        LineForceScaledOpacity opacity_uv(
            group_centers, group_boundaries, kappa_es, sigma_abs, mults_uv);
        StepOutcome const run_uv = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_uv, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/false,
            1.0, 1.0, 1.0, /*capture_matrix=*/true);

        double max_A_diff_uv = 0.0, max_b_diff_uv = 0.0, max_x0_diff_uv = 0.0;
        CompareMatricesBitwise(
            run_poststep.matrix_A, run_poststep.matrix_idx, run_poststep.rhs_b, run_poststep.init_x0,
            run_uv.matrix_A, run_uv.matrix_idx, run_uv.rhs_b, run_uv.init_x0,
            max_A_diff_uv, max_b_diff_uv, max_x0_diff_uv);

        double max_uv_analytic_rel_err = 0.0;
        double max_uv_flux_over_cE = 0.0;
        double max_uv_force_over_fs = 0.0;
        double max_uv_R_new = 0.0;
        double total_dPx_uv = 0.0;
        ComputeAnalyticPostStepDiagnostics(
            tess, boundary, opacity_uv, group_centers, run_uv,
            dt_cgs, /*flux_limiter=*/true, 1.0, 1.0, 1.0,
            max_uv_analytic_rel_err, max_uv_flux_over_cE,
            max_uv_force_over_fs, max_uv_R_new, total_dPx_uv);

        Require(max_A_diff_uv == 0.0 && max_b_diff_uv == 0.0 && max_x0_diff_uv == 0.0,
                "Group-selective CalcFluxForceMultiplier altered BuildMatrix");
        Require(max_uv_analytic_rel_err < 1e-12,
                "Group-selective UV line-force multiplier did not match exact per-group analytic sum");

        // =====================================================================
        // Test 3: flux_limiter_ == false branch (flux_limit == 1.0) &
        //         non-negative finite multiplier guard
        // =====================================================================
        StepOutcome const run_unlimited = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_default, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/false, /*use_prestep_limiter=*/false);

        double max_unlim_analytic_rel_err = 0.0;
        double max_unlim_flux_over_cE = 0.0;
        double max_unlim_force_over_fs = 0.0;
        double max_unlim_R_new = 0.0;
        double total_dPx_unlim = 0.0;
        ComputeAnalyticPostStepDiagnostics(
            tess, boundary, opacity_default, group_centers, run_unlimited,
            dt_cgs, /*flux_limiter=*/false, 1.0, 1.0, 1.0,
            max_unlim_analytic_rel_err, max_unlim_flux_over_cE,
            max_unlim_force_over_fs, max_unlim_R_new, total_dPx_unlim);
        Require(max_unlim_analytic_rel_err < 1e-12,
                "flux_limiter=false did not evaluate flux_limit=1.0 in PostCG");

        std::vector<double> mults_invalid(ENERGY_GROUPS_NUM, -2.0);
        if (ENERGY_GROUPS_NUM >= 3) {
            mults_invalid[0] = -3.0;
            mults_invalid[1] = std::numeric_limits<double>::quiet_NaN();
            mults_invalid[2] = std::numeric_limits<double>::infinity();
            for (std::size_t g = 3; g < ENERGY_GROUPS_NUM; ++g)
                mults_invalid[g] = -std::numeric_limits<double>::infinity();
        }
        LineForceScaledOpacity opacity_invalid(
            group_centers, group_boundaries, kappa_es, sigma_abs, mults_invalid);
        StepOutcome const run_invalid = RunSingleRadiationStep(
            tess, eos, group_centers, group_boundaries, opacity_invalid, boundary,
            init_cells, init_extensives, dt_cgs,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/false);

        double max_invalid_mom = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            Vector3D const& p = run_invalid.extensives[i].momentum;
            Require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z),
                    "Non-finite momentum produced for guarded invalid CalcFluxForceMultiplier");
            max_invalid_mom = std::max(max_invalid_mom, abs(p));
        }
        max_invalid_mom = GlobalMax(max_invalid_mom);
        Require(max_invalid_mom == 0.0,
                "Invalid (negative/NaN/Inf) CalcFluxForceMultiplier was not clamped to 0.0");

        // =====================================================================
        // Test 4: Non-unit (length, time, mass) scale invariance
        // =====================================================================
        double constexpr L_scale = 1.0e13;
        double constexpr T_scale = 1.0e2;
        double constexpr M_scale = 1.0e24;
        double const dx_scaled = dx / L_scale;
        Vector3D const ll_s(0.0, 0.0, 0.0);
        Vector3D const ur_s(L_x / L_scale, dx_scaled, dx_scaled);
        std::vector<Vector3D> points_s;
        if (rank == 0)
            points_s = CartesianMesh(Nx, 1, 1, ll_s, ur_s);
#ifdef RICH_MPI
        points_s = MPI_Spread(points_s, 0, MPI_COMM_WORLD);
#endif
        Voronoi3D tess_s(ll_s, ur_s);
#ifdef RICH_MPI
        tess_s.BuildParallel(points_s);
#else
        tess_s.Build(points_s);
#endif

        // Scale IdealGas cv_code so C_v_cgs = rho_code * cv_code * M / (L * T^2) matches CGS eos.
        double const cv_cgs = CG::boltzmann_constant / (1.67e-24 * (5.0 / 3.0 - 1.0));
        double const cv_scaled = cv_cgs * (T_scale * T_scale) / (L_scale * L_scale);
        IdealGas eos_s(5.0 / 3.0, cv_scaled, 1.0, 0.0);
        double const rho_scaled = rho_cgs * (L_scale * L_scale * L_scale) / M_scale;

        std::vector<ComputationalCell3D> init_cells_s;
        std::vector<Conserved3D> init_extensives_s;
        BuildColdCsmState(tess_s, eos_s, dx_scaled, rho_scaled, T_cold, Eg_floor_cgs,
                          L_scale, T_scale, M_scale, init_cells_s, init_extensives_s);

        StepOutcome const run_scaled = RunSingleRadiationStep(
            tess_s, eos_s, group_centers, group_boundaries, opacity_uv, boundary,
            init_cells_s, init_extensives_s, dt_cgs / T_scale,
            /*flux_limiter=*/true, /*use_prestep_limiter=*/false,
            L_scale, T_scale, M_scale);

        double max_scaled_analytic_rel_err = 0.0;
        double max_scaled_flux_over_cE = 0.0;
        double max_scaled_force_over_fs = 0.0;
        double max_scaled_R_new = 0.0;
        double total_dPx_scaled_cgs = 0.0;
        ComputeAnalyticPostStepDiagnostics(
            tess_s, boundary, opacity_uv, group_centers, run_scaled,
            dt_cgs / T_scale, /*flux_limiter=*/true, L_scale, T_scale, M_scale,
            max_scaled_analytic_rel_err, max_scaled_flux_over_cE,
            max_scaled_force_over_fs, max_scaled_R_new, total_dPx_scaled_cgs);

        double const scaled_total_rel_diff =
            std::abs(total_dPx_scaled_cgs - total_dPx_uv) / std::max(std::abs(total_dPx_uv), 1e-300);
        // PostCG analytic check on scaled run must hold to machine precision (<1e-12);
        // end-to-end BiCGSTAB (tolerance=1e-11 squared -> ~3e-6 linear norm) agrees to <1e-5.
        Require(max_scaled_analytic_rel_err < 1e-12,
                "Non-unit (L, T, M) scaling broke PostCG analytic momentum invariance");
        Require(scaled_total_rel_diff < 1e-5,
                "Non-unit (L, T, M) scaling total momentum deviated beyond BiCGSTAB tolerance");

        if (rank == 0) {
            std::cout << std::scientific << std::setprecision(12)
                      << "POSTCG_BREAKOUT_IMPULSE_PASS"
                      << " nprocs=" << nprocs
                      << " groups=" << ENERGY_GROUPS_NUM
                      << " max_R_new=" << max_post_R_new
                      << " prestep_max_force_over_fs=" << max_prestep_force_over_fs
                      << " poststep_max_force_over_fs=" << max_post_force_over_fs
                      << " poststep_max_flux_over_cE=" << max_post_flux_over_cE
                      << " poststep_analytic_rel_err=" << max_post_analytic_rel_err
                      << " total_dPx_prestep=" << total_dPx_prestep
                      << " total_dPx_poststep=" << total_dPx_poststep
                      << " mult2p5_dP_rel_err=" << max_dP_scale_rel_err
                      << " mult2p5_Eg_rel_diff=" << max_Eg_diff_2p5
                      << " mult2p5_A_diff=" << max_A_diff_2p5
                      << " uv_analytic_rel_err=" << max_uv_analytic_rel_err
                      << " total_dPx_uv=" << total_dPx_uv
                      << " unlimited_analytic_rel_err=" << max_unlim_analytic_rel_err
                      << " scaled_analytic_rel_err=" << max_scaled_analytic_rel_err
                      << " scaled_total_rel_diff=" << scaled_total_rel_diff
                      << std::endl;
        }
    }
    catch (UniversalError const& err) {
        std::cerr << "Rank " << rank << " UniversalError: ";
        reportError(err);
        status = 1;
    }
    catch (std::exception const& err) {
        std::cerr << "Rank " << rank << " FAIL: " << err.what() << std::endl;
        status = 1;
    }

#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
#endif
    return status;
}
