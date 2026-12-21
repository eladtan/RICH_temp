#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/TabulatedLineForceOpacity.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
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

std::vector<double> ReadAsciiTable(std::string const& path)
{
    std::ifstream in(path);
    Require(in.is_open(), "Failed to open reference table: " + path);
    std::vector<double> vals;
    double v = 0.0;
    while (in >> v)
        vals.push_back(v);
    Require(!vals.empty(), "Empty reference table: " + path);
    return vals;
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
        int const side = ClassifyXBoundary(tess, index, outside_point);
        if (side < 0)
            left_flash_.setBoundaryValuesGroup(group, tess, index, outside_point, dt, cells, Area, A, b, face_index);
        else if (side > 0)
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
        int const side = ClassifyXBoundary(tess, index, outside_point);
        if (side < 0)
            left_flash_.getOutsideValuesGroup(group, tess, index, outside_point, cells, Eg_i, Eg_outside, v_outside);
        else if (side > 0)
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
            return -1;
        if (dx < -R * 1e-4)
            return +1;
        return 0;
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

StepOutcome Run12GroupStep(Voronoi3D const& tess,
                           IdealGas const& eos,
                           TabulatedLineForceOpacity const& opacity,
                           MultigroupDiffusionBoundaryCalculator const& boundary,
                           std::vector<ComputationalCell3D> const& init_cells,
                           std::vector<Conserved3D> const& init_extensives,
                           double const dt,
                           bool const use_prestep_limiter = false)
{
    StepOutcome out;
    out.cells = init_cells;
    out.extensives = init_extensives;

    MultigroupDiffusion driver(
        opacity.energy_groups_center,
        opacity.energy_groups_boundary,
        opacity,
        boundary,
        eos,
        std::vector<std::string>(),
        /*flux_limiter=*/true,
        /*hydro_on=*/true,
        /*compton_on=*/false,
        /*doppler_on=*/false,
        /*minimum_temperature=*/-1.0,
        /*protections_on=*/false,
        /*cooling_time_limiter_on=*/false);
    if (use_prestep_limiter)
        driver.setUsePreStepMomentumLimiter(true);

    Require(driver.prestep(tess, out.cells), "12-group MultigroupDiffusion::prestep failed");
    bool const ok = driver.step(1e-11, out.iters, tess, out.cells, out.extensives, dt, 0.0);
    Require(ok, std::string("12-group MultigroupDiffusion::step failed: ") + driver.getLastStepFailureReason());

    out.new_Eg = driver.new_Eg;
    out.cells_cgs = driver.cells_cgs;
    driver.BuildMatrix(tess, out.matrix_A, out.matrix_idx, init_cells, dt, out.rhs_b, out.init_x0, 0.0);
    Require(driver.poststep(), "12-group MultigroupDiffusion::poststep failed");
    return out;
}

void CompareMatricesExact(CG::mat const& A1,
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
            "BuildMatrix sizes differ across 12-group UV line-force brackets");
    max_A_diff = 0.0;
    max_b_diff = 0.0;
    max_x0_diff = 0.0;
    for (std::size_t r = 0; r < A1.size(); ++r) {
        Require(A1[r].size() == A2[r].size() && idx1[r].size() == idx2[r].size(),
                "BuildMatrix row sparsity differs across 12-group UV line-force brackets");
        for (std::size_t k = 0; k < A1[r].size(); ++k) {
            Require(idx1[r][k] == idx2[r][k],
                    "BuildMatrix column indices differ across 12-group UV line-force brackets");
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

void CheckPostStepImpulseAnalytic(Voronoi3D const& tess,
                                  MultigroupDiffusionBoundaryCalculator const& boundary,
                                  TabulatedLineForceOpacity const& opacity,
                                  StepOutcome const& run,
                                  double const dt,
                                  double& max_analytic_rel_err,
                                  double& max_flux_over_cE,
                                  double& max_force_over_fs_bound,
                                  double& max_R_new,
                                  double& total_dPx)
{
    std::size_t const N = tess.GetPointNo();
    double const eg_floor = std::numeric_limits<double>::min() * 1e100;
    std::vector<std::size_t> neighbors;
    face_vec faces;

    max_analytic_rel_err = 0.0;
    max_flux_over_cE = 0.0;
    max_force_over_fs_bound = 0.0;
    max_R_new = 0.0;
    total_dPx = 0.0;

    for (std::size_t i = 0; i < N; ++i) {
        double const volume = tess.GetVolume(i);
        Vector3D const r_i = tess.GetMeshPoint(i);
        tess.GetNeighbors(i, neighbors);
        faces = tess.GetCellFaces(i);
        Vector3D dP_analytic(0.0, 0.0, 0.0);
        double fs_force_bound = 0.0;

        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            Vector3D gradEg_new(0.0, 0.0, 0.0);
            double const Eg_i_new = std::max(run.new_Eg[i * ENERGY_GROUPS_NUM + g], eg_floor);
            for (std::size_t j = 0; j < neighbors.size(); ++j) {
                std::size_t const nb = neighbors[j];
                Vector3D const r_ij = normalize(r_i - tess.GetMeshPoint(nb));
                double const A_ij = tess.GetArea(faces[j]);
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
            double const E_g = opacity.energy_groups_center[g];
            double const D = opacity.CalcDiffusionCoefficient(run.cells_cgs[i], E_g);
            double const sigma_R = CG::speed_of_light / (3.0 * D);

            double const R_new = 3.0 * grad_mag * D / (Eg_i_new * CG::speed_of_light + 1e-200);
            max_R_new = std::max(max_R_new, R_new);

            double const lambda_code = ExactLevermorePomraningCodeLambda(grad_mag, D, Eg_i_new);
            double const flux_mag = lambda_code * D * grad_mag;
            double const cE = CG::speed_of_light * Eg_i_new;
            if (cE > 0.0)
                max_flux_over_cE = std::max(max_flux_over_cE, flux_mag / cE);

            double const force_mult = opacity.CalcFluxForceMultiplier(run.cells_cgs[i], E_g);
            dP_analytic += force_mult * (lambda_code / 3.0) * gradEg_new;
            fs_force_bound += force_mult * volume * sigma_R * Eg_i_new;
        }
        dP_analytic *= dt;

        Vector3D const& dP_actual = run.extensives[i].momentum;
        total_dPx += dP_actual.x;
        double const rel_err = abs(dP_actual - dP_analytic) / std::max(abs(dP_analytic), 1e-300);
        max_analytic_rel_err = std::max(max_analytic_rel_err, rel_err);

        if (fs_force_bound > 0.0) {
            double const force_mag = abs(dP_actual) / dt;
            max_force_over_fs_bound = std::max(max_force_over_fs_bound, force_mag / fs_force_bound);
        }
    }

    max_analytic_rel_err = GlobalMax(max_analytic_rel_err);
    max_flux_over_cE = GlobalMax(max_flux_over_cE);
    max_force_over_fs_bound = GlobalMax(max_force_over_fs_bound);
    max_R_new = GlobalMax(max_R_new);
    total_dPx = GlobalSum(total_dPx);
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
        static_assert(ENERGY_GROUPS_NUM == 12,
                      "glow_12group_opacity_postcg requires --energy_groups_num=12");

        char const* env_dir = std::getenv("RSG_GLOW12_OPACITY_DIR");
        std::string const table_dir = (env_dir != nullptr && env_dir[0] != '\0')
            ? std::string(env_dir)
            : std::string("/home/elads/rsg_fallback/opacity/tables_glow/variants/rsg_ion_12g");

        TabulatedLineForceOpacity const op_none(table_dir, "");
        TabulatedLineForceOpacity const op_base(table_dir, "baseline_continuum");
        TabulatedLineForceOpacity const op_low(table_dir, "low_uv_cak");
        TabulatedLineForceOpacity const op_fid(table_dir, "fiducial_uv_cak");
        TabulatedLineForceOpacity const op_high(table_dir, "high_uv_cak");

        Require(op_none.numGroups() == 12 && op_none.numRho() == 128 && op_none.numTemperature() == 128,
                "Unexpected GLOW 12-group table dimensions (expected 12 x 128 x 128)");
        Require(!op_none.hasUvLineForceTable() && op_base.hasUvLineForceTable() &&
                op_low.hasUvLineForceTable() && op_fid.hasUvLineForceTable() &&
                op_high.hasUvLineForceTable(),
                "hasUvLineForceTable flags mismatched for GLOW 12-group brackets");
        Require(op_fid.ComptonIncludedInTransport(),
                "TabulatedLineForceOpacity must advertise ComptonIncludedInTransport() == true");

        // Verify exact rsg_ion_12g_euv3 ionization-aligned edges in erg
        std::array<double, 13> const expected_edges_ev = {{
            0.01, 1.0, 3.4, 6.8, 10.2, 13.6, 18.0, 24.59, 36.0, 54.42, 85.0, 300.0, 100000.0
        }};
        Require(op_fid.energy_groups_boundary.size() == 13 && op_fid.energy_groups_center.size() == 12,
                "Unexpected energy_groups_boundary / center vector sizes");
        for (std::size_t g = 0; g < 13; ++g) {
            double const exp_erg = expected_edges_ev[g] * TabulatedLineForceOpacity::kEvToErg;
            double const rel = std::abs(op_fid.energy_groups_boundary[g] - exp_erg) / exp_erg;
            Require(rel < 1e-12, "GLOW 12-group energy boundary mismatch");
        }

        // =====================================================================
        // Test 1: Exact recovery of all 12 x 128 x 128 = 196,608 knots across
        //         all 4 opacity families (sr, sp, sap, sar) + all 4 UV brackets
        // =====================================================================
        std::vector<double> const& rho_grid = op_fid.rhoGrid();
        std::vector<double> const& T_grid_K = op_fid.temperatureGridK();
        std::vector<double> const& T_grid_ev = op_fid.temperatureGridEv();
        std::size_t const Nrho = rho_grid.size();
        std::size_t const NT = T_grid_K.size();
        std::size_t const total_knots = op_fid.numGroups() * Nrho * NT;
        Require(total_knots == 196608, "Expected 12 x 128 x 128 = 196,608 table knots");
        Require(std::abs(rho_grid.front() - 1.0e-17) / 1.0e-17 < 1e-12 &&
                std::abs(rho_grid.back() - 1.0e3) / 1.0e3 < 1e-12,
                "Unexpected GLOW rho range (expected 1e-17..1e3 g/cm^3)");
        Require(std::abs(T_grid_ev.front() - 0.5) / 0.5 < 1e-12 &&
                std::abs(T_grid_ev.back() - 1.0e5) / 1.0e5 < 1e-12,
                "Unexpected GLOW T range (expected 0.5..1e5 eV)");

        double max_knot_rel_err_D = 0.0;
        double max_knot_rel_err_absP = 0.0;
        double max_knot_rel_err_absR = 0.0;
        double max_knot_rel_err_scat = 0.0;
        double max_knot_rel_err_mf = 0.0;
        double max_at_temp_diff = 0.0;
        double max_dense_lte_mf = 0.0;

        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            std::string const gs = std::to_string(g + 1);
            std::vector<double> const raw_sr = ReadAsciiTable(table_dir + "/sigma_rossland_" + gs + ".txt");
            std::vector<double> const raw_sap = ReadAsciiTable(table_dir + "/sigma_absorption_planck_" + gs + ".txt");
            std::vector<double> const raw_sar = ReadAsciiTable(table_dir + "/sigma_absorption_rossland_" + gs + ".txt");
            std::vector<double> const raw_sp = ReadAsciiTable(table_dir + "/sigma_scattering_planck_" + gs + ".txt");
            std::vector<double> const raw_mf_base = ReadAsciiTable(table_dir + "/uv_line_force/baseline_continuum/M_F_" + gs + ".txt");
            std::vector<double> const raw_mf_low = ReadAsciiTable(table_dir + "/uv_line_force/low_uv_cak/M_F_" + gs + ".txt");
            std::vector<double> const raw_mf_fid = ReadAsciiTable(table_dir + "/uv_line_force/fiducial_uv_cak/M_F_" + gs + ".txt");
            std::vector<double> const raw_mf_high = ReadAsciiTable(table_dir + "/uv_line_force/high_uv_cak/M_F_" + gs + ".txt");

            double const E_g = op_fid.energy_groups_center[g];
            Require(op_fid.findGroup(E_g) == g, "findGroup(energy_groups_center[g]) != g");

            for (std::size_t i = 0; i < Nrho; ++i) {
                bool const is_dense_lte = (rho_grid[i] >= 1.0e-8);
                for (std::size_t j = 0; j < NT; ++j) {
                    std::size_t const idx = i * NT + j;
                    ComputationalCell3D cell;
                    cell.density = rho_grid[i];
                    cell.temperature = T_grid_K[j];

                    double const D_exp = CG::speed_of_light / (3.0 * rho_grid[i] * raw_sr[idx]);
                    double const D_got = op_fid.CalcDiffusionCoefficient(cell, E_g);
                    double const absP_exp = rho_grid[i] * raw_sap[idx];
                    double const absP_got = op_fid.CalcAbsorptionOpacity(cell, E_g);
                    double const absR_exp = rho_grid[i] * raw_sar[idx];
                    double const absR_got = op_fid.CalcRosselandAbsorptionOpacity(cell, E_g);
                    double const scat_exp = rho_grid[i] * raw_sp[idx];
                    double const scat_got = op_fid.CalcScatteringOpacity(cell, E_g);

                    Require(std::isfinite(D_got) && D_got > 0.0 &&
                            std::isfinite(absP_got) && absP_got > 0.0 &&
                            std::isfinite(absR_got) && absR_got > 0.0 &&
                            std::isfinite(scat_got) && scat_got > 0.0,
                            "Non-finite or non-positive opacity on GLOW 12-group knot");

                    max_knot_rel_err_D = std::max(max_knot_rel_err_D, std::abs(D_got - D_exp) / D_exp);
                    max_knot_rel_err_absP = std::max(max_knot_rel_err_absP, std::abs(absP_got - absP_exp) / absP_exp);
                    max_knot_rel_err_absR = std::max(max_knot_rel_err_absR, std::abs(absR_got - absR_exp) / absR_exp);
                    max_knot_rel_err_scat = std::max(max_knot_rel_err_scat, std::abs(scat_got - scat_exp) / scat_exp);

                    // Verify AtTemperature ignores stale cell.temperature
                    if ((i % 8 == 0) && (j % 8 == 0)) {
                        ComputationalCell3D perturbed = cell;
                        perturbed.temperature = (j == 0) ? T_grid_K.back() : T_grid_K.front();
                        double const absP_atT = op_fid.CalcAbsorptionOpacityAtTemperature(perturbed, E_g, T_grid_K[j]);
                        double const absR_atT = op_fid.CalcRosselandAbsorptionOpacityAtTemperature(perturbed, E_g, T_grid_K[j]);
                        double const scat_atT = op_fid.CalcScatteringOpacityAtTemperature(perturbed, E_g, T_grid_K[j]);
                        max_at_temp_diff = std::max(max_at_temp_diff, std::abs(absP_atT - absP_got) / absP_got);
                        max_at_temp_diff = std::max(max_at_temp_diff, std::abs(absR_atT - absR_got) / absR_got);
                        max_at_temp_diff = std::max(max_at_temp_diff, std::abs(scat_atT - scat_got) / scat_got);
                    }

                    double const mf_none = op_none.CalcFluxForceMultiplier(cell, E_g);
                    double const mf_base = op_base.CalcFluxForceMultiplier(cell, E_g);
                    double const mf_low = op_low.CalcFluxForceMultiplier(cell, E_g);
                    double const mf_fid = op_fid.CalcFluxForceMultiplier(cell, E_g);
                    double const mf_high = op_high.CalcFluxForceMultiplier(cell, E_g);

                    Require(mf_none == 1.0 && mf_base == 1.0,
                            "Empty or baseline_continuum UV bracket did not return exact 1.0");
                    Require(mf_base <= mf_low && mf_low <= mf_fid && mf_fid <= mf_high,
                            "Pointwise UV monotonicity 1.0 == base <= low <= fid <= high violated on GLOW 12g knot");

                    if (is_dense_lte)
                        max_dense_lte_mf = std::max({max_dense_lte_mf, mf_low, mf_fid, mf_high});

                    max_knot_rel_err_mf = std::max(max_knot_rel_err_mf, std::abs(mf_base - raw_mf_base[idx]) / std::max(raw_mf_base[idx], 1.0));
                    max_knot_rel_err_mf = std::max(max_knot_rel_err_mf, std::abs(mf_low - raw_mf_low[idx]) / std::max(raw_mf_low[idx], 1.0));
                    max_knot_rel_err_mf = std::max(max_knot_rel_err_mf, std::abs(mf_fid - raw_mf_fid[idx]) / std::max(raw_mf_fid[idx], 1.0));
                    max_knot_rel_err_mf = std::max(max_knot_rel_err_mf, std::abs(mf_high - raw_mf_high[idx]) / std::max(raw_mf_high[idx], 1.0));
                }
            }
        }

        double const max_knot_rel_err = std::max({
            max_knot_rel_err_D, max_knot_rel_err_absP, max_knot_rel_err_absR,
            max_knot_rel_err_scat, max_knot_rel_err_mf});
        Require(max_knot_rel_err < 1e-12, "GLOW 12-group knot recovery exceeded 1e-12 tolerance");
        Require(max_at_temp_diff == 0.0, "Calc*AtTemperature depended on stale cell.temperature");
        Require(max_dense_lte_mf <= 1.0, "Dense LTE (rho >= 1e-8) UV line-force multiplier exceeded 1.0");

        // =====================================================================
        // Test 2: Off-knot positivity, monotonicity, grey overrides, clamping,
        //         and RSG CSM reference UV ordering
        // =====================================================================
        for (std::size_t i = 0; i + 1 < Nrho; i += 4) {
            double const rho_mid = std::pow(10.0, 0.37 * std::log10(rho_grid[i]) + 0.63 * std::log10(rho_grid[i + 1]));
            for (std::size_t j = 0; j + 1 < NT; j += 4) {
                double const T_mid = std::pow(10.0, 0.41 * std::log10(T_grid_K[j]) + 0.59 * std::log10(T_grid_K[j + 1]));
                ComputationalCell3D cell;
                cell.density = rho_mid;
                cell.temperature = T_mid;

                double const kp_grey = op_fid.CalcPlanckOpacity(cell);
                double const ks_grey = op_fid.CalcScatteringOpacity(cell);
                double const D_grey = op_fid.CalcDiffusionCoefficient(cell);
                Require(std::isfinite(kp_grey) && kp_grey > 0.0 &&
                        std::isfinite(ks_grey) && ks_grey > 0.0 &&
                        std::isfinite(D_grey) && D_grey > 0.0,
                        "Non-positive or non-finite grey opacity override on off-knot point");

                for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                    double const E_g = op_fid.energy_groups_center[g];
                    double const m_base = op_base.CalcFluxForceMultiplier(cell, E_g);
                    double const m_low = op_low.CalcFluxForceMultiplier(cell, E_g);
                    double const m_fid = op_fid.CalcFluxForceMultiplier(cell, E_g);
                    double const m_high = op_high.CalcFluxForceMultiplier(cell, E_g);
                    Require(m_base == 1.0 && m_base <= m_low && m_low <= m_fid && m_fid <= m_high,
                            "Off-knot UV bracket monotonicity failed on GLOW 12-group grid");
                    if (rho_mid >= 1.0e-8)
                        Require(m_high <= 1.0, "Off-knot dense LTE UV multiplier exceeded 1.0");
                }
            }
        }

        // Verify strict UV line-force boost ordering at RSG CSM ref (rho = 1.41e-14, T = 5.02 eV)
        // in Ly-alpha/EUV group g=4 [10.2, 13.6 eV] and HeI/UV group g=7 [24.59, 36.0 eV]
        ComputationalCell3D csm_ref;
        csm_ref.density = 1.4112576178114521e-14;
        csm_ref.temperature = 5.020413079245481 * TabulatedLineForceOpacity::kEvToKelvin;
        double const mf_ref_low_g4 = op_low.CalcFluxForceMultiplier(csm_ref, op_fid.energy_groups_center[4]);
        double const mf_ref_fid_g4 = op_fid.CalcFluxForceMultiplier(csm_ref, op_fid.energy_groups_center[4]);
        double const mf_ref_high_g4 = op_high.CalcFluxForceMultiplier(csm_ref, op_fid.energy_groups_center[4]);
        Require(1.0 < mf_ref_low_g4 && mf_ref_low_g4 < mf_ref_fid_g4 && mf_ref_fid_g4 < mf_ref_high_g4,
                "Expected strict UV ordering 1 < low < fiducial < high at CSM ref state (group 5: 10.2-13.6 eV)");

        // =====================================================================
        // Test 3: Native low-density (1e-17 g/cm^3) Thomson limit (< 2e-3) &
        //         out-of-range boundary clamping
        // =====================================================================
        double constexpr kappa_thomson_aag21 = 0.2 * (1.0 + 0.7438440171131704); // 0.3487688 cm^2/g
        double max_thomson_sp_rel_err_50_250 = 0.0;
        double max_thomson_sr_opt_rel_err_50_250 = 0.0;
        for (std::size_t j = 0; j < NT; ++j) {
            double const T_ev = T_grid_ev[j];
            ComputationalCell3D cell_low;
            cell_low.density = 1.0e-17;
            cell_low.temperature = T_grid_K[j];
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                double const E_g = op_fid.energy_groups_center[g];
                double const D = op_fid.CalcDiffusionCoefficient(cell_low, E_g);
                double const sa = op_fid.CalcAbsorptionOpacity(cell_low, E_g);
                double const ss = op_fid.CalcScatteringOpacity(cell_low, E_g);
                double const mf = op_fid.CalcFluxForceMultiplier(cell_low, E_g);
                Require(std::isfinite(D) && D > 0.0 &&
                        std::isfinite(sa) && sa > 0.0 &&
                        std::isfinite(ss) && ss > 0.0 &&
                        std::isfinite(mf) && mf >= 1.0,
                        "Non-finite or non-positive GLOW 12-group opacity at rho = 1e-17 g/cm^3");

                if (T_ev >= 50.0 && T_ev <= 250.0) {
                    double const kappa_s = ss / cell_low.density;
                    double const kappa_R = CG::speed_of_light / (3.0 * D * cell_low.density);
                    double const sp_err = std::abs(kappa_s - kappa_thomson_aag21) / kappa_thomson_aag21;
                    double const sr_err = std::abs(kappa_R - kappa_thomson_aag21) / kappa_thomson_aag21;
                    if (g < 11) {
                        // Groups 0..10 (0.01..300 eV) are strictly non-relativistic Thomson
                        max_thomson_sp_rel_err_50_250 = std::max(max_thomson_sp_rel_err_50_250, sp_err);
                    } else {
                        // Group 11 (300..1e5 eV) exhibits physical Klein-Nishina reduction (< 1%)
                        Require(sp_err < 1.0e-2 && kappa_s <= kappa_thomson_aag21 * 1.005,
                                "Hard X-ray group outside physical Klein-Nishina range at rho = 1e-17");
                    }
                    if (g < 8)
                        max_thomson_sr_opt_rel_err_50_250 = std::max(max_thomson_sr_opt_rel_err_50_250, sr_err);
                }
            }
        }
        Require(max_thomson_sp_rel_err_50_250 < 2.0e-3,
                "Low-density (1e-17 g/cm^3) GLOW 12-group Thomson scattering error exceeded 2e-3");
        Require(max_thomson_sr_opt_rel_err_50_250 < 5.0e-3,
                "Low-density (1e-17 g/cm^3) GLOW 12-group optical/UV Rosseland Thomson error exceeded 5e-3");

        // Boundary clamping (below rho_min / T_min and above rho_max / T_max)
        {
            ComputationalCell3D at_min, below_min, at_max, above_max;
            at_min.density = rho_grid.front();
            at_min.temperature = T_grid_K.front();
            below_min.density = 1.0e-20;
            below_min.temperature = 1000.0;
            at_max.density = rho_grid.back();
            at_max.temperature = T_grid_K.back();
            above_max.density = 1.0e5;
            above_max.temperature = 5.0e9;

            double const E4 = op_fid.energy_groups_center[4];
            double const ks_min = op_fid.CalcScatteringOpacity(at_min, E4) / at_min.density;
            double const ks_below = op_fid.CalcScatteringOpacity(below_min, E4) / below_min.density;
            Require(std::abs(ks_below - ks_min) / ks_min < 1e-14 &&
                    op_fid.CalcFluxForceMultiplier(below_min, E4) == op_fid.CalcFluxForceMultiplier(at_min, E4),
                    "Below-table clamping failed on GLOW 12-group table");

            double const ks_max = op_fid.CalcScatteringOpacity(at_max, E4) / at_max.density;
            double const ks_above = op_fid.CalcScatteringOpacity(above_max, E4) / above_max.density;
            Require(std::abs(ks_above - ks_max) / ks_max < 1e-14 &&
                    op_fid.CalcFluxForceMultiplier(above_max, E4) == op_fid.CalcFluxForceMultiplier(at_max, E4),
                    "Above-table clamping failed on GLOW 12-group table");
        }

        // =====================================================================
        // Test 4: End-to-end 12-group MultigroupDiffusion::PostCG cold optically
        //         thin CSM breakout flash test (np=1 & np=4, OMP_NUM_THREADS=1 & 4)
        // =====================================================================
        std::size_t constexpr Nx = 32;
        double constexpr L_x = 3.2e14;
        double constexpr dx = L_x / static_cast<double>(Nx);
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

        IdealGas eos(5.0 / 3.0, CG::boltzmann_constant / (1.67e-24 * (5.0 / 3.0 - 1.0)), 1.0, 0.0);
        std::size_t const N = tess.GetPointNo();
        std::vector<ComputationalCell3D> init_cells(N);
        std::vector<Conserved3D> init_extensives(N);

        // Cold-radiation optically thin ionized RSG CSM state (rho=1.41e-14 g/cm^3, T=5.02 eV,
        // tau_cell ~ 0.05 << 1, cold Eg_vol_floor = 1e-16) hit by T_flash = 5e4 K breakout flash.
        double constexpr rho_csm = 1.4112576178114521e-14;
        double const T_csm = 5.020413079245481 * TabulatedLineForceOpacity::kEvToKelvin;
        double constexpr T_flash = 5.0e4;
        double constexpr Eg_vol_floor = 1.0e-16;
        double constexpr dt_cgs = 100.0;

        for (std::size_t i = 0; i < N; ++i) {
            ComputationalCell3D& c = init_cells[i];
            c.ID = static_cast<std::size_t>(std::llround(tess.GetMeshPoint(i).x / dx - 0.5));
            c.density = rho_csm;
            c.temperature = T_csm;
            c.velocity = Vector3D(0.0, 0.0, 0.0);
            c.internal_energy = eos.dT2e(c.density, c.temperature, c.tracers, ComputationalCell3D::tracerNames);
            c.pressure = eos.de2p(c.density, c.internal_energy, c.tracers, ComputationalCell3D::tracerNames);
            double erad_sum = 0.0;
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                c.Eg[g] = Eg_vol_floor / rho_csm;
                erad_sum += c.Eg[g];
            }
            c.Erad = erad_sum;
            PrimitiveToConserved(c, tess.GetVolume(i), init_extensives[i]);
        }

        BreakoutFlashBoundary boundary(T_flash, op_fid.energy_groups_center, op_fid.energy_groups_boundary);

        StepOutcome const run_prestep = Run12GroupStep(tess, eos, op_base, boundary, init_cells, init_extensives, dt_cgs, /*use_prestep_limiter=*/true);
        StepOutcome const run_none = Run12GroupStep(tess, eos, op_none, boundary, init_cells, init_extensives, dt_cgs);
        StepOutcome const run_base = Run12GroupStep(tess, eos, op_base, boundary, init_cells, init_extensives, dt_cgs);
        StepOutcome const run_low  = Run12GroupStep(tess, eos, op_low,  boundary, init_cells, init_extensives, dt_cgs);
        StepOutcome const run_fid  = Run12GroupStep(tess, eos, op_fid,  boundary, init_cells, init_extensives, dt_cgs);
        StepOutcome const run_high = Run12GroupStep(tess, eos, op_high, boundary, init_cells, init_extensives, dt_cgs);

        double max_A_diff = 0.0, max_b_diff = 0.0, max_x0_diff = 0.0;
        for (StepOutcome const* other : {&run_none, &run_low, &run_fid, &run_high}) {
            double a_d = 0.0, b_d = 0.0, x_d = 0.0;
            CompareMatricesExact(run_base.matrix_A, run_base.matrix_idx, run_base.rhs_b, run_base.init_x0,
                                 other->matrix_A, other->matrix_idx, other->rhs_b, other->init_x0,
                                 a_d, b_d, x_d);
            max_A_diff = std::max(max_A_diff, a_d);
            max_b_diff = std::max(max_b_diff, b_d);
            max_x0_diff = std::max(max_x0_diff, x_d);
        }

        double max_Eg_diff_across_brackets = 0.0;
        double max_none_vs_base_dP_diff = 0.0;
        double max_prestep_force_over_fs = 0.0;
        double const eg_floor = std::numeric_limits<double>::min() * 1e100;
        for (std::size_t i = 0; i < N; ++i) {
            max_none_vs_base_dP_diff = std::max(
                max_none_vs_base_dP_diff,
                abs(run_none.extensives[i].momentum - run_base.extensives[i].momentum));

            double fs_bound = 0.0;
            double const volume = tess.GetVolume(i);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                double const e_base = run_base.new_Eg[i * ENERGY_GROUPS_NUM + g];
                for (StepOutcome const* other : {&run_none, &run_low, &run_fid, &run_high}) {
                    double const e_other = other->new_Eg[i * ENERGY_GROUPS_NUM + g];
                    max_Eg_diff_across_brackets = std::max(
                        max_Eg_diff_across_brackets,
                        std::abs(e_other - e_base));
                }
                double const D = op_base.CalcDiffusionCoefficient(run_base.cells_cgs[i], op_base.energy_groups_center[g]);
                double const sigma_R = CG::speed_of_light / (3.0 * D);
                fs_bound += volume * sigma_R * std::max(run_prestep.new_Eg[i * ENERGY_GROUPS_NUM + g], eg_floor);
            }
            if (fs_bound > 0.0) {
                double const force_pre = abs(run_prestep.extensives[i].momentum) / dt_cgs;
                max_prestep_force_over_fs = std::max(max_prestep_force_over_fs, force_pre / fs_bound);
            }
        }
        max_Eg_diff_across_brackets = GlobalMax(max_Eg_diff_across_brackets);
        max_none_vs_base_dP_diff = GlobalMax(max_none_vs_base_dP_diff);
        max_prestep_force_over_fs = GlobalMax(max_prestep_force_over_fs);

        Require(max_A_diff == 0.0 && max_b_diff == 0.0 && max_x0_diff == 0.0,
                "GLOW 12-group UV line-force bracket altered BuildMatrix transport D_g / A / b");
        Require(max_Eg_diff_across_brackets == 0.0,
                "GLOW 12-group UV line-force bracket altered solved post-step Eg_new");
        Require(max_none_vs_base_dP_diff == 0.0,
                "Empty UV bracket and baseline_continuum produced different momentum impulses");
        Require(max_prestep_force_over_fs > 2.0,
                "Pre-step limiter check did not exceed free-streaming bound (regime not optically thin flash)");

        double err_base = 0.0, fce_base = 0.0, ffs_base = 0.0, R_base = 0.0, dPx_base = 0.0;
        double err_low  = 0.0, fce_low  = 0.0, ffs_low  = 0.0, R_low  = 0.0, dPx_low  = 0.0;
        double err_fid  = 0.0, fce_fid  = 0.0, ffs_fid  = 0.0, R_fid  = 0.0, dPx_fid  = 0.0;
        double err_high = 0.0, fce_high = 0.0, ffs_high = 0.0, R_high = 0.0, dPx_high = 0.0;

        CheckPostStepImpulseAnalytic(tess, boundary, op_base, run_base, dt_cgs, err_base, fce_base, ffs_base, R_base, dPx_base);
        CheckPostStepImpulseAnalytic(tess, boundary, op_low,  run_low,  dt_cgs, err_low,  fce_low,  ffs_low,  R_low,  dPx_low);
        CheckPostStepImpulseAnalytic(tess, boundary, op_fid,  run_fid,  dt_cgs, err_fid,  fce_fid,  ffs_fid,  R_fid,  dPx_fid);
        CheckPostStepImpulseAnalytic(tess, boundary, op_high, run_high, dt_cgs, err_high, fce_high, ffs_high, R_high, dPx_high);

        double const max_postcg_analytic_err = std::max({err_base, err_low, err_fid, err_high});
        double const max_flux_over_cE = std::max({fce_base, fce_low, fce_fid, fce_high});
        double const max_force_over_fs = std::max({ffs_base, ffs_low, ffs_fid, ffs_high});
        double const max_R_new = std::max({R_base, R_low, R_fid, R_high});

        Require(max_postcg_analytic_err < 1e-14,
                "12-group PostCG impulse did not match exact Levermore-Pomraning analytic formula within 1e-14");
        Require(max_flux_over_cE > 0.5 && max_flux_over_cE <= 1.0,
                "12-group PostCG violated free-streaming flux limit |F_g| <= c E_{g,new}");
        Require(max_force_over_fs > 0.5 && max_force_over_fs <= 1.0,
                "12-group PostCG violated free-streaming force bound sum_g M_{F,g} V sigma_{R,g} E_{g,new}");
        Require(max_R_new > 10.0,
                "12-group breakout test regime not strongly optically thin (R_new <= 10)");
        Require(dPx_base > 0.0 && dPx_base < dPx_low && dPx_low < dPx_fid && dPx_fid < dPx_high,
                "Expected strict monotonic 12-group total impulse scaling 0 < base < low < fiducial < high");

        double const boost_low = dPx_low / dPx_base;
        double const boost_fid = dPx_fid / dPx_base;
        double const boost_high = dPx_high / dPx_base;
        Require(boost_low > 1.2 && boost_fid > 1.5 && boost_high > 2.0,
                "12-group GLOW-CAK UV line-force impulse boost ratios below expected physical regime");

        if (rank == 0) {
            std::cout << std::scientific << std::setprecision(12)
                      << "GLOW_12GROUP_OPACITY_POSTCG_PASS"
                      << " nprocs=" << nprocs
                      << " groups=" << op_fid.numGroups()
                      << " knots=" << total_knots
                      << " max_knot_rel_err=" << max_knot_rel_err
                      << " dense_lte_max_MF=" << max_dense_lte_mf
                      << " thomson_sp_rel_err=" << max_thomson_sp_rel_err_50_250
                      << " thomson_sr_opt_rel_err=" << max_thomson_sr_opt_rel_err_50_250
                      << " csm_ref_MF_g5=" << mf_ref_low_g4 << "," << mf_ref_fid_g4 << "," << mf_ref_high_g4
                      << " matrix_A_diff=" << max_A_diff
                      << " rhs_b_diff=" << max_b_diff
                      << " Eg_new_diff=" << max_Eg_diff_across_brackets
                      << " postcg_analytic_rel_err=" << max_postcg_analytic_err
                      << " max_flux_over_cE=" << max_flux_over_cE
                      << " max_force_over_fs=" << max_force_over_fs
                      << " prestep_force_over_fs=" << max_prestep_force_over_fs
                      << " max_R_new=" << max_R_new
                      << " dPx_base=" << dPx_base
                      << " boost_low=" << boost_low
                      << " boost_fid=" << boost_fid
                      << " boost_high=" << boost_high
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
