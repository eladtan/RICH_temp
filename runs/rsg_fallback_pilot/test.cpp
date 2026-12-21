#include "runs/rsg_fallback_pilot/rsg_profile_loader.hpp"
#include "runs/rsg_fallback_pilot/saha_eos.hpp"

#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/MassTransferTracker.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/Lagrangian3D.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/PhysicsStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/TabulatedLineForceOpacity.hpp"
#include "source/3D/radiation/MultiSnapshotLineDriver.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include "source/misc/utils.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

#include <unistd.h>

namespace
{

static_assert(MAX_TRACERS >= 8, "rsg_fallback_pilot requires MAX_TRACERS >= 8");
static_assert(ENERGY_GROUPS_NUM >= 4, "rsg_fallback_pilot requires ENERGY_GROUPS_NUM >= 4");

std::string const kDefaultBoundProfile =
    "/home/elads/rsg_fallback/models/profiles/bound_pulsator_vs18.h5";
std::string const kDefaultWindProfile =
    "/home/elads/rsg_fallback/models/profiles/slow_acc_wind_2e-3.h5";
std::string const kDefaultOpacityDir10g =
    "/home/elads/rsg_fallback/opacity/tables_glow";
std::string const kDefaultOpacityDir12g =
    "/home/elads/rsg_fallback/opacity/tables_glow/variants/rsg_ion_12g";

struct PilotConfig
{
    std::string mode = "smoke"; // "smoke", "control", "breakout", "passive_fate_check"
    std::string profile_path = kDefaultBoundProfile;
    std::string wind_profile_path = kDefaultWindProfile;
    std::string out_dir;
    std::string plume_json_path;
    std::string opacity_dir;
    std::string uv_bracket = "fiducial_uv_cak";
    std::string eos_mode = "saha"; // "saha" or "ideal"
    std::string mesh_motion = "eulerian"; // "eulerian", "hybrid_ale", "round", or "lagrangian"
    std::string time_stepping = "global"; // "global", "individual", or "adaptive"

    std::size_t n_shells = 0;         // 0 => mode default (10 in smoke, 16 in control/breakout)
    std::size_t n_ang = 0;            // 0 => mode default (24 in smoke, 40 in control/breakout)
    std::size_t cycles = 0;           // 0 => mode default (6 in smoke, 12 in control/breakout)
    std::size_t tracers_per_cell = 0; // 0 => mode default (4 in smoke, 8 in control/breakout)

    double r_max_cm = 0.0;            // <= 0 => r_max_rstar * R_star (or 4.5 * R_star)
    double r_max_rstar = 0.0;         // > 0 => r_max_rstar * R_star when r_max_cm <= 0
    double r_soft_frac = 0.03;        // Plummer gravity softening radius / R_star
    double e_exp_erg = 1.0e51;
    double cfl = 0.25;
    double t_end_s = 0.0;             // <= 0 => disabled (run full --cycles)
    double snapshot_interval_s = 0.0; // > 0 => periodic snapshots in <out_dir>/snapshots/
    std::size_t snapshot_every = 0;   // > 0 => periodic snapshots every N cycles in <out_dir>/snapshots/
    bool enable_plumes = true;
    bool uv_line_force = true;
    bool run_line_driver = false;
    bool run_line_driver_set = false;
    bool opacity_dir_set = false;
};

void AssertTrue(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error("RSG_PILOT ASSERTION FAILED: " + msg);
}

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

std::string GetEnvString(char const* name, std::string const& fallback)
{
    char const* val = std::getenv(name);
    if (val == nullptr || val[0] == '\0')
        return fallback;
    return std::string(val);
}

bool ParseBoolString(std::string const& s)
{
    return !(s == "0" || s == "false" || s == "FALSE" || s == "off" || s == "no");
}

PilotConfig ParsePilotConfig(int argc, char* argv[])
{
    PilotConfig cfg;
    cfg.mode = GetEnvString("RSG_PILOT_MODE", cfg.mode);
    cfg.profile_path = GetEnvString("RSG_PILOT_PROFILE", cfg.profile_path);
    cfg.wind_profile_path = GetEnvString("RSG_PILOT_WIND_PROFILE", cfg.wind_profile_path);
    cfg.out_dir = GetEnvString("RSG_PILOT_OUT_DIR", cfg.out_dir);
    cfg.plume_json_path = GetEnvString("RSG_PILOT_PLUME_JSON", cfg.plume_json_path);
    if (char const* v_op = std::getenv("RSG_PILOT_OPACITY_DIR"); v_op != nullptr)
    {
        cfg.opacity_dir = v_op;
        cfg.opacity_dir_set = true;
    }
    cfg.uv_bracket = GetEnvString("RSG_PILOT_UV_BRACKET", cfg.uv_bracket);
    cfg.eos_mode = GetEnvString("RSG_PILOT_EOS", cfg.eos_mode);
    cfg.mesh_motion = GetEnvString("RSG_PILOT_MESH_MOTION", cfg.mesh_motion);
    cfg.time_stepping = GetEnvString("RSG_PILOT_TIME_STEPPING", cfg.time_stepping);
    if (std::string v = GetEnvString("RSG_PILOT_R_SOFT_FRAC", ""); !v.empty())
        cfg.r_soft_frac = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_RUN_LINE_DRIVER", ""); !v.empty())
    {
        cfg.run_line_driver = ParseBoolString(v);
        cfg.run_line_driver_set = true;
    }

    if (std::string v = GetEnvString("RSG_PILOT_N_SHELLS", ""); !v.empty())
        cfg.n_shells = static_cast<std::size_t>(std::stoull(v));
    if (std::string v = GetEnvString("RSG_PILOT_N_ANG", ""); !v.empty())
        cfg.n_ang = static_cast<std::size_t>(std::stoull(v));
    if (std::string v = GetEnvString("RSG_PILOT_CYCLES", ""); !v.empty())
        cfg.cycles = static_cast<std::size_t>(std::stoull(v));
    if (std::string v = GetEnvString("RSG_PILOT_TRACERS_PER_CELL", ""); !v.empty())
        cfg.tracers_per_cell = static_cast<std::size_t>(std::stoull(v));
    if (std::string v = GetEnvString("RSG_PILOT_R_MAX", ""); !v.empty())
        cfg.r_max_cm = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_R_MAX_RSTAR", ""); !v.empty())
        cfg.r_max_rstar = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_E_EXP", ""); !v.empty())
        cfg.e_exp_erg = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_T_END_S", ""); !v.empty())
        cfg.t_end_s = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_SNAPSHOT_INTERVAL_S", ""); !v.empty())
        cfg.snapshot_interval_s = std::stod(v);
    if (std::string v = GetEnvString("RSG_PILOT_SNAPSHOT_EVERY", ""); !v.empty())
        cfg.snapshot_every = static_cast<std::size_t>(std::stoull(v));
    if (std::string v = GetEnvString("RSG_PILOT_PLUMES", ""); !v.empty())
        cfg.enable_plumes = ParseBoolString(v);
    if (std::string v = GetEnvString("RSG_PILOT_UV_LINE_FORCE", ""); !v.empty())
        cfg.uv_line_force = ParseBoolString(v);

    for (int i = 1; i < argc; ++i)
    {
        std::string const arg(argv[i]);
        auto parse_flag = [&](std::string const& prefix, std::string& val) -> bool {
            if (arg.rfind(prefix, 0) == 0)
            {
                val = arg.substr(prefix.size());
                return true;
            }
            return false;
        };
        std::string val;
        if (parse_flag("--mode=", val))
            cfg.mode = val;
        else if (parse_flag("--profile=", val))
            cfg.profile_path = val;
        else if (parse_flag("--wind_profile=", val))
            cfg.wind_profile_path = val;
        else if (parse_flag("--out_dir=", val))
            cfg.out_dir = val;
        else if (parse_flag("--plume_json=", val))
            cfg.plume_json_path = val;
        else if (parse_flag("--opacity_dir=", val))
        {
            cfg.opacity_dir = val;
            cfg.opacity_dir_set = true;
        }
        else if (parse_flag("--uv_bracket=", val))
            cfg.uv_bracket = val;
        else if (parse_flag("--eos=", val))
            cfg.eos_mode = val;
        else if (parse_flag("--mesh_motion=", val))
            cfg.mesh_motion = val;
        else if (parse_flag("--time_stepping=", val))
            cfg.time_stepping = val;
        else if (parse_flag("--r_soft_frac=", val))
            cfg.r_soft_frac = std::stod(val);
        else if (parse_flag("--run_line_driver=", val))
        {
            cfg.run_line_driver = ParseBoolString(val);
            cfg.run_line_driver_set = true;
        }
        else if (parse_flag("--n_shells=", val))
            cfg.n_shells = static_cast<std::size_t>(std::stoull(val));
        else if (parse_flag("--n_ang=", val))
            cfg.n_ang = static_cast<std::size_t>(std::stoull(val));
        else if (parse_flag("--cycles=", val))
            cfg.cycles = static_cast<std::size_t>(std::stoull(val));
        else if (parse_flag("--tracers_per_cell=", val))
            cfg.tracers_per_cell = static_cast<std::size_t>(std::stoull(val));
        else if (parse_flag("--r_max=", val))
            cfg.r_max_cm = std::stod(val);
        else if (parse_flag("--r_max_rstar=", val) || parse_flag("--r-max-rstar=", val))
            cfg.r_max_rstar = std::stod(val);
        else if (parse_flag("--e_exp=", val))
            cfg.e_exp_erg = std::stod(val);
        else if (parse_flag("--cfl=", val))
            cfg.cfl = std::stod(val);
        else if (parse_flag("--t_end_s=", val))
            cfg.t_end_s = std::stod(val);
        else if (parse_flag("--snapshot_interval_s=", val))
            cfg.snapshot_interval_s = std::stod(val);
        else if (parse_flag("--snapshot_every=", val))
            cfg.snapshot_every = static_cast<std::size_t>(std::stoull(val));
        else if (parse_flag("--plumes=", val))
            cfg.enable_plumes = ParseBoolString(val);
        else if (parse_flag("--uv_line_force=", val))
            cfg.uv_line_force = ParseBoolString(val);
        else
            throw std::invalid_argument("Unknown CLI option: " + arg);
    }

    bool const is_smoke = (cfg.mode == "smoke");
    if (cfg.n_shells == 0)
        cfg.n_shells = is_smoke ? 10 : 16;
    if (cfg.n_ang == 0)
        cfg.n_ang = is_smoke ? 24 : 40;
    if (cfg.cycles == 0)
        cfg.cycles = is_smoke ? 6 : 12;
    if (cfg.tracers_per_cell == 0)
        cfg.tracers_per_cell = is_smoke ? 4 : 8;
    if (!cfg.opacity_dir_set)
    {
        if (ENERGY_GROUPS_NUM == 12)
            cfg.opacity_dir = kDefaultOpacityDir12g;
        else if (ENERGY_GROUPS_NUM == 10)
            cfg.opacity_dir = kDefaultOpacityDir10g;
        else
            cfg.opacity_dir.clear();
    }
    if (!cfg.run_line_driver_set)
        cfg.run_line_driver = is_smoke;

    AssertTrue(cfg.mode == "smoke" || cfg.mode == "control" ||
                   cfg.mode == "breakout" || cfg.mode == "passive_fate_check",
               "mode must be smoke, control, breakout, or passive_fate_check");
    AssertTrue(cfg.eos_mode == "saha" || cfg.eos_mode == "ideal",
               "eos must be saha or ideal");
    AssertTrue(cfg.mesh_motion == "eulerian" || cfg.mesh_motion == "hybrid_ale" ||
                   cfg.mesh_motion == "round" || cfg.mesh_motion == "lagrangian",
               "mesh_motion must be eulerian, hybrid_ale, round, or lagrangian");
    AssertTrue(cfg.time_stepping == "global" || cfg.time_stepping == "individual" ||
                   cfg.time_stepping == "adaptive",
               "time_stepping must be global, individual, or adaptive");
    AssertTrue(std::isfinite(cfg.r_max_rstar) && cfg.r_max_rstar >= 0.0,
               "r_max_rstar must be finite and >= 0");
    AssertTrue(cfg.r_soft_frac > 0.0 && cfg.r_soft_frac < 1.0,
               "r_soft_frac must be in (0, 1)");
    AssertTrue(cfg.n_shells >= 6, "n_shells must be >= 6");
    AssertTrue(cfg.n_ang >= 12, "n_ang must be >= 12");
    AssertTrue(cfg.cycles >= 1, "cycles must be >= 1");
    AssertTrue(cfg.cfl > 0.0 && cfg.cfl < 1.0, "cfl must be in (0, 1)");
    AssertTrue(std::isfinite(cfg.t_end_s) && cfg.t_end_s >= 0.0,
               "t_end_s must be finite and >= 0");
    AssertTrue(std::isfinite(cfg.snapshot_interval_s) && cfg.snapshot_interval_s >= 0.0,
               "snapshot_interval_s must be finite and >= 0");
    return cfg;
}

// Conservative central gravity source matching the profile's radial enclosed mass M_enc(r)
// with smooth Plummer-like cubic softening inside r_soft.
class RadialProfileGravity3D final : public Acceleration3D
{
public:
    RadialProfileGravity3D(rsg_pilot::RSGProfile1D const& profile, double r_soft_cm)
        : profile_(profile),
          r_soft_cubed_(r_soft_cm * r_soft_cm * r_soft_cm)
    {}

    bool SupportsIndividualTargetEvaluation(void) const override { return true; }

    Vector3D EvalAtPoint(Vector3D const& p) const
    {
        double const r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (r2 <= 0.0)
            return Vector3D(0.0, 0.0, 0.0);
        double const r = std::sqrt(r2);
        double const m_enc = rsg_pilot::InterpolateEnclosedMass(profile_, r);
        double const denom = r2 * r + r_soft_cubed_;
        double const factor = -rsg_pilot::kGravitationalConstant * m_enc / denom;
        return Vector3D(p.x * factor, p.y * factor, p.z * factor);
    }

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& /*cells*/,
                    const vector<Conserved3D>& /*fluxes*/,
                    const double /*time*/,
                    vector<Vector3D>& acc) const override
    {
        std::size_t const n = tess.GetPointNo();
        acc.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            acc[i] = EvalAtPoint(tess.GetCellCM(i));
    }

    void EvaluateIndividualTargets(
        std::pair<Vector3D, Vector3D> const& /*bounds*/,
        vector<Vector3D> const& /*source_points*/,
        vector<double> const& /*source_masses*/,
        vector<std::uint64_t> const& /*source_ids*/,
        vector<Vector3D> const& target_points,
        vector<ComputationalCell3D> const& /*target_cells*/,
        double /*time*/,
        vector<Vector3D>& acc) const override
    {
        acc.resize(target_points.size());
        for (std::size_t i = 0; i < target_points.size(); ++i)
            acc[i] = EvalAtPoint(target_points[i]);
    }

private:
    rsg_pilot::RSGProfile1D const& profile_;
    double r_soft_cubed_;
};

// Core- and boundary-clamped ALE point motion:
//   - w_i = 0 for r <= 0.25 R_* (explosion core) and r >= 0.99 r_outer (guard shell)
//   - smooth C^1 cubic smoothstep ramp 0 -> 1 on [0.25, 0.50] R_*
//   - smooth C^1 cubic smoothstep taper 1 -> 0 on [0.92, 0.99] r_outer
//   - pure Lagrangian (w_i = v_i) across [0.50 R_*, 0.92 r_outer]
//   - honors "freeze_mesh" stickers strictly (w_i = 0).
class RadialDampedALE3D final : public PointMotion3D
{
public:
    RadialDampedALE3D(double r_star_cm, double r_outer_cm, std::size_t freeze_sticker_slot)
        : r_core_lo_(0.25 * r_star_cm),
          r_core_hi_(0.50 * r_star_cm),
          r_out_lo_(0.92 * r_outer_cm),
          r_out_hi_(0.99 * r_outer_cm),
          freeze_slot_(freeze_sticker_slot)
    {}

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    double /*time*/,
                    vector<Vector3D>& res) const override
    {
        std::size_t const n = tess.GetPointNo();
        res.resize(n);
        auto smoothstep = [](double x) noexcept -> double {
            double const t = std::clamp(x, 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        for (std::size_t i = 0; i < n; ++i)
        {
            if (freeze_slot_ < MAX_STICKERS && cells[i].stickers[freeze_slot_])
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            Vector3D const p = tess.GetMeshPoint(i);
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r <= r_core_lo_ || r >= r_out_hi_)
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            double alpha = 1.0;
            if (r < r_core_hi_)
                alpha = smoothstep((r - r_core_lo_) / (r_core_hi_ - r_core_lo_));
            else if (r > r_out_lo_)
                alpha = smoothstep((r_out_hi_ - r) / (r_out_hi_ - r_out_lo_));
            res[i] = cells[i].velocity * alpha;
        }
    }

    bool MovedPoints() const override { return true; }

private:
    double r_core_lo_;
    double r_core_hi_;
    double r_out_lo_;
    double r_out_hi_;
    std::size_t freeze_slot_;
};

// Multigroup RSG + CSM opacity model (Thomson scattering + Kramers free-free/bound-free
// absorption + UV bound-bound line-force multiplier M_F for PostCG momentum deposition).
class RSGMultigroupOpacity final : public OpacityCalculator
{
public:
    RSGMultigroupOpacity(double kappa_es_cgs,
                         double X_H,
                         double Y_He,
                         std::vector<double> const& group_centers,
                         std::vector<double> const& group_boundaries,
                         bool uv_line_force_enabled)
        : kappa_es_(kappa_es_cgs),
          X_H_(X_H),
          Y_He_(Y_He),
          uv_line_force_enabled_(uv_line_force_enabled)
    {
        energy_groups_center = group_centers;
        energy_groups_boundary = group_boundaries;
    }

    bool ComptonIncludedInTransport() const override { return true; }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double /*energy*/,
                                              double temperature) const override
    {
        double const rho = std::max(cell.density, 1e-30);
        double const T = std::max(temperature, 100.0);
        double const xe = rsg_pilot::ComputeElectronFractionSaha(rho, T, X_H_, Y_He_);
        // Keep a physical floor (0.1 * kappa_es) in cool outer CSM for numerical smoothness.
        double const kappa_s = kappa_es_ * std::max(xe, 0.1);
        return std::max(rho * kappa_s, 1e-30);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, 0.0, cell.temperature);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double temperature) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, 0.0, temperature);
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double energy,
                                              double temperature) const override
    {
        double const rho = std::max(cell.density, 1e-30);
        double const T = std::max(temperature, 100.0);
        double const E_erg = std::max(energy, 0.01 * rsg_pilot::kEvToErg);
        double const E_ref = 10.0 * rsg_pilot::kEvToErg;

        double const x = E_erg / (rsg_pilot::kBoltzmannConstant * T);
        double const stim = (x < 1e-6) ? x : (1.0 - std::exp(-std::min(x, 700.0)));
        double const kramers = 1.5e22 * rho * std::pow(T, -3.5) *
                               std::pow(E_ref / E_erg, 2.5) * std::max(stim, 1e-6);
        double const kappa_a = std::clamp(kramers, 1e-4 * kappa_es_, 100.0);
        return std::max(rho * kappa_a, 1e-30);
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        double const sig_a = CalcAbsorptionOpacity(cell, energy);
        double const sig_s = CalcScatteringOpacity(cell, energy);
        double const sig_tot = std::max(sig_a + sig_s, 1e-30);
        return rsg_pilot::kSpeedOfLight / (3.0 * sig_tot);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        double const mid_e = energy_groups_center.empty()
                                 ? (10.0 * rsg_pilot::kEvToErg)
                                 : energy_groups_center[energy_groups_center.size() / 2];
        return CalcDiffusionCoefficient(cell, mid_e);
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell,
                                          double temperature) const override
    {
        double const T = std::max(temperature, 100.0);
        double num = 0.0;
        double den = 0.0;
        for (std::size_t g = 0; g < energy_groups_center.size(); ++g)
        {
            double const bg = planck_integral::planck_energy_density_group_integral(
                energy_groups_boundary[g], energy_groups_boundary[g + 1], T);
            double const sig_a = CalcAbsorptionOpacityAtTemperature(cell, energy_groups_center[g], T);
            num += bg * sig_a;
            den += bg;
        }
        if (den > 0.0 && std::isfinite(num / den))
            return std::max(num / den, 1e-30);
        return CalcAbsorptionOpacityAtTemperature(cell, 10.0 * rsg_pilot::kEvToErg, T);
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
    }

    // UV bound-bound line-force opacity multiplier M_F >= 1.0 (used exclusively in PostCG).
    double CalcFluxForceMultiplier(ComputationalCell3D const& cell, double energy) const override
    {
        if (!uv_line_force_enabled_)
            return 1.0;
        double const E_ev = energy / rsg_pilot::kEvToErg;
        double const T = std::max(cell.temperature, 100.0);
        double const temp_decay = std::exp(-T / 1.5e5);
        if (E_ev >= 3.4 && E_ev < 13.6)
            return 1.0 + 0.8 * temp_decay;
        if (E_ev >= 13.6 && E_ev < 100.0)
            return 1.0 + 1.5 * temp_decay;
        return 1.0;
    }

private:
    double kappa_es_;
    double X_H_;
    double Y_He_;
    bool uv_line_force_enabled_;
};

// Zero-mutation diagnostic observer bracketed around RadiationStep inside Simulation::step()
// to isolate the exact MultigroupDiffusion::PostCG radiative velocity increment dv_rad.
struct RadAccelDiagnostics
{
    double max_dv_rad_all_cms = 0.0;
    double max_dv_rad_env_cms = 0.0;
    double max_dv_rad_csm_cms = 0.0;
    double mean_dv_rad_csm_cms = 0.0;
    double cumulative_mean_dv_rad_csm_cms = 0.0;
    double cumulative_max_dv_rad_env_cms = 0.0;
    double cumulative_max_dv_rad_csm_cms = 0.0;
    std::size_t n_rad_steps = 0;

    std::vector<Vector3D> pre_vel;
};

class RadAccelProbeStep final : public PhysicsStep
{
public:
    RadAccelProbeStep(Tessellation3D const& tess,
                      std::vector<ComputationalCell3D> const& cells,
                      std::vector<Conserved3D> const& extensives,
                      double r_star_cm,
                      double r_outer_phys_cm,
                      bool is_post,
                      RadAccelDiagnostics& diag)
        : tess_(tess),
          cells_(cells),
          extensives_(extensives),
          r_star_cm_(r_star_cm),
          r_outer_phys_cm_(r_outer_phys_cm),
          is_post_(is_post),
          diag_(diag)
    {}

    bool supportsIndividualTimeSteps(void) const override { return true; }

    void suggestIndividualTimeSteps(IndividualStepContext const& /*context*/,
                                    std::vector<double>& /*timeStepLimits*/) const override
    {}

    void stepIndividual(IndividualStepContext const& context) override
    {
        std::size_t const n_canon = cells_.size();
        if (!is_post_)
        {
            if (diag_.pre_vel.size() < n_canon)
                diag_.pre_vel.resize(n_canon);
            for (std::size_t const idx : context.active_indices)
            {
                if (idx < n_canon)
                    diag_.pre_vel[idx] = cells_[idx].velocity;
            }
            return;
        }

        double max_vals[3] = {0.0, 0.0, 0.0}; // all, env, csm
        double sum_vals[2] = {0.0, 0.0};      // sum_csm_m_dv, total_csm_mass
        bool const have_grav_pts = (context.gravity_source_points.size() >= n_canon);

        for (std::size_t const idx : context.active_indices)
        {
            if (idx >= n_canon || idx >= diag_.pre_vel.size())
                continue;
            Vector3D const p = have_grav_pts
                                   ? context.gravity_source_points[idx]
                                   : ((idx < tess_.GetPointNo()) ? tess_.GetCellCM(idx)
                                                                 : Vector3D(0.0, 0.0, 0.0));
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r <= 0.0)
                continue;
            Vector3D const dv = cells_[idx].velocity - diag_.pre_vel[idx];
            double const dv_r = (dv.x * p.x + dv.y * p.y + dv.z * p.z) / r;
            if (dv_r > max_vals[0])
                max_vals[0] = dv_r;
            if (r >= 0.25 * r_star_cm_ && r <= r_star_cm_)
            {
                if (dv_r > max_vals[1])
                    max_vals[1] = dv_r;
            }
            if (r > r_star_cm_ && r <= r_outer_phys_cm_)
            {
                if (dv_r > max_vals[2])
                    max_vals[2] = dv_r;
                double const m_i = (idx < extensives_.size()) ? extensives_[idx].mass : 0.0;
                sum_vals[0] += m_i * dv_r;
            }
        }
        // Denominator is full canonical CSM mass so summing partial events matches Global mean dv_rad.
        std::size_t const n_ext = std::min(n_canon, extensives_.size());
        for (std::size_t i = 0; i < n_ext; ++i)
        {
            Vector3D const p = have_grav_pts
                                   ? context.gravity_source_points[i]
                                   : ((i < tess_.GetPointNo()) ? tess_.GetCellCM(i)
                                                               : Vector3D(0.0, 0.0, 0.0));
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r > r_star_cm_ && r <= r_outer_phys_cm_)
                sum_vals[1] += extensives_[i].mass;
        }

#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, max_vals, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, sum_vals, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

        diag_.max_dv_rad_all_cms = max_vals[0];
        diag_.max_dv_rad_env_cms = max_vals[1];
        diag_.max_dv_rad_csm_cms = max_vals[2];
        diag_.mean_dv_rad_csm_cms = (sum_vals[1] > 0.0) ? (sum_vals[0] / sum_vals[1]) : 0.0;
        diag_.cumulative_mean_dv_rad_csm_cms += diag_.mean_dv_rad_csm_cms;
        diag_.cumulative_max_dv_rad_env_cms = std::max(diag_.cumulative_max_dv_rad_env_cms, max_vals[1]);
        diag_.cumulative_max_dv_rad_csm_cms = std::max(diag_.cumulative_max_dv_rad_csm_cms, max_vals[2]);
        ++diag_.n_rad_steps;
    }

    void step(double /*dt*/) override
    {
        std::size_t const n = tess_.GetPointNo();
        if (!is_post_)
        {
            diag_.pre_vel.resize(n);
            for (std::size_t i = 0; i < n; ++i)
                diag_.pre_vel[i] = cells_[i].velocity;
            return;
        }

        double local_max_all = 0.0;
        double local_max_env = 0.0;
        double local_max_csm = 0.0;
        double local_sum_csm = 0.0;
        double local_mass_csm = 0.0;

        for (std::size_t i = 0; i < n && i < diag_.pre_vel.size(); ++i)
        {
            Vector3D const p = tess_.GetCellCM(i);
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r <= 0.0)
                continue;
            Vector3D const dv = cells_[i].velocity - diag_.pre_vel[i];
            double const dv_r = (dv.x * p.x + dv.y * p.y + dv.z * p.z) / r;
            if (dv_r > local_max_all)
                local_max_all = dv_r;
            if (r >= 0.25 * r_star_cm_ && r <= r_star_cm_)
            {
                if (dv_r > local_max_env)
                    local_max_env = dv_r;
            }
            if (r > r_star_cm_ && r <= r_outer_phys_cm_)
            {
                if (dv_r > local_max_csm)
                    local_max_csm = dv_r;
                double const m_i = cells_[i].density * tess_.GetVolume(i);
                local_sum_csm += m_i * dv_r;
                local_mass_csm += m_i;
            }
        }

#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &local_max_all, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_max_env, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_max_csm, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_sum_csm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_mass_csm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

        diag_.max_dv_rad_all_cms = local_max_all;
        diag_.max_dv_rad_env_cms = local_max_env;
        diag_.max_dv_rad_csm_cms = local_max_csm;
        diag_.mean_dv_rad_csm_cms = (local_mass_csm > 0.0) ? (local_sum_csm / local_mass_csm) : 0.0;
        diag_.cumulative_mean_dv_rad_csm_cms += diag_.mean_dv_rad_csm_cms;
        diag_.cumulative_max_dv_rad_env_cms = std::max(diag_.cumulative_max_dv_rad_env_cms, local_max_env);
        diag_.cumulative_max_dv_rad_csm_cms = std::max(diag_.cumulative_max_dv_rad_csm_cms, local_max_csm);
        ++diag_.n_rad_steps;
    }

    double suggestTimeStep(void) const override { return std::numeric_limits<double>::max(); }
    std::string getName(void) const override { return is_post_ ? "rad_probe_post" : "rad_probe_pre"; }

#ifdef RICH_MPI
    bool allowRebalance(void) override { return false; }
    std::string getRequiredLB(void) const override { return ""; }
    std::vector<double> getLoadBalanceWeights(void) override
    {
        return std::vector<double>(tess_.GetPointNo(), 1.0);
    }
#endif

private:
    Tessellation3D const& tess_;
    std::vector<ComputationalCell3D> const& cells_;
    std::vector<Conserved3D> const& extensives_;
    double r_star_cm_;
    double r_outer_phys_cm_;
    bool is_post_;
    RadAccelDiagnostics& diag_;
};

void ClampTerminalTick(Simulation& simulation, double tf)
{
    if (GetTimeIntegrationMode(simulation) != TimeIntegrationMode::Individual)
        return;
    IndividualTimeStepScheduler* const sched = GetIndividualTimeStepScheduler(simulation);
    if (sched == nullptr || !sched->initialized())
        return;
    double const q = sched->timeQuantum();
    if (!(q > 0.0))
        return;
    long double const rel =
        (static_cast<long double>(tf) - static_cast<long double>(sched->timeOrigin())) /
        static_cast<long double>(q);
    if (rel <= 0.0L || rel >= 4.0e18L)
        return;
    std::uint64_t target = static_cast<std::uint64_t>(std::round(rel));
    long double const t_target =
        static_cast<long double>(sched->timeOrigin()) +
        static_cast<long double>(target) * static_cast<long double>(q);
    if (t_target < static_cast<long double>(tf) * (1.0L - 1.0e-12L))
        ++target;
    if (target > sched->currentTick())
        sched->clampToTerminalTick(target);
}

// Build 3D concentric spherical-shell Fibonacci Voronoi mesh with deterministic ordering.
// Returns global point list (populated on every rank so rank-invariant cell IDs match 1-to-1).
std::vector<Vector3D> BuildConcentricFibonacciPoints(double r_star_cm,
                                                     double r_outer_cm,
                                                     std::size_t n_shells,
                                                     std::size_t n_ang,
                                                     Vector3D& ll_out,
                                                     Vector3D& ur_out)
{
    double const L = 1.15 * r_outer_cm;
    ll_out = Vector3D(-L, -L, -L);
    ur_out = Vector3D(L, L, L);

    std::vector<Vector3D> pts;
    double const golden_angle = rsg_pilot::kPi * (3.0 - std::sqrt(5.0));

    auto append_shell = [&](double r_shell, std::size_t count, std::size_t shell_idx) {
        double const twist = 1.137 * static_cast<double>(shell_idx);
        for (std::size_t k = 0; k < count; ++k)
        {
            double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(count);
            double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
            double const phi = golden_angle * static_cast<double>(k) + twist;
            // Tiny deterministic radial jitter breaks >4-point co-spherical Delaunay degeneracies.
            double const jitter = 1.0 + 1.0e-4 * std::sin(2.3 * static_cast<double>(k) +
                                                          1.7 * static_cast<double>(shell_idx));
            double const r = r_shell * jitter;
            pts.emplace_back(r * sin_t * std::cos(phi), r * sin_t * std::sin(phi), r * z);
        }
    };

    // Inner core cluster well inside 0.25 * R_star.
    append_shell(0.08 * r_star_cm, 6, 0);

    // Split radial shells between stellar interior [0.12, 0.96]*R_star and CSM [1.06*R_star, r_outer].
    std::size_t const n_in = std::max<std::size_t>(3, (n_shells * 4) / 10);
    std::size_t const n_out = std::max<std::size_t>(3, n_shells - n_in);

    double const r_in_lo = 0.12 * r_star_cm;
    double const r_in_hi = 0.96 * r_star_cm;
    for (std::size_t s = 0; s < n_in; ++s)
    {
        double const frac = (n_in > 1) ? (static_cast<double>(s) / static_cast<double>(n_in - 1)) : 0.0;
        double const r_s = r_in_lo * std::pow(r_in_hi / r_in_lo, frac);
        append_shell(r_s, n_ang, 1 + s);
    }

    double const r_csm_lo = 1.06 * r_star_cm;
    double const r_csm_hi = std::max(r_outer_cm, 1.5 * r_star_cm);
    for (std::size_t s = 0; s < n_out; ++s)
    {
        double const frac = (n_out > 1) ? (static_cast<double>(s) / static_cast<double>(n_out - 1)) : 0.0;
        double const r_s = r_csm_lo * std::pow(r_csm_hi / r_csm_lo, frac);
        append_shell(r_s, n_ang, 1 + n_in + s);
    }

    // Outer guard shell inside [-L, L]^3 so physical CSM cells at r <= r_outer are well-bounded.
    append_shell(1.07 * r_csm_hi, n_ang, 1 + n_in + n_out);

    return pts;
}

std::vector<double> BuildEnergyGroupBoundaries(std::size_t G)
{
    std::vector<double> edges(G + 1, 0.0);
    if (G == 4)
    {
        // IR/Optical (0.01-3.4 eV), Balmer/FUV (3.4-13.6 eV), Lyman/EUV (13.6-100 eV), X-ray (0.1-100 keV).
        edges[0] = 0.01 * rsg_pilot::kEvToErg;
        edges[1] = 3.4 * rsg_pilot::kEvToErg;
        edges[2] = 13.6 * rsg_pilot::kEvToErg;
        edges[3] = 100.0 * rsg_pilot::kEvToErg;
        edges[4] = 1.0e5 * rsg_pilot::kEvToErg;
        return edges;
    }
    double const emin = 0.01 * rsg_pilot::kEvToErg;
    double const emax = 1.0e5 * rsg_pilot::kEvToErg;
    edges[0] = emin;
    for (std::size_t g = 0; g < G; ++g)
        edges[g + 1] = emin * std::pow(emax / emin, static_cast<double>(g + 1) / static_cast<double>(G));
    return edges;
}

// Solve rho * eos.dT2e(rho, T) + a * T^4 = u_target for T > 0 robustly via Newton-bisection.
double SolveGasPlusRadTemperature(EquationOfState const& eos,
                                  double rho,
                                  double u_target,
                                  double T_guess,
                                  tvector const& tracers,
                                  std::vector<std::string> const& tracer_names)
{
    double const a_rad = rsg_pilot::kRadiationConstant;
    auto f = [&](double T) -> double {
        double const T2 = T * T;
        return rho * eos.dT2e(rho, T, tracers, tracer_names) + a_rad * T2 * T2 - u_target;
    };
    double lo = 50.0;
    double hi = std::max(T_guess * 2.0, std::pow(std::max(u_target, 1e-30) / a_rad, 0.25) * 1.5);
    while (f(hi) < 0.0)
        hi *= 2.0;
    double T = std::clamp(T_guess, lo, hi);
    for (int iter = 0; iter < 64; ++iter)
    {
        double const T2 = T * T;
        double const val = f(T);
        if (val > 0.0)
            hi = T;
        else
            lo = T;
        if (std::abs(val) <= 1e-13 * std::max(u_target, 1.0) || (hi - lo) <= 1e-13 * hi)
            break;
        double const deriv = eos.dT2cv(rho, T, tracers, tracer_names) + 4.0 * a_rad * T2 * T;
        double const T_next = T - val / std::max(deriv, 1e-300);
        if (T_next > lo && T_next < hi)
            T = T_next;
        else
            T = 0.5 * (lo + hi);
    }
    return T;
}

struct PackedSnapshotCell
{
    std::uint64_t cell_id = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double r = 0.0;
    double volume = 0.0;
    double density = 0.0;
    double temperature = 0.0;
    double T_rad = 0.0;
    double u_rad = 0.0;
    double u_euv_54ev = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double vz = 0.0;
    double v_r = 0.0;
    double x_e = 0.0;
    double X_H = 0.0;
    double Y_He = 0.0;
    double fates[rsg_pilot::kFateCount]{};
};
static_assert(std::is_trivially_copyable_v<PackedSnapshotCell>,
              "PackedSnapshotCell must remain trivially copyable for MPI_Gatherv");

struct RunSummary
{
    std::string model_name;
    std::string mode;
    std::string mesh_motion;
    std::string time_stepping = "global";
    std::string opacity_backend;
    std::string eos_mode;
    double r_soft_frac = 0.03;
    std::size_t num_energy_groups = ENERGY_GROUPS_NUM;
    std::size_t n_cells_global = 0;
    std::size_t n_cycles = 0;
    std::uint64_t its_events = 0;
    std::uint64_t its_partial_events = 0;
    std::uint64_t its_dirichlet_accepted = 0;
    std::uint8_t its_max_bin_spread = 0;
    double loop_wall_seconds = 0.0;
    double total_wall_seconds = 0.0;
    double final_time_s = 0.0;
    double initial_mass_g = 0.0;
    double final_mass_g = 0.0;
    double rel_hydro_mass_err = 0.0;
    double rel_tracker_mass_err = 0.0;
    double max_tracker_class_rel_err = 0.0;
    double max_simplex_err = 0.0;
    double max_ext_simplex_err = 0.0;
    double min_density = 0.0;
    double min_pressure = 0.0;
    double min_temperature = 0.0;
    double max_temperature = 0.0;
    double max_vr_kms = 0.0;
    double csm_mean_vr_kms = 0.0;
    double total_erad_erg = 0.0;
    double photosphere_rad_luminosity_erg_s = 0.0;
    double max_cm_offset = 0.0;
    std::array<double, rsg_pilot::kFateCount> hydro_fate_mass_g{};
    std::array<double, rsg_pilot::kFateCount> csm_fate_mass_g{};
    MassBudgetSummary tracker_init_budget{};
    MassBudgetSummary tracker_final_budget{};
    MassTransferStats tracker_stats{};
    RadAccelDiagnostics rad_diag{};

    // Control/excursion trajectory counts from MassTransferTracker
    std::uint64_t tracers_moved = 0;
    std::uint64_t tracers_inward = 0;
    std::uint64_t tracers_outward = 0;
    std::uint64_t tracers_returned_to_star = 0;
    std::uint64_t tracers_escaped_outer = 0;

    std::string last_snapshot_path;
    std::size_t snapshots_written = 0;

    // Optional MultiSnapshotLineDriver provenance summary
    bool line_driver_ran = false;
    std::size_t line_frames_processed = 0;
    double line_ha_total = 0.0;
    double line_ha_centroid_kms = 0.0;
    double line_r_low = 0.0;
    double line_r_high = 0.0;
    double line_cont_i = 0.0;
    double line_q_frac = 0.0;
    double line_u_frac = 0.0;
    double line_fleck_contribution = 0.0;
    std::string line_provenance_json_path;

    // Optional owned-cell capture for exact bitwise invariance check
    std::vector<ComputationalCell3D> owned_cells;
    std::vector<Conserved3D> owned_extensives;
};

void WriteSnapshotFrameJSON(
    std::string const& filepath,
    rsg_pilot::RSGProfile1D const& profile,
    std::string const& mode,
    std::string const& mesh_motion,
    bool plumes_enabled,
    double e_exp_erg,
    std::size_t cycle,
    double time_s,
    double dt_s,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<double> const& group_boundaries,
    std::array<std::size_t, rsg_pilot::kFateCount> const& fate_slots,
    std::size_t xh_slot,
    RunSummary const& diag_summary)
{
    int rank = 0;
    int nprocs = 1;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif

    double const e_heii_threshold = 54.0 * rsg_pilot::kEvToErg;
    std::size_t const n_local = tess.GetPointNo();
    std::vector<PackedSnapshotCell> local_packed(n_local);
    for (std::size_t i = 0; i < n_local; ++i)
    {
        PackedSnapshotCell& pc = local_packed[i];
        Vector3D const cm = tess.GetCellCM(i);
        double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
        pc.cell_id = static_cast<std::uint64_t>(cells[i].ID);
        pc.x = cm.x;
        pc.y = cm.y;
        pc.z = cm.z;
        pc.r = r;
        pc.volume = tess.GetVolume(i);
        pc.density = cells[i].density;
        pc.temperature = cells[i].temperature;
        pc.u_rad = std::max(pc.density * cells[i].Erad, 0.0);
        pc.T_rad = std::pow(pc.u_rad / rsg_pilot::kRadiationConstant, 0.25);
        double u_euv = 0.0;
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM && g + 1 < group_boundaries.size(); ++g)
        {
            if (group_boundaries[g] >= e_heii_threshold)
                u_euv += std::max(pc.density * cells[i].Eg[g], 0.0);
        }
        pc.u_euv_54ev = u_euv;
        pc.vx = cells[i].velocity.x;
        pc.vy = cells[i].velocity.y;
        pc.vz = cells[i].velocity.z;
        pc.v_r = (r > 0.0)
                     ? ((pc.vx * cm.x + pc.vy * cm.y + pc.vz * cm.z) / r)
                     : 0.0;
        pc.X_H = cells[i].tracers[xh_slot];
        pc.Y_He = profile.Y_He;
        double const T_ion = std::max(pc.temperature, pc.T_rad);
        pc.x_e = rsg_pilot::ComputeElectronFractionSaha(pc.density, T_ion, pc.X_H, pc.Y_He);
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            pc.fates[k] = cells[i].tracers[fate_slots[k]];
    }

    std::vector<PackedSnapshotCell> all_packed;
#ifdef RICH_MPI
    int local_bytes = static_cast<int>(local_packed.size() * sizeof(PackedSnapshotCell));
    std::vector<int> recv_bytes(static_cast<std::size_t>(nprocs), 0);
    MPI_Gather(&local_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
    int total_bytes = 0;
    if (rank == 0)
    {
        for (int p = 0; p < nprocs; ++p)
        {
            displs[static_cast<std::size_t>(p)] = total_bytes;
            total_bytes += recv_bytes[static_cast<std::size_t>(p)];
        }
        all_packed.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedSnapshotCell));
    }
    MPI_Gatherv(local_packed.data(), local_bytes, MPI_BYTE,
                rank == 0 ? reinterpret_cast<char*>(all_packed.data()) : nullptr,
                recv_bytes.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
#else
    all_packed = std::move(local_packed);
#endif

    if (rank != 0)
        return;

    std::sort(all_packed.begin(), all_packed.end(),
              [](PackedSnapshotCell const& a, PackedSnapshotCell const& b) {
                  return a.cell_id < b.cell_id;
              });

    // Rank-invariant photospheric radiative luminosity L_rad_phot = pi * R_*^2 * c * <u_rad>_{0.85..1.35 R_*}.
    double phot_u_sum = 0.0;
    double phot_vol = 0.0;
    for (PackedSnapshotCell const& pc : all_packed)
    {
        if (pc.r >= 0.85 * profile.R_star_cm && pc.r <= 1.35 * profile.R_star_cm)
        {
            phot_u_sum += pc.u_rad * pc.volume;
            phot_vol += pc.volume;
        }
    }
    double const u_rad_phot = (phot_vol > 0.0) ? (phot_u_sum / phot_vol) : 0.0;
    double const L_rad_phot = rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm *
                              rsg_pilot::kSpeedOfLight * u_rad_phot;

    std::ofstream out(filepath);
    if (!out)
        throw std::runtime_error("Failed to open snapshot JSON for writing: " + filepath);

    out << std::setprecision(15);
    out << "{\n";
    out << "  \"schema_version\": \"rsg_pilot_snapshot_v1\",\n";
    out << "  \"model_name\": \"" << profile.model_name << "\",\n";
    out << "  \"family\": \"" << profile.family << "\",\n";
    out << "  \"mode\": \"" << mode << "\",\n";
    out << "  \"mesh_motion\": \"" << mesh_motion << "\",\n";
    out << "  \"time_stepping\": \"" << diag_summary.time_stepping << "\",\n";
    out << "  \"eos\": \"" << diag_summary.eos_mode << "\",\n";
    out << "  \"r_soft_frac\": " << diag_summary.r_soft_frac << ",\n";
    out << "  \"plumes_enabled\": " << (plumes_enabled ? "true" : "false") << ",\n";
    out << "  \"e_exp_erg\": " << e_exp_erg << ",\n";
    out << "  \"cycle\": " << cycle << ",\n";
    out << "  \"time\": " << time_s << ",\n";
    out << "  \"dt\": " << dt_s << ",\n";
    out << "  \"R_star_cm\": " << profile.R_star_cm << ",\n";
    out << "  \"M_star_Msun\": " << profile.M_star_Msun << ",\n";
    out << "  \"photosphereRadius\": " << profile.R_star_cm << ",\n";
    out << "  \"n_procs\": " << nprocs << ",\n";
    out << "  \"n_cells\": " << all_packed.size() << ",\n";

    out << "  \"global_fate_mass_budget\": {\n";
    out << "    \"total_hydro_mass_g\": " << diag_summary.final_mass_g << ",\n";
    out << "    \"rel_hydro_mass_err\": " << diag_summary.rel_hydro_mass_err << ",\n";
    out << "    \"max_simplex_err\": " << diag_summary.max_simplex_err << ",\n";
    out << "    \"tracker_total_mass_g\": " << diag_summary.tracker_final_budget.total_mass << ",\n";
    out << "    \"rel_tracker_mass_err\": " << diag_summary.rel_tracker_mass_err << ",\n";
    out << "    \"hydro_fate_mass_g\": {";
    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
    {
        if (k > 0)
            out << ", ";
        out << "\"" << rsg_pilot::kSortedFateNames[k] << "\": " << diag_summary.hydro_fate_mass_g[k];
    }
    out << "},\n";
    out << "    \"tracker_class_mass_g\": {";
    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
    {
        if (k > 0)
            out << ", ";
        out << "\"" << rsg_pilot::kSortedFateNames[k] << "\": "
            << diag_summary.tracker_final_budget.total_class_mass[k];
    }
    out << "}\n";
    out << "  },\n";

    out << "  \"radiative_diagnostics\": {\n";
    out << "    \"rad_dv_env_max_cms\": " << diag_summary.rad_diag.cumulative_max_dv_rad_env_cms << ",\n";
    out << "    \"rad_dv_csm_max_cms\": " << diag_summary.rad_diag.cumulative_max_dv_rad_csm_cms << ",\n";
    out << "    \"rad_dv_csm_cum_mean_cms\": " << diag_summary.rad_diag.cumulative_mean_dv_rad_csm_cms << ",\n";
    out << "    \"total_erad_erg\": " << diag_summary.total_erad_erg << ",\n";
    out << "    \"photosphere_rad_luminosity_erg_s\": " << L_rad_phot << "\n";
    out << "  },\n";

    out << "  \"cells\": [\n";
    for (std::size_t i = 0; i < all_packed.size(); ++i)
    {
        PackedSnapshotCell const& pc = all_packed[i];
        out << "    {\"cellID\": " << pc.cell_id
            << ", \"position\": [" << pc.x << ", " << pc.y << ", " << pc.z << "]"
            << ", \"r\": " << pc.r
            << ", \"volume\": " << pc.volume
            << ", \"density\": " << pc.density
            << ", \"temperature\": " << pc.temperature
            << ", \"radiationTemperature\": " << pc.T_rad
            << ", \"euvEnergyDensity54eV\": " << pc.u_euv_54ev
            << ", \"velocity\": [" << pc.vx << ", " << pc.vy << ", " << pc.vz << "]"
            << ", \"v_r\": " << pc.v_r
            << ", \"electronFraction\": " << pc.x_e
            << ", \"hydrogenMassFraction\": " << pc.X_H
            << ", \"heliumMassFraction\": " << pc.Y_He
            << ", \"fateFractions\": [";
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
        {
            if (k > 0)
                out << ", ";
            out << pc.fates[k];
        }
        out << "]}" << ((i + 1 < all_packed.size()) ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    out.flush();
    AssertTrue(static_cast<bool>(out), "Write error while writing snapshot JSON: " + filepath);
}

RunSummary RunPilotSimulation(
    rsg_pilot::RSGProfile1D const& profile,
    std::string const& run_mode, // "control" or "breakout"
    PilotConfig const& cfg,
    bool attach_tracker,
    std::size_t override_cycles,
    std::string const& snapshot_dir,
    bool capture_state_for_bitwise,
    bool enable_passive_fate_tracers = true)
{
    auto const run_wall_start = std::chrono::steady_clock::now();
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    if (!enable_passive_fate_tracers)
        attach_tracker = false;

    // Configure sorted tracers (2 base tracers when passive fate disabled; 8 total when enabled).
    std::vector<std::string> const base_tracers{"Entropy", "X_H"};
    std::vector<std::string> const fate_list(
        rsg_pilot::kSortedFateNames.begin(), rsg_pilot::kSortedFateNames.end());
    ComputationalCell3D::tracerNames = enable_passive_fate_tracers
                                           ? PassiveFateTracers::BuildSortedTracerNames(base_tracers, fate_list)
                                           : base_tracers;
    PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
    bool const use_hybrid_freeze_sticker = (cfg.mesh_motion == "hybrid_ale");
    ComputationalCell3D::stickerNames.clear();
    if (use_hybrid_freeze_sticker)
        ComputationalCell3D::stickerNames.push_back("freeze_mesh");

    AssertTrue(std::is_sorted(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end()),
               "tracerNames must be sorted");

    auto find_slot = [](std::string const& name) -> std::size_t {
        auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end(), name);
        AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer: " + name);
        return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
    };
    std::size_t const entropy_slot = find_slot("Entropy");
    std::size_t const xh_slot = find_slot("X_H");
    std::array<std::size_t, rsg_pilot::kFateCount> fate_slots{};
    if (enable_passive_fate_tracers)
    {
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            fate_slots[k] = find_slot(rsg_pilot::kSortedFateNames[k]);
    }

    // Build deterministic 3D concentric spherical-shell Fibonacci mesh.
    double const r_outer = (cfg.r_max_cm > 0.0)
                               ? cfg.r_max_cm
                               : ((cfg.r_max_rstar > 0.0) ? (cfg.r_max_rstar * profile.R_star_cm)
                                                          : (4.5 * profile.R_star_cm));
    AssertTrue(r_outer >= 1.5 * profile.R_star_cm, "r_outer must be >= 1.5 * R_star");
    Vector3D ll, ur;
    std::vector<Vector3D> const global_points =
        BuildConcentricFibonacciPoints(profile.R_star_cm, r_outer, cfg.n_shells, cfg.n_ang, ll, ur);

    std::vector<Vector3D> local_points;
    if (rank == 0)
        local_points = global_points;
#ifdef RICH_MPI
    local_points = MPI_Spread(local_points, 0, MPI_COMM_WORLD);
#endif

    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(local_points);
#else
    tess.Build(local_points);
#endif

    std::size_t const n_owned_init = tess.GetPointNo();
    std::size_t n_global_check = n_owned_init;
#ifdef RICH_MPI
    unsigned long long local_n_ull = static_cast<unsigned long long>(n_owned_init);
    unsigned long long global_n_ull = 0;
    MPI_Allreduce(&local_n_ull, &global_n_ull, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    n_global_check = static_cast<std::size_t>(global_n_ull);
#endif
    AssertTrue(n_global_check == global_points.size(), "Global Voronoi cell count mismatch");

    // Assign exact rank-invariant cell IDs matching global_points indices.
    auto resolve_global_id = [&](Vector3D const& pt) -> std::size_t {
        std::size_t best_idx = 0;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < global_points.size(); ++k)
        {
            Vector3D const d = pt - global_points[k];
            double const d2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (d2 < best_d2)
            {
                best_d2 = d2;
                best_idx = k;
                if (d2 == 0.0)
                    break;
            }
        }
        AssertTrue(best_d2 <= 1e-20 * r_outer * r_outer, "Failed exact rank-invariant point match");
        return best_idx;
    };

    // Setup multigroup opacity backend and photon energy bins.
    std::size_t const G = ENERGY_GROUPS_NUM;
    bool const use_tabulated_opacity =
        !cfg.opacity_dir.empty() && cfg.opacity_dir != "analytic";
    std::unique_ptr<OpacityCalculator> opacity_ptr;
    std::vector<double> group_boundaries;
    std::vector<double> group_centers;
    std::string opacity_backend_label;
    if (use_tabulated_opacity)
    {
        auto tab_op = std::make_unique<TabulatedLineForceOpacity>(cfg.opacity_dir, cfg.uv_bracket);
        AssertTrue(tab_op->numGroups() == G,
                   "TabulatedLineForceOpacity group count (" +
                       std::to_string(tab_op->numGroups()) +
                       ") does not match ENERGY_GROUPS_NUM (" + std::to_string(G) + ")");
        group_boundaries = tab_op->energy_groups_boundary;
        group_centers = tab_op->energy_groups_center;
        opacity_backend_label = "tabulated:" + (cfg.uv_bracket.empty() ? "none" : cfg.uv_bracket);
        opacity_ptr = std::move(tab_op);
    }
    else
    {
        group_boundaries = BuildEnergyGroupBoundaries(G);
        group_centers.assign(G, 0.0);
        for (std::size_t g = 0; g < G; ++g)
            group_centers[g] = std::sqrt(group_boundaries[g] * group_boundaries[g + 1]);
        opacity_backend_label = cfg.uv_line_force ? "analytic:uv_on" : "analytic:uv_off";
        opacity_ptr = std::make_unique<RSGMultigroupOpacity>(
            profile.kappa_es_cgs, profile.X_H, profile.Y_He,
            group_centers, group_boundaries, cfg.uv_line_force);
    }

    // Equation of state: Saha H+He variable-mu EOS (default) or constant-mu ionized IdealGas.
    double const gamma_ad = 5.0 / 3.0;
    std::unique_ptr<EquationOfState> eos_ptr;
    if (cfg.eos_mode == "saha")
    {
        eos_ptr = std::make_unique<rsg_pilot::SahaHydrogenHeliumEOS>(
            gamma_ad, profile.X_H, profile.Y_He, profile.Z_met);
    }
    else
    {
        double const mu_ion =
            1.0 / std::max(2.0 * profile.X_H + 0.75 * profile.Y_He + 0.5 * profile.Z_met, 0.5);
        double const cv_gas =
            rsg_pilot::kBoltzmannConstant / (mu_ion * rsg_pilot::kProtonMass * (gamma_ad - 1.0));
        eos_ptr = std::make_unique<IdealGas>(gamma_ad, cv_gas, 1, 0);
    }
    EquationOfState& eos = *eos_ptr;

    // Populate initial primitive cells from RSG HDF5 profile and record exact t=0 centroid radii.
    std::vector<double> global_init_cm_radii(global_points.size(), 0.0);
    std::vector<ComputationalCell3D> init_cells(n_owned_init);
    for (std::size_t i = 0; i < n_owned_init; ++i)
    {
        Vector3D const mp = tess.GetMeshPoint(i);
        Vector3D const cm = tess.GetCellCM(i);
        init_cells[i].ID = resolve_global_id(mp);
        global_init_cm_radii[init_cells[i].ID] = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);

        rsg_pilot::RSGSample3D const s =
            rsg_pilot::SampleRSGProfile3D(profile, cm, cfg.enable_plumes);

        init_cells[i].density = s.rho_cgs;
        init_cells[i].temperature = std::max(s.T_K, 500.0);
        if (s.r_cm > 0.0)
        {
            double const inv_r = 1.0 / s.r_cm;
            init_cells[i].velocity = Vector3D(cm.x * inv_r * s.v_r_cms,
                                              cm.y * inv_r * s.v_r_cms,
                                              cm.z * inv_r * s.v_r_cms);
        }
        else
        {
            init_cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        }

        init_cells[i].tracers.fill(0.0);
        init_cells[i].stickers.fill(false);
        if (use_hybrid_freeze_sticker)
        {
            double const r_mp = std::sqrt(mp.x * mp.x + mp.y * mp.y + mp.z * mp.z);
            if (r_mp <= 0.25 * profile.R_star_cm || r_mp >= 0.99 * r_outer)
                init_cells[i].stickers[0] = true;
        }
        init_cells[i].tracers[xh_slot] = profile.X_H;
        if (enable_passive_fate_tracers)
        {
            for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                init_cells[i].tracers[fate_slots[k]] = s.fates[k];
        }

        init_cells[i].internal_energy = eos.dT2e(init_cells[i].density, init_cells[i].temperature,
                                                 init_cells[i].tracers, ComputationalCell3D::tracerNames);
        init_cells[i].pressure = eos.de2p(init_cells[i].density, init_cells[i].internal_energy,
                                          init_cells[i].tracers, ComputationalCell3D::tracerNames);
        init_cells[i].tracers[entropy_slot] = eos.dp2s(init_cells[i].density, init_cells[i].pressure,
                                                       init_cells[i].tracers, ComputationalCell3D::tracerNames);

        double const u_rad = rsg_pilot::kRadiationConstant * std::pow(init_cells[i].temperature, 4);
        init_cells[i].Erad = u_rad / init_cells[i].density;
        for (std::size_t g = 0; g < G; ++g)
        {
            double const ug = planck_integral::planck_energy_density_group_integral(
                group_boundaries[g], group_boundaries[g + 1], init_cells[i].temperature);
            init_cells[i].Eg[g] = std::max(ug / init_cells[i].density, init_cells[i].Erad * 1e-10);
        }
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, global_init_cm_radii.data(),
                  static_cast<int>(global_init_cm_radii.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    // In breakout mode, inject E_exp (40% radial kinetic + 60% thermal/radiation) smoothly inside r < 0.25 * R_star.
    if (run_mode == "breakout" && cfg.e_exp_erg > 0.0)
    {
        double const r_inj = 0.25 * profile.R_star_cm;
        double local_V_inj = 0.0;
        double local_M_inj = 0.0;
        for (std::size_t i = 0; i < n_owned_init; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r < r_inj)
            {
                double const vol = tess.GetVolume(i);
                local_V_inj += vol;
                local_M_inj += init_cells[i].density * vol;
            }
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &local_V_inj, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_M_inj, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        AssertTrue(local_V_inj > 0.0 && local_M_inj > 0.0,
                   "Breakout injection zone r < 0.25 R_star contains zero cells");

        double const E_kin = 0.4 * cfg.e_exp_erg;
        double const E_th_rad = 0.6 * cfg.e_exp_erg;
        double const v_kick = std::sqrt(2.0 * E_kin / local_M_inj);
        double const du_th_rad = E_th_rad / local_V_inj;

        for (std::size_t i = 0; i < n_owned_init; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r < r_inj)
            {
                double const rho = init_cells[i].density;
                double const u_old = rho * init_cells[i].internal_energy + rho * init_cells[i].Erad;
                double const T_new = SolveGasPlusRadTemperature(
                    eos, rho, u_old + du_th_rad, init_cells[i].temperature,
                    init_cells[i].tracers, ComputationalCell3D::tracerNames);
                init_cells[i].temperature = T_new;
                init_cells[i].internal_energy = eos.dT2e(rho, T_new,
                                                         init_cells[i].tracers, ComputationalCell3D::tracerNames);
                init_cells[i].pressure = eos.de2p(rho, init_cells[i].internal_energy,
                                                  init_cells[i].tracers, ComputationalCell3D::tracerNames);
                init_cells[i].tracers[entropy_slot] = eos.dp2s(rho, init_cells[i].pressure,
                                                               init_cells[i].tracers, ComputationalCell3D::tracerNames);
                if (r > 0.0)
                {
                    double const inv_r = 1.0 / r;
                    init_cells[i].velocity += Vector3D(cm.x * inv_r * v_kick,
                                                       cm.y * inv_r * v_kick,
                                                       cm.z * inv_r * v_kick);
                }
                double const u_rad_new = rsg_pilot::kRadiationConstant * std::pow(T_new, 4);
                init_cells[i].Erad = u_rad_new / rho;
                for (std::size_t g = 0; g < G; ++g)
                {
                    double const ug = planck_integral::planck_energy_density_group_integral(
                        group_boundaries[g], group_boundaries[g + 1], T_new);
                    init_cells[i].Eg[g] = std::max(ug / rho, init_cells[i].Erad * 1e-10);
                }
            }
        }
    }

    // Hydro, gravity, multigroup FLD radiation, and MassTransferTracker setup.
    bool const use_its_driver = (cfg.time_stepping != "global");
    if (use_its_driver)
    {
        for (std::size_t g = 0; g <= G && g < group_boundaries.size(); ++g)
            ComputationalCell3D::energyBoundaries[g] = group_boundaries[g];
    }
    Hllc3D rs;
    RigidWallGenerator3D ghost;
    std::vector<std::string> calc_tracers{"X_H"};
    if (enable_passive_fate_tracers)
    {
        for (std::string const& fn : fate_list)
            calc_tracers.push_back(fn);
    }
    LinearGauss3D interp(eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers);

    IsBoundaryFace3D is_boundary;
    IsBulkFace3D is_bulk;
    RegularFlux3D normal_flux(rs);
    RigidWallFlux3D rigid_flux(rs);
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>> seq{
        {&is_boundary, &rigid_flux},
        {&is_bulk, &normal_flux}
    };
    ConditionActionFlux1 flux(seq, interp);

    MultigroupDiffusionOpenBoundary diffusion_boundary;
    MultigroupDiffusion diffusion(
        group_centers, group_boundaries, *opacity_ptr, diffusion_boundary, eos,
        std::vector<std::string>(),
        true,  // flux_limiter
        true,  // hydro_on (PostCG radiative momentum deposition)
        false, // compton_on
        false, // doppler_on
        500.0, // minimum_temperature [K]
        true,  // protections_on
        true); // cooling_time_limiter_on
    AssertTrue(!diffusion.getUsePreStepMomentumLimiter(),
               "Post-step PostCG momentum limiter must be active by default");

    DefaultExtensiveUpdater eu;
    DefaultCellUpdater cu(false, 0.0, true, 500.0, &diffusion);
    RadialProfileGravity3D grav_acc(profile, cfg.r_soft_frac * profile.R_star_cm);
    ConservativeForce3D force(grav_acc, false);
    auto tsf = std::make_shared<CourantFriedrichsLewy>(cfg.cfl, 1.0, force);

    std::unique_ptr<PointMotion3D> base_pm_ptr;
    std::unique_ptr<PointMotion3D> pm_ptr;
    if (cfg.mesh_motion == "eulerian")
    {
        pm_ptr = std::make_unique<Eulerian3D>();
    }
    else if (cfg.mesh_motion == "hybrid_ale")
    {
        base_pm_ptr = std::make_unique<RadialDampedALE3D>(profile.R_star_cm, r_outer, 0);
        auto rc = std::make_unique<RoundCells3D>(
            *base_pm_ptr, eos, 1.0, 0.05, false, 0.0, 0.01,
            std::vector<std::string>{"freeze_mesh"});
        rc->SetRelativeVelocitySpeed(true);
        pm_ptr = std::move(rc);
    }
    else if (cfg.mesh_motion == "round")
    {
        base_pm_ptr = std::make_unique<Lagrangian3D>();
        auto rc = std::make_unique<RoundCells3D>(*base_pm_ptr, eos, 1.0, 0.05);
        rc->SetRelativeVelocitySpeed(true);
        pm_ptr = std::move(rc);
    }
    else
    {
        pm_ptr = std::make_unique<Lagrangian3D>();
    }
    PointMotion3D& pm = *pm_ptr;

    // Pass new_start=false so Simulation preserves our exact rank-invariant cell IDs.
    Simulation simulation(tess, init_cells, eos, false);
    simulation.SetTimeStepFunction(tsf);

    // Attach MassTransferTracker when requested (stage_weight = 0.5 for RK2 TIMEADVANCE_2).
    MassTransferTracker tracker(0x52534750494c4f54ULL);
    MassBudgetSummary init_budget{};
    if (attach_tracker)
    {
        tracker.setEnabled(true);
        tracker.setAutoCommit(false);
        tracker.setRecordMatrixLedger(false);
        tracker.seedTracersFromFateFractions(
            tess, simulation.getCells(), simulation.getExtensives(),
            cfg.tracers_per_cell, fate_slots);
        init_budget = tracker.computeGlobalMassBudget();
        eu.SetMassTransferTracker(&tracker);
        eu.SetMassTransferStageWeight(0.5);
    }

    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
                simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

    auto hydro_step = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    RadAccelDiagnostics rad_diag;
    auto rad_probe_pre = std::make_shared<RadAccelProbeStep>(
        tess, simulation.getCells(), simulation.getExtensives(),
        profile.R_star_cm, r_outer, false, rad_diag);
    auto rad_step = std::make_shared<RadiationStep>(
        tess, simulation.getCells(), simulation.getExtensives(), simulation.getTracker(),
#ifdef RICH_MPI
        nullptr,
#endif
        diffusion, false);
    auto rad_probe_post = std::make_shared<RadAccelProbeStep>(
        tess, simulation.getCells(), simulation.getExtensives(),
        profile.R_star_cm, r_outer, true, rad_diag);

    simulation.addPhysics(hydro_step);
    simulation.addPhysics(rad_probe_pre);
    simulation.addPhysics(rad_step);
    simulation.addPhysics(rad_probe_post);

    // Individual Time-Stepping (ITS) / Adaptive Global-ITS configuration.
    IndividualTimeStepOptions its_opts;
    its_opts.time_quantum = 0.0;
    its_opts.initial_bin = 30;
    its_opts.maximum_bin = 40;
    its_opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
    its_opts.radiation_entry_probe = true;
    its_opts.radiation_anchor_band = 0.125;
    if (capture_state_for_bitwise)
    {
        // Keep 0-bit determinism checks free of wall-clock-timed Hilbert ownership switches.
        its_opts.active_hilbert_cache = false;
    }
    bool its_enabled = false;
    std::uint64_t its_events = 0;
    std::uint64_t its_partial_events = 0;
    std::uint8_t its_max_bin_spread = 0;

    // Compute initial total hydro mass globally.
    double initial_mass = 0.0;
    for (std::size_t i = 0; i < n_owned_init; ++i)
        initial_mass += simulation.getExtensives()[i].mass;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &initial_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    // Set initial timestep cap; CourantFriedrichsLewy automatically tightens to hydro CFL.
    double const init_dt = (run_mode == "breakout") ? 5.0e2 : 2.0e3;
    simulation.SetTimeStep(init_dt);

    if (cfg.time_stepping == "adaptive")
    {
        SetAdaptiveIntegrationMode(simulation, true, its_opts);
        its_enabled = true;
    }

    std::size_t const n_steps = (override_cycles > 0) ? override_cycles : cfg.cycles;
    double last_dt = init_dt;

    auto record_its_telemetry = [&]() {
        if (!use_its_driver || GetTimeIntegrationMode(simulation) != TimeIntegrationMode::Individual)
            return;
        ++its_events;
        int loc_partial = (tess.GetPointNo() < simulation.getCells().size()) ? 1 : 0;
        int loc_neg_bmin = -255;
        int loc_bmax = 0;
        IndividualTimeStepScheduler const* const sc = GetIndividualTimeStepScheduler(simulation);
        if (sc != nullptr && sc->initialized())
        {
            int bmin = 255;
            int bmax = 0;
            for (CellTimeState const& cs : sc->states())
            {
                bmin = std::min(bmin, static_cast<int>(cs.time_bin));
                bmax = std::max(bmax, static_cast<int>(cs.time_bin));
            }
            loc_neg_bmin = -bmin;
            loc_bmax = bmax;
        }
        int red[3] = {loc_partial, loc_neg_bmin, loc_bmax};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, red, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if (red[0] != 0)
            ++its_partial_events;
        int const glob_bmin = -red[1];
        int const glob_bmax = red[2];
        if (glob_bmax >= glob_bmin && glob_bmin < 255)
        {
            its_max_bin_spread = std::max<std::uint8_t>(
                its_max_bin_spread, static_cast<std::uint8_t>(glob_bmax - glob_bmin));
        }
    };

    auto synchronize_with_tracker = [&]() {
        if (!use_its_driver || !its_enabled || simulation.GetCycle() == 0)
            return;
        if (StateSynchronized(simulation))
            return;
        IndividualTimeStepScheduler const* const sc = GetIndividualTimeStepScheduler(simulation);
        if (GetTimeIntegrationMode(simulation) == TimeIntegrationMode::Individual &&
            sc != nullptr && !sc->initialized())
            return;
        for (int attempt = 0; attempt < 2 && !StateSynchronized(simulation); ++attempt)
        {
            if (GetTimeIntegrationMode(simulation) == TimeIntegrationMode::Individual)
                RequestSynchronizedIndividualEvent(simulation);
            double const t_before = simulation.GetTime();
            if (attach_tracker)
                tracker.beginTransaction();
            simulation.step();
            double const t_after = simulation.GetTime();
            double const dt_actual = t_after - t_before;
            last_dt = dt_actual;
            if (attach_tracker)
                tracker.commitTransaction(t_after, dt_actual);
            record_its_telemetry();
        }
        AssertTrue(StateSynchronized(simulation),
                   "Failed to reach synchronized individual state");
    };

    // Optional in-situ capture of time-ordered 3D SnapshotFrames for MultiSnapshotLineDriver.
    bool const run_line_driver_now =
        cfg.run_line_driver && !capture_state_for_bitwise &&
        (run_mode == "breakout" || cfg.mode != "smoke");
    std::vector<multi_snapshot_line::SnapshotFrame> line_frames;
    auto capture_line_frame = [&](double frame_time, double frame_dt) {
        auto const& cur_cells = simulation.getCells();
        std::size_t const n_cur = tess.GetPointNo();
        double local_phot_u_sum = 0.0;
        double local_phot_vol = 0.0;
        for (std::size_t idx = 0; idx < n_cur; ++idx)
        {
            Vector3D const cm = tess.GetCellCM(idx);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r >= 0.85 * profile.R_star_cm && r <= 1.35 * profile.R_star_cm)
            {
                double const vol = tess.GetVolume(idx);
                local_phot_u_sum += (cur_cells[idx].density * cur_cells[idx].Erad) * vol;
                local_phot_vol += vol;
            }
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &local_phot_u_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_phot_vol, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        double const u_phot = (local_phot_vol > 0.0) ? (local_phot_u_sum / local_phot_vol) : 0.0;
        double const l_phot = rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm *
                              rsg_pilot::kSpeedOfLight * u_phot;
        double const l_cont = (run_mode == "breakout")
                                  ? std::max(l_phot, 1.0e41)
                                  : std::max(l_phot, 1.0e38);

        multi_snapshot_line::SnapshotFrame frame;
        frame.time = frame_time;
        frame.dt = std::max(frame_dt, 1.0);
        frame.center = Vector3D(0.0, 0.0, 0.0);
        frame.photosphereRadius = profile.R_star_cm;
        frame.centralContinuumLuminosity = l_cont;
        frame.cells.reserve(n_cur);

        for (std::size_t idx = 0; idx < n_cur; ++idx)
        {
            ComputationalCell3D const& cell = cur_cells[idx];
            multi_snapshot_line::SnapshotCellState sc;
            sc.cellID = cell.ID;
            sc.position = tess.GetCellCM(idx);
            sc.volume = tess.GetVolume(idx);
            sc.density = cell.density;
            sc.temperature = cell.temperature;
            sc.velocity = cell.velocity;
            sc.hydrogenMassFraction = cell.tracers[xh_slot];
            sc.heliumMassFraction = profile.Y_He;
            double const u_rad_cell = std::max(cell.density * cell.Erad, 0.0);
            double const T_rad = std::pow(u_rad_cell / rsg_pilot::kRadiationConstant, 0.25);
            double const T_ion = std::max(cell.temperature, T_rad);
            sc.electronFraction = rsg_pilot::ComputeElectronFractionSaha(
                cell.density, T_ion, sc.hydrogenMassFraction, sc.heliumMassFraction);
            for (std::size_t fk = 0; fk < rsg_pilot::kFateCount; ++fk)
                sc.fateFractions[fk] = cell.tracers[fate_slots[fk]];
            sc.isFleckPseudoEmission = false;
            frame.cells.push_back(sc);
        }
        line_frames.push_back(std::move(frame));
    };

    if (run_line_driver_now)
    {
        line_frames.reserve(n_steps + 1);
        capture_line_frame(simulation.GetTime(), init_dt);
    }

    bool const use_periodic_snapshots =
        !snapshot_dir.empty() && (cfg.snapshot_interval_s > 0.0 || cfg.snapshot_every > 0);
    std::string const periodic_dir =
        use_periodic_snapshots ? (snapshot_dir + "/snapshots") : std::string();
    std::size_t periodic_snapshots_written = 0;
    std::size_t last_snap_cycle = std::numeric_limits<std::size_t>::max();
    double last_snap_time = simulation.GetTime();
    std::string last_periodic_snap_path;

    if (use_periodic_snapshots)
    {
        if (rank == 0)
            std::filesystem::create_directories(periodic_dir);
#ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
    }

    auto write_periodic_snapshot = [&](std::size_t cyc_now, double t_now, double dt_now) {
        auto const& cur_cells = simulation.getCells();
        auto const& cur_exts = simulation.getExtensives();
        std::size_t const n_cur = tess.GetPointNo();
        RunSummary snap_diag;
        snap_diag.mesh_motion = cfg.mesh_motion;
        snap_diag.time_stepping = cfg.time_stepping;
        snap_diag.eos_mode = cfg.eos_mode;
        snap_diag.r_soft_frac = cfg.r_soft_frac;
        snap_diag.rad_diag = rad_diag;
        double loc_m = 0.0;
        double loc_erad = 0.0;
        double loc_simp = 0.0;
        std::array<double, rsg_pilot::kFateCount> loc_fm{};
        for (std::size_t idx = 0; idx < n_cur; ++idx)
        {
            loc_m += cur_exts[idx].mass;
            loc_erad += cur_exts[idx].Erad;
            double y_s = 0.0;
            for (std::size_t fk = 0; fk < rsg_pilot::kFateCount; ++fk)
            {
                y_s += cur_cells[idx].tracers[fate_slots[fk]];
                loc_fm[fk] += cur_exts[idx].tracers[fate_slots[fk]];
            }
            loc_simp = std::max(loc_simp, std::abs(y_s - 1.0));
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &loc_m, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &loc_erad, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &loc_simp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, loc_fm.data(),
                      static_cast<int>(rsg_pilot::kFateCount), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        snap_diag.final_mass_g = loc_m;
        snap_diag.rel_hydro_mass_err = std::abs(loc_m - initial_mass) / std::max(initial_mass, 1e-300);
        snap_diag.max_simplex_err = loc_simp;
        snap_diag.total_erad_erg = loc_erad;
        snap_diag.hydro_fate_mass_g = loc_fm;
        if (attach_tracker)
        {
            snap_diag.tracker_final_budget = tracker.computeGlobalMassBudget();
            snap_diag.rel_tracker_mass_err =
                std::abs(snap_diag.tracker_final_budget.total_mass - init_budget.total_mass) /
                std::max(init_budget.total_mass, 1e-300);
        }

        std::ostringstream pfname;
        pfname << periodic_dir << "/snapshot_c"
               << std::setw(6) << std::setfill('0') << cyc_now << ".json";
        last_periodic_snap_path = pfname.str();
        WriteSnapshotFrameJSON(last_periodic_snap_path, profile, run_mode, cfg.mesh_motion, cfg.enable_plumes,
                               (run_mode == "breakout" ? cfg.e_exp_erg : 0.0),
                               cyc_now, t_now, std::max(dt_now, 1.0),
                               tess, cur_cells, group_boundaries, fate_slots, xh_slot, snap_diag);
        last_snap_time = t_now;
        last_snap_cycle = cyc_now;
        ++periodic_snapshots_written;
    };

    if (use_periodic_snapshots)
        write_periodic_snapshot(simulation.GetCycle(), simulation.GetTime(), init_dt);

    auto const loop_wall_start = std::chrono::steady_clock::now();
    for (std::size_t step = 0; step < n_steps; ++step)
    {
        if (use_its_driver && cfg.t_end_s > 0.0 && its_enabled)
        {
            if (GetTimeIntegrationMode(simulation) == TimeIntegrationMode::Individual)
            {
                ClampTerminalTick(simulation, cfg.t_end_s);
            }
            else if (cfg.time_stepping == "adaptive")
            {
                double const rem = cfg.t_end_s - simulation.GetTime();
                double const est_dt = std::max(last_dt, simulation.GetTimeStep());
                if (rem <= 2.0 * est_dt)
                {
                    if (IndividualStep* ind = FindIndividualStep(simulation))
                        ind->SetAdaptiveDecisionsDeferred(true);
                }
            }
        }

        double const t_before = simulation.GetTime();
        if (attach_tracker)
            tracker.beginTransaction();

        simulation.step();

        double const t_after = simulation.GetTime();
        double const dt_actual = t_after - t_before;
        last_dt = dt_actual;
        if (attach_tracker)
            tracker.commitTransaction(t_after, dt_actual);
        record_its_telemetry();

        // In forced individual mode, step 0 is the global CFL anchor step; enable ITS right after.
        if (cfg.time_stepping == "individual" && !its_enabled && step == 0)
        {
            EnableIndividualTimeSteps(simulation, its_opts);
            its_enabled = true;
        }

        if (run_line_driver_now)
        {
            synchronize_with_tracker();
            capture_line_frame(simulation.GetTime(), last_dt);
        }

        double const t_check = simulation.GetTime();
        std::size_t const cyc_after = simulation.GetCycle();
        double const t_end_threshold = use_its_driver ? (cfg.t_end_s * (1.0 - 1.0e-11)) : cfg.t_end_s;
        bool stop_reached =
            (cfg.t_end_s > 0.0 && t_check >= t_end_threshold) || (step + 1 == n_steps);
        if (use_periodic_snapshots)
        {
            bool const due_time =
                (cfg.snapshot_interval_s > 0.0 && (t_check - last_snap_time) >= cfg.snapshot_interval_s);
            bool const due_cycle =
                (cfg.snapshot_every > 0 && (cyc_after % cfg.snapshot_every == 0));
            if (due_time || due_cycle || stop_reached)
            {
                synchronize_with_tracker();
                std::size_t const cyc_snap = simulation.GetCycle();
                double const t_snap = simulation.GetTime();
                if (cyc_snap != last_snap_cycle)
                    write_periodic_snapshot(cyc_snap, t_snap, last_dt);
                if (cfg.t_end_s > 0.0 && t_snap >= t_end_threshold)
                    stop_reached = true;
            }
        }
        if (stop_reached)
            break;
    }
    synchronize_with_tracker();
    double loop_wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - loop_wall_start).count();
    if (!run_line_driver_now)
        AssertTrue(line_frames.empty(), "line_frames must stay empty when --run_line_driver=0");

    // Gather comprehensive post-run physical & conservation diagnostics.
    RunSummary summary;
    summary.model_name = profile.model_name;
    summary.mode = run_mode;
    summary.mesh_motion = cfg.mesh_motion;
    summary.time_stepping = cfg.time_stepping;
    summary.opacity_backend = opacity_backend_label;
    summary.eos_mode = cfg.eos_mode;
    summary.r_soft_frac = cfg.r_soft_frac;
    summary.num_energy_groups = G;
    summary.n_cells_global = global_points.size();
    summary.n_cycles = simulation.GetCycle();
    summary.its_events = its_events;
    summary.its_partial_events = its_partial_events;
    summary.its_max_bin_spread = its_max_bin_spread;
    if (IndividualTimeStepScheduler const* sc = GetIndividualTimeStepScheduler(simulation))
        summary.its_dirichlet_accepted = sc->radiationDefectAccounting().accepted_dirichlet_candidates;
    summary.final_time_s = simulation.GetTime();
    summary.initial_mass_g = initial_mass;
    summary.rad_diag = rad_diag;

    double local_mass = 0.0;
    double local_erad = 0.0;
    double local_phot_u_sum = 0.0;
    double local_phot_vol = 0.0;
    double local_max_cm_offset = 0.0;
    double local_min_rho = std::numeric_limits<double>::infinity();
    double local_min_p = std::numeric_limits<double>::infinity();
    double local_min_T = std::numeric_limits<double>::infinity();
    double local_max_T = 0.0;
    double local_max_vr = 0.0;
    double local_csm_vr_num = 0.0;
    double local_csm_mass = 0.0;
    double local_max_simplex = 0.0;
    double local_max_ext_simplex = 0.0;
    std::array<double, rsg_pilot::kFateCount> local_fate_mass{};
    std::array<double, rsg_pilot::kFateCount> local_csm_fate_mass{};

    auto const& final_cells = simulation.getCells();
    auto const& final_exts = simulation.getExtensives();
    std::size_t const n_final = tess.GetPointNo();

    for (std::size_t i = 0; i < n_final; ++i)
    {
        ComputationalCell3D const& c = final_cells[i];
        Conserved3D const& e = final_exts[i];
        Vector3D const cm = tess.GetCellCM(i);
        Vector3D const mp = tess.GetMeshPoint(i);
        double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
        double const vol = tess.GetVolume(i);
        double const cell_R = std::max(tess.GetWidth(i), 1e-30);
        Vector3D const cm_diff = cm - mp;
        double const cm_off =
            std::sqrt(cm_diff.x * cm_diff.x + cm_diff.y * cm_diff.y + cm_diff.z * cm_diff.z) / cell_R;
        local_max_cm_offset = std::max(local_max_cm_offset, cm_off);
        if (r >= 0.85 * profile.R_star_cm && r <= 1.35 * profile.R_star_cm)
        {
            local_phot_u_sum += std::max(c.density * c.Erad, 0.0) * vol;
            local_phot_vol += vol;
        }

        AssertTrue(std::isfinite(c.density) && c.density > 0.0, "Non-positive or NaN density");
        AssertTrue(std::isfinite(c.pressure) && c.pressure > 0.0, "Non-positive or NaN pressure");
        AssertTrue(std::isfinite(c.temperature) && c.temperature > 0.0, "Non-positive or NaN temperature");
        AssertTrue(std::isfinite(c.Erad) && c.Erad >= 0.0, "Negative or NaN Erad");
        AssertTrue(std::isfinite(e.mass) && e.mass > 0.0, "Non-positive or NaN extensive mass");
        for (std::size_t g = 0; g < G; ++g)
            AssertTrue(std::isfinite(c.Eg[g]) && c.Eg[g] >= 0.0, "Negative or NaN group Eg");

        local_mass += e.mass;
        local_erad += e.Erad;
        local_min_rho = std::min(local_min_rho, c.density);
        local_min_p = std::min(local_min_p, c.pressure);
        local_min_T = std::min(local_min_T, c.temperature);
        local_max_T = std::max(local_max_T, c.temperature);

        double const v_r = (r > 0.0)
                               ? ((c.velocity.x * cm.x + c.velocity.y * cm.y + c.velocity.z * cm.z) / r)
                               : 0.0;
        local_max_vr = std::max(local_max_vr, std::abs(v_r));
        if (r > profile.R_star_cm && r <= r_outer)
        {
            local_csm_vr_num += e.mass * v_r;
            local_csm_mass += e.mass;
        }

        if (enable_passive_fate_tracers)
        {
            double y_sum = 0.0;
            double m_sum = 0.0;
            for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            {
                double const yk = c.tracers[fate_slots[k]];
                double const mk = e.tracers[fate_slots[k]];
                AssertTrue(std::isfinite(yk) && yk >= -1e-15, "Invalid fate fraction");
                AssertTrue(std::isfinite(mk) && mk >= -1e-15 * e.mass, "Invalid extensive fate mass");
                y_sum += yk;
                m_sum += mk;
                local_fate_mass[k] += mk;
                if (r > profile.R_star_cm && r <= r_outer)
                    local_csm_fate_mass[k] += mk;
            }
            local_max_simplex = std::max(local_max_simplex, std::abs(y_sum - 1.0));
            local_max_ext_simplex =
                std::max(local_max_ext_simplex, std::abs(m_sum - e.mass) / std::max(e.mass, 1e-300));
        }
    }

#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &local_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_erad, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_phot_u_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_phot_vol, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_cm_offset, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_min_rho, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_min_p, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_min_T, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_T, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_vr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_csm_vr_num, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_csm_mass, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_simplex, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_ext_simplex, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, local_fate_mass.data(),
                  static_cast<int>(rsg_pilot::kFateCount), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, local_csm_fate_mass.data(),
                  static_cast<int>(rsg_pilot::kFateCount), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    summary.final_mass_g = local_mass;
    summary.rel_hydro_mass_err =
        std::abs(local_mass - initial_mass) / std::max(initial_mass, 1e-300);
    summary.max_simplex_err = local_max_simplex;
    summary.max_ext_simplex_err = local_max_ext_simplex;
    summary.min_density = local_min_rho;
    summary.min_pressure = local_min_p;
    summary.min_temperature = local_min_T;
    summary.max_temperature = local_max_T;
    summary.max_vr_kms = local_max_vr * 1e-5;
    summary.csm_mean_vr_kms = (local_csm_mass > 0.0) ? ((local_csm_vr_num / local_csm_mass) * 1e-5) : 0.0;
    summary.total_erad_erg = local_erad;
    double const u_phot_final = (local_phot_vol > 0.0) ? (local_phot_u_sum / local_phot_vol) : 0.0;
    summary.photosphere_rad_luminosity_erg_s =
        rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm * rsg_pilot::kSpeedOfLight * u_phot_final;
    summary.max_cm_offset = local_max_cm_offset;
    summary.hydro_fate_mass_g = local_fate_mass;
    summary.csm_fate_mass_g = local_csm_fate_mass;

    if (attach_tracker)
    {
        tracker.syncTracerOwnership(tess, final_cells);

        summary.tracker_init_budget = init_budget;
        summary.tracker_final_budget = tracker.computeGlobalMassBudget();
        summary.tracker_stats = tracker.stats();
        summary.rel_tracker_mass_err =
            std::abs(summary.tracker_final_budget.total_mass - init_budget.total_mass) /
            std::max(init_budget.total_mass, 1e-300);
        double max_cls_err = 0.0;
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
        {
            double const m0 = init_budget.total_class_mass[k];
            double const m1 = summary.tracker_final_budget.total_class_mass[k];
            if (m0 > 0.0)
                max_cls_err = std::max(max_cls_err, std::abs(m1 - m0) / m0);
            else
                max_cls_err = std::max(max_cls_err, std::abs(m1) / std::max(init_budget.total_mass, 1e-300));
        }
        summary.max_tracker_class_rel_err = max_cls_err;

        // Build live host cell_id -> centroid radius map for exact moving-mesh & Eulerian excursions.
        std::unordered_map<std::uint64_t, double> live_radius_by_id;
        live_radius_by_id.reserve(n_final);
        for (std::size_t i = 0; i < n_final; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            live_radius_by_id[static_cast<std::uint64_t>(final_cells[i].ID)] =
                std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
        }

        // Excursion & return/escape counts across active tracers.
        unsigned long long local_moved = 0;
        unsigned long long local_inward = 0;
        unsigned long long local_outward = 0;
        unsigned long long local_ret_star = 0;
        unsigned long long local_esc_outer = 0;
        double const move_tol_cm = 1.0e-6 * profile.R_star_cm;
        for (MassTracer const& tr : tracker.tracers())
        {
            if (tr.parent_cell_id < global_init_cm_radii.size())
            {
                double const r0 = global_init_cm_radii[tr.parent_cell_id];
                auto const it_r1 = live_radius_by_id.find(tr.host_cell_id);
                double const r1 = (it_r1 != live_radius_by_id.end())
                                      ? it_r1->second
                                      : ((tr.host_cell_id < global_init_cm_radii.size())
                                             ? global_init_cm_radii[tr.host_cell_id]
                                             : r0);
                bool const moved = (tr.hop_count > 0) || (std::abs(r1 - r0) > move_tol_cm);
                if (moved)
                {
                    ++local_moved;
                    if (r1 < r0)
                        ++local_inward;
                    else if (r1 > r0)
                        ++local_outward;
                }
                if (r0 > profile.R_star_cm && r1 <= profile.R_star_cm)
                    ++local_ret_star;
                if (r0 <= 0.95 * r_outer && r1 > 0.95 * r_outer)
                    ++local_esc_outer;
            }
            else if (tr.hop_count > 0)
            {
                ++local_moved;
            }
        }
        local_esc_outer += tracker.exitedTracers().size();
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &local_moved, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_inward, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_outward, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_ret_star, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_esc_outer, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
        summary.tracers_moved = static_cast<std::uint64_t>(local_moved);
        summary.tracers_inward = static_cast<std::uint64_t>(local_inward);
        summary.tracers_outward = static_cast<std::uint64_t>(local_outward);
        summary.tracers_returned_to_star = static_cast<std::uint64_t>(local_ret_star);
        summary.tracers_escaped_outer = static_cast<std::uint64_t>(local_esc_outer);
    }

    if (run_line_driver_now && !line_frames.empty())
    {
        MultiSnapshotLineDriver::Config lcfg;
        double const inv_sqrt2 = 1.0 / std::sqrt(2.0);
        lcfg.observerDirections = {
            Vector3D(0.0, 0.0, 1.0),
            Vector3D(1.0, 0.0, 0.0),
            Vector3D(inv_sqrt2, 0.0, inv_sqrt2)
        };
        lcfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
        lcfg.referencePlaneOffset = r_outer;
        lcfg.lightSpeed = rsg_pilot::kSpeedOfLight;
        double const t_obs_max =
            simulation.GetTime() + 2.2 * r_outer / rsg_pilot::kSpeedOfLight + std::max(last_dt, 1.0);
        std::size_t const n_tbins = 4;
        lcfg.timeEdges.resize(n_tbins + 1, 0.0);
        for (std::size_t tb = 0; tb <= n_tbins; ++tb)
            lcfg.timeEdges[tb] = t_obs_max * static_cast<double>(tb) / static_cast<double>(n_tbins);
        std::size_t const n_vbins = 80;
        lcfg.velocityEdgesKmS.resize(n_vbins + 1, 0.0);
        for (std::size_t vb = 0; vb <= n_vbins; ++vb)
            lcfg.velocityEdgesKmS[vb] = -600.0 + 1200.0 * static_cast<double>(vb) / static_cast<double>(n_vbins);
        lcfg.timeSubSamplesPerFrame = 8;
        lcfg.use3DLOSCellIntegration = true;
        lcfg.max3DLOSCells = 4096;
        lcfg.includeCentralDirectContinuum = true;
        lcfg.includeThomsonContinuumScattering = true;
        lcfg.coreWindowVMinKmS = -150.0;
        lcfg.coreWindowVMaxKmS = 150.0;

        MultiSnapshotLineDriver line_driver(lcfg);
#ifdef RICH_MPI
        line_driver.processSnapshots(line_frames, MPI_COMM_WORLD, true);
#else
        line_driver.processSnapshots(line_frames, true);
#endif
        auto const epochs = line_driver.summarizeEpochs();
        AssertTrue(!epochs.empty(), "MultiSnapshotLineDriver produced zero epochs");
        AssertTrue(line_driver.processedFrames() == line_frames.size(),
                   "MultiSnapshotLineDriver processed frame count mismatch");

        summary.line_driver_ran = true;
        summary.line_frames_processed = line_driver.processedFrames();
        summary.line_fleck_contribution = line_driver.hAlphaTally().excludedFleckEnergy();
        AssertTrue(summary.line_fleck_contribution == 0.0,
                   "MultiSnapshotLineDriver non-zero Fleck provenance leak");

        // Validate every epoch and extract peak H-alpha epoch metrics (preferring equatorial observer 1).
        std::size_t best_idx = 0;
        double best_ha = -1.0;
        for (std::size_t ep_i = 0; ep_i < epochs.size(); ++ep_i)
        {
            auto const& ep = epochs[ep_i];
            AssertTrue(std::isfinite(ep.haCentroidKmS) && std::isfinite(ep.heII4686CentroidKmS),
                       "Non-finite line centroid in MultiSnapshotLineDriver");
            AssertTrue(std::isfinite(ep.continuumI) && std::isfinite(ep.continuumQ) && std::isfinite(ep.continuumU),
                       "Non-finite continuum Stokes in MultiSnapshotLineDriver");
            AssertTrue(std::isfinite(ep.totalI) && std::isfinite(ep.totalQ) && std::isfinite(ep.totalU),
                       "Non-finite total Stokes in MultiSnapshotLineDriver");
            if (ep.bounds.validHa)
            {
                AssertTrue(ep.bounds.R_low >= -1e-12 && ep.bounds.R_high <= 1.0 + 1e-12 &&
                               ep.bounds.R_low <= ep.bounds.R_high + 1e-12,
                           "Invalid [R_low, R_high] provenance bounds");
            }
            if (ep.observerIndex == 1 && ep.bounds.haTotal > best_ha)
            {
                best_ha = ep.bounds.haTotal;
                best_idx = ep_i;
            }
        }
        auto const& best_ep = epochs[best_idx];
        summary.line_ha_total = best_ep.bounds.haTotal;
        summary.line_ha_centroid_kms = best_ep.haCentroidKmS;
        summary.line_r_low = best_ep.bounds.R_low;
        summary.line_r_high = best_ep.bounds.R_high;
        summary.line_cont_i = best_ep.continuumI;
        summary.line_q_frac = best_ep.qFrac;
        summary.line_u_frac = best_ep.uFrac;

        if (!snapshot_dir.empty())
        {
            if (rank == 0)
                std::filesystem::create_directories(snapshot_dir);
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            summary.line_provenance_json_path =
                snapshot_dir + "/line_provenance_" + profile.model_name + "_" + run_mode + ".json";
            if (rank == 0)
                line_driver.writeProvenanceJson(summary.line_provenance_json_path);
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
        }
    }

    if (use_periodic_snapshots)
    {
        summary.last_snapshot_path = last_periodic_snap_path;
        summary.snapshots_written = periodic_snapshots_written;
    }
    else if (!snapshot_dir.empty())
    {
        if (rank == 0)
            std::filesystem::create_directories(snapshot_dir);
#ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        std::ostringstream fname;
        fname << snapshot_dir << "/snapshot_" << profile.model_name << "_" << run_mode
              << "_cycle_" << std::setw(4) << std::setfill('0') << simulation.GetCycle() << ".json";
        summary.last_snapshot_path = fname.str();
        WriteSnapshotFrameJSON(summary.last_snapshot_path, profile, run_mode, cfg.mesh_motion, cfg.enable_plumes,
                               (run_mode == "breakout" ? cfg.e_exp_erg : 0.0),
                               simulation.GetCycle(), simulation.GetTime(), last_dt,
                               tess, simulation.getCells(), group_boundaries, fate_slots, xh_slot, summary);
        summary.snapshots_written = 1;
    }

    if (capture_state_for_bitwise)
    {
        summary.owned_cells.assign(final_cells.begin(), final_cells.begin() + static_cast<std::ptrdiff_t>(n_final));
        summary.owned_extensives.assign(final_exts.begin(), final_exts.begin() + static_cast<std::ptrdiff_t>(n_final));
    }

    double total_wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - run_wall_start).count();
#ifdef RICH_MPI
    double wall_pair[2] = {loop_wall_seconds, total_wall_seconds};
    MPI_Allreduce(MPI_IN_PLACE, wall_pair, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    loop_wall_seconds = wall_pair[0];
    total_wall_seconds = wall_pair[1];
#endif
    summary.loop_wall_seconds = loop_wall_seconds;
    summary.total_wall_seconds = total_wall_seconds;

    return summary;
}

std::uint64_t CountBitwiseHydroDiffs(RunSummary const& a, RunSummary const& b,
                                     bool compare_all_tracers = true)
{
    AssertTrue(a.owned_cells.size() == b.owned_cells.size(), "Bitwise check: owned cell count mismatch");
    AssertTrue(a.owned_extensives.size() == b.owned_extensives.size(), "Bitwise check: extensive count mismatch");
    std::size_t const n_tr_compare = compare_all_tracers
                                         ? ComputationalCell3D::tracerNames.size()
                                         : std::min<std::size_t>(2, ComputationalCell3D::tracerNames.size());
    unsigned long long local_diffs = 0;
    for (std::size_t i = 0; i < a.owned_cells.size(); ++i)
    {
        ComputationalCell3D const& ca = a.owned_cells[i];
        ComputationalCell3D const& cb = b.owned_cells[i];
        Conserved3D const& ea = a.owned_extensives[i];
        Conserved3D const& eb = b.owned_extensives[i];

        if (ca.ID != cb.ID ||
            !SameDoubleBits(ca.density, cb.density) ||
            !SameDoubleBits(ca.pressure, cb.pressure) ||
            !SameDoubleBits(ca.temperature, cb.temperature) ||
            !SameDoubleBits(ca.internal_energy, cb.internal_energy) ||
            !SameVecBits(ca.velocity, cb.velocity) ||
            !SameDoubleBits(ca.Erad, cb.Erad) ||
            !SameDoubleBits(ea.mass, eb.mass) ||
            !SameVecBits(ea.momentum, eb.momentum) ||
            !SameDoubleBits(ea.energy, eb.energy) ||
            !SameDoubleBits(ea.internal_energy, eb.internal_energy) ||
            !SameDoubleBits(ea.Erad, eb.Erad))
        {
            ++local_diffs;
        }
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        {
            if (!SameDoubleBits(ca.Eg[g], cb.Eg[g]) || !SameDoubleBits(ea.Eg[g], eb.Eg[g]))
                ++local_diffs;
        }
        for (std::size_t t = 0; t < n_tr_compare; ++t)
        {
            if (!SameDoubleBits(ca.tracers[t], cb.tracers[t]) ||
                !SameDoubleBits(ea.tracers[t], eb.tracers[t]))
                ++local_diffs;
        }
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &local_diffs, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    return static_cast<std::uint64_t>(local_diffs);
}

void VerifySnapshotFile(std::string const& path, std::size_t expected_cells, int rank)
{
    int ok = 1;
    if (rank == 0)
    {
        std::ifstream in(path);
        if (!in)
        {
            ok = 0;
        }
        else
        {
            std::ostringstream ss;
            ss << in.rdbuf();
            std::string const txt = ss.str();
            bool const has_schema = txt.find("\"rsg_pilot_snapshot_v1\"") != std::string::npos;
            bool const has_budget = txt.find("\"global_fate_mass_budget\"") != std::string::npos;
            bool const has_trad = txt.find("\"radiationTemperature\":") != std::string::npos;
            bool const has_euv = txt.find("\"euvEnergyDensity54eV\":") != std::string::npos;
            bool const has_lphot = txt.find("\"photosphere_rad_luminosity_erg_s\":") != std::string::npos;
            bool const has_ncells =
                txt.find("\"n_cells\": " + std::to_string(expected_cells)) != std::string::npos;
            std::size_t cell_entries = 0;
            std::size_t pos = 0;
            while ((pos = txt.find("{\"cellID\":", pos)) != std::string::npos)
            {
                ++cell_entries;
                pos += 10;
            }
            if (!(has_schema && has_budget && has_trad && has_euv && has_lphot &&
                  has_ncells && cell_entries == expected_cells))
                ok = 0;
        }
    }
#ifdef RICH_MPI
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    AssertTrue(ok == 1, "Snapshot verification failed for: " + path);
}

void VerifyLineProvenanceJsonFile(std::string const& path, int rank)
{
    int ok = 1;
    if (rank == 0)
    {
        std::ifstream in(path);
        if (!in)
        {
            ok = 0;
        }
        else
        {
            std::ostringstream ss;
            ss << in.rdbuf();
            std::string const txt = ss.str();
            bool const has_fleck = txt.find("\"fleck_pseudo_emission_excluded\": true") != std::string::npos;
            bool const has_fates = txt.find("\"fate_classes\":") != std::string::npos;
            bool const has_vgrid = txt.find("\"v_grid_kms\":") != std::string::npos;
            bool const has_channels = txt.find("\"channels_by_fate\":") != std::string::npos;
            bool const has_epochs = txt.find("\"epochs\":") != std::string::npos;
            if (!(has_fleck && has_fates && has_vgrid && has_channels && has_epochs))
                ok = 0;
        }
    }
#ifdef RICH_MPI
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    AssertTrue(ok == 1, "MultiSnapshotLineDriver provenance JSON verification failed for: " + path);
}

void PrintRunSummary(RunSummary const& s, int rank, int nprocs)
{
    if (rank != 0)
        return;
    std::cout << std::setprecision(6) << std::scientific
              << "RSG_PILOT_RUN"
              << " model=" << s.model_name
              << " mode=" << s.mode
              << " mesh_motion=" << s.mesh_motion
              << " time_stepping=" << s.time_stepping
              << " eos=" << s.eos_mode
              << " r_soft=" << s.r_soft_frac
              << " groups=" << s.num_energy_groups
              << " opacity=" << s.opacity_backend
              << " nprocs=" << nprocs
              << " cells=" << s.n_cells_global
              << " cycles=" << s.n_cycles
              << " t_s=" << s.final_time_s
              << " M_init_Msun=" << (s.initial_mass_g / rsg_pilot::kSolarMass)
              << " hydro_mass_err=" << s.rel_hydro_mass_err
              << " tracker_mass_err=" << s.rel_tracker_mass_err
              << " tracker_cls_err=" << s.max_tracker_class_rel_err
              << " simplex_err=" << s.max_simplex_err
              << " min_rho=" << s.min_density
              << " min_T=" << s.min_temperature
              << " max_T=" << s.max_temperature
              << " max_vr_kms=" << s.max_vr_kms
              << " csm_vr_kms=" << s.csm_mean_vr_kms
              << " rad_dv_env_max=" << s.rad_diag.cumulative_max_dv_rad_env_cms
              << " rad_dv_csm_max=" << s.rad_diag.cumulative_max_dv_rad_csm_cms
              << " rad_dv_csm_mean=" << s.rad_diag.cumulative_mean_dv_rad_csm_cms
              << " tracers_moved=" << s.tracers_moved
              << " inward=" << s.tracers_inward
              << " outward=" << s.tracers_outward
              << " ret_star=" << s.tracers_returned_to_star
              << " esc_out=" << s.tracers_escaped_outer
              << " csm_M_ret_Msun=" << (s.csm_fate_mass_g[4] / rsg_pilot::kSolarMass)
              << " csm_M_esc_Msun=" << (s.csm_fate_mass_g[1] / rsg_pilot::kSolarMass)
              << " L_phot_rad=" << s.photosphere_rad_luminosity_erg_s
              << " max_cm_off=" << s.max_cm_offset
              << " loop_wall_s=" << s.loop_wall_seconds
              << " total_wall_s=" << s.total_wall_seconds;
    if (s.time_stepping != "global")
    {
        std::cout << " its_events=" << s.its_events
                  << " its_partial=" << s.its_partial_events
                  << " its_max_spread=" << static_cast<unsigned>(s.its_max_bin_spread)
                  << " its_dirichlet=" << s.its_dirichlet_accepted;
    }
    if (s.line_driver_ran)
    {
        std::cout << " line_frames=" << s.line_frames_processed
                  << " line_ha_tot=" << s.line_ha_total
                  << " line_ha_cen_kms=" << s.line_ha_centroid_kms
                  << " line_R_low=" << s.line_r_low
                  << " line_R_high=" << s.line_r_high
                  << " line_cont_I=" << s.line_cont_i
                  << " line_q_frac=" << s.line_q_frac
                  << " line_u_frac=" << s.line_u_frac;
    }
    if (s.snapshots_written > 1)
        std::cout << " snapshots_written=" << s.snapshots_written;
    std::cout << std::endl;
}

} // namespace

int main(int argc, char* argv[])
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#endif
    int rank = 0;
    int nprocs = 1;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif

    int exit_code = 0;
    std::string temp_dir_to_clean;

    try
    {
        PilotConfig const cfg = ParsePilotConfig(argc, argv);

        // Determine snapshot output directory (clean up temp dir when --out_dir is unset).
        std::string snap_dir = cfg.out_dir;
        if (snap_dir.empty() && cfg.mode == "smoke")
        {
            long pid = static_cast<long>(getpid());
#ifdef RICH_MPI
            MPI_Bcast(&pid, 1, MPI_LONG, 0, MPI_COMM_WORLD);
#endif
            snap_dir = "/tmp/rsg_pilot_smoke_" + std::to_string(pid);
            temp_dir_to_clean = snap_dir;
        }

        if (cfg.mode == "smoke")
        {
            // 0. Thread-safe SahaHydrogenHeliumEOS unit verification (round-trip & neutral/ionized limits).
            {
                rsg_pilot::SahaHydrogenHeliumEOS saha_check(5.0 / 3.0, 0.7145, 0.2685, 0.0170);
                AssertTrue(saha_check.ThreadSafe(), "SahaHydrogenHeliumEOS must be ThreadSafe()");
                tvector dummy_tr{};
                std::vector<std::string> dummy_names;
                double const mu_cool = saha_check.CalcMeanMolecularWeight(1.0e-11, 3331.0);
                double const mu_hot = saha_check.CalcMeanMolecularWeight(1.0e-7, 1.0e5);
                AssertTrue(mu_cool > 1.25 && mu_cool < 1.30, "Saha neutral photosphere mu out of [1.25, 1.30]");
                AssertTrue(mu_hot > 0.59 && mu_hot < 0.63, "Saha ionized interior mu out of [0.59, 0.63]");
                double const test_rhos[3] = {1.0e-14, 1.0e-10, 1.0e-6};
                double const test_Ts[7] = {1500.0, 3331.0, 6500.0, 10000.0, 25000.0, 1.0e5, 5.0e6};
                for (double rho_v : test_rhos)
                {
                    for (double T_v : test_Ts)
                    {
                        double const e_v = saha_check.dT2e(rho_v, T_v, dummy_tr, dummy_names);
                        double const T_back = saha_check.de2T(rho_v, e_v, dummy_tr, dummy_names);
                        double const p_v = saha_check.de2p(rho_v, e_v, dummy_tr, dummy_names);
                        double const e_back = saha_check.dp2e(rho_v, p_v, dummy_tr, dummy_names);
                        double const s_v = saha_check.dp2s(rho_v, p_v, dummy_tr, dummy_names);
                        double const p_back = saha_check.sd2p(s_v, rho_v, dummy_tr, dummy_names);
                        double const cv_v = saha_check.dT2cv(rho_v, T_v, dummy_tr, dummy_names);
                        double const c_v = saha_check.de2c(rho_v, e_v, dummy_tr, dummy_names);
                        AssertTrue(std::abs(T_back - T_v) <= 1e-11 * T_v, "Saha de2T(dT2e) round-trip failed");
                        AssertTrue(std::abs(e_back - e_v) <= 1e-13 * e_v, "Saha dp2e(de2p) round-trip failed");
                        AssertTrue(std::abs(p_back - p_v) <= 1e-13 * p_v, "Saha sd2p(dp2s) round-trip failed");
                        AssertTrue(std::isfinite(cv_v) && cv_v > 0.0 && std::isfinite(c_v) && c_v > 0.0,
                                   "Saha cv or cs non-positive/non-finite");
                    }
                }
            }

            rsg_pilot::RSGProfile1D bound_prof = rsg_pilot::LoadRSGProfileHDF5(cfg.profile_path);
            rsg_pilot::RSGProfile1D wind_prof = rsg_pilot::LoadRSGProfileHDF5(cfg.wind_profile_path);
            if (!cfg.plume_json_path.empty())
            {
                rsg_pilot::ApplyPlumeJsonParameters(bound_prof, cfg.plume_json_path);
                rsg_pilot::ApplyPlumeJsonParameters(wind_prof, cfg.plume_json_path);
            }

            // 1. Exact zero-perturbation check: control with tracker OFF vs ON.
            std::size_t const bw_cycles = (cfg.time_stepping == "global") ? 2 : 4;
            RunSummary const ctrl_off = RunPilotSimulation(
                bound_prof, "control", cfg, false, bw_cycles, "", true);
            RunSummary const ctrl_on = RunPilotSimulation(
                bound_prof, "control", cfg, true, bw_cycles, "", true);
            std::uint64_t const bit_diffs = CountBitwiseHydroDiffs(ctrl_off, ctrl_on);
            AssertTrue(bit_diffs == 0, "MassTransferTracker perturbed hydro/radiation state");

            // 2. Full smoke control run of bound_pulsator_vs18.
            RunSummary const bound_ctrl = RunPilotSimulation(
                bound_prof, "control", cfg, true, cfg.cycles, snap_dir, false);
            PrintRunSummary(bound_ctrl, rank, nprocs);

            // 3. Full smoke breakout run of bound_pulsator_vs18.
            RunSummary const bound_bo = RunPilotSimulation(
                bound_prof, "breakout", cfg, true, cfg.cycles, snap_dir, false);
            PrintRunSummary(bound_bo, rank, nprocs);

            // 4. Full smoke breakout run of slow_acc_wind_2e-3.
            RunSummary const wind_bo = RunPilotSimulation(
                wind_prof, "breakout", cfg, true, cfg.cycles, snap_dir, false);
            PrintRunSummary(wind_bo, rank, nprocs);

            // Assert all smoke verification gates.
            auto check_common = [&](RunSummary const& s) {
                AssertTrue(s.max_simplex_err < 1e-13,
                           s.model_name + "/" + s.mode + ": fate simplex error >= 1e-13");
                AssertTrue(s.max_ext_simplex_err < 1e-13,
                           s.model_name + "/" + s.mode + ": extensive fate simplex error >= 1e-13");
                AssertTrue(s.rel_hydro_mass_err < 1e-13,
                           s.model_name + "/" + s.mode + ": hydro mass conservation error >= 1e-13");
                AssertTrue(s.rel_tracker_mass_err < 1e-13,
                           s.model_name + "/" + s.mode + ": tracker mass conservation error >= 1e-13");
                AssertTrue(s.max_tracker_class_rel_err < 1e-13,
                           s.model_name + "/" + s.mode + ": tracker class conservation error >= 1e-13");
                AssertTrue(s.min_density > 0.0 && s.min_pressure > 0.0 && s.min_temperature > 0.0,
                           s.model_name + "/" + s.mode + ": non-positive thermodynamic state");
            };

            check_common(bound_ctrl);
            check_common(bound_bo);
            check_common(wind_bo);

            // Non-zero radiative breakout precursor acceleration in breakout mode (both envelope & CSM).
            AssertTrue(bound_bo.rad_diag.cumulative_max_dv_rad_env_cms > 0.0,
                       "bound breakout: zero envelope radiative acceleration");
            AssertTrue(bound_bo.rad_diag.cumulative_max_dv_rad_csm_cms > 0.0,
                       "bound breakout: zero CSM radiative precursor acceleration");
            AssertTrue(bound_bo.rad_diag.cumulative_mean_dv_rad_csm_cms > 0.0,
                       "bound breakout: non-positive mean CSM radiative precursor acceleration");
            AssertTrue(bound_bo.rad_diag.cumulative_max_dv_rad_env_cms >
                           10.0 * bound_ctrl.rad_diag.cumulative_max_dv_rad_env_cms,
                       "bound breakout: envelope radiative kick did not exceed control by >10x");

            AssertTrue(wind_bo.rad_diag.cumulative_max_dv_rad_env_cms > 0.0,
                       "wind breakout: zero envelope radiative acceleration");
            AssertTrue(wind_bo.rad_diag.cumulative_max_dv_rad_csm_cms > 0.0,
                       "wind breakout: zero CSM radiative precursor acceleration");
            AssertTrue(wind_bo.rad_diag.cumulative_mean_dv_rad_csm_cms > 0.0,
                       "wind breakout: non-positive mean CSM radiative precursor acceleration");

            // Distinct physical CSM fate dominance: bound_pulsator -> fate_ret, slow_acc_wind -> fate_esc.
            AssertTrue(bound_bo.csm_fate_mass_g[4] > bound_bo.csm_fate_mass_g[1],
                       "bound_pulsator CSM should be dominated by fate_ret over fate_esc");
            AssertTrue(wind_bo.csm_fate_mass_g[1] > wind_bo.csm_fate_mass_g[4],
                       "slow_acc_wind CSM should be dominated by fate_esc over fate_ret");

            // Verify written JSON snapshots and optional MultiSnapshotLineDriver provenance JSONs.
            VerifySnapshotFile(bound_ctrl.last_snapshot_path, bound_ctrl.n_cells_global, rank);
            VerifySnapshotFile(bound_bo.last_snapshot_path, bound_bo.n_cells_global, rank);
            VerifySnapshotFile(wind_bo.last_snapshot_path, wind_bo.n_cells_global, rank);

            if (cfg.run_line_driver)
            {
                AssertTrue(bound_bo.line_driver_ran && wind_bo.line_driver_ran,
                           "MultiSnapshotLineDriver did not execute in smoke breakout runs");
                AssertTrue(bound_bo.line_frames_processed == cfg.cycles + 1 &&
                               wind_bo.line_frames_processed == cfg.cycles + 1,
                           "MultiSnapshotLineDriver frame count mismatch in smoke");
                AssertTrue(bound_bo.line_ha_total > 0.0 && wind_bo.line_ha_total > 0.0,
                           "MultiSnapshotLineDriver zero H-alpha luminosity in smoke breakout");
                AssertTrue(bound_bo.line_cont_i > 0.0 && wind_bo.line_cont_i > 0.0,
                           "MultiSnapshotLineDriver zero continuum Stokes I in smoke breakout");
                AssertTrue(bound_bo.line_r_low > 0.5,
                           "bound_pulsator breakout should yield R_low > 0.5 in MultiSnapshotLineDriver");
                AssertTrue(wind_bo.line_r_high < 0.05,
                           "slow_acc_wind breakout should yield R_high < 0.05 in MultiSnapshotLineDriver");
                VerifyLineProvenanceJsonFile(bound_bo.line_provenance_json_path, rank);
                VerifyLineProvenanceJsonFile(wind_bo.line_provenance_json_path, rank);
            }

            if (rank == 0)
            {
                double const max_simplex = std::max({bound_ctrl.max_simplex_err,
                                                     bound_bo.max_simplex_err,
                                                     wind_bo.max_simplex_err});
                double const max_tracker_err = std::max({bound_ctrl.rel_tracker_mass_err,
                                                         bound_bo.rel_tracker_mass_err,
                                                         wind_bo.rel_tracker_mass_err});
                double const max_cls_err = std::max({bound_ctrl.max_tracker_class_rel_err,
                                                     bound_bo.max_tracker_class_rel_err,
                                                     wind_bo.max_tracker_class_rel_err});
                std::cout << std::setprecision(6) << std::scientific
                          << "RSG_PILOT_SMOKE_PASS"
                          << " nprocs=" << nprocs
                          << " groups=" << bound_bo.num_energy_groups
                          << " opacity=" << bound_bo.opacity_backend
                          << " cells=" << bound_bo.n_cells_global
                          << " cycles=" << cfg.cycles
                          << " hydro_bit_diffs=" << bit_diffs
                          << " max_simplex_err=" << max_simplex
                          << " max_tracker_mass_err=" << max_tracker_err
                          << " max_tracker_cls_err=" << max_cls_err
                          << " bound_bo_rad_dv_env_cms=" << bound_bo.rad_diag.cumulative_max_dv_rad_env_cms
                          << " bound_bo_rad_dv_csm_cms=" << bound_bo.rad_diag.cumulative_max_dv_rad_csm_cms
                          << " wind_bo_rad_dv_csm_cms=" << wind_bo.rad_diag.cumulative_max_dv_rad_csm_cms
                          << " ctrl_tracers_moved=" << bound_ctrl.tracers_moved;
                if (cfg.run_line_driver)
                {
                    std::cout << " bound_R=[" << bound_bo.line_r_low << "," << bound_bo.line_r_high << "]"
                              << " wind_R=[" << wind_bo.line_r_low << "," << wind_bo.line_r_high << "]"
                              << " bound_q_frac=" << bound_bo.line_q_frac
                              << " wind_q_frac=" << wind_bo.line_q_frac;
                }
                std::cout << std::endl;
            }
        }
        else if (cfg.mode == "passive_fate_check")
        {
            rsg_pilot::RSGProfile1D prof = rsg_pilot::LoadRSGProfileHDF5(cfg.profile_path);
            if (!cfg.plume_json_path.empty())
                rsg_pilot::ApplyPlumeJsonParameters(prof, cfg.plume_json_path);

            // Compare 2-tracer control vs 8-tracer passive-fate (tracker OFF) vs 8-tracer + MassTransferTracker.
            RunSummary const run_2tr = RunPilotSimulation(
                prof, "breakout", cfg, false, cfg.cycles, "", true, false);
            RunSummary const run_8tr_off = RunPilotSimulation(
                prof, "breakout", cfg, false, cfg.cycles, "", true, true);
            RunSummary const run_8tr_on = RunPilotSimulation(
                prof, "breakout", cfg, true, cfg.cycles, "", true, true);

            std::uint64_t const passive_fate_bit_diffs =
                CountBitwiseHydroDiffs(run_2tr, run_8tr_off, false);
            std::uint64_t const tracker_bit_diffs =
                CountBitwiseHydroDiffs(run_8tr_off, run_8tr_on, true);

            AssertTrue(passive_fate_bit_diffs == 0,
                       "Passive fate tracers perturbed hydro/radiation state (2-tracer vs 8-tracer)");
            AssertTrue(tracker_bit_diffs == 0,
                       "MassTransferTracker perturbed hydro/radiation/fate state");
            AssertTrue(run_8tr_on.max_simplex_err < 1e-13, "fate simplex error >= 1e-13");
            AssertTrue(run_8tr_on.max_ext_simplex_err < 1e-13, "extensive fate simplex error >= 1e-13");
            AssertTrue(run_8tr_on.rel_hydro_mass_err < 1e-13, "hydro mass conservation error >= 1e-13");
            AssertTrue(run_8tr_on.rel_tracker_mass_err < 1e-13, "tracker mass conservation error >= 1e-13");
            AssertTrue(run_8tr_on.max_tracker_class_rel_err < 1e-13, "tracker class error >= 1e-13");

            if (rank == 0)
            {
                std::cout << std::setprecision(6) << std::scientific
                          << "RSG_PILOT_PASSIVE_FATE_CHECK_PASS"
                          << " model=" << run_8tr_on.model_name
                          << " mesh_motion=" << run_8tr_on.mesh_motion
                          << " time_stepping=" << run_8tr_on.time_stepping
                          << " nprocs=" << nprocs
                          << " cells=" << run_8tr_on.n_cells_global
                          << " cycles=" << run_8tr_on.n_cycles
                          << " t_s=" << run_8tr_on.final_time_s
                          << " its_events=" << run_8tr_on.its_events
                          << " its_partial=" << run_8tr_on.its_partial_events
                          << " its_max_spread=" << static_cast<unsigned>(run_8tr_on.its_max_bin_spread)
                          << " passive_fate_bit_diffs=" << passive_fate_bit_diffs
                          << " tracker_bit_diffs=" << tracker_bit_diffs
                          << " max_simplex_err=" << run_8tr_on.max_simplex_err
                          << " hydro_mass_err=" << run_8tr_on.rel_hydro_mass_err
                          << " tracker_mass_err=" << run_8tr_on.rel_tracker_mass_err
                          << " tracker_cls_err=" << run_8tr_on.max_tracker_class_rel_err
                          << std::endl;
            }
        }
        else
        {
            rsg_pilot::RSGProfile1D prof = rsg_pilot::LoadRSGProfileHDF5(cfg.profile_path);
            if (!cfg.plume_json_path.empty())
                rsg_pilot::ApplyPlumeJsonParameters(prof, cfg.plume_json_path);

            RunSummary const res = RunPilotSimulation(
                prof, cfg.mode, cfg, true, cfg.cycles, snap_dir, false);
            PrintRunSummary(res, rank, nprocs);

            AssertTrue(res.max_simplex_err < 1e-13, "fate simplex error >= 1e-13");
            AssertTrue(res.rel_hydro_mass_err < 1e-13, "hydro mass conservation error >= 1e-13");
            AssertTrue(res.rel_tracker_mass_err < 1e-13, "tracker mass conservation error >= 1e-13");
            if (!res.last_snapshot_path.empty())
                VerifySnapshotFile(res.last_snapshot_path, res.n_cells_global, rank);
            if (!res.line_provenance_json_path.empty())
                VerifyLineProvenanceJsonFile(res.line_provenance_json_path, rank);
        }
    }
    catch (std::exception const& ex)
    {
        std::cerr << "[rank " << rank << "] ERROR: " << ex.what() << std::endl;
        exit_code = 1;
    }

    if (!temp_dir_to_clean.empty())
    {
#ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        if (rank == 0)
        {
            std::error_code ec;
            std::filesystem::remove_all(temp_dir_to_clean, ec);
        }
    }

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return exit_code;
}
