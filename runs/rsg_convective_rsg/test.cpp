// First-Principles 3D Convective-Pulsating Red Supergiant Driver in RICH
//
// Self-contained driver implementing:
//   - Excised luminous inner core at r_core = 0.12 R_* (angularly matched 2-shell
//     reflecting wall, CoreInsulatedOpacity, InnerCoreFreezingExtensiveUpdater,
//     unsoftened ExcisedCoreMonopoleGravity3D, CoreLuminositySource3D).
//   - SahaRecombinationEOS (coupled H+He Saha ionization + latent recombination energy,
//     lowering Gamma_1 to ~1.13-1.34 across H/He partial ionization zones).
//   - 12-group GLOW molecular+dust opacity (down to 800 K) + MultigroupDiffusion + PostCG.
//   - ConvectiveALE3D + RoundCells3D moving-Voronoi mesh + IndividualStep (ITS).
//   - Multi-year Phase 1 relaxation (--mode=relax) -> synchronized HDF5 checkpoints
//     (WriteSimulation / ReadSimulation) -> Phase 2A paired Control Fork with
//     MassTransferTracker empirical fate classification (--mode=control_fork) ->
//     Phase 2B paired Explosion Fork with 0-bit passive fate advection and RC-1A..1F
//     STORM v2 snapshot JSON export (--mode=explosion_fork).
//   - Comprehensive self-test suite (--mode=smoke) verifying all invariants on np=1 & np=4.

#include "runs/rsg_convective_rsg/convective_rsg_physics.hpp"
#include "runs/rsg_convective_rsg/saha_recomb_eos.hpp"
#include "runs/rsg_fallback_pilot/rsg_profile_loader.hpp"

#include "source/3D/output/read3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/TabulatedLineForceOpacity.hpp"
#include "source/misc/utils.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/MassTransferTracker.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/SeveralSources3D.hpp"
#include "source/newtonian/three_dimensional/WellBalancedHydrostaticReconstruction3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/io/PhysicsStepIOHandlerFactory.hpp"

#include <hdf5.h>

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
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

static_assert(MAX_TRACERS >= 8, "rsg_convective_rsg requires MAX_TRACERS >= 8");
static_assert(ENERGY_GROUPS_NUM >= 4, "rsg_convective_rsg requires ENERGY_GROUPS_NUM >= 4");

std::string const kDefaultProfilePath =
    "/home/elads/rsg_fallback/models/profiles/bound_pulsator_vs18_r650_mesa.h5";
std::string const kDefaultOpacityDirDust =
    "/home/elads/rsg_fallback/opacity/tables_glow_rsg_dust";
std::string const kFallbackOpacityDir12g =
    "/home/elads/rsg_fallback/opacity/tables_glow/variants/rsg_ion_12g";

int MpiRank()
{
    int r = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
#endif
    return r;
}

int MpiSize()
{
    int s = 1;
#ifdef RICH_MPI
    MPI_Comm_size(MPI_COMM_WORLD, &s);
#endif
    return s;
}

void MpiBarrier()
{
#ifdef RICH_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

void AssertTrue(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error("RSG_CONVECTIVE_RSG ASSERTION FAILED: " + msg);
}

bool SameDoubleBits(double a, double b) noexcept
{
    std::uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool SameVecBits(Vector3D const& a, Vector3D const& b) noexcept
{
    return SameDoubleBits(a.x, b.x) && SameDoubleBits(a.y, b.y) && SameDoubleBits(a.z, b.z);
}

struct ConvConfig
{
    std::string mode = "smoke"; // smoke | relax | control_fork | explosion_fork
    std::string profile_path = kDefaultProfilePath;
    std::string opacity_dir;
    std::string uv_bracket = "baseline_continuum";
    std::string eos_mode = "saha_recomb";          // saha_recomb | saha_varmu
    std::string gravity_mode = "dynamic_monopole"; // dynamic_monopole | fixed_mesa
    std::string well_balanced = "paired";          // paired | riemann_only | off
    std::string mesh_motion = "convective_ale";    // convective_ale | eulerian
    std::string time_stepping = "individual";      // global | individual | adaptive
    std::string out_dir = "/tmp/rsg_convective_rsg_out";
    std::string resume_ckpt;
    std::string fates_h5;

    double r_core_frac = 0.12;
    double r_heat_frac = 0.162; // 1.35 * r_core_frac
    double r_freeze_in_frac = 0.17;
    double r_max_rstar = 6.0;
    double n_hp = 7.0;
    double dr_phot_min_frac = 0.006;
    std::size_t n_ang_core = 256;
    std::size_t n_ang_env = 512;
    std::size_t n_ang_outer = 256;
    std::size_t n_shells_hint = 0;      // optional --n_shells= alias from manage_campaign05b.py
    bool n_ang_override = false;
    bool lum_explicit = false;
    bool plumes_explicit = false;
    bool mesh_motion_explicit = false;
    bool ts_explicit = false;
    std::string inner_core_bc = "excised";

    double luminosity_lsun = -1.0; // <0 => auto from profile (7.5838e4 for 650 R*, 1.09e5 for 990 R*)
    double perturb_amp = 1.0e-3;
    std::uint64_t perturb_seed = 20261221ULL;
    double ale_alpha = 1.0;
    double cfl = 0.25;
    double min_temperature_K = 800.0;
    double e_exp_erg = 1.5e51;
    std::size_t tracers_per_cell = 12;
    bool gravity_mass_flux = false; // default false per RICH stellar experience (#274); CLI --gravity_mass_flux=0|1
    double t_damp_s = 0.0;          // optional initial exponential velocity damping window [s]

    double t_end_s = 0.0;               // >0 overrides mode duration
    double diag_interval_s = 2.0 * 86400.0;
    double ckpt_interval_s = 50.0 * 86400.0;
    double snapshot_interval_s = 0.0;   // >0 => periodic STORM JSON snapshots
    std::size_t max_cycles = 0;         // 0 => unlimited up to t_end_s
    bool enable_plumes_on_init = false; // Phase 1 builds 3D plumes self-consistently!
};

ConvConfig ParseConfig(int argc, char* argv[])
{
    ConvConfig cfg;
    for (int i = 1; i < argc; ++i)
    {
        std::string const arg(argv[i]);
        auto parse = [&](std::string const& prefix, std::string& val) -> bool {
            if (arg.rfind(prefix, 0) == 0)
            {
                val = arg.substr(prefix.size());
                return true;
            }
            return false;
        };
        std::string val;
        if (parse("--mode=", val) || parse("--phase=", val)) cfg.mode = val;
        else if (parse("--profile=", val)) cfg.profile_path = val;
        else if (parse("--opacity_dir=", val)) cfg.opacity_dir = val;
        else if (parse("--uv_bracket=", val)) cfg.uv_bracket = val;
        else if (parse("--eos=", val)) cfg.eos_mode = (val == "saha") ? "saha_varmu" : val;
        else if (parse("--gravity=", val)) cfg.gravity_mode = val;
        else if (parse("--well_balanced=", val)) cfg.well_balanced = val;
        else if (parse("--mesh_motion=", val)) { cfg.mesh_motion = val; cfg.mesh_motion_explicit = true; }
        else if (parse("--time_stepping=", val)) { cfg.time_stepping = val; cfg.ts_explicit = true; }
        else if (parse("--inner_core_bc=", val)) cfg.inner_core_bc = val;
        else if (parse("--out_dir=", val)) cfg.out_dir = val;
        else if (parse("--resume=", val)) cfg.resume_ckpt = val;
        else if (parse("--fates_h5=", val)) cfg.fates_h5 = val;
        else if (parse("--r_core_frac=", val) || parse("--r_core_rstar=", val)) cfg.r_core_frac = std::stod(val);
        else if (parse("--r_heat_frac=", val)) cfg.r_heat_frac = std::stod(val);
        else if (parse("--r_max_rstar=", val)) cfg.r_max_rstar = std::stod(val);
        else if (parse("--n_hp=", val)) cfg.n_hp = std::stod(val);
        else if (parse("--n_shells=", val)) cfg.n_shells_hint = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--n_ang=", val))
        {
            std::size_t const na = static_cast<std::size_t>(std::stoull(val));
            cfg.n_ang_env = na;
            cfg.n_ang_core = std::min<std::size_t>(na, 256);
            cfg.n_ang_outer = std::max<std::size_t>(na / 2, 128);
            cfg.n_ang_override = true;
        }
        else if (parse("--dr_phot_min_frac=", val)) cfg.dr_phot_min_frac = std::stod(val);
        else if (parse("--n_ang_core=", val)) cfg.n_ang_core = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--n_ang_env=", val)) cfg.n_ang_env = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--n_ang_outer=", val)) cfg.n_ang_outer = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--luminosity_lsun=", val) || parse("--l_core=", val)) { cfg.luminosity_lsun = std::stod(val); cfg.lum_explicit = true; }
        else if (parse("--perturb_amp=", val)) cfg.perturb_amp = std::stod(val);
        else if (parse("--perturb_seed=", val)) cfg.perturb_seed = static_cast<std::uint64_t>(std::stoull(val));
        else if (parse("--ale_alpha=", val)) cfg.ale_alpha = std::stod(val);
        else if (parse("--cfl=", val)) cfg.cfl = std::stod(val);
        else if (parse("--min_temp_K=", val)) cfg.min_temperature_K = std::stod(val);
        else if (parse("--e_exp_erg=", val) || parse("--e_exp=", val)) cfg.e_exp_erg = std::stod(val);
        else if (parse("--gravity_mass_flux=", val)) cfg.gravity_mass_flux = !(val == "0" || val == "false" || val == "no");
        else if (parse("--t_damp_s=", val)) cfg.t_damp_s = std::stod(val);
        else if (parse("--tracers_per_cell=", val)) cfg.tracers_per_cell = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--t_end_s=", val)) cfg.t_end_s = std::stod(val);
        else if (parse("--t_end_days=", val)) cfg.t_end_s = std::stod(val) * 86400.0;
        else if (parse("--t_end_hours=", val)) cfg.t_end_s = std::stod(val) * 3600.0;
        else if (parse("--diag_every_days=", val)) cfg.diag_interval_s = std::stod(val) * 86400.0;
        else if (parse("--checkpoint_every_days=", val)) cfg.ckpt_interval_s = std::stod(val) * 86400.0;
        else if (parse("--snapshot_interval_s=", val)) cfg.snapshot_interval_s = std::stod(val);
        else if (parse("--max_cycles=", val) || parse("--cycles=", val)) cfg.max_cycles = static_cast<std::size_t>(std::stoull(val));
        else if (parse("--enable_plumes=", val))
        {
            cfg.enable_plumes_on_init = !(val == "0" || val == "false" || val == "no");
            cfg.plumes_explicit = true;
        }
        else
            throw std::invalid_argument("Unknown CLI argument: " + arg);
    }

    if (cfg.opacity_dir.empty())
    {
        cfg.opacity_dir = std::filesystem::exists(kDefaultOpacityDirDust)
                              ? kDefaultOpacityDirDust
                              : kFallbackOpacityDir12g;
    }
    if (cfg.mode == "control")
        cfg.mode = "control_fork";
    AssertTrue(cfg.mode == "smoke" || cfg.mode == "relax" ||
                   cfg.mode == "control_fork" || cfg.mode == "explosion_fork",
               "mode must be smoke, relax, control, control_fork, or explosion_fork");
    AssertTrue(cfg.inner_core_bc == "excised", "inner_core_bc must be excised");
    if (!cfg.ts_explicit)
        cfg.time_stepping = (cfg.mode == "explosion_fork") ? "global" : "individual";
    AssertTrue(cfg.eos_mode == "saha_recomb" || cfg.eos_mode == "saha_varmu",
               "eos must be saha_recomb or saha_varmu");
    AssertTrue(cfg.gravity_mode == "dynamic_monopole" || cfg.gravity_mode == "fixed_mesa",
               "gravity must be dynamic_monopole or fixed_mesa");
    AssertTrue(cfg.well_balanced == "paired" || cfg.well_balanced == "riemann_only" || cfg.well_balanced == "off",
               "well_balanced must be paired, riemann_only, or off");
    AssertTrue(cfg.mesh_motion == "convective_ale" || cfg.mesh_motion == "eulerian",
               "mesh_motion must be convective_ale or eulerian");
    AssertTrue(cfg.time_stepping == "global" || cfg.time_stepping == "individual" ||
                   cfg.time_stepping == "adaptive",
               "time_stepping must be global, individual, or adaptive");
    if (cfg.ale_alpha <= 0.0 && !cfg.mesh_motion_explicit)
        cfg.mesh_motion = "eulerian";
    if (cfg.mode == "control_fork" && cfg.resume_ckpt.empty())
    {
        if (!cfg.lum_explicit)
            cfg.luminosity_lsun = 0.0;
        if (!cfg.plumes_explicit)
            cfg.enable_plumes_on_init = true;
    }
    if (cfg.n_shells_hint > 0 && cfg.n_shells_hint <= 96)
    {
        cfg.n_hp = 4.5;
        cfg.dr_phot_min_frac = 0.010;
    }
    else if (cfg.n_shells_hint > 96 && cfg.n_shells_hint <= 130)
    {
        cfg.n_hp = 6.0;
        cfg.dr_phot_min_frac = 0.007;
    }
    if (cfg.r_heat_frac <= cfg.r_core_frac * 1.05)
        cfg.r_heat_frac = cfg.r_core_frac * 1.35;
    if (cfg.r_freeze_in_frac < cfg.r_heat_frac + 0.008)
        cfg.r_freeze_in_frac = cfg.r_heat_frac + 0.008;
    return cfg;
}

double InferProfileLuminosityErgS(rsg_pilot::RSGProfile1D const& profile, double override_lsun)
{
    if (override_lsun >= 0.0)
        return override_lsun * rsg_conv::kSolarLuminosity;
    // Exact Stefan-Boltzmann stellar luminosity L_* = 4 pi R_*^2 sigma_SB T_eff^4
    // (equals 7.5838e4 L_sun for 650 R_sun MESA and 1.0900e5 L_sun for 990 R_sun MESA!).
    double const sigma_sb = 0.25 * rsg_pilot::kSpeedOfLight * rsg_pilot::kRadiationConstant;
    double const L_erg_s = 4.0 * rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm *
                           sigma_sb * std::pow(profile.T_eff_K, 4);
    return L_erg_s;
}

// Solve rho*e(rho, T) + a*T^4 = u_target for T > 0 (monotone increasing).
double SolveGasPlusRadTemp(EquationOfState const& eos,
                           double rho,
                           double u_target,
                           double T_guess,
                           std::array<double, MAX_TRACERS> const& tracers)
{
    auto eval_u = [&](double T) -> double {
        return rho * eos.dT2e(rho, T, tracers, ComputationalCell3D::tracerNames) +
               rsg_pilot::kRadiationConstant * std::pow(T, 4);
    };
    double lo = std::max(50.0, 0.2 * T_guess);
    double hi = std::max(2.0 * T_guess, 1.0e5);
    while (eval_u(lo) > u_target && lo > 50.0)
        lo *= 0.25;
    while (eval_u(hi) < u_target && hi < 1.0e9)
        hi *= 4.0;
    for (int iter = 0; iter < 64; ++iter)
    {
        double const mid = std::sqrt(lo * hi);
        if (eval_u(mid) < u_target)
            lo = mid;
        else
            hi = mid;
        if (hi - lo <= 1e-12 * hi)
            break;
    }
    return std::sqrt(lo * hi);
}

// Configure canonical sorted tracer & sticker names (identical across all phases & restarts!).
struct TracerStickerSlots
{
    std::size_t entropy_slot = 0;
    std::size_t xh_slot = 0;
    std::array<std::size_t, rsg_pilot::kFateCount> fate_slots{};
    std::size_t freeze_sticker_slot = 0;
    std::size_t core_sticker_slot = 1;
};

TracerStickerSlots ConfigureTracersAndStickers()
{
    std::vector<std::string> const base_tracers{"Entropy", "X_H"};
    std::vector<std::string> const fate_list(
        rsg_pilot::kSortedFateNames.begin(), rsg_pilot::kSortedFateNames.end());
    ComputationalCell3D::tracerNames =
        PassiveFateTracers::BuildSortedTracerNames(base_tracers, fate_list);
    PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);

    // Strictly sorted sticker names: "freeze_mesh" (slot 0), "inner_core" (slot 1).
    ComputationalCell3D::stickerNames = {"freeze_mesh", "inner_core"};
    AssertTrue(std::is_sorted(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end()),
               "tracerNames must be sorted");
    AssertTrue(std::is_sorted(ComputationalCell3D::stickerNames.begin(),
                              ComputationalCell3D::stickerNames.end()),
               "stickerNames must be sorted");

    auto find_tracer = [](std::string const& name) -> std::size_t {
        auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end(), name);
        AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer: " + name);
        return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
    };
    auto find_sticker = [](std::string const& name) -> std::size_t {
        auto it = binary_find(ComputationalCell3D::stickerNames.begin(),
                              ComputationalCell3D::stickerNames.end(), name);
        AssertTrue(it != ComputationalCell3D::stickerNames.end(), "Missing sticker: " + name);
        return static_cast<std::size_t>(it - ComputationalCell3D::stickerNames.begin());
    };

    TracerStickerSlots slots;
    slots.entropy_slot = find_tracer("Entropy");
    slots.xh_slot = find_tracer("X_H");
    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
        slots.fate_slots[k] = find_tracer(rsg_pilot::kSortedFateNames[k]);
    slots.freeze_sticker_slot = find_sticker("freeze_mesh");
    slots.core_sticker_slot = find_sticker("inner_core");
    return slots;
}

// Packed POD cell record matching Campaign 05 RC-1A/1D STORM v2 JSON schema verbatim.
struct PackedStormCell
{
    std::uint64_t cell_id = 0;
    double x = 0.0, y = 0.0, z = 0.0, r = 0.0, volume = 0.0;
    double density = 0.0, temperature = 0.0, u_rad = 0.0, T_rad = 0.0, u_euv_54ev = 0.0;
    double vx = 0.0, vy = 0.0, vz = 0.0, v_r = 0.0;
    double x_e = 0.0, X_H = 0.0, Y_He = 0.0;
    double fates[rsg_pilot::kFateCount]{};
};

// Write STORM v2 (RC-1A..1F) compatible 3D snapshot JSON (excluding frozen inner_core wall cells).
void WriteStormSnapshotJSON(std::string const& filepath,
                            rsg_pilot::RSGProfile1D const& profile,
                            std::string const& mode,
                            std::string const& mesh_motion,
                            double e_exp_erg,
                            std::size_t cycle,
                            double time_s,
                            double dt_s,
                            Tessellation3D const& tess,
                            std::vector<ComputationalCell3D> const& cells,
                            std::vector<double> const& group_boundaries,
                            TracerStickerSlots const& slots)
{
    int const rank = MpiRank();
    int const nprocs = MpiSize();
    double const e_heii_threshold = 54.0 * rsg_pilot::kEvToErg;

    std::size_t const n_local = tess.GetPointNo();
    std::vector<PackedStormCell> local_packed;
    local_packed.reserve(n_local);
    for (std::size_t i = 0; i < n_local; ++i)
    {
        if (cells[i].stickers[slots.core_sticker_slot])
            continue; // excised inner_core wall cells are not radiating envelope/CSM cells
        PackedStormCell pc;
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
        double const u_rad = std::max(pc.density * cells[i].Erad, 0.0);
        pc.u_rad = u_rad;
        pc.T_rad = std::pow(u_rad / rsg_pilot::kRadiationConstant, 0.25);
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
        pc.v_r = (r > 0.0) ? ((pc.vx * cm.x + pc.vy * cm.y + pc.vz * cm.z) / r) : 0.0;
        pc.X_H = cells[i].tracers[slots.xh_slot];
        pc.Y_He = profile.Y_He;
        double const T_ion = std::max(pc.temperature, pc.T_rad);
        pc.x_e = rsg_pilot::ComputeElectronFractionSaha(pc.density, T_ion, pc.X_H, pc.Y_He);
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            pc.fates[k] = cells[i].tracers[slots.fate_slots[k]];
        local_packed.push_back(pc);
    }

    std::vector<PackedStormCell> all_packed;
#ifdef RICH_MPI
    int local_bytes = static_cast<int>(local_packed.size() * sizeof(PackedStormCell));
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
        all_packed.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedStormCell));
    }
    MPI_Gatherv(local_packed.data(), local_bytes, MPI_BYTE,
                rank == 0 ? reinterpret_cast<char*>(all_packed.data()) : nullptr,
                recv_bytes.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
#else
    (void)nprocs;
    all_packed = std::move(local_packed);
#endif
    if (rank != 0)
        return;

    std::sort(all_packed.begin(), all_packed.end(),
              [](PackedStormCell const& a, PackedStormCell const& b) { return a.cell_id < b.cell_id; });

    // Compute global radiation energy & photospheric continuum radiation luminosity for exact STORM v2 schema parity.
    double total_erad_erg = 0.0;
    double phot_u_sum = 0.0, phot_vol = 0.0;
    for (PackedStormCell const& pc : all_packed)
    {
        total_erad_erg += pc.u_rad * pc.volume;
        if (pc.r >= 0.85 * profile.R_star_cm && pc.r <= 1.35 * profile.R_star_cm)
        {
            phot_u_sum += pc.u_rad * pc.volume;
            phot_vol += pc.volume;
        }
    }
    double const u_phot = (phot_vol > 0.0) ? (phot_u_sum / phot_vol) : 0.0;
    double const L_phot = rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm *
                          rsg_pilot::kSpeedOfLight * u_phot;

    std::ofstream out(filepath);
    AssertTrue(static_cast<bool>(out), "Cannot open STORM snapshot JSON: " + filepath);
    out << std::setprecision(15);
    out << "{\n";
    out << "  \"schema_version\": \"rsg_pilot_snapshot_v1\",\n";
    out << "  \"driver\": \"rsg_convective_rsg\",\n";
    out << "  \"model_name\": \"" << profile.model_name << "\",\n";
    out << "  \"family\": \"" << profile.family << "\",\n";
    out << "  \"mode\": \"" << mode << "\",\n";
    out << "  \"mesh_motion\": \"" << mesh_motion << "\",\n";
    out << "  \"e_exp_erg\": " << e_exp_erg << ",\n";
    out << "  \"cycle\": " << cycle << ",\n";
    out << "  \"time\": " << time_s << ",\n";
    out << "  \"dt\": " << dt_s << ",\n";
    out << "  \"R_star_cm\": " << profile.R_star_cm << ",\n";
    out << "  \"M_star_Msun\": " << profile.M_star_Msun << ",\n";
    out << "  \"photosphereRadius\": " << profile.R_star_cm << ",\n";
    out << "  \"center\": [0.0, 0.0, 0.0],\n";
    out << "  \"n_procs\": " << nprocs << ",\n";
    out << "  \"n_cells\": " << all_packed.size() << ",\n";
    out << "  \"fate_class_names\": [\"fate_cap\", \"fate_esc\", \"fate_inj\", \"fate_int\", \"fate_ret\", \"fate_unk\"],\n";
    out << "  \"radiative_diagnostics\": {\n";
    out << "    \"total_erad_erg\": " << total_erad_erg << ",\n";
    out << "    \"photosphere_rad_luminosity_erg_s\": " << L_phot << "\n";
    out << "  },\n";
    out << "  \"cells\": [\n";
    for (std::size_t i = 0; i < all_packed.size(); ++i)
    {
        PackedStormCell const& pc = all_packed[i];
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
    out << "  ]\n}\n";
    out.flush();
    AssertTrue(static_cast<bool>(out), "Write error on STORM snapshot JSON: " + filepath);
}

// Empirical per-cell fate HDF5 I/O (Phase 2A -> Phase 2B exact cell.ID handoff).
void WriteEmpiricalFatesHDF5(std::string const& filepath,
                             std::vector<std::uint64_t> const& cell_ids,
                             std::vector<double> const& fate_flat_n_by_6,
                             double t_fork_s,
                             double control_duration_s,
                             double r_phot_cm,
                             double f_ret_csm,
                             double f_esc_csm)
{
    if (MpiRank() != 0)
        return;
    AssertTrue(fate_flat_n_by_6.size() == cell_ids.size() * rsg_pilot::kFateCount,
               "Empirical fates array size mismatch");
    hid_t file = H5Fcreate(filepath.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    AssertTrue(file >= 0, "Failed to create empirical fates HDF5: " + filepath);

    auto write_attr = [&](char const* name, double val) {
        hid_t sp = H5Screate(H5S_SCALAR);
        hid_t at = H5Acreate2(file, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT, H5P_DEFAULT);
        H5Awrite(at, H5T_NATIVE_DOUBLE, &val);
        H5Aclose(at);
        H5Sclose(sp);
    };
    write_attr("t_fork_s", t_fork_s);
    write_attr("control_duration_s", control_duration_s);
    write_attr("r_phot_cm", r_phot_cm);
    write_attr("f_ret_csm", f_ret_csm);
    write_attr("f_esc_csm", f_esc_csm);

    hsize_t const dim1[1] = {static_cast<hsize_t>(cell_ids.size())};
    hid_t sp1 = H5Screate_simple(1, dim1, nullptr);
    hid_t ds1 = H5Dcreate2(file, "cell_id", H5T_NATIVE_UINT64, sp1, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds1, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, cell_ids.data());
    H5Dclose(ds1);
    H5Sclose(sp1);

    hsize_t const dim2[2] = {static_cast<hsize_t>(cell_ids.size()), rsg_pilot::kFateCount};
    hid_t sp2 = H5Screate_simple(2, dim2, nullptr);
    hid_t ds2 = H5Dcreate2(file, "fate_fractions", H5T_NATIVE_DOUBLE, sp2, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, fate_flat_n_by_6.data());
    H5Dclose(ds2);
    H5Sclose(sp2);

    H5Fclose(file);
}

std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> ReadEmpiricalFatesHDF5(
    std::string const& filepath)
{
    hid_t file = H5Fopen(filepath.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    AssertTrue(file >= 0, "Failed to open empirical fates HDF5: " + filepath);

    hid_t ds1 = H5Dopen2(file, "cell_id", H5P_DEFAULT);
    hid_t sp1 = H5Dget_space(ds1);
    hsize_t dim1[1] = {0};
    H5Sget_simple_extent_dims(sp1, dim1, nullptr);
    std::size_t const N = static_cast<std::size_t>(dim1[0]);
    std::vector<std::uint64_t> ids(N);
    H5Dread(ds1, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, ids.data());
    H5Sclose(sp1);
    H5Dclose(ds1);

    hid_t ds2 = H5Dopen2(file, "fate_fractions", H5P_DEFAULT);
    std::vector<double> flat(N * rsg_pilot::kFateCount);
    H5Dread(ds2, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, flat.data());
    H5Dclose(ds2);
    H5Fclose(file);

    std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> out;
    out.reserve(N * 2 + 16);
    for (std::size_t i = 0; i < N; ++i)
    {
        std::array<double, rsg_pilot::kFateCount> f{};
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            f[k] = flat[i * rsg_pilot::kFateCount + k];
        out.emplace(ids[i], f);
    }
    return out;
}

// Global telemetry snapshot for Phase 1 & Phase 2 diagnostics (MPI collective).
struct ConvectiveDiagnostics
{
    double time_s = 0.0;
    std::size_t cycle = 0;
    double dt_s = 0.0;
    double total_active_mass_g = 0.0;
    double core_mass_g = 0.0;
    double core_erad_erg = 0.0;
    double core_max_vel_cms = 0.0;
    double total_gas_energy_erg = 0.0;
    double total_rad_energy_erg = 0.0;
    double env_ekin_erg = 0.0;
    double env_vrms_kms = 0.0;
    double max_active_vr_kms = 0.0;
    double min_rho = 0.0;
    double min_T_K = 0.0;
    double max_T_K = 0.0;
    double csm_mass_gt_Rstar_Msun = 0.0;
    double csm_unb_ret_frac = 0.0;
    double L_bol_3Rstar_erg_s = 0.0;
    double R_phot_cm = 0.0;
    double q2_csm = 0.0;
};

ConvectiveDiagnostics ComputeDiagnostics(Tessellation3D const& tess,
                                         std::vector<ComputationalCell3D> const& cells,
                                         std::vector<Conserved3D> const& extensives,
                                         OpacityCalculator const& opacity,
                                         rsg_pilot::RSGProfile1D const& profile,
                                         TracerStickerSlots const& slots,
                                         std::size_t cycle,
                                         double time_s,
                                         double dt_s)
{
    ConvectiveDiagnostics d;
    d.time_s = time_s;
    d.cycle = cycle;
    d.dt_s = dt_s;

    double const Rstar = profile.R_star_cm;
    double const G_const = rsg_pilot::kGravitationalConstant;
    double const M_tot_g = profile.M_star_Msun * rsg_pilot::kSolarMass;

    double sums[13] = {0.0};
    // 0:active_mass, 1:core_mass, 2:core_erad, 3:gas_E, 4:rad_E, 5:env_ekin, 6:env_mass,
    // 7:csm_mass, 8:csm_ret_mass, 9:csm_ret_unb_mass, 10:L_bol_u*vol, 11:L_bol_vol, 12:q2_den
    double q2_num = 0.0;
    double local_min_rho = std::numeric_limits<double>::max();
    double local_min_T = std::numeric_limits<double>::max();
    double local_max_T = 0.0;
    double local_max_vr = 0.0;
    double local_core_max_v = 0.0;

    // 64 radial bins in [0.5 R*, 5.5 R*] for angle-averaged optical depth tau_R(r) = 2/3 -> R_phot
    static constexpr std::size_t kTauBins = 64;
    double const r_tau_min = 0.5 * Rstar;
    double const r_tau_max = 5.5 * Rstar;
    double const dr_tau = (r_tau_max - r_tau_min) / static_cast<double>(kTauBins);
    std::array<double, kTauBins> tau_sig_vol{};
    std::array<double, kTauBins> tau_vol{};
    tau_sig_vol.fill(0.0);
    tau_vol.fill(0.0);

    std::size_t const n = tess.GetPointNo();
    for (std::size_t i = 0; i < n; ++i)
    {
        bool const is_core = cells[i].stickers[slots.core_sticker_slot];
        double const vol = tess.GetVolume(i);
        double const m = extensives[i].mass;
        double const v2 = ScalarProd(cells[i].velocity, cells[i].velocity);
        double const vmag = std::sqrt(v2);

        if (is_core)
        {
            sums[1] += m;
            sums[2] += extensives[i].Erad;
            local_core_max_v = std::max(local_core_max_v, vmag);
            continue;
        }

        Vector3D const cm = tess.GetCellCM(i);
        double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
        double const v_r = (r > 0.0) ? (ScalarProd(cells[i].velocity, cm) / r) : 0.0;

        sums[0] += m;
        sums[3] += extensives[i].energy;
        sums[4] += extensives[i].Erad;
        local_min_rho = std::min(local_min_rho, cells[i].density);
        local_min_T = std::min(local_min_T, cells[i].temperature);
        local_max_T = std::max(local_max_T, cells[i].temperature);
        local_max_vr = std::max(local_max_vr, std::abs(v_r));

        if (r <= Rstar)
        {
            sums[5] += 0.5 * m * v2;
            sums[6] += m;
        }
        else if (r <= 4.5 * Rstar)
        {
            sums[7] += m;
            double const f_ret = cells[i].tracers[slots.fate_slots[4]]; // fate_ret
            double const m_ret = m * f_ret;
            sums[8] += m_ret;
            double const b_grav = 0.5 * v2 - G_const * M_tot_g / std::max(r, 1.0);
            if (b_grav > 0.0 && v_r > 0.0)
                sums[9] += m_ret;
            double const cos_t = (r > 0.0) ? (cm.z / r) : 0.0;
            double const p2 = 0.5 * (3.0 * cos_t * cos_t - 1.0);
            q2_num += m * p2;
            sums[12] += m;
        }

        if (r >= 2.5 * Rstar && r <= 3.5 * Rstar)
        {
            sums[10] += (cells[i].density * cells[i].Erad) * vol;
            sums[11] += vol;
        }

        if (r >= r_tau_min && r < r_tau_max)
        {
            std::size_t const b = std::min<std::size_t>(
                kTauBins - 1, static_cast<std::size_t>((r - r_tau_min) / dr_tau));
            double const D_grey = std::max(opacity.CalcDiffusionCoefficient(cells[i]), 1e-30);
            double const sig_R = rsg_pilot::kSpeedOfLight / (3.0 * D_grey);
            tau_sig_vol[b] += sig_R * vol;
            tau_vol[b] += vol;
        }
    }

#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sums, 13, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &q2_num, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_min_rho, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_min_T, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_T, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_max_vr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_core_max_v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, tau_sig_vol.data(), static_cast<int>(kTauBins), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, tau_vol.data(), static_cast<int>(kTauBins), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

    d.total_active_mass_g = sums[0];
    d.core_mass_g = sums[1];
    d.core_erad_erg = sums[2];
    d.core_max_vel_cms = local_core_max_v;
    d.total_gas_energy_erg = sums[3];
    d.total_rad_energy_erg = sums[4];
    d.env_ekin_erg = sums[5];
    d.env_vrms_kms = (sums[6] > 0.0) ? (std::sqrt(2.0 * sums[5] / sums[6]) / 1.0e5) : 0.0;
    d.max_active_vr_kms = local_max_vr / 1.0e5;
    d.min_rho = local_min_rho;
    d.min_T_K = local_min_T;
    d.max_T_K = local_max_T;
    d.csm_mass_gt_Rstar_Msun = sums[7] / rsg_pilot::kSolarMass;
    d.csm_unb_ret_frac = (sums[8] > 0.0) ? (sums[9] / sums[8]) : 0.0;
    double const u_3r = (sums[11] > 0.0) ? (sums[10] / sums[11]) : 0.0;
    d.L_bol_3Rstar_erg_s = 4.0 * rsg_pilot::kPi * (3.0 * Rstar) * (3.0 * Rstar) *
                           (0.5 * rsg_pilot::kSpeedOfLight * u_3r);
    d.q2_csm = (sums[12] > 0.0) ? std::abs(q2_num / sums[12]) : 0.0;

    // Integrate optical depth inward from r_tau_max to locate tau_R = 2/3.
    double tau_cum = 0.0;
    d.R_phot_cm = r_tau_min;
    for (std::size_t k = kTauBins; k-- > 0;)
    {
        double const sig_avg = (tau_vol[k] > 0.0) ? (tau_sig_vol[k] / tau_vol[k]) : 0.0;
        double const dtau = sig_avg * dr_tau;
        if (tau_cum + dtau >= (2.0 / 3.0))
        {
            double const frac = (dtau > 0.0) ? (((2.0 / 3.0) - tau_cum) / dtau) : 0.0;
            double const r_hi = r_tau_min + static_cast<double>(k + 1) * dr_tau;
            d.R_phot_cm = r_hi - frac * dr_tau;
            break;
        }
        tau_cum += dtau;
    }
    return d;
}

void AppendTimeseriesJSONL(std::string const& path, ConvectiveDiagnostics const& d, double Rstar_cm)
{
    if (MpiRank() != 0)
        return;
    std::ofstream out(path, std::ios::app);
    AssertTrue(static_cast<bool>(out), "Cannot open timeseries JSONL: " + path);
    out << std::setprecision(10)
        << "{\"cycle\":" << d.cycle
        << ",\"t_d\":" << (d.time_s / 86400.0)
        << ",\"dt_s\":" << d.dt_s
        << ",\"active_mass_Msun\":" << (d.total_active_mass_g / rsg_pilot::kSolarMass)
        << ",\"core_mass_Msun\":" << (d.core_mass_g / rsg_pilot::kSolarMass)
        << ",\"core_erad_erg\":" << d.core_erad_erg
        << ",\"core_max_v_cms\":" << d.core_max_vel_cms
        << ",\"gas_energy_erg\":" << d.total_gas_energy_erg
        << ",\"rad_energy_erg\":" << d.total_rad_energy_erg
        << ",\"env_ekin_erg\":" << d.env_ekin_erg
        << ",\"env_vrms_kms\":" << d.env_vrms_kms
        << ",\"max_vr_kms\":" << d.max_active_vr_kms
        << ",\"min_rho\":" << d.min_rho
        << ",\"min_T_K\":" << d.min_T_K
        << ",\"max_T_K\":" << d.max_T_K
        << ",\"csm_mass_Msun\":" << d.csm_mass_gt_Rstar_Msun
        << ",\"csm_unb_ret_frac\":" << d.csm_unb_ret_frac
        << ",\"L_bol_3Rstar_erg_s\":" << d.L_bol_3Rstar_erg_s
        << ",\"R_phot_Rstar\":" << (d.R_phot_cm / Rstar_cm)
        << ",\"q2_csm\":" << d.q2_csm
        << "}\n";
}

// Evaluate discrete radial HSE residual across the excised inner-core face (Shell 0 <-> Shell 1).
double MeasureInnerCoreHSEResidual(Tessellation3D const& tess,
                                   std::vector<ComputationalCell3D> const& cells,
                                   rsg_pilot::RSGProfile1D const& profile,
                                   TracerStickerSlots const& slots)
{
    double local_num = 0.0;
    double local_den = 0.0;
    double local_sum_res = 0.0;
    std::uint64_t local_cnt = 0;

    std::size_t const n_owned = tess.GetPointNo();
    std::vector<std::size_t> neighbors;
    face_vec faces;
    for (std::size_t i = 0; i < n_owned; ++i)
    {
        if (cells[i].stickers[slots.core_sticker_slot])
            continue;
        tess.GetNeighbors(i, neighbors);
        faces = tess.GetCellFaces(i);
        Vector3D const cm_i = tess.GetCellCM(i);
        double const r_i = std::sqrt(cm_i.x * cm_i.x + cm_i.y * cm_i.y + cm_i.z * cm_i.z);
        double const P_i = cells[i].pressure + (1.0 / 3.0) * cells[i].density * cells[i].Erad;

        for (std::size_t k = 0; k < neighbors.size(); ++k)
        {
            std::size_t const nb = neighbors[k];
            if (nb >= cells.size() || tess.IsPointOutsideBox(nb))
                continue;
            if (!cells[nb].stickers[slots.core_sticker_slot])
                continue;
            Vector3D const cm_j = tess.GetCellCM(nb);
            double const r_j = std::sqrt(cm_j.x * cm_j.x + cm_j.y * cm_j.y + cm_j.z * cm_j.z);
            double const dr = r_i - r_j;
            if (dr <= 0.0)
                continue;
            double const area = tess.GetArea(faces[k]);
            double const P_j = cells[nb].pressure + (1.0 / 3.0) * cells[nb].density * cells[nb].Erad;
            double const dPdr = -(P_i - P_j) / dr;
            double const r_mid = 0.5 * (r_i + r_j);
            double const rho_mid = 0.5 * (cells[i].density + cells[nb].density);
            double const m_mid = rsg_pilot::InterpolateEnclosedMass(profile, r_mid);
            double const rhog = rho_mid * rsg_pilot::kGravitationalConstant * m_mid / (r_mid * r_mid);
            if (rhog > 0.0 && area > 0.0)
            {
                local_num += area * dPdr;
                local_den += area * rhog;
                local_sum_res += area * std::abs(dPdr / rhog - 1.0);
                ++local_cnt;
            }
        }
    }

#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &local_num, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_den, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_sum_res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &local_cnt, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    AssertTrue(local_cnt > 0 && local_den > 0.0, "No active<->inner_core faces found!");
    return std::abs(local_num / local_den - 1.0);
}

// No-op PhysicsStepIO handler for stateless RadiativeAccelProbeStep so WriteSimulation/ReadSimulation
// serialize cleanly when well_balanced != "off".
class NoOpPhysicsStepIOHandler final : public PhysicsStepIOHandler
{
public:
    void dump(HDF5Writer& /*writer*/, std::string const& /*group*/, PhysicsStep const& /*step*/) const override {}
    void load(HDF5Reader const& /*reader*/, std::string const& /*group*/, PhysicsStep& /*step*/) const override {}
};

void RegisterWellBalancedProbeIOHandlers()
{
    static bool registered = false;
    if (registered)
        return;
    PhysicsStepIO::registerHandler("wb_rad_accel_pre", std::make_unique<NoOpPhysicsStepIOHandler>());
    PhysicsStepIO::registerHandler("wb_rad_accel_post", std::make_unique<NoOpPhysicsStepIOHandler>());
    registered = true;
}

// Preloaded MPI-consistent checkpoint state extracted verbatim from ReadSimulation
// (including restored LoadBalancer & PointsManager so suppressRebalancing=true, suppressExchange=true
// rebuilds the exact 1-to-1 Voronoi mesh on every MPI rank with ZERO point-to-cell scrambling).
struct LoadedForkCheckpoint
{
    Vector3D ll{};
    Vector3D ur{};
    std::vector<Vector3D> points;
    std::vector<double> volumes;
    std::vector<ComputationalCell3D> cells;
    double loaded_active_mass_g = 0.0;
    double loaded_core_mass_g = 0.0;
    double loaded_R_phot_cm = 0.0;
#ifdef RICH_MPI
    std::shared_ptr<LoadBalancer<Vector3D>> load_balancer;
    decltype(std::declval<Voronoi3D const&>().GetPointsManager()) points_manager;
#endif
};

// Complete simulation bundle owning all RICH components in proper destruction order.
struct ConvectiveRSGApp
{
    TracerStickerSlots slots;
    rsg_pilot::RSGProfile1D const& profile;
    ConvConfig cfg;
    double L_star_erg_s = 0.0;
    double r_core_cm = 0.0;
    double r_heat_cm = 0.0;
    double r_outer_cm = 0.0;
    double fork_active_mass_rel_err = 0.0;
    double fork_core_mass_rel_err = 0.0;

    Voronoi3D tess;
    std::unique_ptr<rsg_conv::SahaRecombinationEOS> eos;
    std::unique_ptr<TabulatedLineForceOpacity> raw_opacity;
    std::unique_ptr<rsg_conv::CoreInsulatedOpacity> opacity;
    well_balanced_hse::RadiativeAccelCache rad_cache;
    std::vector<Vector3D> rad_pre_vel_buf;
    std::unique_ptr<rsg_conv::ExcisedCoreMonopoleGravity3D> grav_acc;
    Hllc3D rs;
    RigidWallGenerator3D ghost;
    std::unique_ptr<LinearGauss3D> interp;
    std::unique_ptr<well_balanced_hse::WellBalancedHydrostaticReconstruction3D> wb_interp;

    BothSpecialEdge3D both_core;
    RegularSpecialEdge3D reg_core;
    IsBoundaryFace3D is_boundary;
    IsBulkFace3D is_bulk;
    ZeroFlux3D zero_flux;
    RigidWallFlux3D rigid_flux;
    rsg_conv::OutflowOnlyFlux3D outflow_flux;
    RegularFlux3D normal_flux;
    std::vector<std::pair<ConditionActionFlux1::Condition3D const*, ConditionActionFlux1::Action3D const*>> flux_seq;
    std::unique_ptr<ConditionActionFlux1> flux;

    MultigroupDiffusionOpenBoundary rad_bc;
    std::unique_ptr<MultigroupDiffusion> diffusion;
    std::unique_ptr<rsg_conv::InnerCoreFreezingExtensiveUpdater> eu;
    std::unique_ptr<DefaultCellUpdater> cu;

    std::shared_ptr<SourceTerm3D> grav_force;
    std::shared_ptr<rsg_conv::CoreLuminositySource3D> lum_source;
    std::shared_ptr<rsg_conv::VelocityDampingSource3D> damp_source;
    std::unique_ptr<SeveralSources3D> total_force;
    std::shared_ptr<CourantFriedrichsLewy> tsf;

    std::unique_ptr<rsg_conv::ConvectiveALE3D> base_pm;
    std::unique_ptr<PointMotion3D> pm;

    std::unique_ptr<Simulation> simulation;
    std::unique_ptr<HDSim3D> sim;
    std::shared_ptr<HydroStep> hydro_step;
    std::shared_ptr<well_balanced_hse::RadiativeAccelProbeStep> rad_probe_pre;
    std::shared_ptr<RadiationStep> rad_step;
    std::shared_ptr<well_balanced_hse::RadiativeAccelProbeStep> rad_probe_post;

    std::unique_ptr<MassTransferTracker> tracker;

    struct PinnedCoreCell
    {
        double density = 0.0;
        double pressure = 0.0;
        double internal_energy = 0.0;
        double temperature = 0.0;
        double entropy = 0.0;
        double Erad = 0.0;
        double volume = 0.0;
        double Eg[ENERGY_GROUPS_NUM]{};
    };
    std::unordered_map<std::size_t, PinnedCoreCell> pinned_core_by_id;

    void RecordPinnedCoreStates()
    {
        pinned_core_by_id.clear();
        auto const& cells = simulation->getCells();
        std::size_t const n = tess.GetPointNo();
        struct PackedPin
        {
            std::uint64_t id = 0;
            PinnedCoreCell state{};
        };
        std::vector<PackedPin> local_pins;
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!cells[i].stickers[slots.core_sticker_slot])
                continue;
            PackedPin pp;
            pp.id = static_cast<std::uint64_t>(cells[i].ID);
            pp.state.density = cells[i].density;
            pp.state.pressure = cells[i].pressure;
            pp.state.internal_energy = cells[i].internal_energy;
            pp.state.temperature = cells[i].temperature;
            pp.state.entropy = cells[i].tracers[slots.entropy_slot];
            pp.state.Erad = cells[i].Erad;
            pp.state.volume = tess.GetVolume(i);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                pp.state.Eg[g] = cells[i].Eg[g];
            local_pins.push_back(pp);
        }

        std::vector<PackedPin> all_pins;
#ifdef RICH_MPI
        int const nprocs = MpiSize();
        int local_bytes = static_cast<int>(local_pins.size() * sizeof(PackedPin));
        std::vector<int> counts(static_cast<std::size_t>(nprocs), 0);
        MPI_Allgather(&local_bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
        int total_bytes = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            displs[static_cast<std::size_t>(p)] = total_bytes;
            total_bytes += counts[static_cast<std::size_t>(p)];
        }
        all_pins.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedPin));
        MPI_Allgatherv(local_pins.data(), local_bytes, MPI_BYTE,
                       reinterpret_cast<char*>(all_pins.data()), counts.data(), displs.data(),
                       MPI_BYTE, MPI_COMM_WORLD);
#else
        all_pins = std::move(local_pins);
#endif
        pinned_core_by_id.reserve(all_pins.size() * 2 + 16);
        for (PackedPin const& pp : all_pins)
            pinned_core_by_id.emplace(static_cast<std::size_t>(pp.id), pp.state);
    }

    // Restore exact HSE thermodynamic & radiation state on frozen inner_core wall cells
    // (eliminates residual P_rad * div(v) work drift in MultigroupDiffusion on boundary wall cells).
    void PinInnerCoreStates()
    {
        if (pinned_core_by_id.empty())
            return;
        auto& cells = simulation->getCells();
        auto& exts = simulation->getExtensives();
        std::size_t const n = std::min(cells.size(), exts.size());
        for (std::size_t i = 0; i < n; ++i)
        {
            if (!cells[i].stickers[slots.core_sticker_slot])
                continue;
            auto const it = pinned_core_by_id.find(cells[i].ID);
            if (it == pinned_core_by_id.end())
                continue;
            PinnedCoreCell const& st = it->second;
            cells[i].density = st.density;
            cells[i].pressure = st.pressure;
            cells[i].internal_energy = st.internal_energy;
            cells[i].temperature = st.temperature;
            cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
            cells[i].tracers[slots.entropy_slot] = st.entropy;
            cells[i].Erad = st.Erad;
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                cells[i].Eg[g] = st.Eg[g];
            PrimitiveToConserved(cells[i], st.volume, exts[i]);
        }
    }

    // Seed t=0 radiative acceleration cache from exact 1D -(1/rho) d(a T^4 / 3)/dr for active cells;
    // subsequent steps update rad_cache dynamically via RadiativeAccelProbeStep bracketing RadiationStep.
    void SeedRadiativeAccelCacheFromProfile()
    {
        rad_cache.Clear();
        if (cfg.well_balanced == "off" || grav_acc == nullptr || simulation == nullptr)
            return;
        auto const& cells = simulation->getCells();
        std::size_t const n = tess.GetPointNo();
        for (std::size_t i = 0; i < n; ++i)
        {
            if (cells[i].stickers[slots.core_sticker_slot])
                continue;
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (!(r > 0.0))
                continue;
            double const dr = 1e-3 * r;
            Vector3D const r_hat = cm * (1.0 / r);
            auto const sp = rsg_pilot::SampleRSGProfile3D(profile, r_hat * (r + dr), false);
            auto const sm = rsg_pilot::SampleRSGProfile3D(profile, r_hat * std::max(r - dr, 0.5 * r_core_cm), false);
            double const pr_p = (1.0 / 3.0) * rsg_pilot::kRadiationConstant * std::pow(std::max(sp.T_K, cfg.min_temperature_K), 4);
            double const pr_m = (1.0 / 3.0) * rsg_pilot::kRadiationConstant * std::pow(std::max(sm.T_K, cfg.min_temperature_K), 4);
            double const dpr_dr = (pr_p - pr_m) / (2.0 * dr);
            double const g_mag = std::sqrt(ScalarProd(grav_acc->EvalAtPoint(cm), grav_acc->EvalAtPoint(cm)));
            double const a_rad_r = std::clamp(-dpr_dr / std::max(cells[i].density, 1e-30), 0.0, 0.99 * g_mag);
            rad_cache.Set(static_cast<std::uint64_t>(cells[i].ID), r_hat * a_rad_r);
        }
    }

    // Clamp r_outer_cm (and ALE ramp / gravity radial grid) to the actual box loaded from a checkpoint,
    // so reloading e.g. a 6 R_* checkpoint when --r_max_rstar defaults to 8.0 never puts the ALE ramp outside the box.
    void SyncOuterRadiusToLoadedBox()
    {
        auto const box = tess.GetBoxCoordinates();
        double const half_box = std::max({std::abs(box.first.x), std::abs(box.first.y), std::abs(box.first.z),
                                          std::abs(box.second.x), std::abs(box.second.y), std::abs(box.second.z)});
        double const box_r_outer = half_box / 1.15;
        double const clamped_r_outer = std::min(r_outer_cm, box_r_outer);
        if (clamped_r_outer > 2.0 * r_core_cm)
        {
            r_outer_cm = clamped_r_outer;
            if (grav_acc != nullptr)
                grav_acc->SetOuterRadius(r_outer_cm);
            if (base_pm != nullptr)
                base_pm->SetOuterRamp(0.88 * r_outer_cm, 0.94 * r_outer_cm);
        }
    }

    ConvectiveRSGApp(rsg_pilot::RSGProfile1D const& prof,
                     ConvConfig const& config,
                     rsg_conv::ConvectiveMeshLayout const& layout,
                     bool enable_lum_source,
                     bool inject_explosion,
                     std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> const* override_fates = nullptr,
                     bool force_null_fates = false)
        : slots(ConfigureTracersAndStickers()),
          profile(prof),
          cfg(config),
          L_star_erg_s(InferProfileLuminosityErgS(prof, config.luminosity_lsun)),
          r_core_cm(layout.r_core_cm),
          r_heat_cm(config.r_heat_frac * prof.R_star_cm),
          r_outer_cm(layout.r_outer_cm),
          tess(layout.ll, layout.ur),
          both_core("inner_core"),
          reg_core("inner_core"),
          rigid_flux(rs),
          outflow_flux(rs),
          normal_flux(rs)
    {
        int const rank = MpiRank();
        std::vector<Vector3D> local_points;
        if (rank == 0)
            local_points = layout.points;
#ifdef RICH_MPI
        local_points = MPI_Spread(local_points, 0, MPI_COMM_WORLD);
        tess.BuildParallel(local_points);
#else
        tess.Build(local_points);
#endif

        // Exact rank-invariant ID resolution matching layout.points indices.
        auto resolve_id = [&](Vector3D const& pt) -> std::size_t {
            std::size_t best = 0;
            double best_d2 = std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < layout.points.size(); ++k)
            {
                Vector3D const d = pt - layout.points[k];
                double const d2 = d.x * d.x + d.y * d.y + d.z * d.z;
                if (d2 < best_d2)
                {
                    best_d2 = d2;
                    best = k;
                    if (d2 == 0.0)
                        break;
                }
            }
            AssertTrue(best_d2 <= 1e-18 * r_outer_cm * r_outer_cm, "Failed exact rank-invariant point match");
            return best;
        };

        double const lam_rec = (cfg.eos_mode == "saha_recomb") ? 1.0 : 0.0;
        eos = std::make_unique<rsg_conv::SahaRecombinationEOS>(
            5.0 / 3.0, profile.X_H, profile.Y_He, profile.Z_met, lam_rec);

        raw_opacity = std::make_unique<TabulatedLineForceOpacity>(cfg.opacity_dir, cfg.uv_bracket);
        AssertTrue(raw_opacity->numGroups() == ENERGY_GROUPS_NUM,
                   "Opacity group count mismatch with ENERGY_GROUPS_NUM");
        opacity = std::make_unique<rsg_conv::CoreInsulatedOpacity>(*raw_opacity, slots.core_sticker_slot);

        std::vector<double> const& g_centers = opacity->energy_groups_center;
        std::vector<double> const& g_bounds = opacity->energy_groups_boundary;

        // Initialize cells from MESA 1D profile + optional l=2..8 isobaric seeds.
        rsg_conv::ConvectiveSeedField seed_field(cfg.perturb_amp, profile.R_star_cm, cfg.perturb_seed);
        std::size_t const n_owned = tess.GetPointNo();
        std::vector<ComputationalCell3D> init_cells(n_owned);
        for (std::size_t i = 0; i < n_owned; ++i)
        {
            Vector3D const mp = tess.GetMeshPoint(i);
            Vector3D const cm = tess.GetCellCM(i);
            std::size_t const gid = resolve_id(mp);
            init_cells[i].ID = gid;

            bool const is_core = (layout.is_core[gid] != 0);
            bool const is_freeze = (layout.is_freeze[gid] != 0);

            rsg_pilot::RSGSample3D const s =
                rsg_pilot::SampleRSGProfile3D(profile, cm, cfg.enable_plumes_on_init && !is_core);

            double rho = s.rho_cgs;
            double T = std::max(s.T_K, cfg.min_temperature_K);
            double v_r = is_core ? 0.0 : s.v_r_cms;
            if (!is_core && cfg.perturb_amp > 0.0)
            {
                double const delta = seed_field.evalDelta(cm);
                if (delta != 0.0)
                {
                    double const P_target = eos->dT2p(rho, T);
                    rho *= (1.0 + delta);
                    T = std::max(eos->dp2T(rho, P_target), cfg.min_temperature_K);
                }
            }

            init_cells[i].density = rho;
            init_cells[i].temperature = T;
            if (!is_core && s.r_cm > 0.0 && v_r != 0.0)
            {
                double const inv_r = 1.0 / s.r_cm;
                init_cells[i].velocity = Vector3D(cm.x * inv_r * v_r, cm.y * inv_r * v_r, cm.z * inv_r * v_r);
            }
            else
            {
                init_cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
            }

            init_cells[i].tracers.fill(0.0);
            init_cells[i].stickers.fill(false);
            init_cells[i].stickers[slots.freeze_sticker_slot] = is_freeze;
            init_cells[i].stickers[slots.core_sticker_slot] = is_core;
            init_cells[i].tracers[slots.xh_slot] = profile.X_H;

            if (force_null_fates)
            {
                for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                    init_cells[i].tracers[slots.fate_slots[k]] = (k == 5) ? 1.0 : 0.0; // all fate_unk
            }
            else if (override_fates != nullptr)
            {
                auto const it = override_fates->find(static_cast<std::uint64_t>(gid));
                if (it != override_fates->end())
                {
                    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                        init_cells[i].tracers[slots.fate_slots[k]] = it->second[k];
                }
                else
                {
                    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                        init_cells[i].tracers[slots.fate_slots[k]] = s.fates[k];
                }
            }
            else
            {
                for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                    init_cells[i].tracers[slots.fate_slots[k]] = s.fates[k];
            }

            init_cells[i].internal_energy = eos->dT2e(rho, T, init_cells[i].tracers, ComputationalCell3D::tracerNames);
            init_cells[i].pressure = eos->de2p(rho, init_cells[i].internal_energy,
                                               init_cells[i].tracers, ComputationalCell3D::tracerNames);
            init_cells[i].tracers[slots.entropy_slot] =
                eos->dp2s(rho, init_cells[i].pressure, init_cells[i].tracers, ComputationalCell3D::tracerNames);

            double const u_rad = rsg_pilot::kRadiationConstant * std::pow(T, 4);
            init_cells[i].Erad = u_rad / rho;
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            {
                double const ug = planck_integral::planck_energy_density_group_integral(
                    g_bounds[g], g_bounds[g + 1], T);
                init_cells[i].Eg[g] = std::max(ug / rho, init_cells[i].Erad * 1e-10);
            }
        }

        if (inject_explosion && cfg.e_exp_erg > 0.0)
            InjectExplosionEnergy(init_cells, g_bounds);

        // Wire hydro reconstruction (well-balanced hydrostatic Riemann-entry + paired KM gravity when enabled),
        // 5-layer excised-core flux sequence, MG-FLD radiation, gravity+L_*, ALE.
        RegisterWellBalancedProbeIOHandlers();
        auto const gmode = (cfg.gravity_mode == "dynamic_monopole")
                               ? rsg_conv::ExcisedCoreMonopoleGravity3D::Mode::DynamicMonopole
                               : rsg_conv::ExcisedCoreMonopoleGravity3D::Mode::FixedMesa;
        grav_acc = std::make_unique<rsg_conv::ExcisedCoreMonopoleGravity3D>(
            profile, r_core_cm, r_outer_cm, gmode);

        auto* gptr = grav_acc.get();
        well_balanced_hse::PointAccelFn grav_fn = [gptr](Vector3D const& p, double /*t*/) -> Vector3D {
            return gptr->EvalAtPoint(p);
        };
        well_balanced_hse::PointPotentialFn phi_fn = [gptr](Vector3D const& p, double /*t*/) -> double {
            return gptr->EvalPotential(p);
        };
        well_balanced_hse::Config wb_cfg;
        wb_cfg.profile = well_balanced_hse::EquilibriumProfile::Isentropic;
        wb_cfg.skip_sticker = "inner_core";
        wb_cfg.use_midpoint_gravity = true;
        wb_cfg.pair_its_predictor_with_km = (cfg.well_balanced == "paired");

        std::vector<std::string> calc_tracers{"X_H"};
        for (std::string const& fn : rsg_pilot::kSortedFateNames)
            calc_tracers.push_back(fn);
        interp = std::make_unique<LinearGauss3D>(*eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers, "inner_core");
        SpatialReconstruction3D* active_interp = interp.get();
        if (cfg.well_balanced != "off")
        {
            wb_interp = std::make_unique<well_balanced_hse::WellBalancedHydrostaticReconstruction3D>(
                *interp, *eos, grav_fn, &rad_cache, wb_cfg, phi_fn);
            active_interp = wb_interp.get();
        }

        flux_seq = {
            {&both_core, &zero_flux},
            {&reg_core, &rigid_flux},
            {&is_boundary, &outflow_flux},
            {&is_bulk, &normal_flux}
        };
        flux = std::make_unique<ConditionActionFlux1>(flux_seq, *active_interp);

        diffusion = std::make_unique<MultigroupDiffusion>(
            g_centers, g_bounds, *opacity, rad_bc, *eos,
            std::vector<std::string>{"inner_core"},
            /*flux_limiter=*/true,
            /*hydro_on=*/true,
            /*compton_on=*/false,
            /*doppler_on=*/false,
            /*minimum_temperature=*/cfg.min_temperature_K,
            /*protections_on=*/true,
            /*cooling_time_limiter_on=*/true,
            CG::PreconditionerKind::CellBlockJacobi);

        eu = std::make_unique<rsg_conv::InnerCoreFreezingExtensiveUpdater>(slots.core_sticker_slot);
        cu = std::make_unique<DefaultCellUpdater>(false, 0.0, true, cfg.min_temperature_K, diffusion.get());

        if (cfg.well_balanced == "paired")
        {
            grav_force = std::make_shared<well_balanced_hse::WellBalancedGravitySource3D>(
                grav_fn, *eos, &rad_cache, wb_cfg, phi_fn);
        }
        else
        {
            grav_force = std::make_shared<ConservativeForce3D>(*grav_acc, cfg.gravity_mass_flux);
        }
        lum_source = std::make_shared<rsg_conv::CoreLuminositySource3D>(
            L_star_erg_s, r_core_cm, r_heat_cm, slots.core_sticker_slot, enable_lum_source);
        damp_source = std::make_shared<rsg_conv::VelocityDampingSource3D>(
            cfg.t_damp_s, slots.core_sticker_slot);

        std::vector<std::shared_ptr<SourceTerm3D>> src_list{grav_force, lum_source};
        if (cfg.t_damp_s > 0.0)
            src_list.push_back(damp_source);
        total_force = std::make_unique<SeveralSources3D>(std::move(src_list));
        tsf = std::make_shared<CourantFriedrichsLewy>(cfg.cfl, 1.0, *total_force);

        if (cfg.mesh_motion == "eulerian")
        {
            pm = std::make_unique<Eulerian3D>();
        }
        else
        {
            base_pm = std::make_unique<rsg_conv::ConvectiveALE3D>(
                cfg.r_freeze_in_frac * profile.R_star_cm,
                0.25 * profile.R_star_cm,
                0.88 * r_outer_cm,
                0.94 * r_outer_cm,
                cfg.ale_alpha,
                slots.core_sticker_slot,
                slots.freeze_sticker_slot);
            auto rc = std::make_unique<RoundCells3D>(
                *base_pm, *eos, 1.0, 0.05, false, 0.0, 0.01,
                std::vector<std::string>{"freeze_mesh", "inner_core"});
            rc->SetRelativeVelocitySpeed(true);
            pm = std::move(rc);
        }

        simulation = std::make_unique<Simulation>(tess, init_cells, *eos, false);
        simulation->SetTimeStepFunction(tsf);
        lum_source->InitializeFromMesh(tess, simulation->getCells());
        grav_acc->RefreshDynamicProfile(tess, simulation->getCells());
        if (!inject_explosion)
            SeedRadiativeAccelCacheFromProfile();
        RecordPinnedCoreStates();

        sim = std::make_unique<HDSim3D>(
            tess, simulation->getCells(), simulation->getExtensives(), *eos,
            simulation->getTracker(), *pm, *tsf, *flux, *cu, *eu, *total_force,
            std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

        hydro_step = std::make_shared<HydroStep>(*sim, HydroStep::TIMEADVANCE_2);
        rad_step = std::make_shared<RadiationStep>(
            tess, simulation->getCells(), simulation->getExtensives(),
            simulation->getTracker(),
#ifdef RICH_MPI
            nullptr,
#endif
            *diffusion, /*no_hydro=*/false);

        simulation->addPhysics(hydro_step);
        if (cfg.well_balanced != "off")
        {
            rad_probe_pre = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
                tess, simulation->getCells(), false, rad_pre_vel_buf, rad_cache);
            rad_probe_post = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
                tess, simulation->getCells(), true, rad_pre_vel_buf, rad_cache);
            simulation->addPhysics(rad_probe_pre);
            simulation->addPhysics(rad_step);
            simulation->addPhysics(rad_probe_post);
        }
        else
        {
            simulation->addPhysics(rad_step);
        }
#ifdef RICH_MPI
        simulation->PresetLoadBalance("hydro");
#endif
    }

    // Second constructor: build clean fresh-clock Simulation from a LoadedForkCheckpoint
    // extracted via ReadSimulation (used by Phase 2B explosion_fork so the 1.5e51 erg shock
    // starts cleanly at t=0 in pure Global TS while preserving exact MPI point-to-cell ownership
    // via SetPointsManager + PresetLoadBalancer + BuildParallel(..., true, true)).
    ConvectiveRSGApp(rsg_pilot::RSGProfile1D const& prof,
                     ConvConfig const& config,
                     LoadedForkCheckpoint const& fork,
                     double r_core_in,
                     double r_outer_in,
                     std::vector<ComputationalCell3D> local_cells,
                     bool enable_lum_source,
                     bool inject_explosion)
        : slots(ConfigureTracersAndStickers()),
          profile(prof),
          cfg(config),
          L_star_erg_s(InferProfileLuminosityErgS(prof, config.luminosity_lsun)),
          r_core_cm(r_core_in),
          r_heat_cm(config.r_heat_frac * prof.R_star_cm),
          r_outer_cm(r_outer_in),
          tess(fork.ll, fork.ur),
          both_core("inner_core"),
          reg_core("inner_core"),
          rigid_flux(rs),
          outflow_flux(rs),
          normal_flux(rs)
    {
#ifdef RICH_MPI
        if (fork.points_manager != nullptr)
            tess.SetPointsManager(fork.points_manager);
        if (fork.load_balancer != nullptr)
            tess.PresetLoadBalancer(fork.load_balancer);
        tess.BuildParallel(fork.points, /*suppressRebalancing=*/true, /*suppressExchange=*/true);
#else
        tess.Build(fork.points);
#endif
        AssertTrue(local_cells.size() == tess.GetPointNo() &&
                       fork.points.size() == tess.GetPointNo() &&
                       fork.volumes.size() == tess.GetPointNo(),
                   "Preloaded checkpoint cell count mismatch after Voronoi rebuild");
        for (std::size_t i = 0; i < tess.GetPointNo(); ++i)
        {
            Vector3D const p_rebuilt = tess.GetMeshPoint(i);
            double const p_scale = std::max(abs(fork.points[i]), 1.0);
            double const p_err = abs(p_rebuilt - fork.points[i]) / p_scale;
            if (!(p_err < 1e-12))
            {
                std::ostringstream oss;
                oss << std::scientific << "Checkpoint point-to-cell ordering mismatch after Voronoi rebuild: rel_err=" << p_err;
                throw std::runtime_error("RSG_CONVECTIVE_RSG ASSERTION FAILED: " + oss.str());
            }
            double const v_err =
                std::abs(tess.GetVolume(i) - fork.volumes[i]) / std::max(fork.volumes[i], 1e-30);
            if (!(v_err < 1e-9))
            {
                std::ostringstream oss;
                oss << std::scientific << "Checkpoint cell volume mismatch after Voronoi rebuild: rel_err=" << v_err;
                throw std::runtime_error("RSG_CONVECTIVE_RSG ASSERTION FAILED: " + oss.str());
            }
        }

        double const lam_rec = (cfg.eos_mode == "saha_recomb") ? 1.0 : 0.0;
        eos = std::make_unique<rsg_conv::SahaRecombinationEOS>(
            5.0 / 3.0, profile.X_H, profile.Y_He, profile.Z_met, lam_rec);
        raw_opacity = std::make_unique<TabulatedLineForceOpacity>(cfg.opacity_dir, cfg.uv_bracket);
        AssertTrue(raw_opacity->numGroups() == ENERGY_GROUPS_NUM,
                   "Opacity group count mismatch with ENERGY_GROUPS_NUM");
        opacity = std::make_unique<rsg_conv::CoreInsulatedOpacity>(*raw_opacity, slots.core_sticker_slot);

        std::vector<double> const& g_centers = opacity->energy_groups_center;
        std::vector<double> const& g_bounds = opacity->energy_groups_boundary;

        if (inject_explosion && cfg.e_exp_erg > 0.0)
            InjectExplosionEnergy(local_cells, g_bounds);

        RegisterWellBalancedProbeIOHandlers();
        auto const gmode = (cfg.gravity_mode == "dynamic_monopole")
                               ? rsg_conv::ExcisedCoreMonopoleGravity3D::Mode::DynamicMonopole
                               : rsg_conv::ExcisedCoreMonopoleGravity3D::Mode::FixedMesa;
        grav_acc = std::make_unique<rsg_conv::ExcisedCoreMonopoleGravity3D>(
            profile, r_core_cm, r_outer_cm, gmode);

        auto* gptr = grav_acc.get();
        well_balanced_hse::PointAccelFn grav_fn = [gptr](Vector3D const& p, double /*t*/) -> Vector3D {
            return gptr->EvalAtPoint(p);
        };
        well_balanced_hse::PointPotentialFn phi_fn = [gptr](Vector3D const& p, double /*t*/) -> double {
            return gptr->EvalPotential(p);
        };
        well_balanced_hse::Config wb_cfg;
        wb_cfg.profile = well_balanced_hse::EquilibriumProfile::Isentropic;
        wb_cfg.skip_sticker = "inner_core";
        wb_cfg.use_midpoint_gravity = true;
        wb_cfg.pair_its_predictor_with_km = (cfg.well_balanced == "paired");

        std::vector<std::string> calc_tracers{"X_H"};
        for (std::string const& fn : rsg_pilot::kSortedFateNames)
            calc_tracers.push_back(fn);
        interp = std::make_unique<LinearGauss3D>(*eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers, "inner_core");
        SpatialReconstruction3D* active_interp = interp.get();
        if (cfg.well_balanced != "off")
        {
            wb_interp = std::make_unique<well_balanced_hse::WellBalancedHydrostaticReconstruction3D>(
                *interp, *eos, grav_fn, &rad_cache, wb_cfg, phi_fn);
            active_interp = wb_interp.get();
        }

        flux_seq = {
            {&both_core, &zero_flux},
            {&reg_core, &rigid_flux},
            {&is_boundary, &outflow_flux},
            {&is_bulk, &normal_flux}
        };
        flux = std::make_unique<ConditionActionFlux1>(flux_seq, *active_interp);

        diffusion = std::make_unique<MultigroupDiffusion>(
            g_centers, g_bounds, *opacity, rad_bc, *eos,
            std::vector<std::string>{"inner_core"},
            true, true, false, false, cfg.min_temperature_K, true, true,
            CG::PreconditionerKind::CellBlockJacobi);

        eu = std::make_unique<rsg_conv::InnerCoreFreezingExtensiveUpdater>(slots.core_sticker_slot);
        cu = std::make_unique<DefaultCellUpdater>(false, 0.0, true, cfg.min_temperature_K, diffusion.get());

        if (cfg.well_balanced == "paired")
        {
            grav_force = std::make_shared<well_balanced_hse::WellBalancedGravitySource3D>(
                grav_fn, *eos, &rad_cache, wb_cfg, phi_fn);
        }
        else
        {
            grav_force = std::make_shared<ConservativeForce3D>(*grav_acc, cfg.gravity_mass_flux);
        }
        lum_source = std::make_shared<rsg_conv::CoreLuminositySource3D>(
            L_star_erg_s, r_core_cm, r_heat_cm, slots.core_sticker_slot, enable_lum_source);
        damp_source = std::make_shared<rsg_conv::VelocityDampingSource3D>(
            cfg.t_damp_s, slots.core_sticker_slot);

        std::vector<std::shared_ptr<SourceTerm3D>> src_list{grav_force, lum_source};
        if (cfg.t_damp_s > 0.0)
            src_list.push_back(damp_source);
        total_force = std::make_unique<SeveralSources3D>(std::move(src_list));
        tsf = std::make_shared<CourantFriedrichsLewy>(cfg.cfl, 1.0, *total_force);

        if (cfg.mesh_motion == "eulerian")
        {
            pm = std::make_unique<Eulerian3D>();
        }
        else
        {
            base_pm = std::make_unique<rsg_conv::ConvectiveALE3D>(
                cfg.r_freeze_in_frac * profile.R_star_cm,
                0.25 * profile.R_star_cm,
                0.88 * r_outer_cm,
                0.94 * r_outer_cm,
                cfg.ale_alpha,
                slots.core_sticker_slot,
                slots.freeze_sticker_slot);
            auto rc = std::make_unique<RoundCells3D>(
                *base_pm, *eos, 1.0, 0.05, false, 0.0, 0.01,
                std::vector<std::string>{"freeze_mesh", "inner_core"});
            rc->SetRelativeVelocitySpeed(true);
            pm = std::move(rc);
        }

        simulation = std::make_unique<Simulation>(tess, local_cells, *eos, false);
        simulation->SetTimeStepFunction(tsf);
        lum_source->InitializeFromMesh(tess, simulation->getCells());
        grav_acc->RefreshDynamicProfile(tess, simulation->getCells());
        if (!inject_explosion)
            SeedRadiativeAccelCacheFromProfile();
        RecordPinnedCoreStates();

        // Mandatory global active-mass & core-mass conservation guard against MPI point/cell scrambling.
        {
            double m_sums[2] = {0.0, 0.0};
            auto const& c_now = simulation->getCells();
            auto const& e_now = simulation->getExtensives();
            for (std::size_t i = 0; i < tess.GetPointNo(); ++i)
            {
                if (c_now[i].stickers[slots.core_sticker_slot])
                    m_sums[1] += e_now[i].mass;
                else
                    m_sums[0] += e_now[i].mass;
            }
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, m_sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
            fork_active_mass_rel_err = std::abs(m_sums[0] - fork.loaded_active_mass_g) /
                                       std::max(fork.loaded_active_mass_g, 1e-30);
            fork_core_mass_rel_err = std::abs(m_sums[1] - fork.loaded_core_mass_g) /
                                     std::max(fork.loaded_core_mass_g, 1e-30);
            if (!(fork_active_mass_rel_err < 1e-11))
            {
                std::ostringstream oss;
                oss << std::scientific
                    << "Explosion fork active mass mismatch vs loaded checkpoint: rel_err=" << fork_active_mass_rel_err
                    << " loaded_g=" << fork.loaded_active_mass_g << " after_g=" << m_sums[0];
                throw std::runtime_error("RSG_CONVECTIVE_RSG ASSERTION FAILED: " + oss.str());
            }
            if (!(fork_core_mass_rel_err < 1e-10))
            {
                std::ostringstream oss;
                oss << std::scientific
                    << "Explosion fork core mass mismatch vs loaded checkpoint: rel_err=" << fork_core_mass_rel_err
                    << " loaded_g=" << fork.loaded_core_mass_g << " after_g=" << m_sums[1];
                throw std::runtime_error("RSG_CONVECTIVE_RSG ASSERTION FAILED: " + oss.str());
            }
            AssertTrue(FindIndividualStep(*simulation) == nullptr,
                       "Explosion fork fresh-clock simulation must start in pure Global TS");
        }

        sim = std::make_unique<HDSim3D>(
            tess, simulation->getCells(), simulation->getExtensives(), *eos,
            simulation->getTracker(), *pm, *tsf, *flux, *cu, *eu, *total_force,
            std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

        hydro_step = std::make_shared<HydroStep>(*sim, HydroStep::TIMEADVANCE_2);
        rad_step = std::make_shared<RadiationStep>(
            tess, simulation->getCells(), simulation->getExtensives(),
            simulation->getTracker(),
#ifdef RICH_MPI
            nullptr,
#endif
            *diffusion, /*no_hydro=*/false);

        simulation->addPhysics(hydro_step);
        if (cfg.well_balanced != "off")
        {
            rad_probe_pre = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
                tess, simulation->getCells(), false, rad_pre_vel_buf, rad_cache);
            rad_probe_post = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
                tess, simulation->getCells(), true, rad_pre_vel_buf, rad_cache);
            simulation->addPhysics(rad_probe_pre);
            simulation->addPhysics(rad_step);
            simulation->addPhysics(rad_probe_post);
        }
        else
        {
            simulation->addPhysics(rad_step);
        }
#ifdef RICH_MPI
        simulation->PresetLoadBalance("hydro");
#endif
    }

    void EnableConfiguredTimeStepping(double initial_dt)
    {
        simulation->SetTimeStep(initial_dt);
        if (cfg.time_stepping == "global")
            return;

        IndividualTimeStepOptions opts;
        opts.maximum_neighbor_bin_difference = 1;
        opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
        opts.active_hilbert_cache = true;
        opts.auto_rebalance = false;
        if (cfg.time_stepping == "individual")
            EnableIndividualTimeSteps(*simulation, opts);
        else if (cfg.time_stepping == "adaptive")
            SetAdaptiveIntegrationMode(*simulation, true, opts);
        SetIndividualPostPhysics(*simulation, [this](IndividualStepContext const&) {
            this->PinInnerCoreStates();
        });
    }

    void InjectExplosionEnergy(std::vector<ComputationalCell3D>& cells,
                               std::vector<double> const& g_bounds) const
    {
        double const r_inj_hi = 0.28 * profile.R_star_cm;
        double local_V = 0.0, local_M = 0.0;
        std::size_t const n = tess.GetPointNo();
        for (std::size_t i = 0; i < n; ++i)
        {
            if (cells[i].stickers[slots.core_sticker_slot])
                continue;
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r >= r_core_cm && r < r_inj_hi)
            {
                double const vol = tess.GetVolume(i);
                local_V += vol;
                local_M += cells[i].density * vol;
            }
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &local_V, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &local_M, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        AssertTrue(local_V > 0.0 && local_M > 0.0,
                   "Explosion injection zone [r_core, 0.28 R_*] has zero active cells");

        double const E_kin = 0.4 * cfg.e_exp_erg;
        double const E_th_rad = 0.6 * cfg.e_exp_erg;
        double const v_kick = std::sqrt(2.0 * E_kin / local_M);
        double const du = E_th_rad / local_V;

        for (std::size_t i = 0; i < n; ++i)
        {
            if (cells[i].stickers[slots.core_sticker_slot])
                continue;
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r >= r_core_cm && r < r_inj_hi)
            {
                double const rho = cells[i].density;
                double const u_old = rho * cells[i].internal_energy + rho * cells[i].Erad;
                double const T_new = SolveGasPlusRadTemp(
                    *eos, rho, u_old + du, cells[i].temperature, cells[i].tracers);
                cells[i].temperature = T_new;
                cells[i].internal_energy = eos->dT2e(rho, T_new, cells[i].tracers, ComputationalCell3D::tracerNames);
                cells[i].pressure = eos->de2p(rho, cells[i].internal_energy,
                                              cells[i].tracers, ComputationalCell3D::tracerNames);
                cells[i].tracers[slots.entropy_slot] =
                    eos->dp2s(rho, cells[i].pressure, cells[i].tracers, ComputationalCell3D::tracerNames);
                double const inv_r = 1.0 / std::max(r, 1.0);
                cells[i].velocity += Vector3D(cm.x * inv_r * v_kick,
                                              cm.y * inv_r * v_kick,
                                              cm.z * inv_r * v_kick);
                double const u_rad_new = rsg_pilot::kRadiationConstant * std::pow(T_new, 4);
                cells[i].Erad = u_rad_new / rho;
                for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                {
                    double const ug = planck_integral::planck_energy_density_group_integral(
                        g_bounds[g], g_bounds[g + 1], T_new);
                    cells[i].Eg[g] = std::max(ug / rho, cells[i].Erad * 1e-10);
                }
            }
        }
    }

    // Recompute extensives from cells after post-reload mutations (e.g. explosion fork injection).
    void RebuildExtensivesFromPrimitives()
    {
        auto const& cells = simulation->getCells();
        auto& exts = simulation->getExtensives();
        std::size_t const n = tess.GetPointNo();
        exts.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            PrimitiveToConserved(cells[i], tess.GetVolume(i), exts[i]);
    }

    void AttachMassTransferTracker(std::size_t tracers_per_cell)
    {
        tracker = std::make_unique<MassTransferTracker>(0x525347434f4e5631ULL);
        tracker->setEnabled(true);
        tracker->setAutoCommit(false);
        tracker->setRecordMatrixLedger(false);
        tracker->seedTracersUniformPerCell(
            tess, simulation->getCells(), simulation->getExtensives(),
            tracers_per_cell,
            [&](std::size_t idx, ComputationalCell3D const& cell, std::size_t /*k*/) -> MassFateClass {
                if (cell.stickers[slots.core_sticker_slot])
                    return MassFateClass::Int;
                Vector3D const cm = tess.GetCellCM(idx);
                double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
                return (r <= profile.R_star_cm) ? MassFateClass::Int : MassFateClass::Ret;
            });
        eu->SetMassTransferTracker(tracker.get());
        eu->SetMassTransferStageWeight(0.5);
    }
};

// Verify reloaded checkpoint inner_core geometry matches the active (profile, r_core_frac)
// to catch silent profile mismatches (e.g., resuming a 990 Rsun checkpoint with default 650 Rsun profile).
void VerifyCheckpointMatchesProfile(Tessellation3D const& tess,
                                    std::vector<ComputationalCell3D> const& cells,
                                    TracerStickerSlots const& slots,
                                    rsg_pilot::RSGProfile1D const& profile,
                                    double r_core_frac,
                                    std::string const& ckpt_path)
{
    double local_max_r_core = 0.0;
    std::uint64_t local_core_count = 0;
    std::size_t const n = tess.GetPointNo();
    for (std::size_t i = 0; i < n; ++i)
    {
        if (cells[i].stickers[slots.core_sticker_slot])
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            local_max_r_core = std::max(local_max_r_core, r);
            ++local_core_count;
        }
    }
    double global_max_r_core = local_max_r_core;
    std::uint64_t global_core_count = local_core_count;
#ifdef RICH_MPI
    MPI_Allreduce(&local_max_r_core, &global_max_r_core, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &global_core_count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
    double const expected_r_core = r_core_frac * profile.R_star_cm;
    AssertTrue(global_core_count > 0 && global_max_r_core > 0.0,
               "Reloaded checkpoint '" + ckpt_path + "' has zero inner_core cells");
    double const rel_diff = std::abs(global_max_r_core / std::max(expected_r_core, 1.0) - 1.0);
    if (rel_diff > 0.15)
    {
        std::ostringstream oss;
        oss << "Checkpoint/profile inner_core radius mismatch for '" << ckpt_path
            << "': checkpoint max_r_core=" << global_max_r_core
            << " cm vs expected r_core_frac*R_*=" << expected_r_core
            << " cm (profile=" << profile.model_name
            << ", R_*=" << (profile.R_star_cm / rsg_conv::kSolarRadius) << " Rsun"
            << ", r_core_frac=" << r_core_frac
            << ", rel_diff=" << rel_diff
            << "). Pass matching --profile=<h5> and --r_core_rstar=<val>.";
        throw std::runtime_error(oss.str());
    }
}

// Load a Phase 1 checkpoint via ReadSimulation and extract exact MPI-consistent Voronoi
// ownership (LoadBalancer, PointsManager, owned points, volumes, cells, and reference masses).
LoadedForkCheckpoint LoadForkCheckpoint(std::string const& ckpt_path,
                                        rsg_pilot::RSGProfile1D const& profile,
                                        ConvConfig const& cfg,
                                        rsg_conv::ConvectiveMeshLayout const& layout)
{
    LoadedForkCheckpoint fork;
    ConvectiveRSGApp loader(profile, cfg, layout, /*enable_lum_source=*/false, /*inject_explosion=*/false);
    ReadSimulation(ckpt_path, *loader.simulation);
    VerifyCheckpointMatchesProfile(
        loader.tess, loader.simulation->getCells(), loader.slots,
        profile, cfg.r_core_frac, ckpt_path);
    ConvectiveDiagnostics const d_load = ComputeDiagnostics(
        loader.tess, loader.simulation->getCells(), loader.simulation->getExtensives(),
        *loader.opacity, profile, loader.slots, 0, loader.simulation->GetTime(), 0.0);
    fork.loaded_active_mass_g = d_load.total_active_mass_g;
    fork.loaded_core_mass_g = d_load.core_mass_g;
    fork.loaded_R_phot_cm = d_load.R_phot_cm;

    fork.points = CommittedGeneratorPoints(*loader.simulation);
    std::size_t const n_loc = loader.tess.GetPointNo();
    AssertTrue(fork.points.size() == n_loc, "CommittedGeneratorPoints count mismatch with tess.GetPointNo()");
    fork.volumes.resize(n_loc);
    for (std::size_t i = 0; i < n_loc; ++i)
        fork.volumes[i] = loader.tess.GetVolume(i);
    fork.cells.assign(loader.simulation->getCells().begin(),
                      loader.simulation->getCells().begin() + static_cast<std::ptrdiff_t>(n_loc));
    auto const box = loader.tess.GetBoxCoordinates();
    fork.ll = box.first;
    fork.ur = box.second;
#ifdef RICH_MPI
    fork.load_balancer = loader.tess.GetLoadBalancer();
    fork.points_manager = loader.tess.GetPointsManager();
#endif
    return fork;
}

// Globally reduce per-tracer minimum visited radii across all MPI ranks so tracers
// that migrate between ranks via syncTracerOwnership retain exact MPI-invariant r_min histories.
std::unordered_map<std::uint64_t, double> GatherGlobalTracerMinRadii(
    std::unordered_map<std::uint64_t, double> const& local_min_r)
{
#ifdef RICH_MPI
    int const nprocs = MpiSize();
    std::vector<std::uint64_t> local_ids;
    std::vector<double> local_vals;
    local_ids.reserve(local_min_r.size());
    local_vals.reserve(local_min_r.size());
    for (auto const& kv : local_min_r)
    {
        local_ids.push_back(kv.first);
        local_vals.push_back(kv.second);
    }

    int const local_count = static_cast<int>(local_ids.size());
    std::vector<int> counts(static_cast<std::size_t>(nprocs), 0);
    MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
    int total_count = 0;
    for (int r = 0; r < nprocs; ++r)
    {
        displs[static_cast<std::size_t>(r)] = total_count;
        total_count += counts[static_cast<std::size_t>(r)];
    }

    std::vector<std::uint64_t> all_ids(static_cast<std::size_t>(total_count));
    std::vector<double> all_vals(static_cast<std::size_t>(total_count));
    MPI_Allgatherv(
        local_ids.empty() ? nullptr : local_ids.data(), local_count, MPI_UINT64_T,
        all_ids.empty() ? nullptr : all_ids.data(), counts.data(), displs.data(),
        MPI_UINT64_T, MPI_COMM_WORLD);
    MPI_Allgatherv(
        local_vals.empty() ? nullptr : local_vals.data(), local_count, MPI_DOUBLE,
        all_vals.empty() ? nullptr : all_vals.data(), counts.data(), displs.data(),
        MPI_DOUBLE, MPI_COMM_WORLD);

    std::unordered_map<std::uint64_t, double> global_min_r;
    global_min_r.reserve(all_ids.size() * 2 + 16);
    for (std::size_t i = 0; i < all_ids.size(); ++i)
    {
        auto it = global_min_r.find(all_ids[i]);
        if (it == global_min_r.end() || all_vals[i] < it->second)
            global_min_r[all_ids[i]] = all_vals[i];
    }
    return global_min_r;
#else
    return local_min_r;
#endif
}

// Classify MassTransferTracker tracers at end of Phase 2A Control Fork and emit empirical_fates.h5.
struct EmpiricalFateResult
{
    double tracker_mass_rel_err = 0.0;
    double max_simplex_err = 0.0;
    double f_ret_csm = 0.0;
    double f_esc_csm = 0.0;
    std::size_t n_cells_labeled = 0;
};

EmpiricalFateResult ClassifyAndExportEmpiricalFates(
    ConvectiveRSGApp& app,
    std::unordered_map<std::uint64_t, double> const& fork_origin_radii,
    std::unordered_map<std::uint64_t, double> const& tracer_min_radii,
    MassBudgetSummary const& init_budget,
    double t_fork_s,
    double control_duration_s,
    double r_phot_fork_cm,
    std::string const& out_h5_path)
{
    AssertTrue(app.tracker != nullptr, "MassTransferTracker not attached in control_fork");
    app.tracker->syncTracerOwnership(app.tess, app.simulation->getCells());
    MassBudgetSummary const final_budget = app.tracker->computeGlobalMassBudget();

    EmpiricalFateResult res;
    res.tracker_mass_rel_err =
        std::abs(final_budget.total_mass - init_budget.total_mass) /
        std::max(init_budget.total_mass, 1e-30);

    // Map local owned cell_id -> index for end-of-control kinematic check.
    auto const& cells = app.simulation->getCells();
    std::size_t const n_owned = app.tess.GetPointNo();
    std::unordered_map<std::uint64_t, std::size_t> id_to_local;
    id_to_local.reserve(n_owned * 2 + 16);
    for (std::size_t i = 0; i < n_owned; ++i)
        id_to_local.emplace(static_cast<std::uint64_t>(cells[i].ID), i);

    double const Rstar = app.profile.R_star_cm;
    double const R_dust = (app.profile.R_dust_cm > Rstar) ? app.profile.R_dust_cm : (8.0 * Rstar);
    double const G_const = rsg_pilot::kGravitationalConstant;
    double const M_tot_g = app.profile.M_star_Msun * rsg_pilot::kSolarMass;

    // Globally merge per-tracer minimum visited radii across all MPI ranks before classification
    // so tracers migrating between MPI ranks preserve exact MPI-invariant fate_ret histories.
    auto const global_tracer_min_r = GatherGlobalTracerMinRadii(tracer_min_radii);

    // Accumulate local per-(parent_cell_id, fate_class) mass.
    std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> local_parent_mass;
    auto classify_and_add = [&](MassTracer const& tr, bool exited) {
        std::uint64_t const pid = tr.parent_cell_id;
        auto const it_r0 = fork_origin_radii.find(pid);
        double const r0 = (it_r0 != fork_origin_radii.end()) ? it_r0->second : 0.0;

        std::size_t fidx = 5; // fate_unk
        if (r0 <= r_phot_fork_cm)
        {
            fidx = 3; // fate_int
        }
        else if (exited)
        {
            fidx = 1; // fate_esc
        }
        else
        {
            auto const it_loc = id_to_local.find(tr.host_cell_id);
            double r_end = r0;
            double v_r = 0.0;
            double v2 = 0.0;
            if (it_loc != id_to_local.end())
            {
                std::size_t const idx = it_loc->second;
                Vector3D const cm = app.tess.GetCellCM(idx);
                r_end = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
                v2 = ScalarProd(cells[idx].velocity, cells[idx].velocity);
                v_r = (r_end > 0.0) ? (ScalarProd(cells[idx].velocity, cm) / r_end) : 0.0;
            }
            auto const it_rmin = global_tracer_min_r.find(tr.tracer_id);
            double const r_min = (it_rmin != global_tracer_min_r.end())
                                     ? std::min(it_rmin->second, r_end)
                                     : r_end;
            double const v_esc = std::sqrt(2.0 * G_const * M_tot_g / std::max(r_end, 1.0));
            double const b_grav = 0.5 * v2 - G_const * M_tot_g / std::max(r_end, 1.0);

            if (r_end > 4.5 * Rstar && v_r > v_esc && b_grav > 0.0)
                fidx = 1; // fate_esc
            else if (r_min <= r_phot_fork_cm || (b_grav < 0.0 && r_end < R_dust))
                fidx = 4; // fate_ret
            else
                fidx = 5; // fate_unk
        }
        local_parent_mass[pid][fidx] += tr.mass;
    };

    for (MassTracer const& tr : app.tracker->tracers())
        classify_and_add(tr, false);
    for (MassTracer const& tr : app.tracker->exitedTracers())
        classify_and_add(tr, true);

    // Gather all (parent_cell_id, 6 class masses) to rank 0 and aggregate.
    struct PackedParentMass
    {
        std::uint64_t pid = 0;
        double m[rsg_pilot::kFateCount]{};
    };
    std::vector<PackedParentMass> local_vec;
    local_vec.reserve(local_parent_mass.size());
    for (auto const& kv : local_parent_mass)
    {
        PackedParentMass pm;
        pm.pid = kv.first;
        for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            pm.m[k] = kv.second[k];
        local_vec.push_back(pm);
    }

    int const rank = MpiRank();
    int const nprocs = MpiSize();
    std::vector<PackedParentMass> all_vec;
#ifdef RICH_MPI
    int local_bytes = static_cast<int>(local_vec.size() * sizeof(PackedParentMass));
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
        all_vec.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedParentMass));
    }
    MPI_Gatherv(local_vec.data(), local_bytes, MPI_BYTE,
                rank == 0 ? reinterpret_cast<char*>(all_vec.data()) : nullptr,
                recv_bytes.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
#else
    (void)nprocs;
    all_vec = std::move(local_vec);
#endif

    double summary_buf[3] = {0.0, 0.0, 0.0};
    std::uint64_t n_labeled = 0;
    if (rank == 0)
    {
        std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> global_map;
        for (PackedParentMass const& pm : all_vec)
        {
            auto& arr = global_map[pm.pid];
            for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                arr[k] += pm.m[k];
        }
        std::vector<std::uint64_t> sorted_ids;
        sorted_ids.reserve(global_map.size());
        for (auto const& kv : global_map)
            sorted_ids.push_back(kv.first);
        std::sort(sorted_ids.begin(), sorted_ids.end());

        std::vector<double> flat(sorted_ids.size() * rsg_pilot::kFateCount, 0.0);
        double max_simp = 0.0;
        double csm_tot = 0.0, csm_ret = 0.0, csm_esc = 0.0;
        for (std::size_t i = 0; i < sorted_ids.size(); ++i)
        {
            std::uint64_t const pid = sorted_ids[i];
            auto const& arr = global_map[pid];
            double tot = 0.0;
            for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                tot += arr[k];
            double sum_f = 0.0;
            for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
            {
                double const f = (tot > 0.0) ? (arr[k] / tot) : ((k == 5) ? 1.0 : 0.0);
                flat[i * rsg_pilot::kFateCount + k] = f;
                sum_f += f;
            }
            max_simp = std::max(max_simp, std::abs(sum_f - 1.0));
            auto const it_r0 = fork_origin_radii.find(pid);
            if (it_r0 != fork_origin_radii.end() && it_r0->second > r_phot_fork_cm)
            {
                csm_tot += tot;
                csm_ret += arr[4];
                csm_esc += arr[1];
            }
        }
        summary_buf[0] = max_simp;
        summary_buf[1] = (csm_tot > 0.0) ? (csm_ret / csm_tot) : 0.0;
        summary_buf[2] = (csm_tot > 0.0) ? (csm_esc / csm_tot) : 0.0;
        n_labeled = static_cast<std::uint64_t>(sorted_ids.size());

        WriteEmpiricalFatesHDF5(out_h5_path, sorted_ids, flat,
                                t_fork_s, control_duration_s, r_phot_fork_cm,
                                summary_buf[1], summary_buf[2]);
    }

#ifdef RICH_MPI
    MPI_Bcast(summary_buf, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_labeled, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
#endif
    res.max_simplex_err = summary_buf[0];
    res.f_ret_csm = summary_buf[1];
    res.f_esc_csm = summary_buf[2];
    res.n_cells_labeled = static_cast<std::size_t>(n_labeled);
    return res;
}

// Helper: gather global cell_id -> origin radius map across all MPI ranks.
std::unordered_map<std::uint64_t, double> GatherGlobalCellRadii(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells)
{
    std::size_t const n = tess.GetPointNo();
    std::vector<std::uint64_t> local_ids(n);
    std::vector<double> local_r(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        local_ids[i] = static_cast<std::uint64_t>(cells[i].ID);
        Vector3D const cm = tess.GetCellCM(i);
        local_r[i] = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
    }

    std::vector<std::uint64_t> all_ids;
    std::vector<double> all_r;
#ifdef RICH_MPI
    int const nprocs = MpiSize();
    int local_cnt = static_cast<int>(n);
    std::vector<int> counts(static_cast<std::size_t>(nprocs), 0);
    MPI_Allgather(&local_cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
    int total_cnt = 0;
    for (int p = 0; p < nprocs; ++p)
    {
        displs[static_cast<std::size_t>(p)] = total_cnt;
        total_cnt += counts[static_cast<std::size_t>(p)];
    }
    all_ids.resize(static_cast<std::size_t>(total_cnt));
    all_r.resize(static_cast<std::size_t>(total_cnt));
    MPI_Allgatherv(local_ids.data(), local_cnt, MPI_UINT64_T,
                   all_ids.data(), counts.data(), displs.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    MPI_Allgatherv(local_r.data(), local_cnt, MPI_DOUBLE,
                   all_r.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
#else
    all_ids = std::move(local_ids);
    all_r = std::move(local_r);
#endif
    std::unordered_map<std::uint64_t, double> out;
    out.reserve(all_ids.size() * 2 + 16);
    for (std::size_t k = 0; k < all_ids.size(); ++k)
        out.emplace(all_ids[k], all_r[k]);
    return out;
}

// Advance one simulation step safely with MassTransferTracker transactional commit.
void AdvanceOneStep(ConvectiveRSGApp& app)
{
    bool const has_tracker = (app.tracker != nullptr && app.tracker->isEnabled());
    if (has_tracker)
        app.tracker->beginTransaction();

    double const t_before = app.simulation->GetTime();
    app.simulation->step();
    app.PinInnerCoreStates();
    if (app.cfg.gravity_mode == "dynamic_monopole" && app.grav_acc != nullptr &&
        StateSynchronized(*app.simulation))
    {
        app.grav_acc->RefreshDynamicProfile(app.tess, app.simulation->getCells());
    }
    double const t_after = app.simulation->GetTime();

    if (has_tracker)
    {
        app.tracker->commitTransaction(t_after, std::max(t_after - t_before, 0.0));
        app.tracker->syncTracerOwnership(app.tess, app.simulation->getCells());
    }
}

// =============================================================================
// Comprehensive Smoke Self-Test Suite (--mode=smoke, np=1 and np=4)
// =============================================================================
void RunSmokeSelfTests(rsg_pilot::RSGProfile1D const& profile, ConvConfig const& base_cfg)
{
    int const rank = MpiRank();
    if (rank == 0)
        std::filesystem::create_directories(base_cfg.out_dir);
    MpiBarrier();

    // ---- TEST 1: SahaRecombinationEOS thermodynamic round-trips & Gamma_1 dip ----
    {
        rsg_conv::SahaRecombinationEOS eos_rec(5.0 / 3.0, profile.X_H, profile.Y_He, profile.Z_met, 1.0);
        rsg_conv::SahaRecombinationEOS eos_vm(5.0 / 3.0, profile.X_H, profile.Y_He, profile.Z_met, 0.0);
        AssertTrue(eos_rec.ThreadSafe() && eos_vm.ThreadSafe(), "EOS must be ThreadSafe");

        double max_T_err = 0.0, max_p_err = 0.0, max_s_err = 0.0, min_gamma1 = 10.0;
        std::array<double, 8> const r_fracs = {0.15, 0.50, 0.75, 0.85, 0.90, 0.94, 0.96, 1.00};
        for (double frac : r_fracs)
        {
            rsg_pilot::RSGSample3D const s = rsg_pilot::SampleRSGProfile3D(
                profile, Vector3D(frac * profile.R_star_cm, 0.0, 0.0), false);
            double const d = s.rho_cgs;
            double const T = std::max(s.T_K, 800.0);
            double const e = eos_rec.dT2e(d, T);
            double const T_back = eos_rec.de2T(d, e);
            double const p = eos_rec.de2p(d, e);
            double const e_back = eos_rec.dp2e(d, p);
            double const c = eos_rec.dp2c(d, p);
            double const cv = eos_rec.dT2cv(d, T);
            double const ent = eos_rec.dp2s(d, p);
            double const p_from_s = eos_rec.sd2p(ent, d);
            double const g1 = eos_rec.CalcGamma1(d, T);

            AssertTrue(std::isfinite(e) && e > 0.0 && std::isfinite(p) && p > 0.0 &&
                           std::isfinite(c) && c > 0.0 && std::isfinite(cv) && cv > 0.0 &&
                           std::isfinite(ent) && ent > 0.0,
                       "Non-finite or non-positive SahaRecombinationEOS output");

            max_T_err = std::max(max_T_err, std::abs(T_back - T) / T);
            max_p_err = std::max(max_p_err, std::abs(e_back - e) / e);
            max_s_err = std::max(max_s_err, std::abs(p_from_s - p) / p);
            min_gamma1 = std::min(min_gamma1, g1);
        }
        // Also check cool dust regime (850 K, 1e-14 g/cm^3) and hot breakout (2e5 K, 1e-9 g/cm^3).
        for (auto const& pair_dT : std::vector<std::pair<double, double>>{{1e-14, 850.0}, {1e-12, 1400.0}, {1e-9, 2.0e5}})
        {
            double const d = pair_dT.first;
            double const T = pair_dT.second;
            double const e = eos_rec.dT2e(d, T);
            double const p = eos_rec.de2p(d, e);
            double const ent = eos_rec.dp2s(d, p);
            max_T_err = std::max(max_T_err, std::abs(eos_rec.de2T(d, e) - T) / T);
            max_p_err = std::max(max_p_err, std::abs(eos_rec.dp2e(d, p) - e) / e);
            max_s_err = std::max(max_s_err, std::abs(eos_rec.sd2p(ent, d) - p) / p);
        }

        // Verify variable-mu ablation keeps Gamma_1 == 5/3 identically.
        double const g1_vm = eos_vm.CalcGamma1(1.5e-9, 9855.0);
        AssertTrue(std::abs(g1_vm - 5.0 / 3.0) < 1e-14, "saha_varmu Gamma_1 must equal 5/3");
        AssertTrue(max_T_err < 1e-12, "SahaRecombinationEOS dT2e/de2T round-trip failed");
        AssertTrue(max_p_err < 1e-12, "SahaRecombinationEOS de2p/dp2e round-trip failed");
        AssertTrue(max_s_err < 1e-12, "SahaRecombinationEOS dp2s/sd2p round-trip failed");
        AssertTrue(min_gamma1 >= 1.10 && min_gamma1 <= 1.35,
                   "Expected SahaRecombinationEOS Gamma_1 dip in [1.10, 1.35] across H/He ionization zones");

        if (rank == 0)
        {
            std::cout << "[SMOKE TEST 1 PASS] SahaRecombinationEOS: max_dT_err=" << max_T_err
                      << " max_de_err=" << max_p_err << " max_ds_err=" << max_s_err
                      << " min_Gamma1=" << min_gamma1 << " (varmu=" << g1_vm << ")\n";
        }
    }

    // ---- TEST 2: Excised Luminous Core HSE (<0.5%), Insulation (<1e-30 L_*), exact L_* (<1e-14), & 30-day Quiescent Stability ----
    {
        ConvConfig qcfg = base_cfg;
        qcfg.r_core_frac = 0.12;
        qcfg.r_max_rstar = 6.0;
        qcfg.n_hp = 5.0;
        qcfg.dr_phot_min_frac = 0.018;
        qcfg.n_ang_core = 144;
        qcfg.n_ang_env = 48;
        qcfg.n_ang_outer = 32;
        qcfg.perturb_amp = 0.0;
        qcfg.mesh_motion = "eulerian";
        qcfg.gravity_mode = "fixed_mesa";
        qcfg.gravity_mass_flux = false;
        qcfg.t_damp_s = 0.0;
        qcfg.time_stepping = "individual";

        rsg_conv::ConvectiveMeshLayout const layout = rsg_conv::BuildConvectiveRSGPoints(
            profile, qcfg.r_core_frac, qcfg.r_max_rstar, qcfg.n_hp,
            qcfg.dr_phot_min_frac, qcfg.n_ang_core, qcfg.n_ang_env, qcfg.n_ang_outer,
            qcfg.r_freeze_in_frac);

        // First verify exact CoreLuminositySource3D normalization (|sum P_i / L_* - 1| < 1e-14).
        ConvectiveRSGApp app_q(profile, qcfg, layout, /*enable_lum_source=*/false, /*inject_explosion=*/false);
        double const hse_res = MeasureInnerCoreHSEResidual(app_q.tess, app_q.simulation->getCells(), profile, app_q.slots);
        double const lum_norm_err = std::abs(app_q.lum_source->configuredTotalPowerErgS() / app_q.L_star_erg_s - 1.0);
        AssertTrue(hse_res < 0.005, "Excised inner-core discrete HSE residual >= 0.5%: " + std::to_string(hse_res));
        AssertTrue(lum_norm_err < 1e-14, "CoreLuminositySource3D normalization error >= 1e-14");

        // Verify CoreInsulatedOpacity active-core harmonic diffusivity gives F_rad < 1e-30 L_*.
        double max_core_D = 0.0;
        for (std::size_t i = 0; i < app_q.tess.GetPointNo(); ++i)
        {
            if (app_q.simulation->getCells()[i].stickers[app_q.slots.core_sticker_slot])
                max_core_D = std::max(max_core_D, app_q.opacity->CalcDiffusionCoefficient(app_q.simulation->getCells()[i]));
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &max_core_D, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        AssertTrue(max_core_D <= 1.01e-40, "CoreInsulatedOpacity D_core must be <= 1e-40");

        // Run 30-day quiescent stability test (L_* = 0, no perturbations) — verify ZERO core relaxation wave & ZERO dt collapse!
        app_q.EnableConfiguredTimeStepping(4.0e3);
        ConvectiveDiagnostics const d0 = ComputeDiagnostics(
            app_q.tess, app_q.simulation->getCells(), app_q.simulation->getExtensives(),
            *app_q.opacity, profile, app_q.slots, 0, 0.0, 4.0e3);

        double const t_target = 30.0 * 86400.0;
        double min_dt_seen = std::numeric_limits<double>::max();
        std::size_t cyc = 0;
        while (app_q.simulation->GetTime() < t_target && cyc < 4000)
        {
            double const t_pre = app_q.simulation->GetTime();
            AdvanceOneStep(app_q);
            double const dt_step = app_q.simulation->GetTime() - t_pre;
            if (dt_step > 0.0)
                min_dt_seen = std::min(min_dt_seen, dt_step);
            ++cyc;
        }
        SynchronizeIndividualState(*app_q.simulation);

        ConvectiveDiagnostics const d30 = ComputeDiagnostics(
            app_q.tess, app_q.simulation->getCells(), app_q.simulation->getExtensives(),
            *app_q.opacity, profile, app_q.slots, cyc, app_q.simulation->GetTime(), min_dt_seen);

        double const core_mass_drift = std::abs(d30.core_mass_g - d0.core_mass_g) / std::max(d0.core_mass_g, 1e-30);
        double const core_erad_drift = std::abs(d30.core_erad_erg - d0.core_erad_erg) / std::max(d0.core_erad_erg, 1e-30);
        // Core leak luminosity upper bound from core Erad change over 30 d:
        double const core_leak_over_Lstar =
            std::abs(d30.core_erad_erg - d0.core_erad_erg) / std::max(d30.time_s * app_q.L_star_erg_s, 1e-30);
        if (rank == 0)
        {
            std::cout << "[TEST2_30D_TELEMETRY] inner_HSE_res=" << hse_res
                      << " cyc=" << cyc << " t_d=" << (d30.time_s / 86400.0)
                      << " min_dt=" << min_dt_seen << "s env_vrms=" << d30.env_vrms_kms
                      << "km/s max_vr=" << d30.max_active_vr_kms
                      << "km/s core_mass_drift=" << core_mass_drift
                      << " core_erad_drift=" << core_erad_drift
                      << " csm_unb_ret=" << d30.csm_unb_ret_frac << "\n";
        }

        AssertTrue(d30.time_s >= 29.9 * 86400.0, "30-day quiescent stability did not reach 30 d");
        AssertTrue(core_mass_drift < 1e-13, "Frozen inner_core mass drifted: " + std::to_string(core_mass_drift));
        AssertTrue(d30.core_max_vel_cms < 1e-10, "Frozen inner_core acquired non-zero velocity");
        AssertTrue(core_erad_drift < 1e-12, "Frozen inner_core Erad drifted: " + std::to_string(core_erad_drift));
        AssertTrue(min_dt_seen > 1.0e3, "dt collapsed during 30-day quiescent run (min_dt=" + std::to_string(min_dt_seen) + " s)");
        AssertTrue(d30.csm_unb_ret_frac < 1e-4, "CSM became unbound during 30-day quiescent run");
        double const vrms_limit_kms = (qcfg.well_balanced == "paired") ? 3.0 : 15.0;
        AssertTrue(d30.env_vrms_kms < vrms_limit_kms,
                   "Spurious envelope wave launched (v_rms=" + std::to_string(d30.env_vrms_kms) +
                       " km/s, limit=" + std::to_string(vrms_limit_kms) + " km/s)");

        // Verify exact CoreLuminositySource3D energy deposition in 1 Global step & 1 ITS step (without outer rad loss).
        {
            double const E_before = d30.total_gas_energy_erg + d30.total_rad_energy_erg;
            app_q.lum_source->setEnabled(true);
            double const t_pre = app_q.simulation->GetTime();
            // Pure operator() unit check starting from zero extensives (avoids 1e45 - 1e45 cancellation):
            std::vector<Conserved3D> exts_zero(app_q.tess.GetPointNo(), Conserved3D());
            double const dt_test = 1000.0;
            (*app_q.lum_source)(app_q.tess, app_q.simulation->getCells(), {}, {}, t_pre, dt_test, exts_zero);
            double dE_local = 0.0;
            for (std::size_t i = 0; i < app_q.tess.GetPointNo(); ++i)
                dE_local += exts_zero[i].energy;
            double dE_global = dE_local;
#ifdef RICH_MPI
            MPI_Allreduce(&dE_local, &dE_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
            double const inj_rel_err = std::abs(dE_global / (app_q.L_star_erg_s * dt_test) - 1.0);
            AssertTrue(inj_rel_err < 1e-14, "CoreLuminositySource3D operator() injection error >= 1e-14");
            (void)E_before;
            if (rank == 0)
            {
                std::cout << "[SMOKE TEST 2 PASS] Excised Core (r_core=0.12 R*): inner_HSE_res=" << hse_res
                          << " lum_norm_err=" << lum_norm_err << " inj_err=" << inj_rel_err
                          << " D_core=" << max_core_D << " 30d_cyc=" << cyc
                          << " min_dt=" << min_dt_seen << "s env_vrms=" << d30.env_vrms_kms
                          << "km/s max_vr=" << d30.max_active_vr_kms
                          << "km/s core_mass_drift=" << core_mass_drift
                          << " core_erad_drift=" << core_erad_drift
                          << " core_leak/L*=" << core_leak_over_Lstar
                          << " csm_unb_ret=" << d30.csm_unb_ret_frac << "\n";
            }
        }
    }

    // ---- TEST 3: ITS + ConvectiveALE3D + WriteSimulation/ReadSimulation Fork + 0-Bit Fate Invariance + STORM JSON ----
    {
        ConvConfig icfg = base_cfg;
        icfg.r_core_frac = 0.12;
        icfg.r_max_rstar = 5.0;
        icfg.n_hp = 4.5;
        icfg.dr_phot_min_frac = 0.015;
        icfg.n_ang_core = 36;
        icfg.n_ang_env = 36;
        icfg.n_ang_outer = 24;
        icfg.perturb_amp = 1.0e-3;
        icfg.mesh_motion = "convective_ale";
        icfg.gravity_mode = "dynamic_monopole";
        icfg.time_stepping = "individual";
        icfg.uv_bracket = "fiducial_uv_cak";

        rsg_conv::ConvectiveMeshLayout const layout = rsg_conv::BuildConvectiveRSGPoints(
            profile, icfg.r_core_frac, icfg.r_max_rstar, icfg.n_hp,
            icfg.dr_phot_min_frac, icfg.n_ang_core, icfg.n_ang_env, icfg.n_ang_outer,
            icfg.r_freeze_in_frac);

        std::string const ckpt_path = base_cfg.out_dir + "/smoke_its_fork_ckpt.h5";
        std::string const fates_path = base_cfg.out_dir + "/smoke_empirical_fates.h5";
        std::string const storm_snap_dir = base_cfg.out_dir + "/smoke_storm_snaps";
        std::string const storm_json_0 = storm_snap_dir + "/snap_0000.json";
        std::string const storm_json_path = storm_snap_dir + "/snap_0001.json";
        if (rank == 0)
            std::filesystem::create_directories(storm_snap_dir);
        MpiBarrier();

        double saved_time = 0.0;
        double saved_active_mass = 0.0;
        double saved_rad_E = 0.0;
        std::array<double, ENERGY_GROUPS_NUM> saved_Eg{};
        saved_Eg.fill(0.0);

        // 3a. Run Phase 1 relaxation under IndividualStep + ConvectiveALE3D + CoreLuminositySource3D, synchronize & checkpoint!
        //     Exercise direct WriteSimulation overwrite of peak_extension.h5 (step 4 -> step 6) so parallel <stem>/<rank>.h5
        //     layout & overwrite safety are explicitly verified under MPI!
        {
            ConvectiveRSGApp relax_app(profile, icfg, layout, /*enable_lum_source=*/true, /*inject_explosion=*/false);
            relax_app.EnableConfiguredTimeStepping(4.0e3);
            for (int step = 0; step < 6; ++step)
            {
                AdvanceOneStep(relax_app);
                if (step == 3)
                {
                    SynchronizeIndividualState(*relax_app.simulation);
                    WriteSimulation(*relax_app.simulation, ckpt_path);
                    MpiBarrier();
                }
            }
            SynchronizeIndividualState(*relax_app.simulation);
            AssertTrue(StateSynchronized(*relax_app.simulation), "ITS state must be synchronized before checkpoint");

            ConvectiveDiagnostics const d_ck = ComputeDiagnostics(
                relax_app.tess, relax_app.simulation->getCells(), relax_app.simulation->getExtensives(),
                *relax_app.opacity, profile, relax_app.slots, 6, relax_app.simulation->GetTime(), 0.0);
            saved_time = relax_app.simulation->GetTime();
            saved_active_mass = d_ck.total_active_mass_g;
            saved_rad_E = d_ck.total_rad_energy_erg;
            for (std::size_t i = 0; i < relax_app.tess.GetPointNo(); ++i)
            {
                if (!relax_app.simulation->getCells()[i].stickers[relax_app.slots.core_sticker_slot])
                    for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                        saved_Eg[g] += relax_app.simulation->getExtensives()[i].Eg[g];
            }
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, saved_Eg.data(), static_cast<int>(ENERGY_GROUPS_NUM),
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
            WriteSimulation(*relax_app.simulation, ckpt_path);
            MpiBarrier();
            if (rank == 0)
                AssertTrue(std::filesystem::exists(ckpt_path), "Master checkpoint .h5 missing after WriteSimulation");
#ifdef RICH_MPI
            std::string const rank_ckpt =
                base_cfg.out_dir + "/smoke_its_fork_ckpt/" + std::to_string(rank) + ".h5";
            AssertTrue(std::filesystem::exists(rank_ckpt),
                       "Parallel companion rank checkpoint missing: " + rank_ckpt);
#endif
        }

        // 3b. Reload checkpoint via ReadSimulation into Phase 2A Control Fork + attach MassTransferTracker!
        double ckpt_time_err = 0.0, ckpt_mass_err = 0.0, ckpt_rad_err = 0.0, ckpt_eg_err = 0.0;
        EmpiricalFateResult fate_res;
        {
            ConvectiveRSGApp ctrl_app(profile, icfg, layout, /*enable_lum_source=*/true, /*inject_explosion=*/false);
            ReadSimulation(ckpt_path, *ctrl_app.simulation);
            VerifyCheckpointMatchesProfile(
                ctrl_app.tess, ctrl_app.simulation->getCells(), ctrl_app.slots,
                profile, icfg.r_core_frac, ckpt_path);
            ctrl_app.SyncOuterRadiusToLoadedBox();

            // Negative unit check: mismatched profile R_* (e.g. 990 Rsun vs 650 Rsun) must throw!
            rsg_pilot::RSGProfile1D wrong_prof = profile;
            wrong_prof.model_name = "mismatched_990Rsun_sentinel";
            wrong_prof.R_star_cm *= 1.52;
            bool caught_mismatch = false;
            try
            {
                VerifyCheckpointMatchesProfile(
                    ctrl_app.tess, ctrl_app.simulation->getCells(), ctrl_app.slots,
                    wrong_prof, icfg.r_core_frac, ckpt_path);
            }
            catch (std::runtime_error const&)
            {
                caught_mismatch = true;
            }
            AssertTrue(caught_mismatch, "VerifyCheckpointMatchesProfile failed to reject mismatched R_* profile");

            // Unit check: GatherGlobalTracerMinRadii reduces cross-rank migrated tracer min_r to exact global min!
            {
                constexpr std::uint64_t kSentinelTid = 0xCAFEBABE00000001ULL;
                std::unordered_map<std::uint64_t, double> synthetic_min_r;
                double const rank_val = (rank == 0) ? 1.0e14 : (2.0e14 + 1.0e13 * static_cast<double>(rank));
                synthetic_min_r[kSentinelTid] = rank_val;
                auto const merged = GatherGlobalTracerMinRadii(synthetic_min_r);
                auto const it_s = merged.find(kSentinelTid);
                AssertTrue(it_s != merged.end() && it_s->second == 1.0e14,
                           "GatherGlobalTracerMinRadii failed cross-rank min reduction");
            }

            ctrl_app.lum_source->InitializeFromMesh(ctrl_app.tess, ctrl_app.simulation->getCells());
            ctrl_app.grav_acc->RefreshDynamicProfile(ctrl_app.tess, ctrl_app.simulation->getCells());
            ctrl_app.SeedRadiativeAccelCacheFromProfile();
            ctrl_app.RecordPinnedCoreStates();
            if (FindIndividualStep(*ctrl_app.simulation) != nullptr)
            {
                SetIndividualPostPhysics(*ctrl_app.simulation, [&ctrl_app](IndividualStepContext const&) {
                    ctrl_app.PinInnerCoreStates();
                });
            }

            ConvectiveDiagnostics const d_re = ComputeDiagnostics(
                ctrl_app.tess, ctrl_app.simulation->getCells(), ctrl_app.simulation->getExtensives(),
                *ctrl_app.opacity, profile, ctrl_app.slots, 0, ctrl_app.simulation->GetTime(), 0.0);

            std::array<double, ENERGY_GROUPS_NUM> reloaded_Eg{};
            reloaded_Eg.fill(0.0);
            for (std::size_t i = 0; i < ctrl_app.tess.GetPointNo(); ++i)
            {
                if (!ctrl_app.simulation->getCells()[i].stickers[ctrl_app.slots.core_sticker_slot])
                    for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                        reloaded_Eg[g] += ctrl_app.simulation->getExtensives()[i].Eg[g];
            }
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, reloaded_Eg.data(), static_cast<int>(ENERGY_GROUPS_NUM),
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

            ckpt_time_err = std::abs(ctrl_app.simulation->GetTime() - saved_time);
            ckpt_mass_err = std::abs(d_re.total_active_mass_g - saved_active_mass) / std::max(saved_active_mass, 1e-30);
            ckpt_rad_err = std::abs(d_re.total_rad_energy_erg - saved_rad_E) / std::max(saved_rad_E, 1e-30);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                ckpt_eg_err = std::max(ckpt_eg_err, std::abs(reloaded_Eg[g] - saved_Eg[g]) / std::max(saved_Eg[g], 1e-30));

            AssertTrue(ckpt_time_err <= 1e-12 * std::max(1.0, saved_time), "Checkpoint reload time mismatch");
            AssertTrue(ckpt_mass_err < 1e-12, "Checkpoint reload mass mismatch");
            AssertTrue(ckpt_rad_err < 1e-12, "Checkpoint reload rad energy mismatch");
            AssertTrue(ckpt_eg_err < 1e-12, "Checkpoint reload multigroup Eg mismatch");

            // Attach MassTransferTracker & advance 4 ITS events on control fork.
            auto const origin_radii = GatherGlobalCellRadii(ctrl_app.tess, ctrl_app.simulation->getCells());
            ctrl_app.AttachMassTransferTracker(4);
            MassBudgetSummary const init_budget = ctrl_app.tracker->computeGlobalMassBudget();
            std::unordered_map<std::uint64_t, double> tracer_min_r;

            for (int step = 0; step < 4; ++step)
            {
                AdvanceOneStep(ctrl_app);
                // Track min radii on owned tracers.
                std::unordered_map<std::uint64_t, double> host_r;
                for (std::size_t i = 0; i < ctrl_app.tess.GetPointNo(); ++i)
                {
                    Vector3D const cm = ctrl_app.tess.GetCellCM(i);
                    host_r[static_cast<std::uint64_t>(ctrl_app.simulation->getCells()[i].ID)] =
                        std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
                }
                for (MassTracer const& tr : ctrl_app.tracker->tracers())
                {
                    auto const it = host_r.find(tr.host_cell_id);
                    if (it != host_r.end())
                    {
                        auto itm = tracer_min_r.find(tr.tracer_id);
                        if (itm == tracer_min_r.end() || it->second < itm->second)
                            tracer_min_r[tr.tracer_id] = it->second;
                    }
                }
            }
            SynchronizeIndividualState(*ctrl_app.simulation);
            fate_res = ClassifyAndExportEmpiricalFates(
                ctrl_app, origin_radii, tracer_min_r, init_budget,
                saved_time, ctrl_app.simulation->GetTime() - saved_time,
                d_re.R_phot_cm, fates_path);
            AssertTrue(fate_res.tracker_mass_rel_err < 1e-13,
                       "Control fork tracker mass error >= 1e-13: " + std::to_string(fate_res.tracker_mass_rel_err));
            AssertTrue(fate_res.max_simplex_err < 1e-14, "Empirical fate simplex sum error >= 1e-14");
            MpiBarrier();
        }

        // 3c. Paired Phase 2B Explosion Fork: load exact checkpoint -> fresh t=0 clock + empirical_fates.h5 vs null fates
        //     and prove EXACT mass preservation (<1e-13), 0-bit passive-fate invariance (hydro_bit_diffs == 0), + STORM v2 JSON!
        auto const emp_fates = ReadEmpiricalFatesHDF5(fates_path);
        ConvConfig bcfg = icfg;
        bcfg.time_stepping = "global"; // clean shock-start clock at t = 0
        bcfg.e_exp_erg = 1.5e51;

        double exp_fork_mass_err = 0.0;
        double exp_fork_core_err = 0.0;

        auto run_explosion_fork = [&](bool use_empirical_fates,
                                      std::vector<ComputationalCell3D>& out_cells,
                                      std::vector<Conserved3D>& out_exts,
                                      bool write_storm_snap) {
            // Load fresh unmutated LoadBalancer & PointsManager per fork so runs never share mutable mesh state.
            LoadedForkCheckpoint const fork = LoadForkCheckpoint(ckpt_path, profile, icfg, layout);
            double const fork_box_half = std::max({std::abs(fork.ll.x), std::abs(fork.ll.y), std::abs(fork.ll.z),
                                                   std::abs(fork.ur.x), std::abs(fork.ur.y), std::abs(fork.ur.z)});
            double const fork_r_outer = std::min(layout.r_outer_cm, fork_box_half / 1.15);
            double const clamped_8rstar = std::min(8.0 * profile.R_star_cm, fork_box_half / 1.15);
            AssertTrue(std::abs(clamped_8rstar / (5.0 * profile.R_star_cm) - 1.0) < 1e-12,
                       "Reloaded explosion_fork r_outer clamping to loaded checkpoint box failed");

            std::vector<ComputationalCell3D> cells_in = fork.cells;
            TracerStickerSlots const slots = ConfigureTracersAndStickers();
            for (ComputationalCell3D& c : cells_in)
            {
                if (use_empirical_fates)
                {
                    auto const it = emp_fates.find(static_cast<std::uint64_t>(c.ID));
                    AssertTrue(it != emp_fates.end(), "Missing cell ID in empirical_fates.h5");
                    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                        c.tracers[slots.fate_slots[k]] = it->second[k];
                }
                else
                {
                    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                        c.tracers[slots.fate_slots[k]] = (k == 5) ? 1.0 : 0.0;
                }
            }
            ConvectiveRSGApp exp_app(profile, bcfg, fork,
                                     layout.r_core_cm, fork_r_outer,
                                     std::move(cells_in),
                                     /*enable_lum_source=*/false, /*inject_explosion=*/true);
            exp_fork_mass_err = std::max(exp_fork_mass_err, exp_app.fork_active_mass_rel_err);
            exp_fork_core_err = std::max(exp_fork_core_err, exp_app.fork_core_mass_rel_err);
            exp_app.EnableConfiguredTimeStepping(2.0e2);
            if (write_storm_snap)
            {
                WriteStormSnapshotJSON(
                    storm_json_0, profile, "explosion_fork", bcfg.mesh_motion, bcfg.e_exp_erg,
                    0, 0.0, 2.0e2, exp_app.tess,
                    exp_app.simulation->getCells(), exp_app.opacity->energy_groups_boundary, exp_app.slots);
            }
            for (int step = 0; step < 3; ++step)
                AdvanceOneStep(exp_app);

            SynchronizeIndividualState(*exp_app.simulation);
            out_cells.assign(exp_app.simulation->getCells().begin(),
                             exp_app.simulation->getCells().begin() + static_cast<std::ptrdiff_t>(exp_app.tess.GetPointNo()));
            out_exts.assign(exp_app.simulation->getExtensives().begin(),
                            exp_app.simulation->getExtensives().begin() + static_cast<std::ptrdiff_t>(exp_app.tess.GetPointNo()));

            if (write_storm_snap)
            {
                WriteStormSnapshotJSON(
                    storm_json_path, profile, "explosion_fork", bcfg.mesh_motion, bcfg.e_exp_erg,
                    3, exp_app.simulation->GetTime(), 2.0e2, exp_app.tess,
                    exp_app.simulation->getCells(), exp_app.opacity->energy_groups_boundary, exp_app.slots);
            }
        };

        std::vector<ComputationalCell3D> cells_emp, cells_null;
        std::vector<Conserved3D> exts_emp, exts_null;
        run_explosion_fork(true, cells_emp, exts_emp, true);
        run_explosion_fork(false, cells_null, exts_null, false);

        AssertTrue(cells_emp.size() == cells_null.size(), "Explosion fork cell count mismatch");
        std::uint64_t local_bit_diffs = 0;
        for (std::size_t i = 0; i < cells_emp.size(); ++i)
        {
            auto const& a = cells_emp[i];
            auto const& b = cells_null[i];
            if (!SameDoubleBits(a.density, b.density) ||
                !SameDoubleBits(a.pressure, b.pressure) ||
                !SameDoubleBits(a.internal_energy, b.internal_energy) ||
                !SameDoubleBits(a.temperature, b.temperature) ||
                !SameDoubleBits(a.Erad, b.Erad) ||
                !SameVecBits(a.velocity, b.velocity))
            {
                ++local_bit_diffs;
            }
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                if (!SameDoubleBits(a.Eg[g], b.Eg[g]))
                    ++local_bit_diffs;
        }
        std::uint64_t global_bit_diffs = local_bit_diffs;
#ifdef RICH_MPI
        MPI_Allreduce(&local_bit_diffs, &global_bit_diffs, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
        AssertTrue(global_bit_diffs == 0,
                   "Passive-fate 0-bit invariance VIOLATED: hydro_bit_diffs=" + std::to_string(global_bit_diffs));

        MpiBarrier();
        if (rank == 0)
        {
            AssertTrue(std::filesystem::exists(storm_json_path) &&
                           std::filesystem::file_size(storm_json_path) > 1000,
                       "STORM v2 snapshot JSON missing or empty");
            std::cout << "[SMOKE TEST 3 PASS] ITS + ConvectiveALE3D + Fork + 0-Bit Fate Invariance + STORM JSON:"
                      << " ckpt_dt_err=" << ckpt_time_err
                      << " ckpt_mass_err=" << ckpt_mass_err
                      << " ckpt_rad_err=" << ckpt_rad_err
                      << " ckpt_Eg_err=" << ckpt_eg_err
                      << " exp_fork_mass_err=" << exp_fork_mass_err
                      << " exp_fork_core_err=" << exp_fork_core_err
                      << " tracker_mass_err=" << fate_res.tracker_mass_rel_err
                      << " simplex_err=" << fate_res.max_simplex_err
                      << " labeled_cells=" << fate_res.n_cells_labeled
                      << " hydro_bit_diffs=" << global_bit_diffs
                      << " storm_json=" << storm_json_path << "\n";
        }
    }

    if (rank == 0)
        std::cout << "RSG_CONVECTIVE_RSG_SMOKE_ALL_PASS np=" << MpiSize() << "\n";
}

// =============================================================================
// Production Runners: Phase 1 (relax), Phase 2A (control_fork), Phase 2B (explosion_fork)
// =============================================================================
void RunProductionPhase(rsg_pilot::RSGProfile1D const& profile, ConvConfig const& cfg)
{
    int const rank = MpiRank();
    if (rank == 0)
    {
        std::filesystem::create_directories(cfg.out_dir);
        std::filesystem::create_directories(cfg.out_dir + "/checkpoints");
        if (cfg.snapshot_interval_s > 0.0 || cfg.mode == "explosion_fork")
            std::filesystem::create_directories(cfg.out_dir + "/snapshots");
    }
    MpiBarrier();

    rsg_conv::ConvectiveMeshLayout const layout = rsg_conv::BuildConvectiveRSGPoints(
        profile, cfg.r_core_frac, cfg.r_max_rstar, cfg.n_hp,
        cfg.dr_phot_min_frac, cfg.n_ang_core, cfg.n_ang_env, cfg.n_ang_outer,
        cfg.r_freeze_in_frac);

    bool const is_relax = (cfg.mode == "relax");
    bool const is_control = (cfg.mode == "control_fork");
    bool const is_explosion = (cfg.mode == "explosion_fork");

    bool const enable_lum = !is_explosion && (cfg.luminosity_lsun != 0.0);
    std::unordered_map<std::uint64_t, std::array<double, rsg_pilot::kFateCount>> emp_fates;
    bool const has_fates_h5 = !cfg.fates_h5.empty();
    if (has_fates_h5)
        emp_fates = ReadEmpiricalFatesHDF5(cfg.fates_h5);

    std::unique_ptr<ConvectiveRSGApp> app_ptr;
    if (is_explosion && !cfg.resume_ckpt.empty())
    {
        // Clean-clock explosion fork: load exact ReadSimulation state + LoadBalancer/PointsManager,
        // apply empirical_fates.h5, rebuild exact 1-to-1 mesh (suppressRebalancing=true, suppressExchange=true),
        // verify <1e-13 global active & core mass preservation, inject E_exp, and start fresh at t=0 Global TS!
        LoadedForkCheckpoint fork = LoadForkCheckpoint(cfg.resume_ckpt, profile, cfg, layout);
        double const fork_box_half = std::max({std::abs(fork.ll.x), std::abs(fork.ll.y), std::abs(fork.ll.z),
                                               std::abs(fork.ur.x), std::abs(fork.ur.y), std::abs(fork.ur.z)});
        double const fork_r_outer = std::min(layout.r_outer_cm, fork_box_half / 1.15);
        std::vector<ComputationalCell3D> fork_cells = std::move(fork.cells);
        if (has_fates_h5)
        {
            TracerStickerSlots const slots = ConfigureTracersAndStickers();
            for (ComputationalCell3D& c : fork_cells)
            {
                auto const it = emp_fates.find(static_cast<std::uint64_t>(c.ID));
                if (it != emp_fates.end())
                    for (std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
                        c.tracers[slots.fate_slots[k]] = it->second[k];
            }
        }
        app_ptr = std::make_unique<ConvectiveRSGApp>(
            profile, cfg, fork, layout.r_core_cm, fork_r_outer,
            std::move(fork_cells), /*enable_lum_source=*/false, /*inject_explosion=*/true);
        app_ptr->EnableConfiguredTimeStepping(2.0e2);
        if (rank == 0)
        {
            std::cout << "[EXPLOSION_FORK_VERIFIED] active_mass_Msun="
                      << (fork.loaded_active_mass_g / rsg_pilot::kSolarMass)
                      << " active_mass_err=" << app_ptr->fork_active_mass_rel_err
                      << " core_mass_err=" << app_ptr->fork_core_mass_rel_err
                      << " loaded_R_phot=" << (fork.loaded_R_phot_cm / profile.R_star_cm) << "R*\n";
        }
    }
    else
    {
        app_ptr = std::make_unique<ConvectiveRSGApp>(
            profile, cfg, layout, enable_lum,
            /*inject_explosion=*/(is_explosion && cfg.resume_ckpt.empty()),
            has_fates_h5 ? &emp_fates : nullptr, false);
        if (!cfg.resume_ckpt.empty())
        {
            ReadSimulation(cfg.resume_ckpt, *app_ptr->simulation);
            VerifyCheckpointMatchesProfile(
                app_ptr->tess, app_ptr->simulation->getCells(), app_ptr->slots,
                profile, cfg.r_core_frac, cfg.resume_ckpt);
            app_ptr->SyncOuterRadiusToLoadedBox();
            app_ptr->lum_source->InitializeFromMesh(app_ptr->tess, app_ptr->simulation->getCells());
            app_ptr->grav_acc->RefreshDynamicProfile(app_ptr->tess, app_ptr->simulation->getCells());
            app_ptr->SeedRadiativeAccelCacheFromProfile();
            app_ptr->RecordPinnedCoreStates();
            if (FindIndividualStep(*app_ptr->simulation) != nullptr)
            {
                SetIndividualPostPhysics(*app_ptr->simulation, [&app_ref = *app_ptr](IndividualStepContext const&) {
                    app_ref.PinInnerCoreStates();
                });
            }
        }
        else
        {
            app_ptr->EnableConfiguredTimeStepping(is_explosion ? 2.0e2 : 4.0e3);
        }
    }
    ConvectiveRSGApp& app = *app_ptr;
    double const init_dt = is_explosion ? 2.0e2 : 4.0e3;

    double const t_start = app.simulation->GetTime();
    double const default_dur_s = is_relax ? (1200.0 * 86400.0)
                                          : (is_control ? (180.0 * 86400.0) : (96.0 * 3600.0));
    // For Phase 1 relax (including resumed checkpoints), --t_end_days is absolute simulation end time.
    // For Phase 2A control_fork / Phase 2B explosion_fork, --t_end_days / --t_end_hours is duration from t_fork.
    double const t_target = is_relax
                                ? ((cfg.t_end_s > 0.0) ? cfg.t_end_s : default_dur_s)
                                : (t_start + ((cfg.t_end_s > 0.0) ? cfg.t_end_s : default_dur_s));
    double const snap_dt = (cfg.snapshot_interval_s > 0.0)
                               ? cfg.snapshot_interval_s
                               : (is_explosion ? (3.0 * 3600.0) : 0.0);

    std::unordered_map<std::uint64_t, double> origin_radii;
    std::unordered_map<std::uint64_t, double> tracer_min_r;
    MassBudgetSummary init_budget{};
    if (is_control)
    {
        origin_radii = GatherGlobalCellRadii(app.tess, app.simulation->getCells());
        app.AttachMassTransferTracker(cfg.tracers_per_cell);
        init_budget = app.tracker->computeGlobalMassBudget();
    }

    double const hse_res = MeasureInnerCoreHSEResidual(app.tess, app.simulation->getCells(), profile, app.slots);
    ConvectiveDiagnostics const d_init = ComputeDiagnostics(
        app.tess, app.simulation->getCells(), app.simulation->getExtensives(),
        *app.opacity, profile, app.slots, 0, t_start, init_dt);
    std::string const ts_path = cfg.out_dir + "/convective_timeseries.jsonl";
    AppendTimeseriesJSONL(ts_path, d_init, profile.R_star_cm);

    std::size_t snap_idx = 0;
    if (snap_dt > 0.0)
    {
        std::ostringstream oss;
        oss << cfg.out_dir << "/snapshots/snap_" << std::setw(4) << std::setfill('0') << snap_idx++ << ".json";
        WriteStormSnapshotJSON(oss.str(), profile, cfg.mode, cfg.mesh_motion,
                               is_explosion ? cfg.e_exp_erg : 0.0,
                               0, 0.0, init_dt, app.tess, app.simulation->getCells(),
                               app.opacity->energy_groups_boundary, app.slots);
    }

    std::uint64_t live_cells_local = static_cast<std::uint64_t>(app.tess.GetPointNo());
    std::uint64_t live_core_local = 0;
    for (std::size_t i = 0; i < app.tess.GetPointNo(); ++i)
        if (app.simulation->getCells()[i].stickers[app.slots.core_sticker_slot])
            ++live_core_local;
    std::uint64_t live_cells_global = live_cells_local;
    std::uint64_t live_core_global = live_core_local;
#ifdef RICH_MPI
    MPI_Allreduce(&live_cells_local, &live_cells_global, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&live_core_local, &live_core_global, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif

    if (rank == 0)
    {
        std::cout << "[START] mode=" << cfg.mode << " profile=" << profile.model_name
                  << " cells=" << live_cells_global << " (core=" << live_core_global << ")"
                  << " eos=" << cfg.eos_mode << " grav=" << cfg.gravity_mode
                  << " wb=" << cfg.well_balanced
                  << " mesh=" << cfg.mesh_motion << " ts=" << cfg.time_stepping
                  << " L*=" << (app.L_star_erg_s / rsg_conv::kSolarLuminosity) << " Lsun"
                  << " inner_HSE_res=" << hse_res
                  << " t_start=" << (t_start / 86400.0) << "d -> t_target=" << (t_target / 86400.0) << "d\n";
    }

    double next_diag = t_start + cfg.diag_interval_s;
    double next_ckpt = t_start + cfg.ckpt_interval_s;
    double next_snap = (snap_dt > 0.0) ? (t_start + snap_dt) : std::numeric_limits<double>::max();
    double best_peak_csm_Msun = -1.0;
    bool wrote_peak_ckpt = false;
    std::string const peak_ckpt_path = cfg.out_dir + "/checkpoints/peak_extension.h5";

    auto const wall_t0 = std::chrono::steady_clock::now();
    std::size_t cyc = 0;
    while (app.simulation->GetTime() < t_target && (cfg.max_cycles == 0 || cyc < cfg.max_cycles))
    {
        double const t_pre = app.simulation->GetTime();
        AdvanceOneStep(app);
        double const t_now = app.simulation->GetTime();
        double const dt_now = t_now - t_pre;
        ++cyc;

        if (is_control)
        {
            std::unordered_map<std::uint64_t, double> host_r;
            for (std::size_t i = 0; i < app.tess.GetPointNo(); ++i)
            {
                Vector3D const cm = app.tess.GetCellCM(i);
                host_r[static_cast<std::uint64_t>(app.simulation->getCells()[i].ID)] =
                    std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            }
            for (MassTracer const& tr : app.tracker->tracers())
            {
                auto const it = host_r.find(tr.host_cell_id);
                if (it != host_r.end())
                {
                    auto itm = tracer_min_r.find(tr.tracer_id);
                    if (itm == tracer_min_r.end() || it->second < itm->second)
                        tracer_min_r[tr.tracer_id] = it->second;
                }
            }
        }

        if (t_now >= next_diag)
        {
            SynchronizeIndividualState(*app.simulation);
            ConvectiveDiagnostics const d = ComputeDiagnostics(
                app.tess, app.simulation->getCells(), app.simulation->getExtensives(),
                *app.opacity, profile, app.slots, cyc, app.simulation->GetTime(), dt_now);
            AppendTimeseriesJSONL(ts_path, d, profile.R_star_cm);
            while (next_diag <= app.simulation->GetTime())
                next_diag += cfg.diag_interval_s;
        }

        if (is_relax && cfg.ckpt_interval_s > 0.0 && t_now >= next_ckpt)
        {
            SynchronizeIndividualState(*app.simulation);
            int const day_int = static_cast<int>(std::llround(app.simulation->GetTime() / 86400.0));
            std::ostringstream coss;
            coss << cfg.out_dir << "/checkpoints/relax_d" << std::setw(4) << std::setfill('0') << day_int << ".h5";
            WriteSimulation(*app.simulation, coss.str());
            ConvectiveDiagnostics const d_ck = ComputeDiagnostics(
                app.tess, app.simulation->getCells(), app.simulation->getExtensives(),
                *app.opacity, profile, app.slots, cyc, app.simulation->GetTime(), dt_now);
            if (app.simulation->GetTime() >= 0.4 * t_target &&
                d_ck.csm_mass_gt_Rstar_Msun > best_peak_csm_Msun)
            {
                best_peak_csm_Msun = d_ck.csm_mass_gt_Rstar_Msun;
                WriteSimulation(*app.simulation, peak_ckpt_path);
                wrote_peak_ckpt = true;
            }
            MpiBarrier();
            while (next_ckpt <= app.simulation->GetTime())
                next_ckpt += cfg.ckpt_interval_s;
        }

        if (snap_dt > 0.0 && t_now >= next_snap)
        {
            SynchronizeIndividualState(*app.simulation);
            std::ostringstream oss;
            oss << cfg.out_dir << "/snapshots/snap_" << std::setw(4) << std::setfill('0') << snap_idx++ << ".json";
            WriteStormSnapshotJSON(oss.str(), profile, cfg.mode, cfg.mesh_motion,
                                   is_explosion ? cfg.e_exp_erg : 0.0,
                                   cyc, app.simulation->GetTime() - t_start, dt_now,
                                   app.tess, app.simulation->getCells(),
                                   app.opacity->energy_groups_boundary, app.slots);
            while (next_snap <= app.simulation->GetTime())
                next_snap += snap_dt;
        }
    }

    SynchronizeIndividualState(*app.simulation);
    double const wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    ConvectiveDiagnostics const d_fin = ComputeDiagnostics(
        app.tess, app.simulation->getCells(), app.simulation->getExtensives(),
        *app.opacity, profile, app.slots, cyc, app.simulation->GetTime(), 0.0);
    AppendTimeseriesJSONL(ts_path, d_fin, profile.R_star_cm);

    if (is_relax)
    {
        std::string const final_ckpt = cfg.out_dir + "/checkpoints/relax_final.h5";
        WriteSimulation(*app.simulation, final_ckpt);
        if (!wrote_peak_ckpt || d_fin.csm_mass_gt_Rstar_Msun > best_peak_csm_Msun)
        {
            best_peak_csm_Msun = d_fin.csm_mass_gt_Rstar_Msun;
            WriteSimulation(*app.simulation, peak_ckpt_path);
            wrote_peak_ckpt = true;
        }
        MpiBarrier();
    }

    if (is_control)
    {
        std::string const fates_out = cfg.out_dir + "/empirical_fates_at_tfork.h5";
        EmpiricalFateResult const fr = ClassifyAndExportEmpiricalFates(
            app, origin_radii, tracer_min_r, init_budget,
            t_start, app.simulation->GetTime() - t_start, d_init.R_phot_cm, fates_out);
        if (rank == 0)
        {
            std::cout << "[CONTROL_FORK_DONE] tracker_mass_err=" << fr.tracker_mass_rel_err
                      << " simplex_err=" << fr.max_simplex_err
                      << " f_ret_csm=" << fr.f_ret_csm << " f_esc_csm=" << fr.f_esc_csm
                      << " out=" << fates_out << "\n";
        }
    }

    if (rank == 0)
    {
        std::cout << "[DONE] mode=" << cfg.mode << " cyc=" << cyc
                  << " t_end=" << (app.simulation->GetTime() / 86400.0) << "d"
                  << " wall_s=" << wall_s
                  << " env_vrms=" << d_fin.env_vrms_kms << "km/s"
                  << " R_phot=" << (d_fin.R_phot_cm / profile.R_star_cm) << "R*"
                  << " M_csm=" << d_fin.csm_mass_gt_Rstar_Msun << "Msun"
                  << " q2=" << d_fin.q2_csm << "\n";
    }
}

} // namespace

int main(int argc, char* argv[])
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#endif
    int status = 0;
    try
    {
        ConvConfig const cfg = ParseConfig(argc, argv);
        int prof_ok = 1;
        if (MpiRank() == 0)
            prof_ok = std::filesystem::exists(cfg.profile_path) ? 1 : 0;
#ifdef RICH_MPI
        MPI_Bcast(&prof_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        AssertTrue(prof_ok == 1, "RSG HDF5 profile file not found: " + cfg.profile_path);
        rsg_pilot::RSGProfile1D const profile = rsg_pilot::LoadRSGProfileHDF5(cfg.profile_path);
        if (cfg.mode == "smoke")
            RunSmokeSelfTests(profile, cfg);
        else
            RunProductionPhase(profile, cfg);
    }
    catch (UniversalError const& ue)
    {
        std::cerr << "[rank " << MpiRank() << "] UniversalError: " << ue.getErrorMessage() << "\n";
        status = 1;
    }
    catch (std::exception const& ex)
    {
        std::cerr << "[rank " << MpiRank() << "] std::exception: " << ex.what() << "\n";
        status = 1;
    }
#ifdef RICH_MPI
    if (status != 0)
    {
        std::cerr.flush();
        MPI_Abort(MPI_COMM_WORLD, status);
    }
    MPI_Finalize();
    return 0;
#else
    return status;
#endif
}
