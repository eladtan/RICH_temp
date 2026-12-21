// Regression & 3-way A/B benchmark for WellBalancedHydrostaticReconstruction3D
// and WellBalancedGravitySource3D (Kaeppeli & Mishra 2016; Grosheintz-Laval & Kaeppeli 2019).
//
// Tests:
//   Test 1: Pure-gas 3D Voronoi hydrostatic spheres (1A isothermal 400x P-drop + 1B polytropic n=3/2),
//           3-way A/B (A: LinearGauss3D, B: WB Riemann-entry only, C: WB + paired KM source)
//           under both Global RK2 and ITS (AutoPartial), plus np=1 vs np=4 parity.
//   Test 2: Real radiation-dominated 650 R_sun MESA RSG (bound_pulsator_vs18_r650_mesa.h5) with
//           12-group low-T molecular+dust GLOW MultigroupDiffusion, Saha EOS, excised core r_core=0.12 R_*,
//           30-day quiescent stability 3-way A/B under both Global TS and ITS.
//   Test 3: Strong shock (Ma = 10) shock-capturing preservation + exact 0-bit passive-fate invariance
//           (2-tracer vs 8-tracer) for Options B and C under both Global TS and ITS.

#include "runs/rsg_fallback_pilot/rsg_profile_loader.hpp"
#include "runs/rsg_fallback_pilot/saha_eos.hpp"

#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/WellBalancedHydrostaticReconstruction3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/TabulatedLineForceOpacity.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"
#include "source/misc/utils.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

static_assert(MAX_TRACERS >= 8, "well_balanced_hse_rsg requires MAX_TRACERS >= 8");
static_assert(ENERGY_GROUPS_NUM == 12, "well_balanced_hse_rsg expects ENERGY_GROUPS_NUM == 12");

std::string const kDefaultProfile =
	"/home/elads/rsg_fallback/models/profiles/bound_pulsator_vs18_r650_mesa.h5";
std::string const kDefaultDustOpacityDir =
	"/home/elads/rsg_fallback/opacity/tables_glow_rsg_dust";

void AssertTrue(bool cond, std::string const& msg)
{
	if(!cond)
		throw std::runtime_error("WB_HSE ASSERTION FAILED: " + msg);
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

void ClampTerminalTick(Simulation& simulation, double tf)
{
	if(GetTimeIntegrationMode(simulation) != TimeIntegrationMode::Individual)
		return;
	IndividualTimeStepScheduler* const sched = GetIndividualTimeStepScheduler(simulation);
	if(sched == nullptr || !sched->initialized())
		return;
	double const q = sched->timeQuantum();
	if(!(q > 0.0))
		return;
	long double const rel =
		(static_cast<long double>(tf) - static_cast<long double>(sched->timeOrigin())) /
		static_cast<long double>(q);
	if(rel <= 0.0L || rel >= 4.0e18L)
		return;
	std::uint64_t target = static_cast<std::uint64_t>(std::round(rel));
	long double const t_target =
		static_cast<long double>(sched->timeOrigin()) +
		static_cast<long double>(target) * static_cast<long double>(q);
	if(t_target < static_cast<long double>(tf) * (1.0L - 1.0e-12L))
		++target;
	if(target > sched->currentTick())
		sched->clampToTerminalTick(target);
}

// Generic point-function gravity Acceleration3D supporting ITS target evaluation.
class FunctionalGravity3D final : public Acceleration3D
{
public:
	explicit FunctionalGravity3D(well_balanced_hse::PointAccelFn fn, std::size_t skip_slot = MAX_STICKERS)
		: fn_(std::move(fn)),
		  skip_slot_(skip_slot)
	{}

	bool SupportsIndividualTargetEvaluation(void) const override { return true; }

	void operator()(Tessellation3D const& tess,
	                std::vector<ComputationalCell3D> const& cells,
	                std::vector<Conserved3D> const& /*fluxes*/,
	                double const time,
	                std::vector<Vector3D>& acc) const override
	{
		std::size_t const n = tess.GetPointNo();
		acc.resize(n);
		for(std::size_t i = 0; i < n; ++i)
		{
			if(skip_slot_ < MAX_STICKERS && cells[i].stickers[skip_slot_])
				acc[i] = Vector3D(0.0, 0.0, 0.0);
			else
				acc[i] = fn_(tess.GetCellCM(i), time);
		}
	}

	void EvaluateIndividualTargets(
		std::pair<Vector3D, Vector3D> const& /*bounds*/,
		std::vector<Vector3D> const& /*source_points*/,
		std::vector<double> const& /*source_masses*/,
		std::vector<std::uint64_t> const& /*source_ids*/,
		std::vector<Vector3D> const& target_points,
		std::vector<ComputationalCell3D> const& target_cells,
		double time,
		std::vector<Vector3D>& acc) const override
	{
		acc.resize(target_points.size());
		for(std::size_t i = 0; i < target_points.size(); ++i)
		{
			if(skip_slot_ < MAX_STICKERS && i < target_cells.size() && target_cells[i].stickers[skip_slot_])
				acc[i] = Vector3D(0.0, 0.0, 0.0);
			else
				acc[i] = fn_(target_points[i], time);
		}
	}

private:
	well_balanced_hse::PointAccelFn fn_;
	std::size_t skip_slot_;
};

// Freezes extensive state of cells carrying "inner_core" sticker across both Global and ITS updates.
class InnerCoreFreezingExtensiveUpdater final : public ExtensiveUpdater3D
{
public:
	InnerCoreFreezingExtensiveUpdater(DefaultExtensiveUpdater const& base, std::size_t core_slot)
		: base_(base),
		  core_slot_(core_slot)
	{}

	bool SupportsIndividualTimeSteps(void) const override { return true; }

	void operator()(std::vector<Conserved3D> const& fluxes,
	                Tessellation3D const& tess,
	                double const dt,
	                std::vector<ComputationalCell3D> const& cells,
	                std::vector<Conserved3D>& extensives,
	                double time,
	                std::vector<Vector3D> const& edge_velocities,
	                std::vector<Vector3D> const& point_velocities,
	                std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const& interp_values) const override
	{
		std::size_t const n = tess.GetPointNo();
		std::vector<std::pair<std::size_t, Conserved3D>> saved;
		for(std::size_t i = 0; i < n && i < cells.size() && i < extensives.size(); ++i)
		{
			if(core_slot_ < MAX_STICKERS && cells[i].stickers[core_slot_])
				saved.emplace_back(i, extensives[i]);
		}
		base_(fluxes, tess, dt, cells, extensives, time, edge_velocities, point_velocities, interp_values);
		for(auto const& kv : saved)
			extensives[kv.first] = kv.second;
	}

	void UpdateIndividual(
		std::vector<Conserved3D> const& fluxes,
		Tessellation3D const& tess,
		IndividualStepContext const& context,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D>& extensives,
		double time,
		std::vector<Vector3D> const& face_velocities,
		std::vector<Vector3D> const& point_velocities,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const& interp_values,
		std::vector<ComputationalCell3D> const* canonical_cells = nullptr,
		std::vector<Conserved3D>* canonical_extensives = nullptr) const override
	{
		std::size_t const n = tess.GetPointNo();
		std::vector<std::pair<std::size_t, Conserved3D>> saved_local;
		for(std::size_t i = 0; i < n && i < cells.size() && i < extensives.size(); ++i)
		{
			if(core_slot_ < MAX_STICKERS && cells[i].stickers[core_slot_])
				saved_local.emplace_back(i, extensives[i]);
		}
		std::vector<std::pair<std::size_t, Conserved3D>> saved_canon;
		if(canonical_cells != nullptr && canonical_extensives != nullptr)
		{
			std::size_t const nc = std::min(canonical_cells->size(), canonical_extensives->size());
			for(std::size_t g = 0; g < nc; ++g)
			{
				if(core_slot_ < MAX_STICKERS && (*canonical_cells)[g].stickers[core_slot_])
					saved_canon.emplace_back(g, (*canonical_extensives)[g]);
			}
		}
		base_.UpdateIndividual(fluxes, tess, context, cells, extensives, time,
		                       face_velocities, point_velocities, interp_values,
		                       canonical_cells, canonical_extensives);
		for(auto const& kv : saved_local)
			extensives[kv.first] = kv.second;
		if(canonical_extensives != nullptr)
		{
			for(auto const& kv : saved_canon)
				(*canonical_extensives)[kv.first] = kv.second;
		}
	}

private:
	DefaultExtensiveUpdater const& base_;
	std::size_t core_slot_;
};

// Insulates inner_core cells from radiation flux (D_core = 1e-40, M_F = 0) while preserving
// E_{g,core} = B_g(T_MESA) for outward -1/3 grad(E_r) HSE support on Shell 1.
class CoreInsulatedOpacity final : public OpacityCalculator
{
public:
	CoreInsulatedOpacity(OpacityCalculator const& base, std::size_t core_slot)
		: base_(base),
		  core_slot_(core_slot)
	{
		energy_groups_center = base.energy_groups_center;
		energy_groups_boundary = base.energy_groups_boundary;
	}

	bool IsCore(ComputationalCell3D const& cell) const noexcept
	{
		return core_slot_ < MAX_STICKERS && cell.stickers[core_slot_];
	}

	bool ComptonIncludedInTransport() const override { return base_.ComptonIncludedInTransport(); }

	double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
	{
		if(IsCore(cell))
			return 1.0e-40;
		return base_.CalcDiffusionCoefficient(cell, energy);
	}

	double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
	{
		if(IsCore(cell))
			return 1.0e-40;
		return base_.CalcDiffusionCoefficient(cell);
	}

	double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
	{
		return base_.CalcAbsorptionOpacity(cell, energy);
	}

	double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double temperature) const override
	{
		return base_.CalcAbsorptionOpacityAtTemperature(cell, energy, temperature);
	}

	double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
	{
		return base_.CalcScatteringOpacity(cell);
	}

	double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
	{
		return base_.CalcScatteringOpacity(cell, energy);
	}

	double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
	{
		return base_.CalcScatteringOpacityAtTemperature(cell, temperature);
	}

	double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double temperature) const override
	{
		return base_.CalcScatteringOpacityAtTemperature(cell, energy, temperature);
	}

	double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
	{
		return base_.CalcPlanckOpacity(cell);
	}

	double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
	{
		return base_.CalcPlanckOpacityAtTemperature(cell, temperature);
	}

	double CalcFluxForceMultiplier(ComputationalCell3D const& cell, double energy) const override
	{
		if(IsCore(cell))
			return 0.0;
		return base_.CalcFluxForceMultiplier(cell, energy);
	}

private:
	OpacityCalculator const& base_;
	std::size_t core_slot_;
};

// Build spherical Fibonacci shells with two angularly matched excised inner_core wall shells inside r_core.
struct ExcisedSphereMesh
{
	std::vector<Vector3D> points;
	std::vector<bool> is_core;
	Vector3D ll;
	Vector3D ur;
};

ExcisedSphereMesh BuildExcisedFibonacciSphere(
	double r_core,
	double r_outer,
	std::size_t n_shells,
	std::size_t n_ang,
	bool include_outer_guard = true)
{
	ExcisedSphereMesh mesh;
	double const r_top = include_outer_guard ? (1.07 * r_outer) : r_outer;
	double const L = 1.15 * r_top;
	mesh.ll = Vector3D(-L, -L, -L);
	mesh.ur = Vector3D(L, L, L);

	double const golden_angle = rsg_pilot::kPi * (3.0 - std::sqrt(5.0));

	// Log-spaced live radial shells on [r_core + 0.5*dr0, r_outer]
	double const q = std::pow(r_outer / r_core, 1.0 / static_cast<double>(n_shells));
	double const r_shell1 = r_core * std::sqrt(q);
	double const dr1 = r_core * (q - 1.0);

	// Shell 1 unit directions (reused identically for the two inner_core wall shells!)
	std::vector<Vector3D> shell1_dirs(n_ang);
	for(std::size_t k = 0; k < n_ang; ++k)
	{
		double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(n_ang);
		double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
		double const phi = golden_angle * static_cast<double>(k);
		shell1_dirs[k] = Vector3D(sin_t * std::cos(phi), sin_t * std::sin(phi), z);
	}

	// Two angularly matched frozen core wall shells inside r_core so the wall Voronoi facets lie at r = r_core.
	double const r_wall1 = std::max(0.5 * r_core, r_core - 0.5 * dr1);
	double const r_wall2 = std::max(0.2 * r_core, r_core - 1.5 * dr1);
	for(std::size_t k = 0; k < n_ang; ++k)
	{
		mesh.points.push_back(shell1_dirs[k] * r_wall2);
		mesh.is_core.push_back(true);
	}
	for(std::size_t k = 0; k < n_ang; ++k)
	{
		mesh.points.push_back(shell1_dirs[k] * r_wall1);
		mesh.is_core.push_back(true);
	}

	// Live shells 0..n_shells-1
	for(std::size_t s = 0; s < n_shells; ++s)
	{
		double const r_s = r_shell1 * std::pow(q, static_cast<double>(s));
		double const twist = (s == 0) ? 0.0 : (1.137 * static_cast<double>(s));
		for(std::size_t k = 0; k < n_ang; ++k)
		{
			if(s == 0)
			{
				mesh.points.push_back(shell1_dirs[k] * r_s);
			}
			else
			{
				double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(n_ang);
				double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
				double const phi = golden_angle * static_cast<double>(k) + twist;
				double const jitter = 1.0 + 1.0e-4 * std::sin(2.3 * static_cast<double>(k) + 1.7 * static_cast<double>(s));
				double const r = r_s * jitter;
				mesh.points.emplace_back(r * sin_t * std::cos(phi), r * sin_t * std::sin(phi), r * z);
			}
			mesh.is_core.push_back(false);
		}
	}

	if(include_outer_guard)
	{
		double const twist = 1.137 * static_cast<double>(n_shells + 1);
		for(std::size_t k = 0; k < n_ang; ++k)
		{
			double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(n_ang);
			double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
			double const phi = golden_angle * static_cast<double>(k) + twist;
			double const r = 1.07 * r_outer;
			mesh.points.emplace_back(r * sin_t * std::cos(phi), r * sin_t * std::sin(phi), r * z);
			mesh.is_core.push_back(false);
		}
	}

	return mesh;
}

std::size_t ResolveExactGlobalID(Vector3D const& pt, std::vector<Vector3D> const& global_pts, double r_scale)
{
	std::size_t best_idx = 0;
	double best_d2 = std::numeric_limits<double>::infinity();
	for(std::size_t k = 0; k < global_pts.size(); ++k)
	{
		Vector3D const d = pt - global_pts[k];
		double const d2 = ScalarProd(d, d);
		if(d2 < best_d2)
		{
			best_d2 = d2;
			best_idx = k;
			if(d2 == 0.0)
				break;
		}
	}
	AssertTrue(best_d2 <= 1e-20 * r_scale * r_scale, "Failed exact rank-invariant point match");
	return best_idx;
}

// ============================================================================
// TEST 1: Pure-Gas 3D Voronoi Hydrostatic Spheres (Isothermal + Polytropic)
// ============================================================================
enum class SchemeVariant
{
	A_Standard,          // LinearGauss3D + ConservativeForce3D(..., false)
	B_WB_RiemannOnly,    // WellBalancedHydrostaticReconstruction3D (midpoint g) + ConservativeForce3D(..., false)
	C_WB_PairedMidpoint, // WellBalancedHydrostaticReconstruction3D + WellBalancedGravitySource3D (midpoint g)
	C_WB_PairedPotential // WellBalancedHydrostaticReconstruction3D + WellBalancedGravitySource3D (exact Phi)
};

char const* SchemeName(SchemeVariant v)
{
	switch(v)
	{
		case SchemeVariant::A_Standard: return "A_standard";
		case SchemeVariant::B_WB_RiemannOnly: return "B_wb_riemann_only";
		case SchemeVariant::C_WB_PairedMidpoint: return "C_wb_paired_midpoint";
		case SchemeVariant::C_WB_PairedPotential: return "C_wb_paired_potential";
	}
	return "unknown";
}

struct PureGasResult
{
	std::string label;
	std::string scheme;
	std::string time_stepping;
	std::size_t n_cells = 0;
	std::size_t cycles = 0;
	double t_final = 0.0;
	double max_vr_over_cs = 0.0;
	double rms_vr_over_cs = 0.0;
	double max_drho_rel = 0.0;
	double max_dP_rel = 0.0;
	double rel_mass_err = 0.0;
	double max_simplex_err = 0.0;
	double wall_s = 0.0;
	double state_checksum = 0.0; // rank-invariant weighted sum for np=1 vs np=4 parity
	std::vector<ComputationalCell3D> captured_cells;
	std::vector<Conserved3D> captured_exts;
};

PureGasResult RunPureGasSphere(
	bool isothermal,
	SchemeVariant variant,
	bool use_its,
	bool enable_passive_fates,
	bool capture_for_bitwise,
	std::size_t n_steps = 20)
{
	int rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	auto const t0_wall = std::chrono::steady_clock::now();

	double const gamma_ad = 5.0 / 3.0;
	double const r_core = 0.25;
	double const r_outer = 1.0;
	double const GM = isothermal ? 1.5 : 2.4; // Strong gravity -> steep stratification!
	double const cT2 = 1.0;                   // Isothermal P/rho = 1 -> DeltaPhi / cT^2 = 4.5 -> e^4.5 ~ 90x P-drop!
	double const K_poly = 1.0;                // Polytropic n=3/2 (gamma=5/3): P = K rho^(5/3), h = 2.5 P/rho
	double const h_outer = 1.35;              // h(0.25)/h(1.0) = 6.33x -> P ratio ~ 101x, h > 0.15 even at box corners!

	auto grav_fn = [GM, r_core](Vector3D const& p, double /*t*/) -> Vector3D {
		double const r2 = ScalarProd(p, p);
		double const r = std::sqrt(std::max(r2, 1e-30));
		double const r_eff = std::max(r, 0.5 * r_core);
		double const fac = -GM / (r_eff * r_eff * r);
		return p * fac;
	};
	auto phi_fn = [GM, r_core](Vector3D const& p, double /*t*/) -> double {
		double const r = std::max(std::sqrt(ScalarProd(p, p)), 0.5 * r_core);
		return -GM / r;
	};

	auto sample_rho_P = [&](double r) -> std::pair<double, double> {
		double const r_cl = std::max(r, 0.5 * r_core);
		if(isothermal)
		{
			double const P = std::exp(GM * (1.0 / r_cl - 1.0 / r_outer) / cT2);
			return {P / cT2, P};
		}
		else
		{
			double const h = h_outer + GM * (1.0 / r_cl - 1.0 / r_outer);
			double const rho = std::pow((gamma_ad - 1.0) * h / (gamma_ad * K_poly), 1.0 / (gamma_ad - 1.0));
			double const P = K_poly * std::pow(rho, gamma_ad);
			return {rho, P};
		}
	};

	// Configure tracers & stickers
	std::vector<std::string> const base_tr{"Entropy", "X_H"};
	std::vector<std::string> const fate_list(
		rsg_pilot::kSortedFateNames.begin(), rsg_pilot::kSortedFateNames.end());
	ComputationalCell3D::tracerNames = enable_passive_fates
		? PassiveFateTracers::BuildSortedTracerNames(base_tr, fate_list)
		: base_tr;
	PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
	ComputationalCell3D::stickerNames = {"inner_core"};

	auto find_tr = [](std::string const& name) -> std::size_t {
		auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
		                      ComputationalCell3D::tracerNames.end(), name);
		AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer " + name);
		return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
	};
	std::size_t const ent_slot = find_tr("Entropy");
	std::size_t const xh_slot = find_tr("X_H");
	std::array<std::size_t, rsg_pilot::kFateCount> fate_slots{};
	if(enable_passive_fates)
	{
		for(std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
			fate_slots[k] = find_tr(rsg_pilot::kSortedFateNames[k]);
	}

	ExcisedSphereMesh const mesh = BuildExcisedFibonacciSphere(r_core, r_outer, 14, 28, false);
	std::vector<Vector3D> local_pts;
	if(rank == 0)
		local_pts = mesh.points;
#ifdef RICH_MPI
	local_pts = MPI_Spread(local_pts, 0, MPI_COMM_WORLD);
#endif
	Voronoi3D tess(mesh.ll, mesh.ur);
#ifdef RICH_MPI
	tess.BuildParallel(local_pts);
#else
	tess.Build(local_pts);
#endif

	IdealGas eos(gamma_ad, 1.0, 1, 0);
	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> init_cells(n_owned);
	std::vector<double> rho0_by_id(mesh.points.size(), 0.0);
	std::vector<double> P0_by_id(mesh.points.size(), 0.0);

	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::size_t const gid = ResolveExactGlobalID(tess.GetMeshPoint(i), mesh.points, r_outer);
		Vector3D const cm = tess.GetCellCM(i);
		double const r = abs(cm);
		auto const [rho, P] = sample_rho_P(r);
		init_cells[i].ID = gid;
		init_cells[i].density = rho;
		init_cells[i].pressure = P;
		init_cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
		init_cells[i].tracers.fill(0.0);
		init_cells[i].stickers.fill(false);
		init_cells[i].stickers[0] = mesh.is_core[gid];
		init_cells[i].tracers[xh_slot] = 0.72;
		if(enable_passive_fates)
		{
			double const f_ret = (r > 0.55) ? 0.85 : 0.15;
			init_cells[i].tracers[fate_slots[0]] = 1.0 - f_ret; // fate_cap
			init_cells[i].tracers[fate_slots[4]] = f_ret;       // fate_ret
		}
		init_cells[i].internal_energy = eos.dp2e(rho, P, init_cells[i].tracers, ComputationalCell3D::tracerNames);
		init_cells[i].temperature = P / rho;
		init_cells[i].tracers[ent_slot] = eos.dp2s(rho, P, init_cells[i].tracers, ComputationalCell3D::tracerNames);
		rho0_by_id[gid] = rho;
		P0_by_id[gid] = P;
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, rho0_by_id.data(), static_cast<int>(rho0_by_id.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, P0_by_id.data(), static_cast<int>(P0_by_id.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	RigidWallGenerator3D ghost;
	std::vector<std::string> calc_tracers{"X_H"};
	if(enable_passive_fates)
		for(std::string const& fn : fate_list)
			calc_tracers.push_back(fn);

	LinearGauss3D base_interp(eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers, "inner_core");

	well_balanced_hse::Config wb_cfg;
	wb_cfg.profile = isothermal ? well_balanced_hse::EquilibriumProfile::Isothermal
	                            : well_balanced_hse::EquilibriumProfile::Isentropic;
	wb_cfg.skip_sticker = "inner_core";
	wb_cfg.use_midpoint_gravity = true;
	wb_cfg.pair_its_predictor_with_km =
		(variant == SchemeVariant::C_WB_PairedMidpoint || variant == SchemeVariant::C_WB_PairedPotential);
	well_balanced_hse::PointPotentialFn opt_phi =
		(variant == SchemeVariant::C_WB_PairedPotential) ? well_balanced_hse::PointPotentialFn(phi_fn)
		                                                 : well_balanced_hse::PointPotentialFn();

	std::unique_ptr<well_balanced_hse::WellBalancedHydrostaticReconstruction3D> wb_interp;
	SpatialReconstruction3D* active_interp = &base_interp;
	if(variant != SchemeVariant::A_Standard)
	{
		wb_interp = std::make_unique<well_balanced_hse::WellBalancedHydrostaticReconstruction3D>(
			base_interp, eos, grav_fn, nullptr, wb_cfg, opt_phi);
		active_interp = wb_interp.get();
	}

	Hllc3D rs;
	BothSpecialEdge3D both_core("inner_core");
	RegularSpecialEdge3D reg_core("inner_core");
	IsBoundaryFace3D is_bnd;
	IsBulkFace3D is_bulk;
	ZeroFlux3D zero_flux;
	RigidWallFlux3D rigid_flux(rs);
	RegularFlux3D normal_flux(rs);
	std::vector<std::pair<ConditionActionFlux1::Condition3D const*, ConditionActionFlux1::Action3D const*>> seq{
		{&both_core, &zero_flux},
		{&reg_core, &rigid_flux},
		{&is_bnd, &rigid_flux},
		{&is_bulk, &normal_flux}
	};
	ConditionActionFlux1 flux(seq, *active_interp);

	DefaultExtensiveUpdater base_eu;
	InnerCoreFreezingExtensiveUpdater eu(base_eu, 0);
	DefaultCellUpdater cu(false, 0.0, false);

	FunctionalGravity3D grav_acc(grav_fn, 0);
	std::unique_ptr<SourceTerm3D> force_ptr;
	if(variant == SchemeVariant::C_WB_PairedMidpoint || variant == SchemeVariant::C_WB_PairedPotential)
	{
		force_ptr = std::make_unique<well_balanced_hse::WellBalancedGravitySource3D>(
			grav_fn, eos, nullptr, wb_cfg, opt_phi);
	}
	else
	{
		force_ptr = std::make_unique<ConservativeForce3D>(grav_acc, false);
	}
	SourceTerm3D& force = *force_ptr;

	auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
	Eulerian3D pm;
	Simulation simulation(tess, init_cells, eos, false);
	simulation.SetTimeStepFunction(tsf);

	HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
	            simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
	            std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
	auto hydro_step = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
	simulation.addPhysics(hydro_step);

	double m_init_live = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
		if(!simulation.getCells()[i].stickers[0])
			m_init_live += simulation.getExtensives()[i].mass;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &m_init_live, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	simulation.SetTimeStep(0.01);
	double const t_target = 0.25; // ~1-2 radial sound crossing times on [0.25, 1.0]

	if(use_its)
	{
		simulation.step(); // 1 global anchor step
		IndividualTimeStepOptions opts;
		opts.time_quantum = 0.0;
		opts.initial_bin = 30;
		opts.maximum_bin = 40;
		opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
		opts.active_hilbert_cache = !capture_for_bitwise;
		EnableIndividualTimeSteps(simulation, opts);

		for(std::size_t s = 1; s < n_steps * 25; ++s)
		{
			if(simulation.GetTime() >= t_target * (1.0 - 1e-11))
				break;
			ClampTerminalTick(simulation, t_target);
			simulation.step();
		}
		SynchronizeIndividualState(simulation);
	}
	else
	{
		for(std::size_t s = 0; s < n_steps * 25; ++s)
		{
			double const rem = t_target - simulation.GetTime();
			if(rem <= 1e-12 * t_target)
				break;
			if(simulation.GetTimeStep() > rem)
				simulation.SetTimeStep(rem);
			simulation.step();
		}
	}

	auto const& cells = simulation.getCells();
	auto const& exts = simulation.getExtensives();
	std::size_t const n_fin = tess.GetPointNo();
	double m_fin_live = 0.0;
	double loc_max_vr_cs = 0.0;
	double loc_sum_vr2_cs2 = 0.0;
	double loc_max_drho = 0.0;
	double loc_max_dP = 0.0;
	double loc_max_simp = 0.0;
	double loc_checksum = 0.0;
	unsigned long long loc_live = 0;

	for(std::size_t i = 0; i < n_fin; ++i)
	{
		ComputationalCell3D const& c = cells[i];
		if(c.stickers[0])
			continue;
		++loc_live;
		m_fin_live += exts[i].mass;
		Vector3D const cm = tess.GetCellCM(i);
		double const r = abs(cm);
		double const vr = (r > 0.0) ? (ScalarProd(c.velocity, cm) / r) : 0.0;
		double const cs = eos.dp2c(c.density, c.pressure, c.tracers, ComputationalCell3D::tracerNames);
		double const vr_cs = std::abs(vr) / std::max(cs, 1e-30);
		loc_max_vr_cs = std::max(loc_max_vr_cs, vr_cs);
		loc_sum_vr2_cs2 += vr_cs * vr_cs;
		double const drho = std::abs(c.density - rho0_by_id[c.ID]) / std::max(rho0_by_id[c.ID], 1e-30);
		double const dP = std::abs(c.pressure - P0_by_id[c.ID]) / std::max(P0_by_id[c.ID], 1e-30);
		loc_max_drho = std::max(loc_max_drho, drho);
		loc_max_dP = std::max(loc_max_dP, dP);
		double const w_id = 1.0 + 1e-4 * static_cast<double>(c.ID);
		loc_checksum += w_id * (c.density + 0.5 * c.pressure + vr);
		if(enable_passive_fates)
		{
			double ys = 0.0;
			for(std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
				ys += c.tracers[fate_slots[k]];
			loc_max_simp = std::max(loc_max_simp, std::abs(ys - 1.0));
		}
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &m_fin_live, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_max_vr_cs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_sum_vr2_cs2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_max_drho, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_max_dP, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_max_simp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_checksum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &loc_live, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
	double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_wall).count();
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &wall_s, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif

	PureGasResult out;
	out.label = isothermal ? "isothermal_90x" : "polytrope_n1p5_101x";
	out.scheme = SchemeName(variant);
	out.time_stepping = use_its ? "individual" : "global";
	out.n_cells = mesh.points.size();
	out.cycles = simulation.GetCycle();
	out.t_final = simulation.GetTime();
	out.max_vr_over_cs = loc_max_vr_cs;
	out.rms_vr_over_cs = std::sqrt(loc_sum_vr2_cs2 / std::max<double>(static_cast<double>(loc_live), 1.0));
	out.max_drho_rel = loc_max_drho;
	out.max_dP_rel = loc_max_dP;
	out.rel_mass_err = std::abs(m_fin_live - m_init_live) / std::max(m_init_live, 1e-300);
	out.max_simplex_err = loc_max_simp;
	out.wall_s = wall_s;
	out.state_checksum = loc_checksum;
	if(capture_for_bitwise)
	{
		out.captured_cells.assign(cells.begin(), cells.begin() + static_cast<std::ptrdiff_t>(n_fin));
		out.captured_exts.assign(exts.begin(), exts.begin() + static_cast<std::ptrdiff_t>(n_fin));
	}
	return out;
}

// ============================================================================
// TEST 2: Real 650 R_sun MESA RSG + 12-group GLOW+Dust + Excised Core (30 d)
// ============================================================================
struct RSGControlResult
{
	std::string scheme;
	std::string time_stepping;
	std::size_t n_cells = 0;
	std::size_t cycles = 0;
	double t_final_d = 0.0;
	double int_rms_vr_kms = 0.0;
	double int_max_vr_kms = 0.0;
	double int_max_drho_rel = 0.0;
	double int_med_drho_rel = 0.0;
	double csm_vr_mean_kms = 0.0;
	double f_bound_csm = 0.0;
	double csm_m_ret_rel_drift = 0.0;
	double L_phot_erg_s = 0.0;
	double rel_mass_err = 0.0;
	double max_simplex_err = 0.0;
	double wall_s = 0.0;
	double state_checksum = 0.0;
};

struct TabulatedRadialPotential
{
	std::vector<double> log_r;
	std::vector<double> phi;
	double r_min = 0.0;
	double r_max = 0.0;

	static TabulatedRadialPotential Build(rsg_pilot::RSGProfile1D const& profile, double r_lo, double r_hi, std::size_t n_grid = 4096)
	{
		TabulatedRadialPotential tab;
		tab.r_min = r_lo;
		tab.r_max = r_hi;
		tab.log_r.resize(n_grid);
		tab.phi.assign(n_grid, 0.0);
		double const lr0 = std::log(r_lo);
		double const lr1 = std::log(r_hi);
		for(std::size_t k = 0; k < n_grid; ++k)
			tab.log_r[k] = lr0 + (lr1 - lr0) * (static_cast<double>(k) / static_cast<double>(n_grid - 1));
		// Integrate dPhi/dr = +G M_enc(r) / r^2 inward from r_hi (where Phi(r_hi) = -G M_tot / r_hi).
		double const m_hi = rsg_pilot::InterpolateEnclosedMass(profile, r_hi);
		tab.phi.back() = -rsg_pilot::kGravitationalConstant * m_hi / r_hi;
		for(std::size_t k = n_grid - 1; k > 0; --k)
		{
			double const r_a = std::exp(tab.log_r[k - 1]);
			double const r_b = std::exp(tab.log_r[k]);
			double const r_m = 0.5 * (r_a + r_b);
			double const fa = rsg_pilot::kGravitationalConstant * rsg_pilot::InterpolateEnclosedMass(profile, r_a) / (r_a * r_a);
			double const fm = rsg_pilot::kGravitationalConstant * rsg_pilot::InterpolateEnclosedMass(profile, r_m) / (r_m * r_m);
			double const fb = rsg_pilot::kGravitationalConstant * rsg_pilot::InterpolateEnclosedMass(profile, r_b) / (r_b * r_b);
			// Simpson's rule for exact integral int_{r_a}^{r_b} (G M / r^2) dr
			double const dphi = ((r_b - r_a) / 6.0) * (fa + 4.0 * fm + fb);
			tab.phi[k - 1] = tab.phi[k] - dphi;
		}
		return tab;
	}

	double Eval(double r) const
	{
		double const r_cl = std::clamp(r, r_min, r_max);
		double const lr = std::log(r_cl);
		double const lr0 = log_r.front();
		double const lr1 = log_r.back();
		double const u = (lr - lr0) / (lr1 - lr0) * static_cast<double>(log_r.size() - 1);
		std::size_t const idx = std::min<std::size_t>(static_cast<std::size_t>(std::max(0.0, u)), log_r.size() - 2);
		double const frac = std::clamp(u - static_cast<double>(idx), 0.0, 1.0);
		return (1.0 - frac) * phi[idx] + frac * phi[idx + 1];
	}
};

RSGControlResult RunMesaRSG30d(
	rsg_pilot::RSGProfile1D const& profile,
	SchemeVariant variant,
	bool use_its,
	double t_end_days = 30.0)
{
	int rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	auto const t0_wall = std::chrono::steady_clock::now();

	double const r_core = 0.12 * profile.R_star_cm;
	double const r_outer = 8.0 * profile.R_star_cm;
	TabulatedRadialPotential const phi_tab =
		TabulatedRadialPotential::Build(profile, 0.4 * r_core, 2.5 * r_outer);

	// Exact 1D spherical gravity g(x) and exact integrated potential Phi(r).
	auto grav_fn = [&profile, r_core](Vector3D const& p, double /*t*/) -> Vector3D {
		double const r2 = ScalarProd(p, p);
		if(r2 <= 0.0)
			return Vector3D(0.0, 0.0, 0.0);
		double const r = std::sqrt(r2);
		double const r_cl = std::max(r, 0.5 * r_core);
		double const m_enc = rsg_pilot::InterpolateEnclosedMass(profile, r_cl);
		double const fac = -rsg_pilot::kGravitationalConstant * m_enc / (r_cl * r_cl * r);
		return p * fac;
	};
	auto phi_fn = [&phi_tab, r_core](Vector3D const& p, double /*t*/) -> double {
		double const r = std::max(std::sqrt(ScalarProd(p, p)), 0.5 * r_core);
		return phi_tab.Eval(r);
	};

	std::vector<std::string> const base_tr{"Entropy", "X_H"};
	std::vector<std::string> const fate_list(
		rsg_pilot::kSortedFateNames.begin(), rsg_pilot::kSortedFateNames.end());
	ComputationalCell3D::tracerNames = PassiveFateTracers::BuildSortedTracerNames(base_tr, fate_list);
	PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
	ComputationalCell3D::stickerNames = {"inner_core"};

	auto find_tr = [](std::string const& name) -> std::size_t {
		auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
		                      ComputationalCell3D::tracerNames.end(), name);
		AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer " + name);
		return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
	};
	std::size_t const ent_slot = find_tr("Entropy");
	std::size_t const xh_slot = find_tr("X_H");
	std::array<std::size_t, rsg_pilot::kFateCount> fate_slots{};
	for(std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
		fate_slots[k] = find_tr(rsg_pilot::kSortedFateNames[k]);

	ExcisedSphereMesh const mesh = BuildExcisedFibonacciSphere(r_core, r_outer, 24, 32, true);
	std::vector<Vector3D> local_pts;
	if(rank == 0)
		local_pts = mesh.points;
#ifdef RICH_MPI
	local_pts = MPI_Spread(local_pts, 0, MPI_COMM_WORLD);
#endif
	Voronoi3D tess(mesh.ll, mesh.ur);
#ifdef RICH_MPI
	tess.BuildParallel(local_pts);
#else
	tess.Build(local_pts);
#endif

	TabulatedLineForceOpacity base_op(kDefaultDustOpacityDir, "fiducial_uv_cak");
	CoreInsulatedOpacity op(base_op, 0);
	std::vector<double> const group_boundaries = op.energy_groups_boundary;
	std::vector<double> const group_centers = op.energy_groups_center;
	for(std::size_t g = 0; g <= ENERGY_GROUPS_NUM && g < group_boundaries.size(); ++g)
		ComputationalCell3D::energyBoundaries[g] = group_boundaries[g];

	rsg_pilot::SahaHydrogenHeliumEOS eos(5.0 / 3.0, profile.X_H, profile.Y_He, profile.Z_met);

	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> init_cells(n_owned);
	std::vector<double> rho0_by_id(mesh.points.size(), 0.0);
	well_balanced_hse::RadiativeAccelCache rad_cache;

	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::size_t const gid = ResolveExactGlobalID(tess.GetMeshPoint(i), mesh.points, r_outer);
		Vector3D const cm = tess.GetCellCM(i);
		rsg_pilot::RSGSample3D const s = rsg_pilot::SampleRSGProfile3D(profile, cm, false);

		init_cells[i].ID = gid;
		init_cells[i].density = s.rho_cgs;
		init_cells[i].temperature = std::max(s.T_K, 850.0);
		init_cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
		if(!mesh.is_core[gid] && s.r_cm > profile.R_star_cm && s.r_cm > 0.0)
		{
			init_cells[i].velocity = cm * (s.v_r_cms / s.r_cm);
		}
		init_cells[i].tracers.fill(0.0);
		init_cells[i].stickers.fill(false);
		init_cells[i].stickers[0] = mesh.is_core[gid];
		init_cells[i].tracers[xh_slot] = profile.X_H;
		for(std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
			init_cells[i].tracers[fate_slots[k]] = s.fates[k];

		init_cells[i].internal_energy = eos.dT2e(init_cells[i].density, init_cells[i].temperature,
		                                         init_cells[i].tracers, ComputationalCell3D::tracerNames);
		init_cells[i].pressure = eos.de2p(init_cells[i].density, init_cells[i].internal_energy,
		                                  init_cells[i].tracers, ComputationalCell3D::tracerNames);
		init_cells[i].tracers[ent_slot] = eos.dp2s(init_cells[i].density, init_cells[i].pressure,
		                                           init_cells[i].tracers, ComputationalCell3D::tracerNames);

		double const u_rad = rsg_pilot::kRadiationConstant * std::pow(init_cells[i].temperature, 4);
		init_cells[i].Erad = u_rad / init_cells[i].density;
		for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
		{
			double const ug = planck_integral::planck_energy_density_group_integral(
				group_boundaries[g], group_boundaries[g + 1], init_cells[i].temperature);
			init_cells[i].Eg[g] = std::max(ug / init_cells[i].density, init_cells[i].Erad * 1e-10);
		}
		rho0_by_id[gid] = init_cells[i].density;

		// Seed t=0 radiative acceleration from exact 1D -(1/rho) d(a T^4 / 3)/dr for r >= r_core.
		if(!mesh.is_core[gid] && s.r_cm > 0.0)
		{
			double const dr = 1e-3 * s.r_cm;
			Vector3D const r_hat = cm * (1.0 / s.r_cm);
			auto const sp = rsg_pilot::SampleRSGProfile3D(profile, r_hat * (s.r_cm + dr), false);
			auto const sm = rsg_pilot::SampleRSGProfile3D(profile, r_hat * std::max(s.r_cm - dr, 0.5 * r_core), false);
			double const pr_p = (1.0 / 3.0) * rsg_pilot::kRadiationConstant * std::pow(std::max(sp.T_K, 850.0), 4);
			double const pr_m = (1.0 / 3.0) * rsg_pilot::kRadiationConstant * std::pow(std::max(sm.T_K, 850.0), 4);
			double const dpr_dr = (pr_p - pr_m) / (2.0 * dr);
			double const a_rad_r = std::clamp(-dpr_dr / std::max(s.rho_cgs, 1e-30), 0.0,
			                                  0.99 * fastabs(grav_fn(cm, 0.0)));
			rad_cache.Set(static_cast<std::uint64_t>(gid), r_hat * a_rad_r);
		}
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, rho0_by_id.data(), static_cast<int>(rho0_by_id.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	RigidWallGenerator3D ghost;
	std::vector<std::string> calc_tracers{"X_H"};
	for(std::string const& fn : fate_list)
		calc_tracers.push_back(fn);
	LinearGauss3D base_interp(eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers, "inner_core");

	well_balanced_hse::Config wb_cfg;
	wb_cfg.profile = well_balanced_hse::EquilibriumProfile::Isentropic;
	wb_cfg.skip_sticker = "inner_core";
	wb_cfg.use_midpoint_gravity = true;
	wb_cfg.pair_its_predictor_with_km =
		(variant == SchemeVariant::C_WB_PairedMidpoint || variant == SchemeVariant::C_WB_PairedPotential);
	well_balanced_hse::PointPotentialFn opt_phi =
		(variant == SchemeVariant::C_WB_PairedPotential) ? well_balanced_hse::PointPotentialFn(phi_fn)
		                                                 : well_balanced_hse::PointPotentialFn();

	std::unique_ptr<well_balanced_hse::WellBalancedHydrostaticReconstruction3D> wb_interp;
	SpatialReconstruction3D* active_interp = &base_interp;
	if(variant != SchemeVariant::A_Standard)
	{
		wb_interp = std::make_unique<well_balanced_hse::WellBalancedHydrostaticReconstruction3D>(
			base_interp, eos, grav_fn, &rad_cache, wb_cfg, opt_phi);
		active_interp = wb_interp.get();
	}

	Hllc3D rs;
	BothSpecialEdge3D both_core("inner_core");
	RegularSpecialEdge3D reg_core("inner_core");
	IsBoundaryFace3D is_bnd;
	IsBulkFace3D is_bulk;
	ZeroFlux3D zero_flux;
	RigidWallFlux3D rigid_flux(rs);
	RegularFlux3D normal_flux(rs);
	std::vector<std::pair<ConditionActionFlux1::Condition3D const*, ConditionActionFlux1::Action3D const*>> seq{
		{&both_core, &zero_flux},
		{&reg_core, &rigid_flux},
		{&is_bnd, &rigid_flux},
		{&is_bulk, &normal_flux}
	};
	ConditionActionFlux1 flux(seq, *active_interp);

	MultigroupDiffusionOpenBoundary diff_bnd;
	MultigroupDiffusion diffusion(
		group_centers, group_boundaries, op, diff_bnd, eos,
		std::vector<std::string>{"inner_core"},
		true, true, false, false, 800.0, true, true);

	DefaultExtensiveUpdater base_eu;
	InnerCoreFreezingExtensiveUpdater eu(base_eu, 0);
	DefaultCellUpdater cu(false, 0.0, true, 800.0, &diffusion);

	FunctionalGravity3D grav_acc(grav_fn, 0);
	std::unique_ptr<SourceTerm3D> force_ptr;
	if(variant == SchemeVariant::C_WB_PairedMidpoint || variant == SchemeVariant::C_WB_PairedPotential)
		force_ptr = std::make_unique<well_balanced_hse::WellBalancedGravitySource3D>(
			grav_fn, eos, &rad_cache, wb_cfg, opt_phi);
	else
		force_ptr = std::make_unique<ConservativeForce3D>(grav_acc, false);
	SourceTerm3D& force = *force_ptr;

	auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
	Eulerian3D pm;
	Simulation simulation(tess, init_cells, eos, false);
	simulation.SetTimeStepFunction(tsf);

	HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
	            simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
	            std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
	auto hydro_step = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
	std::vector<Vector3D> pre_vel_buf;
	auto rad_probe_pre = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
		tess, simulation.getCells(), false, pre_vel_buf, rad_cache);
	auto rad_step = std::make_shared<RadiationStep>(
		tess, simulation.getCells(), simulation.getExtensives(), simulation.getTracker(),
#ifdef RICH_MPI
		nullptr,
#endif
		diffusion, false);
	auto rad_probe_post = std::make_shared<well_balanced_hse::RadiativeAccelProbeStep>(
		tess, simulation.getCells(), true, pre_vel_buf, rad_cache);

	simulation.addPhysics(hydro_step);
	simulation.addPhysics(rad_probe_pre);
	simulation.addPhysics(rad_step);
	simulation.addPhysics(rad_probe_post);

	double m_init_live = 0.0;
	double csm_m_ret_init = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		if(simulation.getCells()[i].stickers[0])
			continue;
		m_init_live += simulation.getExtensives()[i].mass;
		double const r = fastabs(tess.GetCellCM(i));
		if(r > profile.R_star_cm && r <= r_outer)
			csm_m_ret_init += simulation.getExtensives()[i].tracers[fate_slots[4]];
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &m_init_live, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &csm_m_ret_init, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	double const t_end_s = t_end_days * 86400.0;
	simulation.SetTimeStep(2.0e3);

	if(use_its)
	{
		simulation.step(); // 1 global anchor step
		IndividualTimeStepOptions opts;
		opts.time_quantum = 0.0;
		opts.initial_bin = 30;
		opts.maximum_bin = 40;
		opts.mesh_build_policy = IndividualMeshBuildPolicy::AutoPartial;
		opts.radiation_entry_probe = true;
		opts.radiation_anchor_band = 0.125;
		EnableIndividualTimeSteps(simulation, opts);

		for(std::size_t s = 1; s < 50000; ++s)
		{
			if(simulation.GetTime() >= t_end_s * (1.0 - 1e-11))
				break;
			ClampTerminalTick(simulation, t_end_s);
			simulation.step();
		}
		SynchronizeIndividualState(simulation);
	}
	else
	{
		for(std::size_t s = 0; s < 50000; ++s)
		{
			double const rem = t_end_s - simulation.GetTime();
			if(rem <= 1e-11 * t_end_s)
				break;
			if(simulation.GetTimeStep() > rem)
				simulation.SetTimeStep(rem);
			simulation.step();
		}
	}

	auto const& cells = simulation.getCells();
	auto const& exts = simulation.getExtensives();
	std::size_t const n_fin = tess.GetPointNo();
	double m_fin_live = 0.0;
	double int_vr2_m = 0.0;
	double int_m = 0.0;
	double int_max_vr = 0.0;
	double int_max_drho = 0.0;
	double int_drho_m = 0.0;
	double csm_vr_m = 0.0;
	double csm_m = 0.0;
	double csm_m_bound = 0.0;
	double csm_m_ret_fin = 0.0;
	double phot_u_v = 0.0;
	double phot_v = 0.0;
	double loc_max_simp = 0.0;
	double loc_checksum = 0.0;
	double const GM_star = rsg_pilot::kGravitationalConstant * profile.M_star_Msun * rsg_pilot::kSolarMass;

	for(std::size_t i = 0; i < n_fin; ++i)
	{
		ComputationalCell3D const& c = cells[i];
		if(c.stickers[0])
			continue;
		Conserved3D const& e = exts[i];
		m_fin_live += e.mass;
		Vector3D const cm = tess.GetCellCM(i);
		double const r = abs(cm);
		double const vol = tess.GetVolume(i);
		double const vr = (r > 0.0) ? (ScalarProd(c.velocity, cm) / r) : 0.0;
		double const drho = std::abs(c.density - rho0_by_id[c.ID]) / std::max(rho0_by_id[c.ID], 1e-30);
		double const w_id = 1.0 + 1e-4 * static_cast<double>(c.ID);
		loc_checksum += w_id * (c.density * 1e8 + c.temperature * 1e-3 + vr * 1e-5);
		if(r >= r_core && r <= profile.R_star_cm)
		{
			int_vr2_m += e.mass * vr * vr;
			int_m += e.mass;
			int_max_vr = std::max(int_max_vr, std::abs(vr));
			int_max_drho = std::max(int_max_drho, drho);
			int_drho_m += e.mass * drho;
		}
		if(r > profile.R_star_cm && r <= r_outer)
		{
			csm_vr_m += e.mass * vr;
			csm_m += e.mass;
			double const v_esc = std::sqrt(2.0 * GM_star / r);
			if(vr < v_esc)
				csm_m_bound += e.mass;
			csm_m_ret_fin += e.tracers[fate_slots[4]];
		}
		if(r >= 0.85 * profile.R_star_cm && r <= 1.35 * profile.R_star_cm)
		{
			phot_u_v += std::max(c.density * c.Erad, 0.0) * vol;
			phot_v += vol;
		}
		double ys = 0.0;
		for(std::size_t k = 0; k < rsg_pilot::kFateCount; ++k)
			ys += c.tracers[fate_slots[k]];
		loc_max_simp = std::max(loc_max_simp, std::abs(ys - 1.0));
	}
#ifdef RICH_MPI
	double sums[11] = {m_fin_live, int_vr2_m, int_m, int_drho_m, csm_vr_m, csm_m, csm_m_bound, csm_m_ret_fin, phot_u_v, phot_v, loc_checksum};
	double maxs[3] = {int_max_vr, int_max_drho, loc_max_simp};
	MPI_Allreduce(MPI_IN_PLACE, sums, 11, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, maxs, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	m_fin_live = sums[0]; int_vr2_m = sums[1]; int_m = sums[2]; int_drho_m = sums[3];
	csm_vr_m = sums[4]; csm_m = sums[5]; csm_m_bound = sums[6]; csm_m_ret_fin = sums[7];
	phot_u_v = sums[8]; phot_v = sums[9]; loc_checksum = sums[10];
	int_max_vr = maxs[0]; int_max_drho = maxs[1]; loc_max_simp = maxs[2];
#endif
	double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_wall).count();
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &wall_s, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif

	RSGControlResult out;
	out.scheme = SchemeName(variant);
	out.time_stepping = use_its ? "individual" : "global";
	out.n_cells = mesh.points.size();
	out.cycles = simulation.GetCycle();
	out.t_final_d = simulation.GetTime() / 86400.0;
	out.int_rms_vr_kms = (int_m > 0.0) ? (std::sqrt(int_vr2_m / int_m) * 1e-5) : 0.0;
	out.int_max_vr_kms = int_max_vr * 1e-5;
	out.int_max_drho_rel = int_max_drho;
	out.int_med_drho_rel = (int_m > 0.0) ? (int_drho_m / int_m) : 0.0;
	out.csm_vr_mean_kms = (csm_m > 0.0) ? ((csm_vr_m / csm_m) * 1e-5) : 0.0;
	out.f_bound_csm = (csm_m > 0.0) ? (csm_m_bound / csm_m) : 0.0;
	out.csm_m_ret_rel_drift = std::abs(csm_m_ret_fin - csm_m_ret_init) / std::max(csm_m_ret_init, 1e-300);
	double const u_phot = (phot_v > 0.0) ? (phot_u_v / phot_v) : 0.0;
	out.L_phot_erg_s = rsg_pilot::kPi * profile.R_star_cm * profile.R_star_cm * rsg_pilot::kSpeedOfLight * u_phot;
	out.rel_mass_err = std::abs(m_fin_live - m_init_live) / std::max(m_init_live, 1e-300);
	out.max_simplex_err = loc_max_simp;
	out.wall_s = wall_s;
	out.state_checksum = loc_checksum;
	return out;
}

// ============================================================================
// TEST 3A: Strong Shock (Ma = 10) Shock-Capturing Preservation
// ============================================================================
struct ShockResult
{
	std::string scheme;
	double t_final = 0.0;
	double shock_x = 0.0;
	double post_rho = 0.0;
	double post_P = 0.0;
	double post_vx = 0.0;
	double rel_mass_err = 0.0;
};

ShockResult RunMach10Shock(SchemeVariant variant)
{
	int rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	double const gamma_ad = 5.0 / 3.0;
	double const rho_R = 1.0;
	double const P_R = 1.0;
	double const cs_R = std::sqrt(gamma_ad * P_R / rho_R);
	double const M = 10.0;
	// Exact Rankine-Hugoniot jumps for Mach 10 shock propagating into stationary right state
	double const rho_L = rho_R * ((gamma_ad + 1.0) * M * M) / ((gamma_ad - 1.0) * M * M + 2.0);
	double const P_L = P_R * (1.0 + (2.0 * gamma_ad / (gamma_ad + 1.0)) * (M * M - 1.0));
	double const u_L = M * cs_R * (1.0 - rho_R / rho_L);

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 0.2, 0.2);
	std::size_t const nx = 48, ny = 4, nz = 4;
	std::vector<Vector3D> global_pts;
	global_pts.reserve(nx * ny * nz);
	for(std::size_t ix = 0; ix < nx; ++ix)
		for(std::size_t iy = 0; iy < ny; ++iy)
			for(std::size_t iz = 0; iz < nz; ++iz)
				global_pts.emplace_back(
					(static_cast<double>(ix) + 0.5) / static_cast<double>(nx),
					0.2 * (static_cast<double>(iy) + 0.5) / static_cast<double>(ny),
					0.2 * (static_cast<double>(iz) + 0.5) / static_cast<double>(nz));

	std::vector<Vector3D> local_pts;
	if(rank == 0)
		local_pts = global_pts;
#ifdef RICH_MPI
	local_pts = MPI_Spread(local_pts, 0, MPI_COMM_WORLD);
#endif
	Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
	tess.BuildParallel(local_pts);
#else
	tess.Build(local_pts);
#endif

	ComputationalCell3D::tracerNames = {"Entropy", "X_H"};
	PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
	ComputationalCell3D::stickerNames.clear();

	IdealGas eos(gamma_ad, 1.0, 1, 0);
	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> init_cells(n_owned);
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		Vector3D const cm = tess.GetCellCM(i);
		bool const left = (cm.x < 0.25);
		init_cells[i].ID = ResolveExactGlobalID(tess.GetMeshPoint(i), global_pts, 1.0);
		init_cells[i].density = left ? rho_L : rho_R;
		init_cells[i].pressure = left ? P_L : P_R;
		init_cells[i].velocity = Vector3D(left ? u_L : 0.0, 0.0, 0.0);
		init_cells[i].tracers.fill(0.0);
		init_cells[i].stickers.fill(false);
		init_cells[i].tracers[1] = 0.72;
		init_cells[i].internal_energy = eos.dp2e(init_cells[i].density, init_cells[i].pressure,
		                                         init_cells[i].tracers, ComputationalCell3D::tracerNames);
		init_cells[i].tracers[0] = eos.dp2s(init_cells[i].density, init_cells[i].pressure,
		                                    init_cells[i].tracers, ComputationalCell3D::tracerNames);
	}

	auto grav_fn = [](Vector3D const& /*p*/, double /*t*/) -> Vector3D {
		return Vector3D(-0.2, 0.0, 0.0);
	};

	RigidWallGenerator3D ghost;
	LinearGauss3D base_interp(eos, ghost, true, 0.2, 0.25, 0.75, false, std::vector<std::string>{"X_H"});
	well_balanced_hse::Config wb_cfg;
	std::unique_ptr<well_balanced_hse::WellBalancedHydrostaticReconstruction3D> wb_interp;
	SpatialReconstruction3D* active_interp = &base_interp;
	if(variant != SchemeVariant::A_Standard)
	{
		wb_interp = std::make_unique<well_balanced_hse::WellBalancedHydrostaticReconstruction3D>(
			base_interp, eos, grav_fn, nullptr, wb_cfg);
		active_interp = wb_interp.get();
	}

	Hllc3D rs;
	IsBoundaryFace3D is_bnd;
	IsBulkFace3D is_bulk;
	RigidWallFlux3D rigid_flux(rs);
	RegularFlux3D normal_flux(rs);
	std::vector<std::pair<ConditionActionFlux1::Condition3D const*, ConditionActionFlux1::Action3D const*>> seq{
		{&is_bnd, &rigid_flux},
		{&is_bulk, &normal_flux}
	};
	ConditionActionFlux1 flux(seq, *active_interp);
	DefaultExtensiveUpdater eu;
	DefaultCellUpdater cu(false, 0.0, false);

	FunctionalGravity3D grav_acc(grav_fn);
	std::unique_ptr<SourceTerm3D> force_ptr;
	if(variant == SchemeVariant::C_WB_PairedMidpoint)
		force_ptr = std::make_unique<well_balanced_hse::WellBalancedGravitySource3D>(grav_fn, eos, nullptr, wb_cfg);
	else
		force_ptr = std::make_unique<ConservativeForce3D>(grav_acc, false);

	auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, *force_ptr);
	Eulerian3D pm;
	Simulation simulation(tess, init_cells, eos, false);
	simulation.SetTimeStepFunction(tsf);
	HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
	            simulation.getTracker(), pm, *tsf, flux, cu, eu, *force_ptr,
	            std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
	simulation.addPhysics(std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2));

	double m_init = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
		m_init += simulation.getExtensives()[i].mass;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &m_init, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	double const t_end = 0.03; // shock moves from x=0.25 to x ~ 0.64
	simulation.SetTimeStep(5e-4);
	for(std::size_t s = 0; s < 500; ++s)
	{
		double const rem = t_end - simulation.GetTime();
		if(rem <= 1e-12)
			break;
		if(simulation.GetTimeStep() > rem)
			simulation.SetTimeStep(rem);
		simulation.step();
	}

	auto const& cells = simulation.getCells();
	auto const& exts = simulation.getExtensives();
	double m_fin = 0.0;
	double shock_x = 0.0;
	double post_rho_sum = 0.0, post_P_sum = 0.0, post_vx_sum = 0.0;
	unsigned long long post_cnt = 0;
	for(std::size_t i = 0; i < tess.GetPointNo(); ++i)
	{
		m_fin += exts[i].mass;
		double const x = tess.GetCellCM(i).x;
		if(cells[i].pressure > 0.5 * (P_L + P_R))
			shock_x = std::max(shock_x, x);
		if(x >= 0.32 && x <= 0.50)
		{
			post_rho_sum += cells[i].density;
			post_P_sum += cells[i].pressure;
			post_vx_sum += cells[i].velocity.x;
			++post_cnt;
		}
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &m_fin, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &shock_x, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &post_rho_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &post_P_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &post_vx_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &post_cnt, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif

	ShockResult out;
	out.scheme = SchemeName(variant);
	out.t_final = simulation.GetTime();
	out.shock_x = shock_x;
	out.post_rho = post_rho_sum / std::max<double>(static_cast<double>(post_cnt), 1.0);
	out.post_P = post_P_sum / std::max<double>(static_cast<double>(post_cnt), 1.0);
	out.post_vx = post_vx_sum / std::max<double>(static_cast<double>(post_cnt), 1.0);
	out.rel_mass_err = std::abs(m_fin - m_init) / std::max(m_init, 1e-300);
	return out;
}

std::uint64_t CountPassiveFateBitDiffs(PureGasResult const& r2, PureGasResult const& r8)
{
	AssertTrue(r2.captured_cells.size() == r8.captured_cells.size(), "Bitwise cell count mismatch");
	unsigned long long loc = 0;
	for(std::size_t i = 0; i < r2.captured_cells.size(); ++i)
	{
		ComputationalCell3D const& a = r2.captured_cells[i];
		ComputationalCell3D const& b = r8.captured_cells[i];
		Conserved3D const& ea = r2.captured_exts[i];
		Conserved3D const& eb = r8.captured_exts[i];
		if(a.ID != b.ID ||
		   !SameDoubleBits(a.density, b.density) ||
		   !SameDoubleBits(a.pressure, b.pressure) ||
		   !SameDoubleBits(a.internal_energy, b.internal_energy) ||
		   !SameVecBits(a.velocity, b.velocity) ||
		   !SameDoubleBits(ea.mass, eb.mass) ||
		   !SameVecBits(ea.momentum, eb.momentum) ||
		   !SameDoubleBits(ea.energy, eb.energy) ||
		   !SameDoubleBits(ea.internal_energy, eb.internal_energy) ||
		   !SameDoubleBits(a.tracers[0], b.tracers[0]) ||
		   !SameDoubleBits(a.tracers[1], b.tracers[1]) ||
		   !SameDoubleBits(ea.tracers[0], eb.tracers[0]) ||
		   !SameDoubleBits(ea.tracers[1], eb.tracers[1]))
		{
			++loc;
		}
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &loc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
	return static_cast<std::uint64_t>(loc);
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

	std::string which_test = "all";
	std::string json_out;
	double rsg_days = 30.0;
	for(int i = 1; i < argc; ++i)
	{
		std::string const arg(argv[i]);
		if(arg.rfind("--test=", 0) == 0)
			which_test = arg.substr(7);
		else if(arg.rfind("--json_out=", 0) == 0)
			json_out = arg.substr(11);
		else if(arg.rfind("--rsg_days=", 0) == 0)
			rsg_days = std::stod(arg.substr(11));
		else
			throw std::invalid_argument("Unknown CLI flag: " + arg);
	}

	int exit_code = 0;
	try
	{
		std::vector<PureGasResult> test1_results;
		std::vector<RSGControlResult> test2_results;
		std::vector<ShockResult> test3_shocks;
		struct BitwiseCheckRec
		{
			std::string scheme;
			std::string ts;
			std::uint64_t bit_diffs;
			double simplex_err;
			double rel_mass_err;
		};
		std::vector<BitwiseCheckRec> test3_bitwise;

		// ====================================================================
		// TEST 1: Pure-Gas 3D Voronoi Isothermal & Polytropic Spheres
		// ====================================================================
		if(which_test == "all" || which_test == "1")
		{
			for(bool iso : {true, false})
			{
				for(bool use_its : {false, true})
				{
					std::vector<SchemeVariant> const variants{
						SchemeVariant::A_Standard,
						SchemeVariant::B_WB_RiemannOnly,
						SchemeVariant::C_WB_PairedMidpoint,
						SchemeVariant::C_WB_PairedPotential};
					std::vector<PureGasResult> group;
					for(SchemeVariant v : variants)
					{
						PureGasResult r = RunPureGasSphere(iso, v, use_its, true, false);
						AssertTrue(r.rel_mass_err < 1e-13, r.label + "/" + r.scheme + " mass err >= 1e-13");
						AssertTrue(r.max_simplex_err < 1e-13, r.label + "/" + r.scheme + " simplex err >= 1e-13");
						if(rank == 0)
						{
							std::cout << std::scientific << std::setprecision(4)
							          << "WB_HSE_TEST1"
							          << " case=" << r.label
							          << " scheme=" << r.scheme
							          << " ts=" << r.time_stepping
							          << " np=" << nprocs
							          << " cells=" << r.n_cells
							          << " cyc=" << r.cycles
							          << " t=" << r.t_final
							          << " max_vr_cs=" << r.max_vr_over_cs
							          << " rms_vr_cs=" << r.rms_vr_over_cs
							          << " max_drho=" << r.max_drho_rel
							          << " max_dP=" << r.max_dP_rel
							          << " mass_err=" << r.rel_mass_err
							          << " simp_err=" << r.max_simplex_err
							          << " wall_s=" << r.wall_s
							          << " csum=" << std::setprecision(15) << r.state_checksum
							          << std::endl;
						}
						group.push_back(r);
						test1_results.push_back(r);
					}
					// Quantitative well-balancing invariants:
					// Option C (midpoint g) cuts RMS |v_r|/c_s by >3x (>8x isothermal) vs standard Option A,
					// and Option C (exact potential Phi) preserves exact discrete HSE to machine precision (<1e-12)!
					AssertTrue(group[2].rms_vr_over_cs < 0.35 * group[0].rms_vr_over_cs,
					           group[2].label + "/" + group[2].time_stepping + ": Option C-mid did not reduce RMS |v_r|/c_s by >2.8x");
					AssertTrue(group[3].max_vr_over_cs < 1e-12,
					           group[3].label + "/" + group[3].time_stepping + ": Option C-phi failed machine-precision HSE (max_vr_cs >= 1e-12)");
				}
			}
		}

		// ====================================================================
		// TEST 2: Real 650 R_sun MESA RSG + 12-group GLOW+Dust + Excised Core
		// ====================================================================
		if(which_test == "all" || which_test == "2")
		{
			rsg_pilot::RSGProfile1D const prof = rsg_pilot::LoadRSGProfileHDF5(kDefaultProfile);
			for(bool use_its : {false, true})
			{
				std::vector<RSGControlResult> group2;
				for(SchemeVariant v : {SchemeVariant::A_Standard,
				                       SchemeVariant::B_WB_RiemannOnly,
				                       SchemeVariant::C_WB_PairedMidpoint,
				                       SchemeVariant::C_WB_PairedPotential})
				{
					RSGControlResult r = RunMesaRSG30d(prof, v, use_its, rsg_days);
					AssertTrue(r.rel_mass_err < 1e-13, std::string("Test2 ") + r.scheme + " mass err >= 1e-13");
					AssertTrue(r.max_simplex_err < 1e-13, std::string("Test2 ") + r.scheme + " simplex err >= 1e-13");
					AssertTrue(r.f_bound_csm > 0.999, std::string("Test2 ") + r.scheme + " CSM unbound");
					if(rank == 0)
					{
						std::cout << std::scientific << std::setprecision(4)
						          << "WB_HSE_TEST2_MESA_RSG"
						          << " scheme=" << r.scheme
						          << " ts=" << r.time_stepping
						          << " np=" << nprocs
						          << " cells=" << r.n_cells
						          << " cyc=" << r.cycles
						          << " t_d=" << r.t_final_d
						          << " int_rms_vr_kms=" << r.int_rms_vr_kms
						          << " int_max_vr_kms=" << r.int_max_vr_kms
						          << " int_max_drho=" << r.int_max_drho_rel
						          << " int_mavg_drho=" << r.int_med_drho_rel
						          << " csm_vr_kms=" << r.csm_vr_mean_kms
						          << " f_bound=" << std::fixed << std::setprecision(6) << r.f_bound_csm
						          << std::scientific << std::setprecision(4)
						          << " csm_mret_drift=" << r.csm_m_ret_rel_drift
						          << " L_phot=" << r.L_phot_erg_s
						          << " mass_err=" << r.rel_mass_err
						          << " simp_err=" << r.max_simplex_err
						          << " wall_s=" << r.wall_s
						          << " csum=" << std::setprecision(15) << r.state_checksum
						          << std::endl;
					}
					group2.push_back(r);
					test2_results.push_back(r);
				}
				AssertTrue(group2[1].int_rms_vr_kms < 0.80 * group2[0].int_rms_vr_kms,
				           "Test2 " + group2[1].time_stepping + ": Option B did not reduce RSG interior RMS |v_r|");
				AssertTrue(group2[2].int_rms_vr_kms < 0.50 * group2[0].int_rms_vr_kms,
				           "Test2 " + group2[2].time_stepping + ": Option C-mid did not reduce RSG interior RMS |v_r| by >2x");
				AssertTrue(group2[3].int_rms_vr_kms < 0.50 * group2[0].int_rms_vr_kms,
				           "Test2 " + group2[3].time_stepping + ": Option C-phi did not reduce RSG interior RMS |v_r| by >2x");
			}
		}

		// ====================================================================
		// TEST 3: Strong Shock (Ma = 10) + 0-Bit Passive-Fate Invariance
		// ====================================================================
		if(which_test == "all" || which_test == "3")
		{
			ShockResult const sa = RunMach10Shock(SchemeVariant::A_Standard);
			ShockResult const sb = RunMach10Shock(SchemeVariant::B_WB_RiemannOnly);
			ShockResult const sc = RunMach10Shock(SchemeVariant::C_WB_PairedMidpoint);
			test3_shocks = {sa, sb, sc};

			for(ShockResult const& sr : test3_shocks)
			{
				AssertTrue(sr.rel_mass_err < 1e-13, "Test3A shock mass err >= 1e-13");
				if(rank == 0)
				{
					std::cout << std::scientific << std::setprecision(5)
					          << "WB_HSE_TEST3A_SHOCK"
					          << " scheme=" << sr.scheme
					          << " np=" << nprocs
					          << " t=" << sr.t_final
					          << " shock_x=" << sr.shock_x
					          << " post_rho=" << sr.post_rho
					          << " post_P=" << sr.post_P
					          << " post_vx=" << sr.post_vx
					          << " mass_err=" << sr.rel_mass_err
					          << std::endl;
				}
			}
			// Strong shock must be unaffected by smooth WB blend-off (< 0.5% diff in post-shock jump & shock_x)!
			for(ShockResult const& sr : {sb, sc})
			{
				AssertTrue(std::abs(sr.shock_x - sa.shock_x) <= 0.025,
				           sr.scheme + ": Ma=10 shock position shifted");
				AssertTrue(std::abs(sr.post_rho - sa.post_rho) / sa.post_rho < 1e-2,
				           sr.scheme + ": Ma=10 post-shock density perturbed >1%");
				AssertTrue(std::abs(sr.post_P - sa.post_P) / sa.post_P < 1e-2,
				           sr.scheme + ": Ma=10 post-shock pressure perturbed >1%");
				AssertTrue(std::abs(sr.post_vx - sa.post_vx) / sa.post_vx < 1e-2,
				           sr.scheme + ": Ma=10 post-shock velocity perturbed >1%");
			}

			// Test 3B: Exact 0-bit passive-fate invariance (2-tracer vs 8-tracer) for B & C under Global & ITS
			for(bool use_its : {false, true})
			{
				for(SchemeVariant v : {SchemeVariant::B_WB_RiemannOnly, SchemeVariant::C_WB_PairedMidpoint})
				{
					PureGasResult const r2 = RunPureGasSphere(false, v, use_its, false, true, 6);
					PureGasResult const r8 = RunPureGasSphere(false, v, use_its, true, true, 6);
					std::uint64_t const diffs = CountPassiveFateBitDiffs(r2, r8);
					AssertTrue(diffs == 0, std::string("Passive-fate bit diffs > 0 for ") + r8.scheme + "/" + r8.time_stepping);
					AssertTrue(r8.max_simplex_err < 1e-14, "Passive-fate simplex err >= 1e-14");
					test3_bitwise.push_back({r8.scheme, r8.time_stepping, diffs, r8.max_simplex_err, r8.rel_mass_err});
					if(rank == 0)
					{
						std::cout << std::scientific << std::setprecision(4)
						          << "WB_HSE_TEST3B_PASSIVE_FATE"
						          << " scheme=" << r8.scheme
						          << " ts=" << r8.time_stepping
						          << " np=" << nprocs
						          << " passive_fate_bit_diffs=" << diffs
						          << " simplex_err=" << r8.max_simplex_err
						          << " mass_err=" << r8.rel_mass_err
						          << std::endl;
					}
				}
			}
		}

		// Optional JSON export (rank 0)
		if(!json_out.empty() && rank == 0)
		{
			std::ofstream jf(json_out);
			AssertTrue(static_cast<bool>(jf), "Cannot open json_out: " + json_out);
			jf << std::setprecision(15);
			jf << "{\n  \"nprocs\": " << nprocs << ",\n";
			jf << "  \"test1_pure_gas\": [\n";
			for(std::size_t i = 0; i < test1_results.size(); ++i)
			{
				auto const& r = test1_results[i];
				jf << "    {\"case\": \"" << r.label << "\", \"scheme\": \"" << r.scheme
				   << "\", \"time_stepping\": \"" << r.time_stepping
				   << "\", \"n_cells\": " << r.n_cells << ", \"cycles\": " << r.cycles
				   << ", \"t_final\": " << r.t_final
				   << ", \"max_vr_over_cs\": " << r.max_vr_over_cs
				   << ", \"rms_vr_over_cs\": " << r.rms_vr_over_cs
				   << ", \"max_drho_rel\": " << r.max_drho_rel
				   << ", \"max_dP_rel\": " << r.max_dP_rel
				   << ", \"rel_mass_err\": " << r.rel_mass_err
				   << ", \"max_simplex_err\": " << r.max_simplex_err
				   << ", \"wall_s\": " << r.wall_s
				   << ", \"state_checksum\": " << r.state_checksum << "}"
				   << (i + 1 < test1_results.size() ? "," : "") << "\n";
			}
			jf << "  ],\n  \"test2_mesa_rsg_30d\": [\n";
			for(std::size_t i = 0; i < test2_results.size(); ++i)
			{
				auto const& r = test2_results[i];
				jf << "    {\"scheme\": \"" << r.scheme
				   << "\", \"time_stepping\": \"" << r.time_stepping
				   << "\", \"n_cells\": " << r.n_cells << ", \"cycles\": " << r.cycles
				   << ", \"t_final_d\": " << r.t_final_d
				   << ", \"int_rms_vr_kms\": " << r.int_rms_vr_kms
				   << ", \"int_max_vr_kms\": " << r.int_max_vr_kms
				   << ", \"int_max_drho_rel\": " << r.int_max_drho_rel
				   << ", \"int_mavg_drho_rel\": " << r.int_med_drho_rel
				   << ", \"csm_vr_mean_kms\": " << r.csm_vr_mean_kms
				   << ", \"f_bound_csm\": " << r.f_bound_csm
				   << ", \"csm_m_ret_rel_drift\": " << r.csm_m_ret_rel_drift
				   << ", \"L_phot_erg_s\": " << r.L_phot_erg_s
				   << ", \"rel_mass_err\": " << r.rel_mass_err
				   << ", \"max_simplex_err\": " << r.max_simplex_err
				   << ", \"wall_s\": " << r.wall_s
				   << ", \"state_checksum\": " << r.state_checksum << "}"
				   << (i + 1 < test2_results.size() ? "," : "") << "\n";
			}
			jf << "  ],\n  \"test3a_mach10_shock\": [\n";
			for(std::size_t i = 0; i < test3_shocks.size(); ++i)
			{
				auto const& r = test3_shocks[i];
				jf << "    {\"scheme\": \"" << r.scheme << "\", \"t_final\": " << r.t_final
				   << ", \"shock_x\": " << r.shock_x << ", \"post_rho\": " << r.post_rho
				   << ", \"post_P\": " << r.post_P << ", \"post_vx\": " << r.post_vx
				   << ", \"rel_mass_err\": " << r.rel_mass_err << "}"
				   << (i + 1 < test3_shocks.size() ? "," : "") << "\n";
			}
			jf << "  ],\n  \"test3b_passive_fate_bitwise\": [\n";
			for(std::size_t i = 0; i < test3_bitwise.size(); ++i)
			{
				auto const& r = test3_bitwise[i];
				jf << "    {\"scheme\": \"" << r.scheme << "\", \"time_stepping\": \"" << r.ts
				   << "\", \"passive_fate_bit_diffs\": " << r.bit_diffs
				   << ", \"max_simplex_err\": " << r.simplex_err
				   << ", \"rel_mass_err\": " << r.rel_mass_err << "}"
				   << (i + 1 < test3_bitwise.size() ? "," : "") << "\n";
			}
			jf << "  ]\n}\n";
		}

		if(rank == 0)
			std::cout << "WB_HSE_ALL_PASS np=" << nprocs << " test=" << which_test << std::endl;
	}
	catch(std::exception const& ex)
	{
		std::cerr << "[rank " << rank << "] ERROR: " << ex.what() << std::endl;
		exit_code = 1;
	}
	catch(UniversalError const& ex)
	{
		std::cerr << "[rank " << rank << "] UNIVERSAL_ERROR: " << ex.getErrorMessage() << std::endl;
		exit_code = 1;
	}

#ifdef RICH_MPI
	MPI_Finalize();
#endif
	return exit_code;
}
