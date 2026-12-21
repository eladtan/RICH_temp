/*! \file WellBalancedHydrostaticReconstruction3D.hpp
 *  \brief Positivity-preserving well-balanced hydrostatic Riemann-entry reconstruction
 *         (Kaeppeli & Mishra 2016; Grosheintz-Laval & Kaeppeli 2019; Zingale et al. 2002)
 *         and optional paired Kaeppeli-Mishra face-integral momentum source for RICH 3D Voronoi FVM.
 *
 *  Design goals:
 *  - Clean SpatialReconstruction3D wrapper around LinearGauss3D supporting both Global (RK2)
 *    and Individual Time-Stepping (InterpolateIndividual + MUSCL-Hancock GetSlopesForTimePrediction).
 *  - Because it wraps SpatialReconstruction3D (not inheriting from LinearGauss3D), ConditionActionFlux1
 *    cleanly routes face states through the exact HLLC Riemann solver without bypassing well-balancing.
 *  - Positivity-preserving exponential hydrostatic extrapolation using effective gas-pressure gravity
 *    g_eff = g + a_rad (with optional scalar potential Phi(x) or 2nd-order midpoint gravity),
 *    direct least-squares reconstruction + Barth-Jespersen limiting of ONLY the dynamic pressure
 *    perturbation delta P, and smooth C^1 shock blend-off to exact 0-bit raw LinearGauss3D in shocks.
 *  - Strictly preserves PassiveFateTracers (never mutates tracer slots -> 0-bit passive-fate invariance)
 *    and MPI rank invariance (ghost-synced POD cell data via Serializer dump/load).
 */

#ifndef WELL_BALANCED_HYDROSTATIC_RECONSTRUCTION_3D_HPP
#define WELL_BALANCED_HYDROSTATIC_RECONSTRUCTION_3D_HPP 1

#include "LinearGauss3D.hpp"
#include "SourceTerm3D.hpp"
#include "ConservativeForce3D.hpp"
#include "simulation/steps/PhysicsStep.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "misc/utils.hpp"
#include "VOLT/Host.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "mpi/mpi_commands.hpp"
#include <mpi_utils/serialize/Serializer.hpp>
#endif

namespace well_balanced_hse
{

using PointAccelFn = std::function<Vector3D(Vector3D const&, double)>;
using PointPotentialFn = std::function<double(Vector3D const&, double)>;

enum class EquilibriumProfile
{
	Isothermal, //!< P_eq(x_f) = P_i * exp(eta), exact for T = const
	Isentropic  //!< P_eq(x_f) = P_i * (1 + ((gamma-1)/gamma)*eta)^(gamma/(gamma-1)) with C^1 exp tail, exact for s = const
};

struct Config
{
	EquilibriumProfile profile = EquilibriumProfile::Isentropic; //!< Local hydrostatic stratification law
	double eta_clamp = 5.0;          //!< Clamp exponent |rho g_eff . dx / P| <= eta_clamp
	double mach_lo = 0.25;           //!< Smooth shock blend-off start in cell Mach number
	double mach_hi = 0.50;           //!< Smooth shock blend-off end in cell Mach number
	double vjump_lo = 0.25;          //!< Smooth shock blend-off start in |dv| / c_s across neighbors
	double vjump_hi = 0.50;          //!< Smooth shock blend-off end in |dv| / c_s across neighbors
	double ppert_lo = 0.50;          //!< Smooth shock blend-off start in |P_j - P_eq| / max(P_j, P_eq)
	double ppert_hi = 0.80;          //!< Smooth shock blend-off end in |P_j - P_eq| / max(P_j, P_eq)
	double p_floor_frac = 0.10;      //!< Positivity safety floor relative to P_eq
	bool use_midpoint_gravity = true;//!< 2nd-order midpoint gravity 0.5*(g(x_i)+g(x_target)) when Phi is unset
	bool enable_perturbation_gradient = true; //!< Reconstruct Barth-Jespersen limited grad(delta P)
	bool pair_its_predictor_with_km = false;  //!< Match ITS PredictPrimitives grad(P) to paired KM source accel
	std::string skip_sticker;        //!< Optional frozen wall sticker (e.g. "inner_core")
};

//! \brief Stable-ID keyed cache of per-cell radiative acceleration a_rad = dv_rad / dt from PostCG.
class RadiativeAccelCache
{
public:
	void Clear() { accel_by_id_.clear(); }

	void Set(std::uint64_t cell_id, Vector3D const& a_rad)
	{
		if(std::isfinite(a_rad.x) && std::isfinite(a_rad.y) && std::isfinite(a_rad.z))
			accel_by_id_[cell_id] = a_rad;
	}

	Vector3D Lookup(std::uint64_t cell_id) const
	{
		auto const it = accel_by_id_.find(cell_id);
		if(it == accel_by_id_.end())
			return Vector3D(0.0, 0.0, 0.0);
		return it->second;
	}

	bool Empty() const { return accel_by_id_.empty(); }

private:
	std::unordered_map<std::uint64_t, Vector3D> accel_by_id_;
};

//! \brief Zero-mutation pre/post PhysicsStep bracket around RadiationStep to populate RadiativeAccelCache.
//!        Supports both Global TS and Individual Time-Stepping cleanly with zero MPI collectives.
class RadiativeAccelProbeStep final : public PhysicsStep
{
public:
	RadiativeAccelProbeStep(Tessellation3D const& tess,
	                        std::vector<ComputationalCell3D> const& cells,
	                        bool is_post,
	                        std::vector<Vector3D>& pre_vel_buf,
	                        RadiativeAccelCache& cache)
		: tess_(tess),
		  cells_(cells),
		  is_post_(is_post),
		  pre_vel_(pre_vel_buf),
		  cache_(cache)
	{}

	bool supportsIndividualTimeSteps(void) const override { return true; }

	void suggestIndividualTimeSteps(IndividualStepContext const& /*context*/,
	                                std::vector<double>& /*timeStepLimits*/) const override
	{}

	void step(double dt) override
	{
		std::size_t const n = tess_.GetPointNo();
		if(!is_post_)
		{
			pre_vel_.resize(n);
			for(std::size_t i = 0; i < n; ++i)
				pre_vel_[i] = cells_[i].velocity;
			return;
		}
		if(!(dt > 0.0) || !std::isfinite(dt))
			return;
		double const inv_dt = 1.0 / dt;
		for(std::size_t i = 0; i < n && i < pre_vel_.size(); ++i)
		{
			Vector3D const dv = cells_[i].velocity - pre_vel_[i];
			cache_.Set(static_cast<std::uint64_t>(cells_[i].ID), dv * inv_dt);
		}
	}

	void stepIndividual(IndividualStepContext const& context) override
	{
		std::size_t const n_canon = cells_.size();
		if(!is_post_)
		{
			if(pre_vel_.size() < n_canon)
				pre_vel_.resize(n_canon);
			for(std::size_t const idx : context.active_indices)
			{
				if(idx < n_canon)
					pre_vel_[idx] = cells_[idx].velocity;
			}
			return;
		}
		for(std::size_t const idx : context.active_indices)
		{
			if(idx >= n_canon || idx >= pre_vel_.size())
				continue;
			double const dt_i = context.cellTimeStep(idx);
			if(!(dt_i > 0.0) || !std::isfinite(dt_i))
				continue;
			Vector3D const dv = cells_[idx].velocity - pre_vel_[idx];
			cache_.Set(static_cast<std::uint64_t>(cells_[idx].ID), dv * (1.0 / dt_i));
		}
	}

	double suggestTimeStep(void) const override { return std::numeric_limits<double>::max(); }
	std::string getName(void) const override { return is_post_ ? "wb_rad_accel_post" : "wb_rad_accel_pre"; }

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
	bool is_post_;
	std::vector<Vector3D>& pre_vel_;
	RadiativeAccelCache& cache_;
};

namespace detail
{

inline double SmoothBlendOff(double x, double x_lo, double x_hi) noexcept
{
	if(x <= x_lo)
		return 1.0;
	if(x >= x_hi || !(x_hi > x_lo))
		return 0.0;
	double const t = (x - x_lo) / (x_hi - x_lo);
	return 1.0 - t * t * (3.0 - 2.0 * t);
}

inline std::size_t FindStickerSlot(std::string const& sticker_name)
{
	if(sticker_name.empty())
		return MAX_STICKERS;
	auto const it = binary_find(ComputationalCell3D::stickerNames.begin(),
	                            ComputationalCell3D::stickerNames.end(),
	                            sticker_name);
	if(it == ComputationalCell3D::stickerNames.end())
		return MAX_STICKERS;
	return static_cast<std::size_t>(it - ComputationalCell3D::stickerNames.begin());
}

inline bool HasSticker(ComputationalCell3D const& cell, std::size_t slot) noexcept
{
	return slot < MAX_STICKERS && cell.stickers[slot];
}

//! \brief Compute positivity-preserving local hydrostatic equilibrium pressure from x_i to x_target.
inline double ComputeEquilibriumPressure(
	double P_i,
	double rho_i,
	double gamma_eff,
	Vector3D const& x_i,
	Vector3D const& x_target,
	Vector3D const& g_i,
	Vector3D const& a_rad_i,
	double time,
	PointAccelFn const& grav_at_point,
	PointPotentialFn const& phi_at_point,
	Config const& cfg)
{
	if(!(P_i > 0.0) || !(rho_i > 0.0) || !std::isfinite(P_i) || !std::isfinite(rho_i))
		return std::max(P_i, 0.0);
	Vector3D const dx = x_target - x_i;
	double work = 0.0;
	if(phi_at_point)
	{
		// Exact potential difference for bare gravity: -Delta Phi_grav = Phi(x_i) - Phi(x_target).
		work = (phi_at_point(x_i, time) - phi_at_point(x_target, time)) + ScalarProd(a_rad_i, dx);
	}
	else if(cfg.use_midpoint_gravity && grav_at_point)
	{
		Vector3D const g_t = grav_at_point(x_target, time);
		Vector3D const g_eff_mid = 0.5 * (g_i + g_t) + a_rad_i;
		work = ScalarProd(g_eff_mid, dx);
	}
	else
	{
		work = ScalarProd(g_i + a_rad_i, dx);
	}
	double const raw_eta = (rho_i * work) / P_i;
	if(!std::isfinite(raw_eta))
		return P_i;
	if(cfg.profile == EquilibriumProfile::Isentropic)
	{
		double const g_loc = std::clamp(std::isfinite(gamma_eff) ? gamma_eff : (5.0 / 3.0), 1.05, 3.0);
		double const alpha = (g_loc - 1.0) / g_loc;
		double const inv_alpha = 1.0 / alpha;
		double const xi = 1.0 + alpha * raw_eta;
		double const xi_switch = 0.05;
		if(xi >= xi_switch)
		{
			double const xi_clamped = std::min(xi, std::exp(alpha * cfg.eta_clamp));
			return P_i * std::pow(xi_clamped, inv_alpha);
		}
		// C^1-smooth positivity-preserving exponential tail when xi < 0.25 (e.g., vacuum edge).
		double const tail_exp = std::clamp((xi - xi_switch) / (xi_switch * alpha), -cfg.eta_clamp, 0.0);
		return P_i * std::pow(xi_switch, inv_alpha) * std::exp(tail_exp);
	}
	double const eta = std::clamp(raw_eta, -cfg.eta_clamp, cfg.eta_clamp);
	return P_i * std::exp(eta);
}

//! \brief Exact outward face-integral Kaeppeli-Mishra effective acceleration (matching ConditionActionFlux1 normalize).
inline Vector3D ComputeCellKMAccel(
	std::size_t i,
	Tessellation3D const& tess,
	ComputationalCell3D const& ci,
	double gamma_eff,
	Vector3D const& x_i,
	Vector3D const& g_i,
	Vector3D const& a_rad_i,
	double time,
	PointAccelFn const& grav_at_point,
	PointPotentialFn const& phi_at_point,
	Config const& cfg)
{
	double const m_src = tess.GetVolume(i) * ci.density;
	if(!(m_src > 0.0) || !std::isfinite(m_src))
		return g_i;
	face_vec const& faces = tess.GetCellFaces(i);
	Vector3D f_km(0.0, 0.0, 0.0);
	for(std::size_t const f : faces)
	{
		auto const nb = tess.GetFaceNeighbors(f);
		Vector3D const raw_n = tess.Normal(f);
		double const n_len = abs(raw_n); // Exact IEEE sqrt, matching ConditionActionFlux1::normalize
		if(!(n_len > 0.0))
			continue;
		double const sgn = (nb.first == i) ? 1.0 : -1.0;
		Vector3D const n_out = raw_n * (sgn / n_len);
		double const area = tess.GetArea(f);
		Vector3D const x_f = tess.FaceCM(f);
		double const p_eq_f = ComputeEquilibriumPressure(
			ci.pressure, ci.density, gamma_eff, x_i, x_f, g_i, a_rad_i, time,
			grav_at_point, phi_at_point, cfg);
		f_km += n_out * (area * p_eq_f);
	}
	Vector3D const a_km = f_km * (1.0 / m_src) - a_rad_i;
	if(!std::isfinite(a_km.x) || !std::isfinite(a_km.y) || !std::isfinite(a_km.z))
		return g_i;
	return a_km;
}

//! \brief Alignment-safe MPI packet carrying per-cell well-balanced data across ghosts.
struct WellBalancedCellPacket
{
	double grad_dp_x = 0.0;
	double grad_dp_y = 0.0;
	double grad_dp_z = 0.0;
	double a_rad_x = 0.0;
	double a_rad_y = 0.0;
	double a_rad_z = 0.0;
	double a_pred_x = 0.0;
	double a_pred_y = 0.0;
	double a_pred_z = 0.0;
	double gamma_eff = 5.0 / 3.0;
	double wb_weight = 0.0;

#ifdef RICH_MPI
	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(grad_dp_x);
		bytes += serializer->insert(grad_dp_y);
		bytes += serializer->insert(grad_dp_z);
		bytes += serializer->insert(a_rad_x);
		bytes += serializer->insert(a_rad_y);
		bytes += serializer->insert(a_rad_z);
		bytes += serializer->insert(a_pred_x);
		bytes += serializer->insert(a_pred_y);
		bytes += serializer->insert(a_pred_z);
		bytes += serializer->insert(gamma_eff);
		bytes += serializer->insert(wb_weight);
		return bytes;
	}

	std::size_t load(Serializer const* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(grad_dp_x, byte_offset + bytes);
		bytes += serializer->extract(grad_dp_y, byte_offset + bytes);
		bytes += serializer->extract(grad_dp_z, byte_offset + bytes);
		bytes += serializer->extract(a_rad_x, byte_offset + bytes);
		bytes += serializer->extract(a_rad_y, byte_offset + bytes);
		bytes += serializer->extract(a_rad_z, byte_offset + bytes);
		bytes += serializer->extract(a_pred_x, byte_offset + bytes);
		bytes += serializer->extract(a_pred_y, byte_offset + bytes);
		bytes += serializer->extract(a_pred_z, byte_offset + bytes);
		bytes += serializer->extract(gamma_eff, byte_offset + bytes);
		bytes += serializer->extract(wb_weight, byte_offset + bytes);
		return bytes;
	}
#endif
};

inline void FillPeriodicPackets(Tessellation3D const& tess, std::vector<WellBalancedCellPacket>& data)
{
	if(!tess.HasPeriodic())
		return;
	std::size_t const norg = tess.GetPointNo();
	std::size_t const total = tess.GetTotalPointNumber();
	if(data.size() < total)
		data.resize(total);
	std::vector<unsigned char> mpi_ghost(total, 0);
#ifdef RICH_MPI
	for(auto const& indices : tess.GetGhostIndeces())
		for(std::size_t idx : indices)
			if(idx < total)
				mpi_ghost[idx] = 1;
#endif
	for(std::size_t idx = norg; idx < total; ++idx)
	{
		if(mpi_ghost[idx] != 0 || !tess.IsPeriodicImage(idx))
			continue;
		std::size_t const phys = tess.ResolvePeriodicImageIndex(idx);
		if(phys < norg)
			data[idx] = data[phys];
	}
}

inline void SyncPackets(Tessellation3D const& tess,
                        std::vector<WellBalancedCellPacket>& data,
                        bool may_be_partial)
{
#ifdef RICH_MPI
	if(may_be_partial)
	{
		bool has_map = !tess.GetIndicesInAllPoints().empty();
		bool is_partial = (tess.GetPointNo() < tess.GetAllPointsNo()) ||
		                  (tess.GetIndicesInAllPoints().size() > tess.GetPointNo());
		int flags[2] = {has_map ? 1 : 0, is_partial ? 1 : 0};
		MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		if(flags[0] != 0 && flags[1] != 0)
		{
			tess.SyncPartialBuildDataWithoutCanonical(data);
			FillPeriodicPackets(tess, data);
			return;
		}
	}
	WellBalancedCellPacket const zero_pkt{};
	MPI_exchange_data(tess, data, true, 1, &zero_pkt);
#else
	(void)may_be_partial;
#endif
	FillPeriodicPackets(tess, data);
}

//! \brief Solve 3x3 symmetric linear system A * x = b (Gaussian elimination with partial pivoting).
inline bool Solve3x3(double A[3][3], double const b[3], double x[3]) noexcept
{
	double M[3][4];
	for(int r = 0; r < 3; ++r)
	{
		M[r][0] = A[r][0];
		M[r][1] = A[r][1];
		M[r][2] = A[r][2];
		M[r][3] = b[r];
	}
	double const scale = std::max({std::abs(A[0][0]), std::abs(A[1][1]), std::abs(A[2][2]), 1e-300});
	for(int col = 0; col < 3; ++col)
	{
		int piv = col;
		double max_v = std::abs(M[col][col]);
		for(int r = col + 1; r < 3; ++r)
		{
			double const v = std::abs(M[r][col]);
			if(v > max_v)
			{
				max_v = v;
				piv = r;
			}
		}
		if(!(max_v > 1e-12 * scale) || !std::isfinite(max_v))
			return false;
		if(piv != col)
		{
			for(int c = col; c < 4; ++c)
				std::swap(M[col][c], M[piv][c]);
		}
		double const inv_piv = 1.0 / M[col][col];
		for(int r = col + 1; r < 3; ++r)
		{
			double const f = M[r][col] * inv_piv;
			for(int c = col + 1; c < 4; ++c)
				M[r][c] -= f * M[col][c];
		}
	}
	for(int r = 2; r >= 0; --r)
	{
		double sum = M[r][3];
		for(int c = r + 1; c < 3; ++c)
			sum -= M[r][c] * x[c];
		x[r] = sum / M[r][r];
		if(!std::isfinite(x[r]))
			return false;
	}
	return true;
}

//! \brief Compute shock blend-off weight w_i and Barth-Jespersen limited grad(delta P) for cell i.
inline WellBalancedCellPacket ComputeCellWellBalancedData(
	std::size_t i,
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells,
	EquationOfState const& eos,
	double time,
	PointAccelFn const& grav_at_point,
	PointPotentialFn const& phi_at_point,
	RadiativeAccelCache const* rad_accel_cache,
	std::size_t skip_slot,
	Config const& cfg)
{
	WellBalancedCellPacket pkt{};
	ComputationalCell3D const& ci = cells[i];
	if(HasSticker(ci, skip_slot) || !(ci.density > 0.0) || !(ci.pressure > 0.0))
		return pkt;

	Vector3D const x_i = tess.GetCellCM(i);
	Vector3D const g_i = grav_at_point ? grav_at_point(x_i, time) : Vector3D(0.0, 0.0, 0.0);
	Vector3D const a_rad_i = (rad_accel_cache != nullptr)
	                             ? rad_accel_cache->Lookup(static_cast<std::uint64_t>(ci.ID))
	                             : Vector3D(0.0, 0.0, 0.0);
	pkt.a_rad_x = a_rad_i.x;
	pkt.a_rad_y = a_rad_i.y;
	pkt.a_rad_z = a_rad_i.z;
	pkt.a_pred_x = g_i.x;
	pkt.a_pred_y = g_i.y;
	pkt.a_pred_z = g_i.z;

	double const cs_i = std::max(
		eos.dp2c(ci.density, ci.pressure, ci.tracers, ComputationalCell3D::tracerNames),
		1e-30);
	double const gamma_eff = std::clamp((ci.density * cs_i * cs_i) / ci.pressure, 1.05, 3.0);
	pkt.gamma_eff = gamma_eff;
	double const mach_i = abs(ci.velocity) / cs_i;
	double const w_mach = SmoothBlendOff(mach_i, cfg.mach_lo, cfg.mach_hi);
	if(w_mach <= 0.0)
		return pkt;

	face_vec const& faces = tess.GetCellFaces(i);
	double dp_min = 0.0;
	double dp_max = 0.0;
	double max_vjump = 0.0;
	double max_ppert = 0.0;
	double ata[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
	double atb[3] = {0.0, 0.0, 0.0};
	std::size_t valid_neighbors = 0;

	for(std::size_t const f : faces)
	{
		auto const nb = tess.GetFaceNeighbors(f);
		std::size_t const j = (nb.first == i) ? nb.second : nb.first;
		if(j >= cells.size() || tess.IsPointOutsideBox(j))
			continue;
		ComputationalCell3D const& cj = cells[j];
		if(HasSticker(cj, skip_slot) || !(cj.density > 0.0) || !(cj.pressure > 0.0))
			continue;

		Vector3D const x_j = tess.GetCellCM(j);
		double const p_eq_ij = ComputeEquilibriumPressure(
			ci.pressure, ci.density, gamma_eff, x_i, x_j, g_i, a_rad_i, time,
			grav_at_point, phi_at_point, cfg);
		double const dp_j = cj.pressure - p_eq_ij;
		dp_min = std::min(dp_min, dp_j);
		dp_max = std::max(dp_max, dp_j);

		double const vjump = abs(cj.velocity - ci.velocity) / cs_i;
		max_vjump = std::max(max_vjump, vjump);

		double const p_scale = std::max({cj.pressure, p_eq_ij, 1e-300});
		max_ppert = std::max(max_ppert, std::abs(dp_j) / p_scale);

		if(cfg.enable_perturbation_gradient)
		{
			Vector3D const d = x_j - x_i;
			double const d2 = ScalarProd(d, d);
			if(d2 > 0.0)
			{
				double const inv_d2 = 1.0 / d2; // inverse-distance-squared weighting
				double const v[3] = {d.x, d.y, d.z};
				for(int r = 0; r < 3; ++r)
				{
					atb[r] += inv_d2 * v[r] * dp_j;
					for(int c = 0; c < 3; ++c)
						ata[r][c] += inv_d2 * v[r] * v[c];
				}
				++valid_neighbors;
			}
		}
	}

	double const w_vjump = SmoothBlendOff(max_vjump, cfg.vjump_lo, cfg.vjump_hi);
	double const w_ppert = SmoothBlendOff(max_ppert, cfg.ppert_lo, cfg.ppert_hi);
	pkt.wb_weight = w_mach * w_vjump * w_ppert;
	if(pkt.wb_weight <= 0.0)
		return pkt;

	if(cfg.pair_its_predictor_with_km)
	{
		Vector3D const a_km = ComputeCellKMAccel(
			i, tess, ci, gamma_eff, x_i, g_i, a_rad_i, time,
			grav_at_point, phi_at_point, cfg);
		Vector3D const a_eff = g_i * (1.0 - pkt.wb_weight) + a_km * pkt.wb_weight;
		pkt.a_pred_x = a_eff.x;
		pkt.a_pred_y = a_eff.y;
		pkt.a_pred_z = a_eff.z;
	}

	if(cfg.enable_perturbation_gradient && valid_neighbors >= 4 && (dp_max > 0.0 || dp_min < 0.0))
	{
		double gsol[3] = {0.0, 0.0, 0.0};
		if(Solve3x3(ata, atb, gsol))
		{
			Vector3D const grad_raw(gsol[0], gsol[1], gsol[2]);
			double alpha = 1.0;
			for(std::size_t const f : faces)
			{
				Vector3D const dx_f = tess.FaceCM(f) - x_i;
				double const delta_f = ScalarProd(grad_raw, dx_f);
				if(delta_f > 0.0)
					alpha = std::min(alpha, dp_max / delta_f);
				else if(delta_f < 0.0)
					alpha = std::min(alpha, dp_min / delta_f);
			}
			alpha = std::clamp(alpha, 0.0, 1.0);
			pkt.grad_dp_x = alpha * grad_raw.x;
			pkt.grad_dp_y = alpha * grad_raw.y;
			pkt.grad_dp_z = alpha * grad_raw.z;
		}
	}

	return pkt;
}

} // namespace detail

/*! \brief Well-balanced hydrostatic SpatialReconstruction3D wrapper around LinearGauss3D.
 *
 *  Wraps LinearGauss3D without inheriting from it, so ConditionActionFlux1 routes every face
 *  through the exact HLLC Riemann solver using the well-balanced face states (in both Global TS
 *  and ITS). In strong shocks (w_f == 0), face states are left untouched (0-bit identical to raw
 *  LinearGauss3D). Passive fate tracers are never modified (0-bit passive-fate invariance).
 */
class WellBalancedHydrostaticReconstruction3D final : public SpatialReconstruction3D
{
public:
	WellBalancedHydrostaticReconstruction3D(
		LinearGauss3D& base_interp,
		EquationOfState const& eos,
		PointAccelFn grav_at_point,
		RadiativeAccelCache const* rad_accel_cache = nullptr,
		Config cfg = Config(),
		PointPotentialFn phi_at_point = PointPotentialFn())
		: base_interp_(base_interp),
		  eos_(eos),
		  grav_at_point_(std::move(grav_at_point)),
		  phi_at_point_(std::move(phi_at_point)),
		  rad_accel_cache_(rad_accel_cache),
		  cfg_(std::move(cfg))
	{}

	void operator()(Tessellation3D const& tess,
	                std::vector<ComputationalCell3D> const& cells,
	                double time,
	                std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>>& res) const override
	{
		ReconstructImpl(tess, cells, time, nullptr, res);
	}

	void InterpolateIndividual(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		double time,
		std::vector<unsigned char> const& active_mask,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>>& res) const override
	{
		ReconstructImpl(tess, cells, time, &active_mask, res);
	}

	void BuildSlopes(Tessellation3D const& tess,
	                 std::vector<ComputationalCell3D> const& cells,
	                 double time) override
	{
		base_interp_.BuildSlopes(tess, cells, time);
	}

	std::vector<Slope3D>& GetSlopes(void) override
	{
		return base_interp_.GetSlopes();
	}

	std::vector<Slope3D> const* GetSlopesForTimePrediction(void) const override
	{
		if(!wb_slopes_.empty())
			return &wb_slopes_;
		return base_interp_.GetSlopesForTimePrediction();
	}

	Config const& GetConfig() const noexcept { return cfg_; }
	PointAccelFn const& GetGravityFn() const noexcept { return grav_at_point_; }
	PointPotentialFn const& GetPotentialFn() const noexcept { return phi_at_point_; }
	RadiativeAccelCache const* GetRadAccelCache() const noexcept { return rad_accel_cache_; }

private:
	void ReconstructImpl(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		double time,
		std::vector<unsigned char> const* active_mask,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>>& res) const
	{
		if(active_mask != nullptr)
			base_interp_.InterpolateIndividual(tess, cells, time, *active_mask, res);
		else
			base_interp_(tess, cells, time, res);

		std::size_t const n_owned = tess.GetPointNo();
		std::size_t const n_faces = tess.GetTotalFacesNumber();
		std::size_t const skip_slot = detail::FindStickerSlot(cfg_.skip_sticker);

		cell_packets_.resize(n_owned);
		VOLT::HostParallelFor("rich.hydro.slopes", n_owned, [&](std::size_t i)
		{
			cell_packets_[i] = detail::ComputeCellWellBalancedData(
				i, tess, cells, eos_, time, grav_at_point_, phi_at_point_,
				rad_accel_cache_, skip_slot, cfg_);
		}, eos_.ThreadSafe());

		detail::SyncPackets(tess, cell_packets_, active_mask != nullptr);

		// In ITS mode, prepare hydrostatic-consistent pressure slopes for MUSCL-Hancock PredictPrimitives:
		// PredictPrimitives computes dv = -v.grad(v) - grad(P_pred)/rho + g_grav. Setting
		// grad(P_pred) = rho * g_grav + grad(delta P) ensures dv == 0 in both pure-gas and
		// radiation-supported hydrostatic equilibrium while smoothly blending to raw LinearGauss3D in shocks.
		if(active_mask != nullptr)
		{
			std::vector<Slope3D> const* base_slopes = base_interp_.GetSlopesForTimePrediction();
			if(base_slopes != nullptr)
			{
				wb_slopes_ = *base_slopes;
				std::size_t const n_sl = std::min({wb_slopes_.size(), cells.size(), cell_packets_.size()});
				VOLT::HostParallelFor("rich.hydro.slopes", n_sl, [&](std::size_t idx)
				{
					double const w = cell_packets_[idx].wb_weight;
					if(w <= 0.0 || tess.IsPointOutsideBox(idx))
						return;
					detail::WellBalancedCellPacket const& pk = cell_packets_[idx];
					double const rho = cells[idx].density;
					double const px_wb = rho * pk.a_pred_x + pk.grad_dp_x;
					double const py_wb = rho * pk.a_pred_y + pk.grad_dp_y;
					double const pz_wb = rho * pk.a_pred_z + pk.grad_dp_z;
					wb_slopes_[idx].xderivative.pressure =
						(1.0 - w) * wb_slopes_[idx].xderivative.pressure + w * px_wb;
					wb_slopes_[idx].yderivative.pressure =
						(1.0 - w) * wb_slopes_[idx].yderivative.pressure + w * py_wb;
					wb_slopes_[idx].zderivative.pressure =
						(1.0 - w) * wb_slopes_[idx].zderivative.pressure + w * pz_wb;
				});
			}
			else
			{
				wb_slopes_.clear();
			}
		}
		else
		{
			wb_slopes_.clear();
		}

		std::size_t const mask_n = active_mask != nullptr ? active_mask->size() : 0;
		VOLT::HostParallelFor("rich.hydro.slopes", n_faces, [&](std::size_t f)
		{
			if(f >= res.size())
				return;
			auto const nb = tess.GetFaceNeighbors(f);
			if(active_mask != nullptr)
			{
				bool const act0 = (nb.first < mask_n && (*active_mask)[nb.first] != 0);
				bool const act1 = (nb.second < mask_n && (*active_mask)[nb.second] != 0);
				if(!act0 && !act1)
					return;
			}

			bool const p0 = (nb.first < cells.size() && nb.first < cell_packets_.size() &&
			                 !tess.IsPointOutsideBox(nb.first));
			bool const p1 = (nb.second < cells.size() && nb.second < cell_packets_.size() &&
			                 !tess.IsPointOutsideBox(nb.second));
			if(!p0 && !p1)
				return;

			bool const s0 = p0 && detail::HasSticker(cells[nb.first], skip_slot);
			bool const s1 = p1 && detail::HasSticker(cells[nb.second], skip_slot);
			if(s0 && s1)
				return;

			double w_f = 0.0;
			if(p0 && p1 && !s0 && !s1)
				w_f = std::min(cell_packets_[nb.first].wb_weight, cell_packets_[nb.second].wb_weight);
			else if(p0 && !s0)
				w_f = cell_packets_[nb.first].wb_weight;
			else if(p1 && !s1)
				w_f = cell_packets_[nb.second].wb_weight;

			// Exact 0-bit identity with raw LinearGauss3D inside shocks (w_f == 0).
			if(w_f <= 0.0)
				return;

			Vector3D const x_f = tess.FaceCM(f);
			auto apply_side = [&](std::size_t idx, ComputationalCell3D& fv)
			{
				ComputationalCell3D const& c = cells[idx];
				detail::WellBalancedCellPacket const& pk = cell_packets_[idx];
				Vector3D const x_i = tess.GetCellCM(idx);
				Vector3D const g_i = grav_at_point_ ? grav_at_point_(x_i, time) : Vector3D(0.0, 0.0, 0.0);
				Vector3D const a_rad_i(pk.a_rad_x, pk.a_rad_y, pk.a_rad_z);
				double const p_eq = detail::ComputeEquilibriumPressure(
					c.pressure, c.density, pk.gamma_eff, x_i, x_f, g_i, a_rad_i, time,
					grav_at_point_, phi_at_point_, cfg_);
				Vector3D const dx_f = x_f - x_i;
				double const dp_lin = pk.grad_dp_x * dx_f.x + pk.grad_dp_y * dx_f.y + pk.grad_dp_z * dx_f.z;
				double const p_wb = std::max(p_eq + dp_lin, cfg_.p_floor_frac * p_eq);
				double const p_new = (1.0 - w_f) * fv.pressure + w_f * p_wb;
				if(std::isfinite(p_new) && p_new > 0.0 && fv.density > 0.0)
				{
					fv.pressure = p_new;
					// Re-close internal energy consistently without touching passive fate tracers.
					double const e_new = eos_.dp2e(
						fv.density, fv.pressure, fv.tracers, ComputationalCell3D::tracerNames);
					if(std::isfinite(e_new) && e_new > 0.0)
						fv.internal_energy = e_new;
				}
			};

			if(p0 && !s0)
				apply_side(nb.first, res[f].first);
			if(p1 && !s1)
				apply_side(nb.second, res[f].second);
		}, eos_.ThreadSafe());
	}

	LinearGauss3D& base_interp_;
	EquationOfState const& eos_;
	PointAccelFn grav_at_point_;
	PointPotentialFn phi_at_point_;
	RadiativeAccelCache const* rad_accel_cache_;
	Config cfg_;
	mutable std::vector<detail::WellBalancedCellPacket> cell_packets_;
	mutable std::vector<Slope3D> wb_slopes_;
};

/*! \brief Optional paired Kaeppeli-Mishra face-integral gravity source term (SourceTerm3D).
 *
 *  For quiescent cells (w_i -> 1), evaluates the exact discrete face-integral momentum source
 *      S_mom,i = sum_{f in dV_i} A_f P_{i,f}^{eq,eff} n_{i,f} - m_i a_rad,i
 *  using the exact same equilibrium pressure P_{i,f}^{eq,eff} as WellBalancedHydrostaticReconstruction3D,
 *  so that in discrete hydrostatic equilibrium:
 *      -sum_f A_f P_{i,f}^{eq,eff} n_{i,f}  [hydro HLLC]
 *      + (sum_f A_f P_{i,f}^{eq,eff} n_{i,f} - m_i a_rad,i)  [this gravity source]
 *      + m_i a_rad,i  [PostCG radiation]
 *      == 0  to machine precision (~1e-16),
 *  while smoothly blending to standard cell-centered gravity m_i g_i (ConservativeForce3D(..., false))
 *  in shocks (w_i -> 0). Supports both Global RK2 and Individual Time-Stepping (AutoPartial).
 */
class WellBalancedGravitySource3D final : public SourceTerm3D
{
public:
	static constexpr double kIndividualGravityEta = 0.25;

	WellBalancedGravitySource3D(
		PointAccelFn grav_at_point,
		EquationOfState const& eos,
		RadiativeAccelCache const* rad_accel_cache = nullptr,
		Config cfg = Config(),
		PointPotentialFn phi_at_point = PointPotentialFn())
		: grav_at_point_(std::move(grav_at_point)),
		  phi_at_point_(std::move(phi_at_point)),
		  eos_(eos),
		  rad_accel_cache_(rad_accel_cache),
		  cfg_(std::move(cfg))
	{}

	void operator()(Tessellation3D const& tess,
	                std::vector<ComputationalCell3D> const& cells,
	                std::vector<Conserved3D> const& fluxes,
	                std::vector<Vector3D> const& point_velocities,
	                double const t,
	                double dt,
	                std::vector<Conserved3D>& extensives) const override
	{
		ApplyImpl(tess, cells, fluxes, point_velocities, t, dt, extensives, nullptr);
	}

	bool HasStageEnergyExcess(void) const override { return true; }

	void ApplyWithStageEnergyExcess(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& fluxes,
		std::vector<Vector3D> const& point_velocities,
		double const t,
		double dt,
		std::vector<Conserved3D>& extensives,
		std::vector<double>& stage_energy_excess) const override
	{
		if(stage_energy_excess.size() < tess.GetPointNo())
			throw std::logic_error(
				"WellBalancedGravitySource3D: stage_energy_excess smaller than local cell count");
		ApplyImpl(tess, cells, fluxes, point_velocities, t, dt, extensives, &stage_energy_excess);
	}

	double SuggestInverseTimeStep(void) const override { return dt_; }

	bool SupportsIndividualTimeSteps(void) const override { return true; }
	bool SupportsPartialMesh(void) const override { return true; }
	bool UsesIndividualAccelerationCache(void) const override { return true; }
	bool SupportsIndividualAccelerationRefresh(void) const override { return true; }

	void RefreshIndividualAccelerations(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& /*extensives*/,
		double time,
		std::vector<Vector3D>& accelerations) const override
	{
		std::size_t const n = tess.GetPointNo();
		std::size_t const skip_slot = detail::FindStickerSlot(cfg_.skip_sticker);
		accelerations.resize(n);
		VOLT::HostParallelFor("rich.hydro.sources", n, [&](std::size_t i)
		{
			accelerations[i] = ComputeCellEffectiveAccel(i, tess, cells, time, skip_slot).first;
		}, eos_.ThreadSafe());
	}

	bool IndividualFirstHalfNeedsGeometry(IndividualStepContext const& context) const override
	{
		for(std::size_t const idx : context.active_indices)
		{
			if(idx >= context.gravity_half_kick_pending.size() ||
			   idx >= context.cached_accelerations.size() ||
			   context.gravity_half_kick_pending[idx] == 0)
				return true;
		}
		return false;
	}

	void ApplyIndividualFirstHalfFromCache(
		std::vector<ComputationalCell3D> const& /*cells*/,
		std::vector<Vector3D> const& /*point_velocities*/,
		double /*time*/,
		IndividualStepContext const& context,
		std::vector<Conserved3D>& extensives) const override
	{
		VOLT::HostParallelFor("rich.hydro.sources", context.active_indices.size(), [&](std::size_t target)
		{
			std::size_t const idx = context.active_indices[target];
			context.gravity_half_kick_pending[idx] = 0;
			double const dt = 0.5 * context.cellTimeStep(idx);
			Conserved3D& ext = extensives[idx];
			double const mass = ext.mass;
			if(!(mass > 0.0))
				return;
			Vector3D const dv = context.cached_accelerations[idx] * dt;
			Vector3D const p_old = ext.momentum;
			ext.momentum += mass * dv;
			ext.energy += ScalarProd(p_old + 0.5 * mass * dv, dv);
		});
	}

	void ApplyIndividual(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& /*fluxes*/,
		std::vector<Vector3D> const& /*point_velocities*/,
		double time,
		IndividualStepContext const& context,
		IndividualSourcePhase phase,
		std::vector<Conserved3D>& extensives) const override
	{
		std::size_t const norg = tess.GetPointNo();
		bool calc_accel = (phase != IndividualSourcePhase::FirstHalf);
		if(!calc_accel)
		{
			for(std::size_t const idx : context.active_indices)
			{
				if(idx >= context.gravity_half_kick_pending.size() ||
				   context.gravity_half_kick_pending[idx] == 0)
				{
					calc_accel = true;
					break;
				}
			}
		}
#ifdef RICH_MPI
		int any_calc = calc_accel ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &any_calc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		calc_accel = (any_calc != 0);
#endif

		std::size_t const n_active = context.active_indices.size();
		std::size_t const skip_slot = detail::FindStickerSlot(cfg_.skip_sticker);
		acc_buf_ = context.cached_accelerations;
		if(acc_buf_.size() < norg)
			acc_buf_.resize(norg, Vector3D(0.0, 0.0, 0.0));

		if(calc_accel)
		{
			individual_time_step_limits_.assign(norg, std::numeric_limits<double>::infinity());
			dt_ = 0.0;
			std::vector<double> active_inv_dt(n_active, 0.0);
			VOLT::HostParallelFor("rich.hydro.sources", n_active, [&](std::size_t target)
			{
				std::size_t const idx = context.active_indices[target];
				auto const pair_a = ComputeCellEffectiveAccel(idx, tess, cells, time, skip_slot);
				acc_buf_[idx] = pair_a.first;
				double const amag = std::max(fastabs(pair_a.first), fastabs(pair_a.second));
				double const width = tess.GetWidth(idx);
				if(amag > 0.0 && width > 0.0)
				{
					double const inv_dt = fastsqrt(amag / width);
					active_inv_dt[target] = inv_dt;
					if(inv_dt > 0.0)
						individual_time_step_limits_[idx] = kIndividualGravityEta / inv_dt;
				}
			}, eos_.ThreadSafe());
			for(std::size_t target = 0; target < n_active; ++target)
				dt_ = std::max(dt_, active_inv_dt[target]);
		}

		double const fraction = (phase == IndividualSourcePhase::Full) ? 1.0 : 0.5;
		VOLT::HostParallelFor("rich.hydro.sources", n_active, [&](std::size_t target)
		{
			std::size_t const idx = context.active_indices[target];
			if(calc_accel)
				context.cached_accelerations[idx] = acc_buf_[idx];
			context.gravity_half_kick_pending[idx] =
				(phase == IndividualSourcePhase::FirstHalf) ? 0 : 1;

			double const dt = fraction * context.cellTimeStep(idx);
			Conserved3D& ext = extensives[idx];
			double const mass = ext.mass;
			if(!(mass > 0.0))
				return;
			Vector3D const dv = acc_buf_[idx] * dt;
			Vector3D const p_old = ext.momentum;
			ext.momentum += mass * dv;
			ext.energy += ScalarProd(p_old + 0.5 * mass * dv, dv);
		});
	}

	void SuggestIndividualTimeSteps(
		Tessellation3D const& /*tess*/,
		std::vector<ComputationalCell3D> const& /*cells*/,
		IndividualStepContext const& context,
		std::vector<double>& time_step_limits) const override
	{
		for(std::size_t const idx : context.active_indices)
		{
			if(idx < individual_time_step_limits_.size() && idx < time_step_limits.size())
				time_step_limits[idx] = std::min(time_step_limits[idx], individual_time_step_limits_[idx]);
		}
	}

	void SynchronizedIndividualLimits(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& /*extensives*/,
		double time,
		std::vector<double>& limits,
		std::vector<Vector3D>& accelerations) const override
	{
		std::size_t const n = tess.GetPointNo();
		std::size_t const skip_slot = detail::FindStickerSlot(cfg_.skip_sticker);
		accelerations.resize(n);
		if(limits.size() < n)
			limits.resize(n, std::numeric_limits<double>::infinity());
		VOLT::HostParallelFor("rich.hydro.sources", n, [&](std::size_t i)
		{
			auto const pair_a = ComputeCellEffectiveAccel(i, tess, cells, time, skip_slot);
			accelerations[i] = pair_a.first;
			double const amag = std::max(fastabs(pair_a.first), fastabs(pair_a.second));
			double const width = tess.GetWidth(i);
			if(amag > 0.0 && width > 0.0)
			{
				double const lim = kIndividualGravityEta * fastsqrt(width / amag);
				limits[i] = std::min(limits[i], lim);
			}
		}, eos_.ThreadSafe());
	}

private:
	// Returns {a_effective_wb, a_bare_grav} for owned cell i.
	std::pair<Vector3D, Vector3D> ComputeCellEffectiveAccel(
		std::size_t i,
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		double time,
		std::size_t skip_slot) const
	{
		ComputationalCell3D const& ci = cells[i];
		if(detail::HasSticker(ci, skip_slot) || !(ci.density > 0.0) || !(ci.pressure > 0.0))
			return {Vector3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 0.0)};

		double const vol = tess.GetVolume(i);
		double const m_src = vol * ci.density;
		if(!(m_src > 0.0) || !std::isfinite(m_src))
			return {Vector3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 0.0)};

		Vector3D const x_i = tess.GetCellCM(i);
		Vector3D const g_i = grav_at_point_ ? grav_at_point_(x_i, time) : Vector3D(0.0, 0.0, 0.0);
		Vector3D const a_rad_i = (rad_accel_cache_ != nullptr)
		                             ? rad_accel_cache_->Lookup(static_cast<std::uint64_t>(ci.ID))
		                             : Vector3D(0.0, 0.0, 0.0);

		// Compute smooth shock blend-off weight w_i identically to WellBalancedHydrostaticReconstruction3D.
		double const cs_i = std::max(
			eos_.dp2c(ci.density, ci.pressure, ci.tracers, ComputationalCell3D::tracerNames),
			1e-30);
		double const gamma_eff = std::clamp((ci.density * cs_i * cs_i) / ci.pressure, 1.05, 3.0);
		double const w_mach = detail::SmoothBlendOff(abs(ci.velocity) / cs_i, cfg_.mach_lo, cfg_.mach_hi);
		if(w_mach <= 0.0)
			return {g_i, g_i};

		face_vec const& faces = tess.GetCellFaces(i);
		double max_vjump = 0.0;
		double max_ppert = 0.0;
		for(std::size_t const f : faces)
		{
			auto const nb = tess.GetFaceNeighbors(f);
			std::size_t const j = (nb.first == i) ? nb.second : nb.first;
			if(j >= cells.size() || tess.IsPointOutsideBox(j))
				continue;
			ComputationalCell3D const& cj = cells[j];
			if(detail::HasSticker(cj, skip_slot) || !(cj.density > 0.0) || !(cj.pressure > 0.0))
				continue;
			Vector3D const x_j = tess.GetCellCM(j);
			double const p_eq_ij = detail::ComputeEquilibriumPressure(
				ci.pressure, ci.density, gamma_eff, x_i, x_j, g_i, a_rad_i, time,
				grav_at_point_, phi_at_point_, cfg_);
			max_vjump = std::max(max_vjump, abs(cj.velocity - ci.velocity) / cs_i);
			max_ppert = std::max(max_ppert, std::abs(cj.pressure - p_eq_ij) / std::max({cj.pressure, p_eq_ij, 1e-300}));
		}
		double const w_i = w_mach *
		                   detail::SmoothBlendOff(max_vjump, cfg_.vjump_lo, cfg_.vjump_hi) *
		                   detail::SmoothBlendOff(max_ppert, cfg_.ppert_lo, cfg_.ppert_hi);
		if(w_i <= 0.0)
			return {g_i, g_i};

		// Exact paired Kaeppeli-Mishra face integral (exact IEEE normalize matching ConditionActionFlux1).
		Vector3D const a_km = detail::ComputeCellKMAccel(
			i, tess, ci, gamma_eff, x_i, g_i, a_rad_i, time,
			grav_at_point_, phi_at_point_, cfg_);
		Vector3D const a_eff = g_i * (1.0 - w_i) + a_km * w_i;
		return {a_eff, g_i};
	}

	void ApplyImpl(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> const& /*fluxes*/,
		std::vector<Vector3D> const& /*point_velocities*/,
		double const t,
		double dt,
		std::vector<Conserved3D>& extensives,
		std::vector<double>* stage_energy_excess) const
	{
		std::size_t const n = tess.GetPointNo();
		std::size_t const skip_slot = detail::FindStickerSlot(cfg_.skip_sticker);
		std::vector<double> inverse_dt(n, 0.0);
		VOLT::HostParallelFor("rich.hydro.sources", n, [&](std::size_t i)
		{
			auto const pair_a = ComputeCellEffectiveAccel(i, tess, cells, t, skip_slot);
			Vector3D const& a_eff = pair_a.first;
			double const amag = std::max(fastabs(a_eff), fastabs(pair_a.second));
			double const width = tess.GetWidth(i);
			if(width > 0.0 && amag > 0.0)
				inverse_dt[i] = fastsqrt(amag / width);
			Conserved3D& ext = extensives[i];
			double const mass = ext.mass;
			if(!(mass > 0.0))
				return;
			double const m_src = tess.GetVolume(i) * cells[i].density;
			Vector3D const dp = (m_src * dt) * a_eff;
			Vector3D const p_old = ext.momentum;
			ext.momentum += dp;
			double const dEk = ScalarProd(p_old + 0.5 * dp, dp) / mass;
			ext.energy += dEk;
			if(stage_energy_excess != nullptr)
				(*stage_energy_excess)[i] +=
					ScalarProd(p_old - mass * cells[i].velocity + 0.5 * dp, dp) / mass;
		}, eos_.ThreadSafe());

		double max_inv_dt = 0.0;
		for(std::size_t i = 0; i < n; ++i)
			max_inv_dt = std::max(max_inv_dt, inverse_dt[i]);
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &max_inv_dt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
		dt_ = max_inv_dt;
	}

	PointAccelFn grav_at_point_;
	PointPotentialFn phi_at_point_;
	EquationOfState const& eos_;
	RadiativeAccelCache const* rad_accel_cache_;
	Config cfg_;
	mutable double dt_ = 0.0;
	mutable std::vector<Vector3D> acc_buf_;
	mutable std::vector<double> individual_time_step_limits_;
};

} // namespace well_balanced_hse

#endif // WELL_BALANCED_HYDROSTATIC_RECONSTRUCTION_3D_HPP
