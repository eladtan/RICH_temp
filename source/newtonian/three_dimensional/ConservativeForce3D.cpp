#include "ConservativeForce3D.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#include "mpi/mpi_commands.hpp"
#endif

namespace
{
	// Safety factor for individual-timestep gravitational limits (dt_g = eta_g * sqrt(w / |g|)).
	// Leaves Global SuggestInverseTimeStep() / dt_ untouched (0 ULP Global).
	constexpr double kIndividualGravityEta = 0.25;

	void RequireOnEveryRank(bool valid, char const* message)
	{
#ifdef RICH_MPI
		int valid_on_every_rank = valid ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &valid_on_every_rank, 1, MPI_INT, MPI_MIN,
			MPI_COMM_WORLD);
		valid = valid_on_every_rank != 0;
#endif
		if(!valid)
			throw std::runtime_error(message);
	}

	void FillLocalPeriodicHydrostaticFlags(Tessellation3D const& tess, vector<unsigned char>& hydrostatic)
	{
		if(!tess.HasPeriodic())
			return;
		size_t const norg = tess.GetPointNo();
		size_t const total = tess.GetTotalPointNumber();
		if(hydrostatic.size() < total)
			hydrostatic.resize(total, 0);
		vector<unsigned char> mpi_ghost_mask(total, 0);
#ifdef RICH_MPI
		for(auto const& indices : tess.GetGhostIndeces())
			for(size_t index : indices)
				if(index < total)
					mpi_ghost_mask[index] = 1;
#endif
		for(size_t index = norg; index < total; ++index)
		{
			if(mpi_ghost_mask[index] != 0 || !tess.IsPeriodicImage(index))
				continue;
			size_t const physical = tess.ResolvePeriodicImageIndex(index);
			if(physical < norg)
				hydrostatic[index] = hydrostatic[physical];
		}
	}

	void SyncFullMeshHydrostaticFlags(Tessellation3D const& tess, vector<unsigned char>& hydrostatic)
	{
#ifdef RICH_MPI
		unsigned char const zero_flag = 0;
		MPI_exchange_data(tess, hydrostatic, true, 1, &zero_flag);
#endif
		FillLocalPeriodicHydrostaticFlags(tess, hydrostatic);
	}

	void SyncIndividualHydrostaticFlags(Tessellation3D const& tess, vector<unsigned char>& hydrostatic)
	{
		// Only genuine partial builds (subset of canonical cells or extra same-rank
		// supports) need canonical-map sync; full builds use direct MPI_exchange_data.
		// On a partial build, SyncPartialBuildDataWithoutCanonical leaves non-target
		// geometric supports at 0 (conservative non-hydrostatic default across
		// target-to-support faces).
		bool has_map = !tess.GetIndicesInAllPoints().empty();
		bool is_partial = (tess.GetPointNo() < tess.GetAllPointsNo()) ||
			(tess.GetIndicesInAllPoints().size() > tess.GetPointNo());
#ifdef RICH_MPI
		int flags[2] = {has_map ? 1 : 0, is_partial ? 1 : 0};
		MPI_Allreduce(MPI_IN_PLACE, flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		has_map = flags[0] != 0;
		is_partial = flags[1] != 0;
#endif
		if(has_map && is_partial)
		{
			tess.SyncPartialBuildDataWithoutCanonical(hydrostatic);
			FillLocalPeriodicHydrostaticFlags(tess, hydrostatic);
		}
		else
		{
			SyncFullMeshHydrostaticFlags(tess, hydrostatic);
		}
	}

	Vector3D MassFluxSymmetric(
		Tessellation3D const& tess,
		size_t point,
		vector<Conserved3D> const& fluxes,
		vector<unsigned char> const& hydrostatic)
	{
		Vector3D dm(0.0, 0.0, 0.0);
		Vector3D const center = tess.GetMeshPoint(point);
		face_vec const& faces = tess.GetCellFaces(point);
		size_t const Nfaces = faces.size();

		for (size_t i = 0; i < Nfaces; ++i)
		{
			size_t const face = faces[i];
			auto const neighbors = tess.GetFaceNeighbors(face);
			bool const is_first = (point == neighbors.first);
			size_t const other = is_first ? neighbors.second : neighbors.first;
			bool const face_hydrostatic = tess.BoundaryFace(face) ||
				(other < hydrostatic.size() && hydrostatic[other] != 0);
			if (!face_hydrostatic)
				continue;
			Vector3D const contrib = tess.GetArea(face) * fluxes[face].mass *
				(center - tess.GetMeshPoint(other));
			if (is_first)
				dm -= contrib;
			else
				dm += contrib;
		}
		return dm;
	}
}

ConservativeForce3D::ConservativeForce3D(const Acceleration3D& acc,bool mass_flux) : acc_(acc),mass_flux_(mass_flux),dt_(0) {}

ConservativeForce3D::~ConservativeForce3D(void) {}

void ConservativeForce3D::operator()(const Tessellation3D& tess,const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,const vector<Vector3D>& point_velocities,const double t,double dt,
	vector<Conserved3D> & extensives) const
{
	ApplyImpl(tess, cells, fluxes, point_velocities, t, dt, extensives, nullptr);
}

void ConservativeForce3D::ApplyWithStageEnergyExcess(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,
	const vector<Vector3D>& point_velocities,
	const double t,
	double dt,
	vector<Conserved3D>& extensives,
	vector<double>& stage_energy_excess) const
{
	if (stage_energy_excess.size() < tess.GetPointNo())
		throw std::logic_error(
			"ConservativeForce3D::ApplyWithStageEnergyExcess: stage energy excess size is smaller than local cell count");
	ApplyImpl(tess, cells, fluxes, point_velocities, t, dt, extensives, &stage_energy_excess);
}

void ConservativeForce3D::ApplyImpl(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,
	const vector<Vector3D>& point_velocities,
	const double t,
	double dt,
	vector<Conserved3D>& extensives,
	vector<double>* stage_energy_excess) const
{
	size_t N = tess.GetPointNo();
	acc_buf_.clear();
	acc_(tess, cells, fluxes, t, acc_buf_);
	dt_ = 0;
	size_t loc = 0;
	int rank = 0;
 #ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	vector<unsigned char> hydrostatic;
	if (mass_flux_)
	{
		hydrostatic.assign(N, 0);
		VOLT::HostParallelFor("rich.hydro.sources", N, [&](size_t i)
		{
			if ((fastabs(acc_buf_[i]) * tess.GetWidth(i) * cells[i].density) < (0.5 * cells[i].pressure))
				hydrostatic[i] = 1;
		});
		SyncFullMeshHydrostaticFlags(tess, hydrostatic);
	}
	// Each cell's update and inverse time step on the host's threads, then the largest, in order, as one loop over
	// the cells finds it
	vector<double> inverse_dt(N, 0.0);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](size_t i)
	{
		double const width = tess.GetWidth(i);
		if (width > 0.0)
			inverse_dt[i] = fastsqrt(fastabs(acc_buf_[i]) / width);
		Conserved3D& extensive = extensives[i];
		double const mass = extensive.mass;
		if (!(mass > 0.0))
			return;
		// Use the stage-start source mass rho*V matching acc_ so self-gravity
		// satisfies Newton's 3rd law and RK2 remains 2nd-order with mass fluxes.
		double const m_src = tess.GetVolume(i) * cells[i].density;
		Vector3D const dp = (m_src * dt) * acc_buf_[i];
		Vector3D const p_old = extensive.momentum;
		extensive.momentum += dp;
		if (mass_flux_ && hydrostatic[i] != 0)
		{
			double const part0 = m_src * ScalarProd(point_velocities[i], acc_buf_[i]);
			double const part1 = 0.5 * ScalarProd(MassFluxSymmetric(tess, i, fluxes, hydrostatic), acc_buf_[i]);
			extensive.energy += (part0 + part1) * dt;
			double const dE_int_mf = (m_src * ScalarProd(point_velocities[i] - cells[i].velocity, acc_buf_[i]) + part1) * dt;
			extensive.internal_energy += dE_int_mf;
		}
		else
		{
			double const dEk = ScalarProd(p_old + 0.5 * dp, dp) / mass;
			extensive.energy += dEk;
			if (stage_energy_excess != nullptr)
				(*stage_energy_excess)[i] += ScalarProd(p_old - mass * cells[i].velocity + 0.5 * dp, dp) / mass;
		}
	});
	for (size_t i = 0; i < N; ++i)
	{
		if (inverse_dt[i] > dt_)
		{
			dt_ = inverse_dt[i];
			loc = i;
		}
	}
	struct
		{
			double val;
			int mpi_id;
		}max_data;
		max_data.mpi_id = rank;
		// A rank without cells has none to report, so it enters the reduction
		// below every rank with cells; the reduced value is unchanged.
		max_data.val = N > 0 ? dt_ : -1.0;
	// The limiting cell, reported by rank 0 so that the line cannot split
	// another line rank 0 is writing.
	struct
	{
		unsigned long long id;
		double width;
		double radius;
		double acceleration;
		int valid;
	} report = {0, 0.0, 0.0, 0.0, 0};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &max_data, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    dt_ = std::max(max_data.val, 0.0);
#endif
    if(rank == max_data.mpi_id && N > 0)
        report = {static_cast<unsigned long long>(cells[loc].ID), tess.GetWidth(loc),
            fastabs(tess.GetMeshPoint(loc)), fastabs(acc_buf_[loc]), 1};
#ifdef RICH_MPI
    MPI_Bcast(&report, sizeof(report), MPI_BYTE, max_data.mpi_id, MPI_COMM_WORLD);
#endif
    if(rank == 0 && report.valid != 0 && RuntimeLogDetailed())
        std::cout<<"ConservativeForce3D dt ID "<<report.id<<" width "<<report.width<<" r "<<report.radius<<" acc "<<report.acceleration<<" next dt "<<dt_<<std::endl;

}

Acceleration3D::~Acceleration3D(void) {}

void Acceleration3D::EvaluateIndividualTargets(
	std::pair<Vector3D, Vector3D> const& /*bounds*/,
	vector<Vector3D> const& /*source_points*/,
	vector<double> const& /*source_masses*/,
	vector<std::uint64_t> const& /*source_ids*/,
	vector<Vector3D> const& /*target_points*/,
	vector<ComputationalCell3D> const& /*target_cells*/,
	double /*time*/,
	vector<Vector3D>& /*acc*/) const
{
	throw std::logic_error(
		"Acceleration provider does not support individual target evaluation");
}

double ConservativeForce3D::SuggestInverseTimeStep(void)const
{
	return dt_;
}

void ConservativeForce3D::ApplyIndividual(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,
	const vector<Vector3D>& point_velocities,
	double time,
	const IndividualStepContext& context,
	IndividualSourcePhase phase,
	vector<Conserved3D>& extensives) const
{
	auto require_on_every_rank = [](bool valid, char const* message)
	{
#ifdef RICH_MPI
		int valid_on_every_rank = valid ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &valid_on_every_rank, 1, MPI_INT, MPI_MIN,
			MPI_COMM_WORLD);
		valid = valid_on_every_rank != 0;
#endif
		if(!valid)
			throw std::runtime_error(message);
	};

	const std::size_t norg = tess.GetPointNo();
	bool active_indices_valid = true;
	for(std::size_t index : context.active_indices)
		if(index >= norg)
		{
			active_indices_valid = false;
			break;
		}
	require_on_every_rank(
		cells.size() >= norg && extensives.size() >= norg &&
		context.cell_time_steps.size() >= norg &&
		context.cached_accelerations.size() >= norg &&
		context.gravity_half_kick_pending.size() >= norg &&
		active_indices_valid &&
		(!mass_flux_ || (point_velocities.size() >= norg &&
			fluxes.size() >= tess.GetTotalFacesNumber())),
		"Individual conservative force has inconsistent event arrays or active indices");
	bool calculate_acceleration = phase != IndividualSourcePhase::FirstHalf;
	if(!calculate_acceleration)
		for(std::size_t index : context.active_indices)
			if(context.gravity_half_kick_pending[index] == 0)
			{
				calculate_acceleration = true;
				break;
			}
#ifdef RICH_MPI
	int calculate_on_any_rank = calculate_acceleration ? 1 : 0;
	MPI_Allreduce(MPI_IN_PLACE, &calculate_on_any_rank, 1, MPI_INT, MPI_MAX,
		MPI_COMM_WORLD);
	calculate_acceleration = calculate_on_any_rank != 0;
#endif

	if(calculate_acceleration)
	{
		individual_time_step_limits_.assign(
			norg, std::numeric_limits<double>::infinity());
		dt_ = 0;
		if(acc_.SupportsIndividualTargetEvaluation())
		{
			require_on_every_rank(
				context.gravity_source_points.size() ==
					context.gravity_source_masses.size() &&
				context.gravity_source_points.size() ==
					context.gravity_source_ids.size(),
				"Individual gravity source point/mass/ID counts differ");
			std::size_t const n_active = context.active_indices.size();
			vector<Vector3D> target_points(n_active);
			vector<ComputationalCell3D> target_cells(n_active);
			VOLT::HostParallelFor("rich.hydro.sources", n_active, [&](std::size_t target)
			{
				std::size_t const index = context.active_indices[target];
				target_points[target] = tess.GetCellCM(index);
				target_cells[target] = cells[index];
				double const volume = tess.GetVolume(index);
				if(volume > 0 && std::isfinite(volume))
					target_cells[target].density = extensives[index].mass / volume;
			});
			vector<Vector3D> target_accelerations;
			acc_.EvaluateIndividualTargets(tess.GetBoxCoordinates(),
				context.gravity_source_points, context.gravity_source_masses,
				context.gravity_source_ids,
				target_points, target_cells, time, target_accelerations);
			require_on_every_rank(
				target_accelerations.size() == n_active,
				"Acceleration provider returned the wrong active-target count");
			acc_buf_ = context.cached_accelerations;
			VOLT::HostParallelFor("rich.hydro.sources", n_active, [&](std::size_t target)
			{
				acc_buf_[context.active_indices[target]] =
					target_accelerations[target];
			});
		}
		else
		{
			vector<ComputationalCell3D> force_cells = cells;
			VOLT::HostParallelFor("rich.hydro.sources", norg, [&](std::size_t index)
			{
				double const volume = tess.GetVolume(index);
				if(volume > 0 && std::isfinite(volume))
					force_cells[index].density = extensives[index].mass / volume;
			});
			acc_buf_.clear();
			acc_(tess, force_cells, fluxes, time, acc_buf_);
			require_on_every_rank(acc_buf_.size() >= norg,
				"Acceleration provider returned too few individual accelerations");
		}
		std::size_t const n_active = context.active_indices.size();
		vector<double> active_inv_dt(n_active, 0.0);
		VOLT::HostParallelFor("rich.hydro.sources", n_active, [&](std::size_t target)
		{
			std::size_t const index = context.active_indices[target];
			const double acceleration = fastabs(acc_buf_[index]);
			if(acceleration <= 0)
				return;
			const double inverse_dt =
				fastsqrt(acceleration / tess.GetWidth(index));
			active_inv_dt[target] = inverse_dt;
			if(inverse_dt > 0)
				individual_time_step_limits_[index] = kIndividualGravityEta / inverse_dt;
		});
		for(std::size_t target = 0; target < n_active; ++target)
			dt_ = std::max(dt_, active_inv_dt[target]);
	}
	else
		acc_buf_ = context.cached_accelerations;

	const double fraction = phase == IndividualSourcePhase::Full ? 1.0 : 0.5;
	// FirstHalf runs with zero-initialized fluxes; use the pure kinetic kick
	// there (matching ApplyIndividualFirstHalfFromCache) so internal_energy is
	// not perturbed by uncompensated (w - v) . g work.
	bool const apply_mass_flux = mass_flux_ && phase != IndividualSourcePhase::FirstHalf;
	vector<unsigned char> hydrostatic;
	if(apply_mass_flux)
	{
		hydrostatic.assign(norg, 0);
		VOLT::HostParallelFor("rich.hydro.sources", norg, [&](std::size_t index)
		{
			if(fastabs(acc_buf_[index]) * tess.GetWidth(index) * cells[index].density <
				0.5 * cells[index].pressure)
				hydrostatic[index] = 1;
		});
		SyncIndividualHydrostaticFlags(tess, hydrostatic);
	}
	VOLT::HostParallelFor("rich.hydro.sources", context.active_indices.size(), [&](std::size_t target)
	{
		std::size_t const index = context.active_indices[target];
		if(calculate_acceleration)
			context.cached_accelerations[index] = acc_buf_[index];
		context.gravity_half_kick_pending[index] =
			phase == IndividualSourcePhase::FirstHalf ? 0 : 1;

		const double dt = fraction * context.cellTimeStep(index);
		Conserved3D& extensive = extensives[index];
		const double mass = extensive.mass;
		if(!(mass > 0.0))
			return;
		Vector3D const dv = acc_buf_[index] * dt;
		Vector3D const p_old = extensive.momentum;
		extensive.momentum += mass * dv;
		if(apply_mass_flux && hydrostatic[index] != 0)
		{
			const double part0 = mass *
				ScalarProd(point_velocities[index], acc_buf_[index]);
			const double part1 = 0.5 * ScalarProd(
				MassFluxSymmetric(tess, index, fluxes, hydrostatic), acc_buf_[index]);
			extensive.energy += (part0 + part1) * dt;
			const double dE_int_mf = (mass *
				ScalarProd(point_velocities[index] - cells[index].velocity, acc_buf_[index]) + part1) * dt;
			extensive.internal_energy += dE_int_mf;
		}
		else
		{
			double const dEk = ScalarProd(p_old + 0.5 * mass * dv, dv);
			extensive.energy += dEk;
		}
	});
}

bool ConservativeForce3D::IndividualFirstHalfNeedsGeometry(
	const IndividualStepContext& context) const
{
	// The mass-flux energy term reads face geometry; the cached kick does not.
	if(mass_flux_)
		return true;
	// A cell without a pending half kick has no cached acceleration for the
	// interval that is closing and must evaluate one on the interval-start
	// mesh, exactly as ApplyIndividual's FirstHalf branch does.
	for(std::size_t index : context.active_indices)
		if(index >= context.gravity_half_kick_pending.size() ||
		   index >= context.cached_accelerations.size() ||
		   context.gravity_half_kick_pending[index] == 0)
			return true;
	return false;
}

void ConservativeForce3D::ApplyIndividualFirstHalfFromCache(
	const vector<ComputationalCell3D>& cells,
	const vector<Vector3D>& /*point_velocities*/,
	double /*time*/,
	const IndividualStepContext& context,
	vector<Conserved3D>& extensives) const
{
	bool valid = !mass_flux_ && cells.size() == extensives.size() &&
		context.cell_time_steps.size() >= extensives.size() &&
		context.cached_accelerations.size() >= extensives.size() &&
		context.gravity_half_kick_pending.size() >= extensives.size();
	for(std::size_t index : context.active_indices)
		if(index >= extensives.size() ||
		   context.gravity_half_kick_pending[index] == 0)
		{
			valid = false;
			break;
		}
	RequireOnEveryRank(valid,
		"Individual conservative force cannot apply its first half from cache");
	// The same kick as ApplyIndividual's cached FirstHalf branch, on canonical
	// arrays and without a mesh: the energy change is the kinetic change.
	VOLT::HostParallelFor("rich.hydro.sources", context.active_indices.size(), [&](std::size_t target)
	{
		std::size_t const index = context.active_indices[target];
		Vector3D const& acceleration = context.cached_accelerations[index];
		context.gravity_half_kick_pending[index] = 0;
		const double dt = 0.5 * context.cellTimeStep(index);
		Conserved3D& extensive = extensives[index];
		const double mass = extensive.mass;
		if(!(mass > 0.0))
			return;
		Vector3D const dv = acceleration * dt;
		Vector3D const p_old = extensive.momentum;
		extensive.momentum += mass * dv;
		double const dEk = ScalarProd(p_old + 0.5 * mass * dv, dv);
		extensive.energy += dEk;
	});
}

void ConservativeForce3D::SuggestIndividualTimeSteps(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& /*cells*/,
	const IndividualStepContext& /*context*/,
	vector<double>& time_step_limits) const
{
	VOLT::HostParallelFor("rich.hydro.sources", tess.GetPointNo(), [&](std::size_t index)
	{
		double limit = std::numeric_limits<double>::infinity();
		if(index < individual_time_step_limits_.size())
			limit = individual_time_step_limits_[index];
		else if(index < acc_buf_.size())
		{
			double const magnitude = fastabs(acc_buf_[index]);
			if(magnitude > 0)
				limit = kIndividualGravityEta * fastsqrt(tess.GetWidth(index) / magnitude);
		}
		time_step_limits.at(index) = std::min(time_step_limits.at(index), limit);
	});
}

void ConservativeForce3D::RefreshIndividualAccelerations(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	double time,
	vector<Vector3D>& accelerations) const
{
	std::size_t const N = tess.GetPointNo();
	RequireOnEveryRank(cells.size() >= N && extensives.size() >= N,
		"Conservative-force acceleration refresh needs one entry per owned cell");
	// ApplyIndividual's evaluation with every owned cell as a target: sources
	// are the cells' centroids and masses on this mesh.
	RequireOnEveryRank(acc_.SupportsIndividualTargetEvaluation(),
		"Conservative-force acceleration refresh needs an acceleration with target evaluation");
	vector<Vector3D> points(N);
	vector<double> masses(N);
	vector<std::uint64_t> ids(N);
	vector<ComputationalCell3D> target_cells(N);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](std::size_t index)
	{
		points[index] = tess.GetCellCM(index);
		masses[index] = extensives[index].mass;
		ids[index] = static_cast<std::uint64_t>(cells[index].ID);
		target_cells[index] = cells[index];
		double const volume = tess.GetVolume(index);
		if(volume > 0 && std::isfinite(volume))
			target_cells[index].density = extensives[index].mass / volume;
	});
	vector<Vector3D> acceleration;
	acc_.EvaluateIndividualTargets(tess.GetBoxCoordinates(), points, masses,
		ids, points, target_cells, time, acceleration);
	RequireOnEveryRank(acceleration.size() == N,
		"Acceleration provider returned the wrong refreshed target count");
	accelerations.swap(acceleration);
}

void ConservativeForce3D::SynchronizedIndividualLimits(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	double time,
	vector<double>& limits,
	vector<Vector3D>& accelerations) const
{
	std::size_t const N = tess.GetPointNo();
	RequireOnEveryRank(limits.size() >= N,
		"Synchronized conservative-force limits need one entry per owned cell");
	RefreshIndividualAccelerations(tess, cells, extensives, time, accelerations);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](std::size_t index)
	{
		double const magnitude = fastabs(accelerations[index]);
		if(magnitude > 0)
		{
			double const inverse_dt = fastsqrt(magnitude / tess.GetWidth(index));
			if(inverse_dt > 0)
				limits[index] = std::min(limits[index], kIndividualGravityEta / inverse_dt);
		}
	});
}

ConstantAcceleration3D::ConstantAcceleration3D(Vector3D const g): g_(g){}

void ConstantAcceleration3D::operator()(const Tessellation3D& tess, 
	const vector<ComputationalCell3D>& /*cells*/, const vector<Conserved3D>& 
	/*fluxes*/, const double /*time*/, vector<Vector3D>& acc) const
{
	size_t const N = tess.GetPointNo();
	acc.resize(N);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](size_t i)
	{
		acc[i] = g_;
	});
}

void ConstantAcceleration3D::EvaluateIndividualTargets(
	std::pair<Vector3D, Vector3D> const& /*bounds*/,
	vector<Vector3D> const& /*source_points*/,
	vector<double> const& /*source_masses*/,
	vector<std::uint64_t> const& /*source_ids*/,
	vector<Vector3D> const& target_points,
	vector<ComputationalCell3D> const& /*target_cells*/,
	double /*time*/,
	vector<Vector3D>& acc) const
{
	std::size_t const N = target_points.size();
	acc.resize(N);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](std::size_t i)
	{
		acc[i] = g_;
	});
}
