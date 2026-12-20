#include "CourantFriedrichsLewy.hpp"
#include "../../misc/utils.hpp"
#include "../../misc/lazy_list.hpp"
#include "VOLT/Host.hpp"
#include <limits>
#include <cmath>
#include <iostream>
#ifdef RICH_MPI
#include <mpi.h>
#endif

CourantFriedrichsLewy::CourantFriedrichsLewy(double cfl, double SourceCFL, SourceTerm3D const& source, 
	std::vector<std::string> no_calc, bool debug) :
	cfl_(cfl), sourcecfl_(SourceCFL), source_(source), no_calc_(no_calc), debug_(debug), first_try_(true), dt_(0), dt_first_(-1), dt_suggest_(0), last_time_(-10000)
{
	assert(cfl_ < 1 && "cfl number must be smaller than 1");
}

double CourantFriedrichsLewy::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
	const EquationOfState& eos, const vector<Vector3D>& face_velocities, const double time)
{
	double res = 0.001 * std::numeric_limits<double>::max();
	size_t const N = tess.GetPointNo();
	size_t loc = 0;
	bool raw_found = false;
	size_t const N_no_calc = no_calc_.size();
	std::vector<size_t> no_calc_indeces(N_no_calc);
	for(size_t i = 0; i <N_no_calc; ++i)
		no_calc_indeces[i] = binary_index_find(ComputationalCell3D::stickerNames, no_calc_[i]);
	if (N > 0)
	{
		// Each cell's time step on the host's threads, then the smallest, in order, as one loop over the cells finds it
		vector<double> cell_dt(N);
		vector<char> skipped(N, 0);
		VOLT::HostParallelFor("rich.hydro.timestep", N, [&](size_t i)
		{
			const ComputationalCell3D &cell = cells[i];
			if(std::any_of(no_calc_indeces.cbegin(), no_calc_indeces.cend(), [&cell](const size_t &idx){return cell.stickers[idx];}))
			{
				skipped[i] = 1;
				return;
			}
			double res_temp = 0;
			double c = 0;
#ifdef RICH_DEBUG
			try
			{
#endif
				c = eos.de2c(cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
#ifdef RICH_DEBUG
			}
			catch (UniversalError& eo)
			{
				eo.addEntry("Error in CFL", 0);
				eo.addEntry("Cell number", i);
				throw eo;
			}
#endif
			Vector3D const& v = cell.velocity;
			face_vec const& faces = tess.GetCellFaces(i);
			size_t const Nloop = faces.size();
			double max_face_area = 0;
			for (size_t j = 0; j < Nloop; ++j)
			{
				Vector3D n = tess.Normal(faces[j]);
				n *= 1.0 / fastabs(n);
				res_temp = fmax(res_temp, (c + std::abs(ScalarProd(n, v - face_velocities[faces[j]]))));
				max_face_area = std::max(max_face_area, tess.GetArea(faces[j]));
			}
			double cell_effective_radius = std::min(tess.GetWidth(i), tess.GetVolume(i) / max_face_area);
			cell_dt[i] = cell_effective_radius / res_temp;
		}, eos.ThreadSafe());
		for (size_t i = 0; i < N; ++i)
		{
			if (skipped[i] == 0 && cell_dt[i] < res)
			{
				res = cell_dt[i];
				loc = i;
				raw_found = true;
			}
		}
	}
	res *= cfl_;
	double old_res = res;
	double const source_inverse = source_.SuggestInverseTimeStep();
	res = 1.0 / std::max(source_inverse / sourcecfl_, 1.0 / res);
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
	double hydro_res = res;
	bool const was_first_try = first_try_;
	if (dt_first_ > 0 && (was_first_try || last_time_ == time))
	{
		res = std::min(res, dt_first_);
		first_try_ = false;
		if (!was_first_try && last_time_ == time)
			dt_first_ = -1;
	}
	else
	{
		first_try_ = false;
		dt_first_ = -1;
	}
	int rank = 0;
	int limiting_rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	struct { double val; int rank; } local_min{old_res, rank}, global_min;
	MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
	limiting_rank = global_min.rank;
#endif
	if (debug_ && rank == limiting_rank && raw_found && loc < N &&
		hydro_res < 0.9999 * dt_suggest_)
	{
		Vector3D const& v = cells[loc].velocity;
		double c = eos.dp2c(cells[loc].density, cells[loc].pressure, cells[loc].tracers, ComputationalCell3D::tracerNames);
		double source_inv = source_.SuggestInverseTimeStep();
		double dt_force = source_inv > 0 ? 1.0 / source_inv : -1;
		std::cout << "Min dt="<<res<<", cell ID " << cells[loc].ID << " width " << tess.GetWidth(loc) << " c "
			<< c << " cell v " << cells[loc].velocity.x << "," << cells[loc].velocity.y << "," << cells[loc].velocity.z <<" dt_org "<<old_res<<" dt_force "<<dt_force<<" dt_rad "<<dt_first_<<" density "<<cells[loc].density<<std::endl;
		std::cout<<"Location "<<tess.GetMeshPoint(loc)<<" CM "<<tess.GetCellCM(loc)<<std::endl;
		face_vec const& faces = tess.GetCellFaces(loc);
		size_t Nloop = faces.size();
		double max_face_area = 0;
		for (size_t j = 0; j < Nloop; ++j)
		{
			max_face_area = std::max(max_face_area, tess.GetArea(faces[j]));
			std::cout << " face_vel " << face_velocities[faces[j]] <<" dv= " <<fastabs(v - face_velocities[faces[j]]) << " ";
			Vector3D p1 = tess.GetMeshPoint(tess.GetFaceNeighbors(faces[j]).first);
			Vector3D p2 = tess.GetMeshPoint(tess.GetFaceNeighbors(faces[j]).second);
			std::cout<<"p1="<<p1.x<<","<<p1.y<<","<<p1.z<<" p2="<<p2.x<<","<<p2.y<<","<<p2.z<<std::endl;
			p1 = cells[tess.GetFaceNeighbors(faces[j]).first].velocity;
			p2 = cells[tess.GetFaceNeighbors(faces[j]).second].velocity;
			std::cout<<"v1="<<p1.x<<","<<p1.y<<","<<p1.z<<" |v1|="<<fastabs(p1)
			<<" v2="<<p2.x<<","<<p2.y<<","<<p2.z<<" |v2|="<<fastabs(p2)
			<<" A "<<tess.GetArea(faces[j])<<std::endl;
			if (point_velocities_)
			{
				size_t n1 = tess.GetFaceNeighbors(faces[j]).first;
				size_t n2 = tess.GetFaceNeighbors(faces[j]).second;
				if (n1 < point_velocities_->size() && n2 < point_velocities_->size())
					std::cout<<"pv1="<<(*point_velocities_)[n1]<<" pv2="<<(*point_velocities_)[n2]<<std::endl;
			}
		}
		double cell_effective_radius = std::min(tess.GetWidth(loc), tess.GetVolume(loc) / max_face_area);
		std::cout<<"cell_effective_radius "<<cell_effective_radius<<std::endl;
	}

	this->last_time_ = time;
	this->dt_ = res;
	this->dt_suggest_ = hydro_res;
	return res;
}

double CourantFriedrichsLewy::GetTimeStep(void) const
{
	return this->first_try_ ? this->dt_first_ : this->dt_;
}

void CourantFriedrichsLewy::SetTimeStep(double dt)
{
	dt_first_ = dt;
	first_try_ = true;
}

double CourantFriedrichsLewy::SuggestTimeStep(void) const
{
	return this->dt_suggest_;
}

void CourantFriedrichsLewy::CellTimeSteps(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const EquationOfState& eos,
	const vector<Vector3D>& face_velocities,
	vector<double>& limits,
	bool const include_source_limit) const
{
	std::size_t const N = tess.GetPointNo();
	limits.assign(N, std::numeric_limits<double>::infinity());
	std::vector<std::size_t> no_calc_indices(no_calc_.size());
	for(std::size_t i = 0; i < no_calc_.size(); ++i)
		no_calc_indices[i] = binary_index_find(ComputationalCell3D::stickerNames, no_calc_[i]);
	double const source_inverse =
		include_source_limit ? source_.SuggestInverseTimeStep() : 0;
	double const source_limit = source_inverse > 0 ?
		sourcecfl_ / source_inverse : std::numeric_limits<double>::infinity();
	std::size_t const count = std::min(N, cells.size());
	VOLT::HostParallelFor("rich.hydro.timestep", count, [&](std::size_t index)
	{
		const ComputationalCell3D& cell = cells[index];
		if(std::any_of(no_calc_indices.cbegin(), no_calc_indices.cend(),
			[&cell](std::size_t sticker){return cell.stickers[sticker];}))
			return;
		const double sound_speed = eos.de2c(cell.density, cell.internal_energy,
			cell.tracers, ComputationalCell3D::tracerNames);
		double signal_speed = 0;
		double maximum_face_area = 0;
		bool faces_valid = true;
		for(std::size_t face : tess.GetCellFaces(index))
		{
			if(face >= face_velocities.size())
			{
				faces_valid = false;
				break;
			}
			Vector3D normal = tess.Normal(face);
			normal *= 1.0 / fastabs(normal);
			signal_speed = std::max(signal_speed, sound_speed +
				std::abs(ScalarProd(normal, cell.velocity - face_velocities[face])));
			maximum_face_area = std::max(maximum_face_area, tess.GetArea(face));
		}
		double limit = source_limit;
		if(faces_valid && signal_speed > 0 && maximum_face_area > 0)
		{
			const double effective_radius = std::min(tess.GetWidth(index),
				tess.GetVolume(index) / maximum_face_area);
			limit = std::min(limit, cfl_ * effective_radius / signal_speed);
		}
		limits[index] = limit;
	}, eos.ThreadSafe());
}

void CourantFriedrichsLewy::SuggestIndividualTimeSteps(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const EquationOfState& eos,
	const vector<Vector3D>& face_velocities,
	double /*time*/,
	const IndividualStepContext& context,
	vector<double>& time_step_limits) const
{
	std::vector<double> source_limits(cells.size(), std::numeric_limits<double>::infinity());
	source_.SuggestIndividualTimeSteps(tess, cells, context, source_limits);
	std::size_t const active_count = context.active_indices.size();
	VOLT::HostParallelFor("rich.hydro.timestep", active_count, [&](std::size_t k)
	{
		std::size_t const index = context.active_indices[k];
		if(index < source_limits.size() && index < time_step_limits.size())
			time_step_limits[index] = std::min(time_step_limits[index],
				source_limits[index] * sourcecfl_);
	});
	std::vector<std::size_t> no_calc_indices(no_calc_.size());
	for(std::size_t i = 0; i < no_calc_.size(); ++i)
		no_calc_indices[i] = binary_index_find(ComputationalCell3D::stickerNames, no_calc_[i]);

	double const anchor = (context.anchor_time_step > 0.0 &&
		std::isfinite(context.anchor_time_step))
		? context.anchor_time_step
		: 0.0;

	bool const has_periodic = tess.HasPeriodic();
	std::size_t const owned_n = tess.GetPointNo();
	std::vector<std::size_t> periodic_state_index;
	if(has_periodic)
	{
		std::size_t const total_points = tess.GetTotalPointNumber();
		std::vector<unsigned char> filled_ghost(total_points, 0);
		for(auto const& entry : tess.GetIndicesInAllPoints())
			if(entry.first < total_points)
				filled_ghost[entry.first] = 1;
#ifdef RICH_MPI
		for(auto const& ghost_list : tess.GetGhostIndeces())
			for(std::size_t g : ghost_list)
				if(g < total_points)
					filled_ghost[g] = 1;
#endif
		periodic_state_index.assign(total_points, std::numeric_limits<std::size_t>::max());
		for(std::size_t p = 0; p < total_points; ++p)
		{
			if(p < owned_n || !tess.IsPointOutsideBox(p))
			{
				periodic_state_index[p] = p;
			}
			else if(tess.IsPeriodicImage(p))
			{
				if(filled_ghost[p] != 0 && p < cells.size())
				{
					periodic_state_index[p] = p;
				}
				else
				{
					std::size_t const physical = tess.ResolvePeriodicImageIndex(p);
					if(physical < owned_n)
						periodic_state_index[p] = physical;
				}
			}
		}
	}

	VOLT::HostParallelFor("rich.hydro.timestep", active_count, [&](std::size_t k)
	{
		std::size_t const index = context.active_indices[k];
		const ComputationalCell3D& cell = cells.at(index);
		if(std::any_of(no_calc_indices.cbegin(), no_calc_indices.cend(),
			[&cell](std::size_t sticker){return cell.stickers[sticker];}))
			return;

		const double sound_speed = eos.de2c(cell.density, cell.internal_energy,
			cell.tracers, ComputationalCell3D::tracerNames);
		double base_signal_speed = 0;
		double signal_speed = 0;
		double maximum_face_area = 0;
		const face_vec& faces = tess.GetCellFaces(index);
		for(std::size_t face : faces)
		{
			Vector3D normal = tess.Normal(face);
			normal *= 1.0 / fastabs(normal);
			double const base_face_speed = std::abs(ScalarProd(normal, cell.velocity - face_velocities.at(face)));
			double face_speed = base_face_speed;
			if(!tess.BoundaryFace(face))
			{
				auto const neighbors = tess.GetFaceNeighbors(face);
				std::size_t const other = neighbors.first == index ? neighbors.second : neighbors.first;
				std::size_t state_index = std::numeric_limits<std::size_t>::max();
				if(has_periodic)
				{
					if(other < periodic_state_index.size())
						state_index = periodic_state_index[other];
				}
				else if(other < cells.size() && !tess.IsPointOutsideBox(other))
				{
					state_index = other;
				}
				if(state_index < cells.size())
				{
					Vector3D const dv = cells[state_index].velocity - cell.velocity;
					double const outward_sign = neighbors.first == index ? 1.0 : -1.0;
					double const dv_n = outward_sign * ScalarProd(normal, dv);
					double const dv_sq = ScalarProd(dv, dv);
					double const dv_t_sq = dv_sq - dv_n * dv_n;
					double const dv_t = dv_t_sq > 0.0 ? fastsqrt(dv_t_sq) : 0.0;
					double const jump_speed = 0.75 * std::max(0.0, -dv_n) + 0.30 * dv_t;
					face_speed = std::max(face_speed, jump_speed);
				}
			}
			base_signal_speed = std::max(base_signal_speed, sound_speed + base_face_speed);
			signal_speed = std::max(signal_speed, sound_speed + face_speed);
			maximum_face_area = std::max(maximum_face_area, tess.GetArea(face));
		}
		double hydro_limit = std::numeric_limits<double>::infinity();
		if(signal_speed > 0 && maximum_face_area > 0)
		{
			const double effective_radius = std::min(tess.GetWidth(index),
				tess.GetVolume(index) / maximum_face_area);
			const double jump_hydro_limit = cfl_ * effective_radius / signal_speed;
			if(anchor > 0.0)
			{
				const double base_hydro_limit = base_signal_speed > 0
					? (cfl_ * effective_radius / base_signal_speed)
					: std::numeric_limits<double>::infinity();
				hydro_limit = base_hydro_limit < anchor
					? base_hydro_limit
					: std::max(anchor, jump_hydro_limit);
			}
			else
				hydro_limit = jump_hydro_limit;
		}
		time_step_limits.at(index) = std::min(time_step_limits.at(index),
			hydro_limit);
	}, eos.ThreadSafe());
}
