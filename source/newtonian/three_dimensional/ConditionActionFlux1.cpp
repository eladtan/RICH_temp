#include "ConditionActionFlux1.hpp"
#include "Hllc3D.hpp"
#include "HllcKernels.hpp"
#include "LinearGauss3D.hpp"
#include "LinearGaussArrays.hpp"
#include "VOLT/VOLT.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

// The flat arrays of the flux kernel, kept between calls
struct ConditionActionFluxArrays
{
	TessellationStamp meshStamp; // the tessellation the normals (and actions that depend on it only) are from
	VOLT::vector<double> normals, faceVelocities, soundSpeeds, fluxes;
	VOLT::vector<std::uint8_t> action, aux, sideStatus, status;
	std::vector<std::uint8_t> actionKinds; // per action in the sequence: what the kernel does with it (FaceKind)

	// Compact O(M_f) arrays for CalculateIndividual (PredictPrimitives + FaceFluxes over activeFaces)
	VOLT::vector<double> indOrigValues, indValues;
	VOLT::vector<double> indPredCell, indPredSlope, indPredAccel, indPredTimeOffset;
	VOLT::vector<std::uint8_t> indPredMask, indPredStatus;
	VOLT::vector<double> indNormals, indFaceVelocities, indSoundSpeeds, indFluxes;
	VOLT::vector<std::uint8_t> indAction, indAux, indSideStatus, indStatus;
};

ConditionActionFlux1::ConditionActionFlux1(const vector<pair<const Condition3D*, const Action3D*> >& sequence,
	SpatialReconstruction3D const& interp) :
	sequence_(sequence),interp_(interp) {}

ConditionActionFlux1::~ConditionActionFlux1(void)
{}

namespace
{
	double directional_derivative(double vx, double vy, double vz,
		double dx, double dy, double dz)
	{
		return vx * dx + vy * dy + vz * dz;
	}

	void predict_primitive(ComputationalCell3D &face_value,
		const ComputationalCell3D &cell,
		const Slope3D &slope,
		const EquationOfState &eos,
		const Vector3D &face_velocity,
		const Vector3D &acceleration,
		double time_offset)
	{
		const double vx = cell.velocity.x - face_velocity.x;
		const double vy = cell.velocity.y - face_velocity.y;
		const double vz = cell.velocity.z - face_velocity.z;
		const double div_v = slope.xderivative.velocity.x +
			slope.yderivative.velocity.y + slope.zderivative.velocity.z;
		const double drho = -directional_derivative(vx, vy, vz,
			slope.xderivative.density, slope.yderivative.density,
			slope.zderivative.density) - cell.density * div_v;
		const Vector3D pressure_gradient(slope.xderivative.pressure,
			slope.yderivative.pressure, slope.zderivative.pressure);
		Vector3D dv;
		dv.x = -directional_derivative(vx, vy, vz,
			slope.xderivative.velocity.x, slope.yderivative.velocity.x,
			slope.zderivative.velocity.x) - pressure_gradient.x / cell.density;
		dv.y = -directional_derivative(vx, vy, vz,
			slope.xderivative.velocity.y, slope.yderivative.velocity.y,
			slope.zderivative.velocity.y) - pressure_gradient.y / cell.density;
		dv.z = -directional_derivative(vx, vy, vz,
			slope.xderivative.velocity.z, slope.yderivative.velocity.z,
			slope.zderivative.velocity.z) - pressure_gradient.z / cell.density;
		dv += acceleration;
		const double de = -directional_derivative(vx, vy, vz,
			slope.xderivative.internal_energy,
			slope.yderivative.internal_energy,
			slope.zderivative.internal_energy) -
			cell.pressure * div_v / cell.density;

		ComputationalCell3D candidate = face_value;
		double predictor_factor = 1;
		for(std::size_t attempt = 0; attempt < 20; ++attempt)
		{
			candidate.density = face_value.density +
				predictor_factor * time_offset * drho;
			candidate.velocity = face_value.velocity +
				predictor_factor * time_offset * dv;
			candidate.internal_energy = face_value.internal_energy +
				predictor_factor * time_offset * de;
			for(std::size_t tracer = 0; tracer < candidate.tracers.size(); ++tracer)
			{
				const double dq = -directional_derivative(vx, vy, vz,
					slope.xderivative.tracers[tracer],
					slope.yderivative.tracers[tracer],
					slope.zderivative.tracers[tracer]);
				candidate.tracers[tracer] = face_value.tracers[tracer] +
					predictor_factor * time_offset * dq;
			}

			bool const primitive_valid = candidate.density > 0 &&
				candidate.internal_energy > 0 &&
				std::isfinite(candidate.density) &&
				std::isfinite(candidate.internal_energy) &&
				std::isfinite(candidate.velocity.x) &&
				std::isfinite(candidate.velocity.y) &&
				std::isfinite(candidate.velocity.z);
			if(primitive_valid)
			{
				try
				{
					candidate.pressure = eos.de2p(candidate.density,
						candidate.internal_energy, candidate.tracers,
						ComputationalCell3D::tracerNames);
					if(candidate.pressure > 0 &&
					   std::isfinite(candidate.pressure))
					{
						face_value = candidate;
						return;
					}
				}
				catch(UniversalError&)
					{}
			}
			predictor_factor *= 0.5;
		}
		// The spatially reconstructed face state was already EOS-closed.  Keep it
		// when no admissible temporal correction can be found.
	}

	void choose_action(size_t face, const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
		const EquationOfState& eos, const Vector3D& face_velocity,
		const vector<pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*> >& sequence,
		Conserved3D &res, double time, std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values)
	{
		for (size_t i = 0; i < sequence.size(); ++i)
		{
			const pair<bool, bool> flag_aux = (*sequence[i].first)
				(face, tess, cells);
#ifdef RICH_DEBUG
			try
			{
#endif
				if (flag_aux.first)
				{
					(*sequence[i].second)(
						face, tess, face_velocity, cells, eos,
						flag_aux.second, res, time, face_values);
					return;
				}
#ifdef RICH_DEBUG
			}
			catch (UniversalError &eo)
			{
				eo.addEntry("Face number", face);
				size_t n0 = tess.GetFaceNeighbors(face).first;
				size_t n1 = tess.GetFaceNeighbors(face).second;
				eo.addEntry("Left cell density", cells[n0].density);
				eo.addEntry("Left cell pressure", cells[n0].pressure);
				eo.addEntry("Left cell Vx", cells[n0].velocity.x);
				eo.addEntry("Left cell Vy", cells[n0].velocity.y);
				eo.addEntry("Left cell Vz", cells[n0].velocity.z);
				eo.addEntry("Left cell internal energy", cells[n0].internal_energy);
				eo.addEntry("Left cell ID", cells[n0].ID);
				eo.addEntry("Right cell density", cells[n1].density);
				eo.addEntry("Right cell pressure", cells[n1].pressure);
				eo.addEntry("Right cell Vx", cells[n1].velocity.x);
				eo.addEntry("Right cell Vy", cells[n1].velocity.y);
				eo.addEntry("Right cell Vz", cells[n1].velocity.z);
				eo.addEntry("Right cell internal energy", cells[n1].internal_energy);
				eo.addEntry("Right cell ID", cells[n1].ID);
				throw;
			}
#endif
		}
		throw UniversalError("Error in ConditionActionFlux1");
	}
}

namespace
{
	// What the kernel does with a face's action: nothing (the face is computed on the host), RegularFlux3D or RigidWallFlux3D
	enum FaceKind : std::uint8_t
	{
		HostFace = 0,
		BulkFace,
		WallFace
	};

	constexpr std::size_t maxKernelActions = 8;
	constexpr std::uint8_t noAction = 255;

	enum PredStatus : std::uint8_t
	{
		PredNeedEos = 0, // attempt 0 primitive state is valid and needs eos.de2pArrays
		PredRetry = 1,   // attempt 0 failed validity or EOS; host runs full 20-attempt predict_primitive
		PredSkip = 2     // side is not time-predicted (boundary ghost or out of slopes range)
	};

	// Flat slope layout per predicted side:
	// [0..2]: density, [3..5]: pressure, [6..8]: internal_energy,
	// [9..11]: vx, [12..14]: vy, [15..17]: vz, [18 + 3*t .. 18 + 3*t + 2]: tracers[t]
	constexpr std::size_t predSlopeStride = 18 + 3 * MAX_TRACERS;
	constexpr std::size_t predFields = gauss::FirstTracer + MAX_TRACERS;

	void PackFaceSide(ComputationalCell3D const& c, double *out)
	{
		out[gauss::Density] = c.density;
		out[gauss::Pressure] = c.pressure;
		out[gauss::InternalEnergy] = c.internal_energy;
		out[gauss::VelocityX] = c.velocity.x;
		out[gauss::VelocityY] = c.velocity.y;
		out[gauss::VelocityZ] = c.velocity.z;
		out[gauss::SoundSpeed] = 0;
		out[gauss::TimeStep] = 0;
		for(std::size_t t = 0; t < MAX_TRACERS; ++t)
			out[gauss::FirstTracer + t] = c.tracers[t];
	}

	void PackPredSlope(Slope3D const& s, double *out)
	{
		out[0] = s.xderivative.density;
		out[1] = s.yderivative.density;
		out[2] = s.zderivative.density;
		out[3] = s.xderivative.pressure;
		out[4] = s.yderivative.pressure;
		out[5] = s.zderivative.pressure;
		out[6] = s.xderivative.internal_energy;
		out[7] = s.yderivative.internal_energy;
		out[8] = s.zderivative.internal_energy;
		out[9] = s.xderivative.velocity.x;
		out[10] = s.yderivative.velocity.x;
		out[11] = s.zderivative.velocity.x;
		out[12] = s.xderivative.velocity.y;
		out[13] = s.yderivative.velocity.y;
		out[14] = s.zderivative.velocity.y;
		out[15] = s.xderivative.velocity.z;
		out[16] = s.yderivative.velocity.z;
		out[17] = s.zderivative.velocity.z;
		for(std::size_t t = 0; t < MAX_TRACERS; ++t)
		{
			out[18 + 3 * t] = s.xderivative.tracers[t];
			out[18 + 3 * t + 1] = s.yderivative.tracers[t];
			out[18 + 3 * t + 2] = s.zderivative.tracers[t];
		}
	}

	void UnpackPredictedSide(const double *in, ComputationalCell3D &c)
	{
		c.density = in[gauss::Density];
		c.pressure = in[gauss::Pressure];
		c.internal_energy = in[gauss::InternalEnergy];
		c.velocity.x = in[gauss::VelocityX];
		c.velocity.y = in[gauss::VelocityY];
		c.velocity.z = in[gauss::VelocityZ];
		for(std::size_t t = 0; t < MAX_TRACERS; ++t)
			c.tracers[t] = in[gauss::FirstTracer + t];
	}

	bool FluxesRunSerial()
	{
		return VOLT::detail::Effective("rich.hydro.fluxes", false).backend == VOLT::Backend::Serial;
	}

	bool IsValidIndividualSide(ComputationalCell3D const& c)
	{
		return (c.density > 0) && (c.pressure > 0) && (c.internal_energy > 0) &&
			std::isfinite(c.density) && std::isfinite(c.pressure) && std::isfinite(c.internal_energy);
	}

	// MUSCL-Hancock temporal predictor (attempt 0, predictor_factor = 1) over 2 * M_f active face sides
	struct PredictPrimitives
	{
		const double *original = nullptr;       // predFields per side
		const double *cellData = nullptr;       // 5 per side: density, pressure, vx, vy, vz
		const double *slopeData = nullptr;      // predSlopeStride per side
		const double *faceVelocities = nullptr; // 3 per active face (index s / 2)
		const double *accelerations = nullptr;  // 3 per side
		const double *timeOffsets = nullptr;    // 1 per side
		const std::uint8_t *mask = nullptr;     // 1 per side (1 = predict, 0 = copy original)
		double *candidate = nullptr;            // predFields per side
		std::uint8_t *predStatus = nullptr;     // 1 per side (PredStatus)

		VOLT_INLINE_FUNCTION void operator()(std::size_t s) const
		{
			const double *orig = this->original + s * predFields;
			double *cand = this->candidate + s * predFields;
			if(this->mask[s] == 0)
			{
				for(std::size_t f = 0; f < predFields; ++f)
					cand[f] = orig[f];
				this->predStatus[s] = PredSkip;
				return;
			}
			const std::size_t k = s / 2;
			const double *fv = this->faceVelocities + 3 * k;
			const double *cell = this->cellData + 5 * s;
			const double *sl = this->slopeData + s * predSlopeStride;
			const double *acc = this->accelerations + 3 * s;

			const double cell_d = cell[0];
			const double cell_p = cell[1];
			const double vx = cell[2] - fv[0];
			const double vy = cell[3] - fv[1];
			const double vz = cell[4] - fv[2];

			const double div_v = sl[9] + sl[13] + sl[17];
			const double drho = -(vx * sl[0] + vy * sl[1] + vz * sl[2]) - cell_d * div_v;
			const double dvx = (-(vx * sl[9] + vy * sl[10] + vz * sl[11]) - sl[3] / cell_d) + acc[0];
			const double dvy = (-(vx * sl[12] + vy * sl[13] + vz * sl[14]) - sl[4] / cell_d) + acc[1];
			const double dvz = (-(vx * sl[15] + vy * sl[16] + vz * sl[17]) - sl[5] / cell_d) + acc[2];
			const double de = -(vx * sl[6] + vy * sl[7] + vz * sl[8]) - cell_p * div_v / cell_d;

			const double dt = this->timeOffsets[s];
			const double rho = orig[gauss::Density] + dt * drho;
			const double uvx = orig[gauss::VelocityX] + dt * dvx;
			const double uvy = orig[gauss::VelocityY] + dt * dvy;
			const double uvz = orig[gauss::VelocityZ] + dt * dvz;
			const double ie = orig[gauss::InternalEnergy] + dt * de;

			cand[gauss::Density] = rho;
			cand[gauss::Pressure] = orig[gauss::Pressure];
			cand[gauss::InternalEnergy] = ie;
			cand[gauss::VelocityX] = uvx;
			cand[gauss::VelocityY] = uvy;
			cand[gauss::VelocityZ] = uvz;
			cand[gauss::SoundSpeed] = 0;
			cand[gauss::TimeStep] = 0;
			for(std::size_t t = 0; t < MAX_TRACERS; ++t)
			{
				const double *ts = sl + 18 + 3 * t;
				const double dq = -(vx * ts[0] + vy * ts[1] + vz * ts[2]);
				cand[gauss::FirstTracer + t] = orig[gauss::FirstTracer + t] + dt * dq;
			}
			const bool valid = rho > 0 && ie > 0 &&
				VOLT::IsFinite(rho) && VOLT::IsFinite(ie) &&
				VOLT::IsFinite(uvx) && VOLT::IsFinite(uvy) && VOLT::IsFinite(uvz);
			this->predStatus[s] = valid ? PredNeedEos : PredRetry;
		}
	};

	// Each face's flux by HLLC, as RegularFlux3D and RigidWallFlux3D with Hllc3D compute it
	struct FaceFluxes
	{
		const double *values = nullptr; // LinearGauss3D's face sides, `fields` each
		std::size_t fields = 0;
		const std::uint8_t *sideStatus = nullptr; // per side: not 0 if the side or its sound speed is missing
		const double *soundSpeeds = nullptr; // per side
		const double *normals = nullptr; // 3 per face
		const double *faceVelocities = nullptr; // 3 per face
		const std::uint8_t *action = nullptr; // per face: its index in the sequence
		const std::uint8_t *aux = nullptr; // per face: the condition's auxiliary flag
		std::uint8_t kinds[maxKernelActions] = {};
		double gammas[maxKernelActions] = {};
		double *fluxes = nullptr; // 5 per face: mass, momentum, energy
		std::uint8_t *status = nullptr; // per face: 0 if computed here

		VOLT_INLINE_FUNCTION hllc::Primitive Side(std::size_t face, std::size_t side) const
		{
			const double *v = this->values + (2 * face + side) * this->fields;
			return hllc::Primitive{v[gauss::Density], v[gauss::Pressure], v[gauss::InternalEnergy], v[gauss::VelocityX],
				v[gauss::VelocityY], v[gauss::VelocityZ]};
		}

		VOLT_INLINE_FUNCTION void operator()(std::size_t face) const
		{
			this->status[face] = 1;
			const std::uint8_t a = this->action[face];
			if(a >= maxKernelActions or this->kinds[a] == HostFace)
			{
				return;
			}
			const double nx = this->normals[3 * face], ny = this->normals[3 * face + 1], nz = this->normals[3 * face + 2];
			hllc::Primitive left, right;
			double cl = 0, cr = 0;
			if(this->kinds[a] == WallFace)
			{
				// the face's own side on both sides of the wall, mirrored on the ghost's
				const std::size_t own = this->aux[face] ? 0 : 1;
				if(this->sideStatus[2 * face + own] != 0)
				{
					return;
				}
				(own == 0 ? left : right) = this->Side(face, own);
				hllc::RigidWallStates(left, right, own == 0, [nx, ny, nz](hllc::Primitive &state) {
					hllc::Reflect(state.vx, state.vy, state.vz, nx, ny, nz);
				});
				cl = this->soundSpeeds[2 * face + own];
				cr = cl;
			}
			else
			{
				if(this->sideStatus[2 * face] != 0 or this->sideStatus[2 * face + 1] != 0)
				{
					return;
				}
				left = this->Side(face, 0);
				right = this->Side(face, 1);
				cl = this->soundSpeeds[2 * face];
				cr = this->soundSpeeds[2 * face + 1];
			}
			const double velocity = hllc::NormalVelocity(nx, ny, nz, this->faceVelocities[3 * face],
				this->faceVelocities[3 * face + 1], this->faceVelocities[3 * face + 2]);
			hllc::Flux flux;
			hllc::Primitive local_left, local_right;
			hllc::WaveSpeeds ws;
			double frame_velocity = 0;
			if(hllc::Solve(left, right, velocity, nx, ny, nz, cl, cr, this->gammas[a], flux, local_left, local_right, ws,
				frame_velocity) != hllc::Ok)
			{
				return;
			}
			double *out = this->fluxes + 5 * face;
			out[0] = flux.mass;
			out[1] = flux.mx;
			out[2] = flux.my;
			out[3] = flux.mz;
			out[4] = flux.energy;
			this->status[face] = 0;
		}
	};
}

void ConditionActionFlux1::CalculateIndividual(
	vector<Conserved3D>& fluxes,
	const Tessellation3D& tess,
	const vector<Vector3D>& face_velocities,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& /*extensives*/,
	const EquationOfState& eos,
	const IndividualStepContext& context,
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& face_values) const
{
	const std::size_t faces = tess.GetTotalFacesNumber();
	for(std::size_t i = 0; i < sequence_.size(); ++i)
		sequence_[i].second->Reset(faces);
	if(dynamic_cast<LinearGauss3D const*>(&interp_) == nullptr)
		face_values.clear();
	interp_.InterpolateIndividual(tess, cells, context.event_time, context.active_mask, face_values);
	if(fluxes.size() != faces)
		fluxes.assign(faces, Conserved3D());

	const std::size_t norg = context.active_mask.size();
	const std::size_t owned_cell_count = tess.GetPointNo();
	std::vector<std::uint8_t> active_flags(faces, 0);
	VOLT::HostParallelFor("rich.hydro.fluxes", faces, [&](std::size_t face)
	{
		const auto neighbors = tess.GetFaceNeighbors(face);
		const bool first_active = neighbors.first < norg && context.isActive(neighbors.first);
		const bool second_active = neighbors.second < norg && context.isActive(neighbors.second);
		if(first_active || second_active)
			active_flags[face] = 1;
	});
	std::vector<std::size_t> activeFaces;
	for(std::size_t face = 0; face < faces; ++face)
		if(active_flags[face] != 0)
			activeFaces.push_back(face);
	const std::size_t Mf = activeFaces.size();
	if(Mf == 0)
		return;

	if(FluxesRunSerial())
	{
		arrays_.reset();
		const std::vector<Slope3D>* slopes = interp_.GetSlopesForTimePrediction();
		const std::size_t slopesSize = slopes != nullptr ? slopes->size() : 0;
		for(std::size_t k = 0; k < Mf; ++k)
		{
			const std::size_t face = activeFaces[k];
			const auto neighbors = tess.GetFaceNeighbors(face);
			const double face_dt = (neighbors.first < norg && neighbors.second < norg)
				? context.hydroFaceTimeStep(neighbors.first, neighbors.second)
				: (neighbors.first < norg ? context.cellTimeStep(neighbors.first) : context.cellTimeStep(neighbors.second));
			const double midpoint_time = context.event_time - 0.5 * face_dt;
			if(slopes != nullptr)
			{
				const bool boundary_face = tess.BoundaryFace(face);
				auto predict_side = [&](std::size_t idx, std::size_t fallback_idx, ComputationalCell3D &fv_side)
				{
					if(idx >= slopesSize || (boundary_face && idx >= owned_cell_count))
						return;
					const std::size_t source = idx < norg ? idx : fallback_idx;
					const Vector3D acc = source < context.cached_accelerations.size()
						? context.cached_accelerations[source] : Vector3D();
					const double time_offset = source < context.primitive_ticks.size()
						? midpoint_time - (context.time_origin + context.time_quantum *
							static_cast<double>(context.primitive_ticks[source]))
						: 0.5 * face_dt;
					predict_primitive(fv_side, cells[idx], (*slopes)[idx], eos, face_velocities[face], acc, time_offset);
				};
				predict_side(neighbors.first, neighbors.second, face_values[face].first);
				predict_side(neighbors.second, neighbors.first, face_values[face].second);
			}
			if(!IsValidIndividualSide(face_values[face].first) || !IsValidIndividualSide(face_values[face].second))
				throw UniversalError("Bad input to individual flux calculator");
			choose_action(face, tess, cells, eos, face_velocities[face], sequence_,
				fluxes[face], midpoint_time, face_values[face]);
		}
		return;
	}

	std::vector<double> activeFaceDt(Mf, 0);
	VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
	{
		const std::size_t face = activeFaces[k];
		const auto neighbors = tess.GetFaceNeighbors(face);
		if(neighbors.first < norg && neighbors.second < norg)
			activeFaceDt[k] = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
		else if(neighbors.first < norg)
			activeFaceDt[k] = context.cellTimeStep(neighbors.first);
		else
			activeFaceDt[k] = context.cellTimeStep(neighbors.second);
	});

	if(!arrays_)
		arrays_ = std::make_shared<ConditionActionFluxArrays>();
	ConditionActionFluxArrays &data = *arrays_;

	data.indFaceVelocities.resize(3 * Mf, VOLT::uninitialized);
	VOLT::vector<double> &indFaceVel = data.indFaceVelocities;
	VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
	{
		const std::size_t face = activeFaces[k];
		indFaceVel[3 * k] = face_velocities[face].x;
		indFaceVel[3 * k + 1] = face_velocities[face].y;
		indFaceVel[3 * k + 2] = face_velocities[face].z;
	});

	const std::vector<Slope3D>* slopes = interp_.GetSlopesForTimePrediction();
	if(slopes != nullptr)
	{
		const std::size_t sidesNum = 2 * Mf;
		data.indOrigValues.resize(sidesNum * predFields, VOLT::uninitialized);
		data.indPredCell.resize(sidesNum * 5, VOLT::uninitialized);
		data.indPredSlope.resize(sidesNum * predSlopeStride, VOLT::uninitialized);
		data.indPredAccel.resize(sidesNum * 3, VOLT::uninitialized);
		data.indPredTimeOffset.resize(sidesNum, VOLT::uninitialized);
		data.indPredMask.resize(sidesNum, VOLT::uninitialized);
		data.indValues.clear();
		data.indValues.resize(sidesNum * predFields, VOLT::uninitialized);
		data.indPredStatus.clear();
		data.indPredStatus.resize(sidesNum, VOLT::uninitialized);

		VOLT::vector<double> &origValues = data.indOrigValues;
		VOLT::vector<double> &predCell = data.indPredCell;
		VOLT::vector<double> &predSlope = data.indPredSlope;
		VOLT::vector<double> &predAccel = data.indPredAccel;
		VOLT::vector<double> &predOffset = data.indPredTimeOffset;
		VOLT::vector<std::uint8_t> &predMask = data.indPredMask;
		const std::size_t slopesSize = slopes->size();
		VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
		{
			const std::size_t face = activeFaces[k];
			const auto neighbors = tess.GetFaceNeighbors(face);
			const bool boundary_face = tess.BoundaryFace(face);
			const double face_dt = activeFaceDt[k];
			const double midpoint_time = context.event_time - 0.5 * face_dt;
			auto pack_side = [&](std::size_t side, std::size_t idx, std::size_t fallback_idx,
				ComputationalCell3D const& fv_side)
			{
				const std::size_t s = 2 * k + side;
				PackFaceSide(fv_side, origValues.data() + s * predFields);
				// Physical boundary ghosts have no cell-centred primitive state.
				// Their face state is supplied by the boundary reconstruction/action.
				const bool do_predict = (idx < slopesSize) && (!boundary_face || idx < owned_cell_count);
				predMask[s] = do_predict ? 1 : 0;
				if(!do_predict)
					return;
				double *cd = predCell.data() + 5 * s;
				cd[0] = cells[idx].density;
				cd[1] = cells[idx].pressure;
				cd[2] = cells[idx].velocity.x;
				cd[3] = cells[idx].velocity.y;
				cd[4] = cells[idx].velocity.z;
				PackPredSlope((*slopes)[idx], predSlope.data() + s * predSlopeStride);
				const std::size_t source = idx < norg ? idx : fallback_idx;
				const Vector3D acc = source < context.cached_accelerations.size()
					? context.cached_accelerations[source] : Vector3D();
				predAccel[3 * s] = acc.x;
				predAccel[3 * s + 1] = acc.y;
				predAccel[3 * s + 2] = acc.z;
				predOffset[s] = source < context.primitive_ticks.size()
					? midpoint_time - (context.time_origin + context.time_quantum *
						static_cast<double>(context.primitive_ticks[source]))
					: 0.5 * face_dt;
			};
			pack_side(0, neighbors.first, neighbors.second, face_values[face].first);
			pack_side(1, neighbors.second, neighbors.first, face_values[face].second);
		});

		// VOLT Stage: MUSCL-Hancock attempt-0 temporal prediction over 2 * M_f active face sides
		{
			VOLT::Stage stage("rich.hydro.fluxes");
			PredictPrimitives predKernel;
			predKernel.original = stage.Read(data.indOrigValues).data();
			predKernel.cellData = stage.Read(data.indPredCell).data();
			predKernel.slopeData = stage.Read(data.indPredSlope).data();
			predKernel.faceVelocities = stage.Read(data.indFaceVelocities).data();
			predKernel.accelerations = stage.Read(data.indPredAccel).data();
			predKernel.timeOffsets = stage.Read(data.indPredTimeOffset).data();
			predKernel.mask = stage.Read(data.indPredMask).data();
			predKernel.candidate = stage.Write(data.indValues).data();
			predKernel.predStatus = stage.Write(data.indPredStatus).data();
			stage.For(sidesNum, predKernel);
		}

		// EOS closure for all valid attempt-0 predicted sides
		EosArrays de2p(data.indValues, data.indValues, &data.indPredStatus);
		de2p.n = sidesNum;
		de2p.stride = predFields;
		de2p.density = gauss::Density;
		de2p.second = gauss::InternalEnergy;
		de2p.tracers = gauss::FirstTracer;
		de2p.tracersNum = MAX_TRACERS;
		de2p.tracerNames = &ComputationalCell3D::tracerNames;
		de2p.resultOffset = gauss::Pressure;
		de2p.resultStride = predFields;
		de2p.failure = PredRetry;
		de2p.feature = "rich.hydro.fluxes";
		eos.de2pArrays(de2p);

		// Unpack accepted attempt-0 predictions to face_values and mark rare sides needing 20-retry host fallback
		const VOLT::vector<double> &candValues = data.indValues;
		const VOLT::vector<std::uint8_t> &predStatuses = data.indPredStatus;
		std::vector<std::uint8_t> needsRetry(sidesNum, 0);
		std::atomic<int> anyRetry{0};
		VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
		{
			const std::size_t face = activeFaces[k];
			for(std::size_t side = 0; side < 2; ++side)
			{
				const std::size_t s = 2 * k + side;
				const std::uint8_t st = predStatuses[s];
				if(st == PredSkip)
					continue;
				const double *cand = candValues.data() + s * predFields;
				if(st == PredNeedEos && cand[gauss::Pressure] > 0 && std::isfinite(cand[gauss::Pressure]))
				{
					ComputationalCell3D &fv_side = side == 0 ? face_values[face].first : face_values[face].second;
					UnpackPredictedSide(cand, fv_side);
				}
				else
				{
					needsRetry[s] = 1;
					anyRetry.store(1, std::memory_order_relaxed);
				}
			}
		});

		if(anyRetry.load(std::memory_order_relaxed) != 0)
		{
			VOLT::vector<double> &indValuesWrite = data.indValues;
			const VOLT::vector<double> &predAccelRead = data.indPredAccel;
			const VOLT::vector<double> &predOffsetRead = data.indPredTimeOffset;
			VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
			{
				if(needsRetry[2 * k] == 0 && needsRetry[2 * k + 1] == 0)
					return;
				const std::size_t face = activeFaces[k];
				const auto neighbors = tess.GetFaceNeighbors(face);
				for(std::size_t side = 0; side < 2; ++side)
				{
					const std::size_t s = 2 * k + side;
					if(needsRetry[s] == 0)
						continue;
					const std::size_t idx = side == 0 ? neighbors.first : neighbors.second;
					ComputationalCell3D &fv_side = side == 0 ? face_values[face].first : face_values[face].second;
					const Vector3D acc(predAccelRead[3 * s], predAccelRead[3 * s + 1], predAccelRead[3 * s + 2]);
					predict_primitive(fv_side, cells[idx], (*slopes)[idx], eos, face_velocities[face],
						acc, predOffsetRead[s]);
					PackFaceSide(fv_side, indValuesWrite.data() + s * predFields);
				}
			}, eos.ThreadSafe());
		}
	}
	else
	{
		data.indValues.resize(2 * Mf * predFields, VOLT::uninitialized);
		VOLT::vector<double> &indValuesWrite = data.indValues;
		VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
		{
			const std::size_t face = activeFaces[k];
			PackFaceSide(face_values[face].first, indValuesWrite.data() + (2 * k) * predFields);
			PackFaceSide(face_values[face].second, indValuesWrite.data() + (2 * k + 1) * predFields);
		});
	}

	// Determine whether the HLLC VOLT kernel applies to any action in sequence_
	FaceFluxes kernel;
	bool anyKernelAction = false;
	for(std::size_t i = 0; i < sequence_.size() && i < maxKernelActions; ++i)
	{
		const RiemannSolver3D *rs = nullptr;
		if(const RegularFlux3D *regular = dynamic_cast<const RegularFlux3D*>(sequence_[i].second))
		{
			rs = &regular->GetRiemannSolver();
			kernel.kinds[i] = BulkFace;
		}
		else if(const RigidWallFlux3D *wall = dynamic_cast<const RigidWallFlux3D*>(sequence_[i].second))
		{
			rs = &wall->GetRiemannSolver();
			kernel.kinds[i] = WallFace;
		}
		const Hllc3D *hllc = dynamic_cast<const Hllc3D*>(rs);
		if(hllc == nullptr)
		{
			kernel.kinds[i] = HostFace;
			continue;
		}
		kernel.gammas[i] = hllc->GetIterationFactor();
		anyKernelAction = true;
	}
	const LinearGauss3D *gauss = dynamic_cast<const LinearGauss3D*>(&interp_);
	LinearGaussArrays *sides = gauss != nullptr ? gauss->GetArrays() : nullptr;
	const bool useKernel = anyKernelAction && !(sides != nullptr && sides->sr) && face_velocities.size() >= faces;

	std::vector<std::uint8_t> badInput(Mf, 0);
	data.indSideStatus.resize(2 * Mf, VOLT::uninitialized);
	VOLT::vector<std::uint8_t> &indSideStatus = data.indSideStatus;
	VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
	{
		const std::size_t face = activeFaces[k];
		const bool valid = IsValidIndividualSide(face_values[face].first) &&
			IsValidIndividualSide(face_values[face].second);
		badInput[k] = valid ? 0 : 1;
		indSideStatus[2 * k] = valid ? 0 : 1;
		indSideStatus[2 * k + 1] = valid ? 0 : 1;
	});

	if(useKernel)
	{
		data.actionKinds.assign(kernel.kinds, kernel.kinds + maxKernelActions);

		// Compute compact normals and actions strictly over activeFaces (O(M_f), no full-mesh O(N_f) repack on partial builds)
		data.indNormals.resize(3 * Mf, VOLT::uninitialized);
		data.indAction.resize(Mf, VOLT::uninitialized);
		data.indAux.resize(Mf, VOLT::uninitialized);
		VOLT::vector<double> &indNormals = data.indNormals;
		VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
		{
			const std::size_t face = activeFaces[k];
			const Vector3D normal = normalize(tess.Normal(face));
			indNormals[3 * k] = normal.x;
			indNormals[3 * k + 1] = normal.y;
			indNormals[3 * k + 2] = normal.z;
		});
		VOLT::vector<std::uint8_t> &indAction = data.indAction;
		VOLT::vector<std::uint8_t> &indAux = data.indAux;
		VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
		{
			const std::size_t face = activeFaces[k];
			indAction[k] = noAction;
			indAux[k] = 0;
			for(std::size_t i = 0; i < sequence_.size(); ++i)
			{
				const pair<bool, bool> flag_aux = (*sequence_[i].first)(face, tess, cells);
				if(flag_aux.first)
				{
					indAction[k] = i < maxKernelActions ? static_cast<std::uint8_t>(i) : noAction;
					indAux[k] = flag_aux.second ? 1 : 0;
					break;
				}
			}
		}, ConditionsThreadSafe());

		data.indSoundSpeeds.resize(2 * Mf);
		data.indFluxes.clear();
		data.indFluxes.resize(5 * Mf, VOLT::uninitialized);
		data.indStatus.clear();
		data.indStatus.resize(Mf, VOLT::uninitialized);

		EosArrays dp2c(data.indValues, data.indSoundSpeeds, &data.indSideStatus);
		dp2c.n = 2 * Mf;
		dp2c.stride = predFields;
		dp2c.density = gauss::Density;
		dp2c.second = gauss::Pressure;
		dp2c.tracers = gauss::FirstTracer;
		dp2c.tracersNum = MAX_TRACERS;
		dp2c.tracerNames = &ComputationalCell3D::tracerNames;
		dp2c.feature = "rich.hydro.fluxes";
		eos.dp2cArrays(dp2c);

		VOLT::Stage stage("rich.hydro.fluxes");
		kernel.values = stage.Read(data.indValues).data();
		kernel.fields = predFields;
		kernel.sideStatus = stage.Read(data.indSideStatus).data();
		kernel.soundSpeeds = stage.Read(data.indSoundSpeeds).data();
		kernel.normals = stage.Read(data.indNormals).data();
		kernel.faceVelocities = stage.Read(data.indFaceVelocities).data();
		kernel.action = stage.Read(data.indAction).data();
		kernel.aux = stage.Read(data.indAux).data();
		kernel.fluxes = stage.Write(data.indFluxes).data();
		kernel.status = stage.Write(data.indStatus).data();
		stage.For(Mf, kernel);
	}

	enum : std::uint8_t { KernelDone = 0, BadInput, HostAction };
	std::vector<std::uint8_t> remaining(Mf);
	const VOLT::vector<std::uint8_t> &indStatusRead = data.indStatus;
	const VOLT::vector<double> &indFluxesRead = data.indFluxes;
	const VOLT::vector<std::uint8_t> &indActionRead = data.indAction;
	const VOLT::vector<std::uint8_t> &indAuxRead = data.indAux;
	const std::uint8_t *kernelStatus = useKernel ? indStatusRead.data() : nullptr;
	const double *kernelFluxes = useKernel ? indFluxesRead.data() : nullptr;
	const std::uint8_t *kernelActions = useKernel ? indActionRead.data() : nullptr;
	const std::uint8_t *kernelAux = useKernel ? indAuxRead.data() : nullptr;
	VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
	{
		if(badInput[k] != 0)
		{
			remaining[k] = BadInput;
			return;
		}
		if(!useKernel || kernelStatus[k] != 0)
		{
			remaining[k] = HostAction;
			return;
		}
		remaining[k] = KernelDone;
		const std::size_t face = activeFaces[k];
		const double *f = kernelFluxes + 5 * k;
		Conserved3D &res = fluxes[face];
		res = Conserved3D();
		res.mass = f[0];
		res.momentum = Vector3D(f[1], f[2], f[3]);
		res.energy = f[4];
		res.internal_energy = 0;
		if(data.actionKinds[kernelActions[k]] == WallFace)
		{
			const ComputationalCell3D &own = kernelAux[k] ? face_values[face].first : face_values[face].second;
			AddTracers3D(own, own, res);
		}
		else
			AddTracers3D(face_values[face].first, face_values[face].second, res);
	});

	VOLT::HostParallelFor("rich.hydro.fluxes", Mf, [&](std::size_t k)
	{
		if(remaining[k] == KernelDone)
			return;
		if(remaining[k] == BadInput)
			throw UniversalError("Bad input to individual flux calculator");
		const std::size_t face = activeFaces[k];
		choose_action(face, tess, cells, eos, face_velocities[face], sequence_,
			fluxes[face], context.event_time - 0.5 * activeFaceDt[k], face_values[face]);
	}, ActionsThreadSafe(eos));
}

const ConditionActionFluxArrays *ConditionActionFlux1::KernelFluxes(const Tessellation3D& tess,
	const vector<Vector3D>& face_velocities, const vector<ComputationalCell3D>& cells, const EquationOfState& eos) const
{
	const LinearGauss3D *gauss = dynamic_cast<const LinearGauss3D*>(&interp_);
	LinearGaussArrays *sides = gauss != nullptr ? gauss->GetArrays() : nullptr;
	const size_t faces = tess.GetTotalFacesNumber();
	if(sides == nullptr or sides->sr or sides->activeSubset or sides->facesNum != faces or face_velocities.size() < faces)
	{
		return nullptr;
	}
	// The actions the kernel computes
	FaceFluxes kernel;
	bool any = false;
	for(size_t i = 0; i < sequence_.size() and i < maxKernelActions; ++i)
	{
		const RiemannSolver3D *rs = nullptr;
		if(const RegularFlux3D *regular = dynamic_cast<const RegularFlux3D*>(sequence_[i].second))
		{
			rs = &regular->GetRiemannSolver();
			kernel.kinds[i] = BulkFace;
		}
		else if(const RigidWallFlux3D *wall = dynamic_cast<const RigidWallFlux3D*>(sequence_[i].second))
		{
			rs = &wall->GetRiemannSolver();
			kernel.kinds[i] = WallFace;
		}
		const Hllc3D *hllc = dynamic_cast<const Hllc3D*>(rs);
		if(hllc == nullptr)
		{
			kernel.kinds[i] = HostFace;
			continue;
		}
		kernel.gammas[i] = hllc->GetIterationFactor();
		any = true;
	}
	if(not any)
	{
		return nullptr;
	}
	if(not arrays_)
	{
		arrays_ = std::make_shared<ConditionActionFluxArrays>();
	}
	ConditionActionFluxArrays &data = *arrays_;

	data.actionKinds.assign(kernel.kinds, kernel.kinds + maxKernelActions);

	/* Each face's action, as choose_action finds it, on the host's threads if the conditions are thread safe. If the
	   conditions only read the tessellation (IsBoundaryFace3D, IsBulkFace3D), only when it changed. The normals too
	   are found only when the tessellation changed. */
	bool meshConditions = true;
	for(const pair<const Condition3D*, const Action3D*> &step : sequence_)
	{
		if(dynamic_cast<const IsBoundaryFace3D*>(step.first) == nullptr and dynamic_cast<const IsBulkFace3D*>(step.first) == nullptr)
		{
			meshConditions = false;
		}
	}
	const bool meshChanged = data.meshStamp.Changed(tess);
	if(meshChanged or not meshConditions or data.action.size() != faces)
	{
		data.action.assign(faces, noAction);
		data.aux.assign(faces, 0);
		VOLT::vector<std::uint8_t> &action = data.action;
		VOLT::vector<std::uint8_t> &aux = data.aux;
		VOLT::HostParallelFor("rich.hydro.fluxes", faces, [&](size_t face)
		{
			for(size_t i = 0; i < sequence_.size(); ++i)
			{
				const pair<bool, bool> flag_aux = (*sequence_[i].first)(face, tess, cells);
				if(flag_aux.first)
				{
					action[face] = i < maxKernelActions ? static_cast<std::uint8_t>(i) : noAction;
					aux[face] = flag_aux.second ? 1 : 0;
					break;
				}
			}
		}, ConditionsThreadSafe());
	}
	if(meshChanged or data.normals.size() != 3 * faces)
	{
		data.normals.resize(3 * faces, VOLT::uninitialized);
		VOLT::vector<double> &normals = data.normals;
		VOLT::HostParallelFor("rich.hydro.fluxes", faces, [&](size_t face)
		{
			const Vector3D normal = normalize(tess.Normal(face));
			normals[3 * face] = normal.x;
			normals[3 * face + 1] = normal.y;
			normals[3 * face + 2] = normal.z;
		});
	}
	data.faceVelocities.resize(3 * faces, VOLT::uninitialized);
	VOLT::vector<double> &velocities = data.faceVelocities;
	VOLT::HostParallelFor("rich.hydro.fluxes", faces, [&](size_t face)
	{
		velocities[3 * face] = face_velocities[face].x;
		velocities[3 * face + 1] = face_velocities[face].y;
		velocities[3 * face + 2] = face_velocities[face].z;
	});

	// The sides' sound speeds (a side LinearGauss3D did not compute stays missing)
	data.sideStatus = sides->faceStatus;
	data.soundSpeeds.resize(2 * faces);
	data.fluxes.clear(); // the kernel writes every flux and status
	data.fluxes.resize(5 * faces, VOLT::uninitialized);
	data.status.clear();
	data.status.resize(faces, VOLT::uninitialized);
	const size_t fields = sides->config.fields;
	EosArrays arrays(sides->faceValues, data.soundSpeeds, &data.sideStatus);
	arrays.n = 2 * faces;
	arrays.stride = fields;
	arrays.density = gauss::Density;
	arrays.second = gauss::Pressure;
	arrays.tracers = gauss::FirstTracer;
	arrays.tracersNum = sides->config.tracers;
	arrays.tracerNames = &ComputationalCell3D::tracerNames;
	arrays.feature = "rich.hydro.fluxes";
	eos.dp2cArrays(arrays);

	VOLT::Stage stage("rich.hydro.fluxes");
	kernel.values = stage.Read(sides->faceValues).data();
	kernel.fields = fields;
	kernel.sideStatus = stage.Read(data.sideStatus).data();
	kernel.soundSpeeds = stage.Read(data.soundSpeeds).data();
	kernel.normals = stage.Read(data.normals).data();
	kernel.faceVelocities = stage.Read(data.faceVelocities).data();
	kernel.action = stage.Read(data.action).data();
	kernel.aux = stage.Read(data.aux).data();
	kernel.fluxes = stage.Write(data.fluxes).data();
	kernel.status = stage.Write(data.status).data();
	stage.For(faces, kernel);
	return &data;
}

std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > ConditionActionFlux1::operator()(vector<Conserved3D> &fluxes, const Tessellation3D& tess, const vector<Vector3D>& face_velocities,
													   const vector<ComputationalCell3D>& cells, const vector<Conserved3D>& /*extensives*/, const EquationOfState& eos,
	const double time, const double /*dt*/) const
{
	vector<std::pair<ComputationalCell3D, ComputationalCell3D> > face_values;
	this->Calculate(fluxes, tess, face_velocities, cells, vector<Conserved3D>(), eos, time, 0, face_values);
	return face_values;
}

void ConditionActionFlux1::Calculate(vector<Conserved3D> &fluxes, const Tessellation3D& tess, const vector<Vector3D>& face_velocities,
													   const vector<ComputationalCell3D>& cells, const vector<Conserved3D>& /*extensives*/, const EquationOfState& eos,
	const double time, const double /*dt*/, std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values) const
{
	for (size_t i = 0; i < sequence_.size(); ++i)
		sequence_[i].second->Reset(tess.GetTotalFacesNumber());
	// LinearGauss3D rewrites every face value, so the vector keeps its elements between steps
	if (dynamic_cast<const LinearGauss3D*>(&interp_) == nullptr)
		face_values.clear();
	interp_(tess, cells, time, face_values);
	fluxes.resize(tess.GetTotalFacesNumber());
	size_t Nloop = fluxes.size();
	if (FluxesRunSerial())
	{
		arrays_.reset();
		for (size_t i = 0; i < Nloop; ++i)
		{
			if (face_values[i].first.density < 0 || face_values[i].first.internal_energy < 0
				|| face_values[i].second.density < 0 || face_values[i].second.internal_energy < 0)
			{
				UniversalError eo("Bad input to flux calculator");
				eo.addEntry("Face", static_cast<double>(i));
				eo.addEntry("Face neigh 0", static_cast<double>(tess.GetFaceNeighbors(i).first));
				eo.addEntry("Face neigh 1", static_cast<double>(tess.GetFaceNeighbors(i).second));
				eo.addEntry("First input Density", face_values[i].first.density);
				eo.addEntry("First input pressure", face_values[i].first.pressure);
				eo.addEntry("First input internal energy", face_values[i].first.internal_energy);
				eo.addEntry("First input vx", face_values[i].first.velocity.x);
				eo.addEntry("First input vy", face_values[i].first.velocity.y);
				eo.addEntry("First input vz", face_values[i].first.velocity.z);
				eo.addEntry("Second input Density", face_values[i].second.density);
				eo.addEntry("Second input pressure", face_values[i].second.pressure);
				eo.addEntry("Second input internal energy", face_values[i].second.internal_energy);
				eo.addEntry("Second input vx", face_values[i].second.velocity.x);
				eo.addEntry("Second input vy", face_values[i].second.velocity.y);
				eo.addEntry("Second input vz", face_values[i].second.velocity.z);
				eo.addEntry("First cell Density", cells[tess.GetFaceNeighbors(i).first].density);
				eo.addEntry("First cell pressure", cells[tess.GetFaceNeighbors(i).first].pressure);
				eo.addEntry("First cell internal energy", cells[tess.GetFaceNeighbors(i).first].internal_energy);
				eo.addEntry("First cell vx", cells[tess.GetFaceNeighbors(i).first].velocity.x);
				eo.addEntry("First cell vy", cells[tess.GetFaceNeighbors(i).first].velocity.y);
				eo.addEntry("First cell vz", cells[tess.GetFaceNeighbors(i).first].velocity.z);
				eo.addEntry("Second cell Density", cells[tess.GetFaceNeighbors(i).second].density);
				eo.addEntry("Second cell pressure", cells[tess.GetFaceNeighbors(i).second].pressure);
				eo.addEntry("Second cell internal energy", cells[tess.GetFaceNeighbors(i).second].internal_energy);
				eo.addEntry("Second cell vx", cells[tess.GetFaceNeighbors(i).second].velocity.x);
				eo.addEntry("Second cell vy", cells[tess.GetFaceNeighbors(i).second].velocity.y);
				eo.addEntry("Second cell vz", cells[tess.GetFaceNeighbors(i).second].velocity.z);
				eo.addEntry("Face vx", face_velocities[i].x);
				eo.addEntry("Face vy", face_velocities[i].y);
				eo.addEntry("Face vz", face_velocities[i].z);
				throw eo;
			}
			choose_action(i, tess, cells, eos, face_velocities[i], sequence_, fluxes[i], time, face_values[i]);
		}
		return;
	}
	const ConditionActionFluxArrays *flat = this->KernelFluxes(tess, face_velocities, cells, eos);
	/* The faces the kernel computed get their fluxes here, on the host's threads (they cannot throw). The loop
	   below then goes through the others in order: bad inputs (thrown) and faces left to the actions. */
	enum : std::uint8_t { KernelDone = 0, BadInput, HostAction };
	vector<std::uint8_t> remaining(Nloop);
	const std::uint8_t *kernelStatus = flat != nullptr ? flat->status.data() : nullptr;
	const double *kernelFluxes = flat != nullptr ? flat->fluxes.data() : nullptr;
	const std::uint8_t *kernelActions = flat != nullptr ? flat->action.data() : nullptr;
	const std::uint8_t *kernelAux = flat != nullptr ? flat->aux.data() : nullptr;
	VOLT::HostParallelFor("rich.hydro.fluxes", Nloop, [&](size_t i)
	{
		if (face_values[i].first.density < 0 ||  face_values[i].first.internal_energy < 0
			|| face_values[i].second.density < 0  || face_values[i].second.internal_energy < 0)
		{
			remaining[i] = BadInput;
			return;
		}
		if (flat == nullptr || kernelStatus[i] != 0)
		{
			remaining[i] = HostAction;
			return;
		}
		remaining[i] = KernelDone;
		// a wall's two sides advect the face's own side
		const double *f = kernelFluxes + 5 * i;
		Conserved3D &res = fluxes[i];
		res = Conserved3D();
		res.mass = f[0];
		res.momentum = Vector3D(f[1], f[2], f[3]);
		res.energy = f[4];
		res.internal_energy = 0;
		if (flat->actionKinds[kernelActions[i]] == WallFace)
		{
			const ComputationalCell3D &own = kernelAux[i] ? face_values[i].first : face_values[i].second;
			AddTracers3D(own, own, res);
		}
		else
			AddTracers3D(face_values[i].first, face_values[i].second, res);
	});
	// The faces the kernel did not compute, on the host's threads if every condition and action is thread safe (the
	// lowest failing face's error is thrown, as one loop over the faces finds it)
	VOLT::HostParallelFor("rich.hydro.fluxes", Nloop, [&](size_t i)
	{
		if (remaining[i] == KernelDone)
			return;
		if (remaining[i] == BadInput)
		{
			UniversalError eo("Bad input to flux calculator");
			eo.addEntry("Face", static_cast<double>(i));
			eo.addEntry("Face neigh 0", static_cast<double>(tess.GetFaceNeighbors(i).first));
			eo.addEntry("Face neigh 1", static_cast<double>(tess.GetFaceNeighbors(i).second));
			eo.addEntry("First input Density", face_values[i].first.density);
			eo.addEntry("First input pressure", face_values[i].first.pressure);
			eo.addEntry("First input internal energy", face_values[i].first.internal_energy);
			eo.addEntry("First input vx", face_values[i].first.velocity.x);
			eo.addEntry("First input vy", face_values[i].first.velocity.y);
			eo.addEntry("First input vz", face_values[i].first.velocity.z);
			eo.addEntry("Second input Density", face_values[i].second.density);
			eo.addEntry("Second input pressure", face_values[i].second.pressure);
			eo.addEntry("Second input internal energy", face_values[i].second.internal_energy);
			eo.addEntry("Second input vx", face_values[i].second.velocity.x);
			eo.addEntry("Second input vy", face_values[i].second.velocity.y);
			eo.addEntry("Second input vz", face_values[i].second.velocity.z);
			eo.addEntry("First cell Density", cells[tess.GetFaceNeighbors(i).first].density);
			eo.addEntry("First cell pressure", cells[tess.GetFaceNeighbors(i).first].pressure);
			eo.addEntry("First cell internal energy", cells[tess.GetFaceNeighbors(i).first].internal_energy);
			eo.addEntry("First cell vx", cells[tess.GetFaceNeighbors(i).first].velocity.x);
			eo.addEntry("First cell vy", cells[tess.GetFaceNeighbors(i).first].velocity.y);
			eo.addEntry("First cell vz", cells[tess.GetFaceNeighbors(i).first].velocity.z);
			eo.addEntry("Second cell Density", cells[tess.GetFaceNeighbors(i).second].density);
			eo.addEntry("Second cell pressure", cells[tess.GetFaceNeighbors(i).second].pressure);
			eo.addEntry("Second cell internal energy", cells[tess.GetFaceNeighbors(i).second].internal_energy);
			eo.addEntry("Second cell vx", cells[tess.GetFaceNeighbors(i).second].velocity.x);
			eo.addEntry("Second cell vy", cells[tess.GetFaceNeighbors(i).second].velocity.y);
			eo.addEntry("Second cell vz", cells[tess.GetFaceNeighbors(i).second].velocity.z);
			eo.addEntry("Face vx", face_velocities[i].x);
			eo.addEntry("Face vy", face_velocities[i].y);
			eo.addEntry("Face vz", face_velocities[i].z);
			throw eo;
		}
		choose_action(i, tess, cells, eos, face_velocities[i], sequence_, fluxes[i], time, face_values[i]);
	}, ActionsThreadSafe(eos));
}

bool ConditionActionFlux1::ConditionsThreadSafe(void) const
{
	return std::all_of(sequence_.begin(), sequence_.end(),
		[](const pair<const Condition3D*, const Action3D*> &step) { return step.first->ThreadSafe(); });
}

bool ConditionActionFlux1::ActionsThreadSafe(const EquationOfState& eos) const
{
	return eos.ThreadSafe() and ConditionsThreadSafe() and std::all_of(sequence_.begin(), sequence_.end(),
		[](const pair<const Condition3D*, const Action3D*> &step) { return step.second->ThreadSafe(); });
}

ConditionActionFlux1::Condition3D::~Condition3D(void) {}

ConditionActionFlux1::Action3D::~Action3D(void) {}

RegularFlux3D::RegularFlux3D(const RiemannSolver3D& rs) :
	rs_(rs) {}

void RegularFlux3D::operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
	const vector<ComputationalCell3D>& /*cells*/, const EquationOfState& eos, const bool /*aux*/, Conserved3D &res,
	double /*time*/, std::pair<ComputationalCell3D, ComputationalCell3D>
	const& face_values) const
{
	const Vector3D normal = normalize(tess.Normal(face_index));
	RotateSolveBack3D(normal, face_values.first, face_values.second, face_velocity, rs_, res, eos);
}

RigidWallFlux3D::RigidWallFlux3D(const RiemannSolver3D& rs) : rs_(rs) {}

namespace
{
	void reflect(ComputationalCell3D & cell, Vector3D const& normal)
	{
		hllc::Reflect(cell.velocity.x, cell.velocity.y, cell.velocity.z, normal.x, normal.y, normal.z);
	}

	void rigid_wall_states(std::pair<ComputationalCell3D, ComputationalCell3D> &res,
		Vector3D const& normal, const bool aux)
	{
		hllc::RigidWallStates(res.first, res.second, aux, [&normal](ComputationalCell3D &cell) { reflect(cell, normal); });
	}
}

void RigidWallFlux3D::operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
	const vector<ComputationalCell3D>& /*cells*/, const EquationOfState& eos, const bool aux, Conserved3D &res,
	double /*time*/, std::pair<ComputationalCell3D, ComputationalCell3D>
	const& face_values) const
{
	const Vector3D normal = normalize(tess.Normal(face_index));
	std::pair<ComputationalCell3D, ComputationalCell3D>	rigid_states(face_values);
	rigid_wall_states(rigid_states, normal, aux);
	RotateSolveBack3D(normal, rigid_states.first, rigid_states.second, face_velocity, rs_, res, eos);
}

FreeFlowFlux3D::FreeFlowFlux3D(const RiemannSolver3D& rs) : rs_(rs) {}

void FreeFlowFlux3D::operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
	const vector<ComputationalCell3D>& /*cells*/, const EquationOfState& eos, const bool aux, Conserved3D &res,
	double /*time*/, std::pair<ComputationalCell3D, ComputationalCell3D>
	const& face_values) const
{
	const Vector3D normal = normalize(tess.Normal(face_index));
	std::pair<ComputationalCell3D, ComputationalCell3D>	states(face_values);
	if (aux)
		states.second = states.first;
	else
		states.first = states.second;
	RotateSolveBack3D(normal, states.first, states.second, face_velocity, rs_, res, eos);
}

IsBoundaryFace3D::IsBoundaryFace3D(void) {}

pair<bool, bool> IsBoundaryFace3D::operator()(size_t face_index, const Tessellation3D& tess,
	const vector<ComputationalCell3D>& /*cells*/) const
{
	if (!tess.BoundaryFace(face_index))
		return pair<bool, bool>(false, false);
	if (tess.GetFaceNeighbors(face_index).first >= tess.GetPointNo())
		return pair<bool, bool>(true, false);
	else
		return pair<bool, bool>(true, true);
}

IsBulkFace3D::IsBulkFace3D(void) {}

pair<bool, bool> IsBulkFace3D::operator()(size_t face_index, const Tessellation3D& tess,
	const vector<ComputationalCell3D>& /*cells*/)const
{
	if (tess.BoundaryFace(face_index))
		return pair<bool, bool>(false, false);
	else
		return pair<bool, bool>(true, false);
}

RegularSpecialEdge3D::RegularSpecialEdge3D(const string& sticker_name) :
	sticker_name_(sticker_name) {}

pair<bool, bool> RegularSpecialEdge3D::operator()(size_t face_index, const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells)const
{
  if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).first).stickers.begin(), ComputationalCell3D::stickerNames.begin(),
		     ComputationalCell3D::stickerNames.end(), sticker_name_))
	{
	  if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).second).stickers.begin(), ComputationalCell3D::stickerNames.begin(),
			     ComputationalCell3D::stickerNames.end(), sticker_name_))
			return pair<bool, bool>(false, false);
		return pair<bool, bool>(true, false);
	}
  if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).second).stickers.begin(), ComputationalCell3D::stickerNames.begin(),
		     ComputationalCell3D::stickerNames.end(), sticker_name_))
		return pair<bool, bool>(true, true);
	return pair<bool, bool>(false, false);
}

LagrangianFlux3D::LagrangianFlux3D(const LagrangianHLLC3D & rs, const LagrangianHLLC3D & rs2, 
	LagrangianCriteria3D const & criteria):ws_(std::vector<double>()), edge_vel_(std::vector<double>()),
	Lag_calc_(std::vector<char>()), rs_(rs), rs2_(rs2), criteria_(criteria) {}

void LagrangianFlux3D::operator()(size_t face_index, const Tessellation3D & tess, const Vector3D & face_velocity, 
	const vector<ComputationalCell3D>& cells, const EquationOfState & eos, const bool aux, Conserved3D & res, double time, 
	 std::pair<ComputationalCell3D, ComputationalCell3D> const & face_values) const
{
	const Vector3D normal = normalize(tess.Normal(face_index));
	if (criteria_(face_index, tess, face_velocity, cells, eos, aux, face_values, time))
	{
		RotateSolveBack3D(normal, face_values.first, face_values.second, face_velocity, rs_, res, eos, ws_[face_index]);
		Lag_calc_[face_index] = 1;
	}
	else
	{
		RotateSolveBack3D(normal, face_values.first, face_values.second, face_velocity, rs2_, res, eos);
		ws_[face_index] = 0;
		Lag_calc_[face_index] = 0;
	}
	edge_vel_[face_index] = ScalarProd(normal, face_velocity);
}

void LagrangianFlux3D::Reset(size_t faces) const
{
	ws_.assign(faces, 0);
	edge_vel_.assign(faces, 0);
	Lag_calc_.assign(faces, 0);
}

LagrangianFlux3D::LagrangianCriteria3D::~LagrangianCriteria3D(){}

BothSpecialEdge3D::BothSpecialEdge3D(const string& sticker_name):sticker_name_(sticker_name)
{}

pair<bool, bool> BothSpecialEdge3D::operator()(size_t face_index, const Tessellation3D& tess, const vector<ComputationalCell3D>& cells) const
{
	if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).first).stickers.begin(), 
		ComputationalCell3D::stickerNames.begin(),
		ComputationalCell3D::stickerNames.end(), sticker_name_) &&
		*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).second).stickers.begin(), 
			ComputationalCell3D::stickerNames.begin(),
			ComputationalCell3D::stickerNames.end(), sticker_name_))
			return pair<bool, bool>(true, false);
	else
		return pair<bool, bool>(false, false);
}

TwoSpecialEdge3D::TwoSpecialEdge3D(const string& sticker_name1, const string& sticker_name2):
	sticker_name1_(sticker_name1), sticker_name2_(sticker_name2){}

pair<bool, bool> TwoSpecialEdge3D::operator()(size_t face_index, const Tessellation3D& tess, const vector<ComputationalCell3D>& cells) const
{
	if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).first).stickers.begin(), 
			ComputationalCell3D::stickerNames.begin(),
			ComputationalCell3D::stickerNames.end(), sticker_name1_) &&
		*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).second).stickers.begin(), 
			ComputationalCell3D::stickerNames.begin(),
			ComputationalCell3D::stickerNames.end(), sticker_name2_))
		return pair<bool, bool>(true, false);
	else
		if (*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).first).stickers.begin(), 
				ComputationalCell3D::stickerNames.begin(),
				ComputationalCell3D::stickerNames.end(), sticker_name2_) &&
			*safe_retrieve(cells.at(tess.GetFaceNeighbors(face_index).second).stickers.begin(), 
				ComputationalCell3D::stickerNames.begin(),
				ComputationalCell3D::stickerNames.end(), sticker_name1_))
			return pair<bool, bool>(true, true);
		else
			return pair<bool, bool>(false, false);
}

void ZeroFlux3D::operator()(size_t /*face_index*/, const Tessellation3D& /*tess*/, 
	const Vector3D& /*face_velocity*/, const vector<ComputationalCell3D>& 
	/*cells*/, const EquationOfState& /*eos*/, const bool /*aux*/, Conserved3D& res, 
	double /*time*/, std::pair<ComputationalCell3D, ComputationalCell3D> const& /*face_values*/) const
{
	res.energy = 0;
	res.internal_energy = 0;
	res.mass = 0;
	res.momentum = Vector3D();
	size_t const Ntracers = ComputationalCell3D::tracerNames.size();
	for (size_t i = 0; i < Ntracers; ++i)
		res.tracers[i] = 0;
}
