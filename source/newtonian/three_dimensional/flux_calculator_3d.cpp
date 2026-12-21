#include "flux_calculator_3d.hpp"
#include "HllcKernels.hpp"
#include "PassiveFateTracers.hpp"
#include "../common/LagrangianHLLC3D.hpp"
#include "VOLT/Host.hpp"

FluxCalculator3D::~FluxCalculator3D(void) {}

void FluxCalculator3D::CalculateIndividual(
	vector<Conserved3D>& fluxes,
	const Tessellation3D& tess,
	const vector<Vector3D>& edge_velocities,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	const EquationOfState& eos,
	const IndividualStepContext& context,
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& face_values) const
{
	// The individual hydro step leaves face_values as the previous event left it; this path starts from an empty one.
	face_values.clear();
	Calculate(fluxes, tess, edge_velocities, cells, extensives, eos,
		context.event_time, 0, face_values);
	const std::size_t norg = context.active_mask.size();
	VOLT::HostParallelFor("rich.hydro.fluxes", fluxes.size(), [&](std::size_t face)
	{
		const auto neighbors = tess.GetFaceNeighbors(face);
		const bool active = (neighbors.first < norg && context.isActive(neighbors.first)) ||
			(neighbors.second < norg && context.isActive(neighbors.second));
		if(!active)
			fluxes[face] = Conserved3D();
	});
}

void AddTracers3D(ComputationalCell3D const& left, ComputationalCell3D const& right, Conserved3D &res)
{
		size_t const ntracers = left.tracers.size();
		ComputationalCell3D const& upwind = (res.mass > 0) ? left : right;
		res.Erad = upwind.Erad * res.mass;
		res.Erad_dt = upwind.Erad_dt * res.mass;
		res.Erad_dt_dt = upwind.Erad_dt_dt * res.mass;
		for (size_t i = 0; i < ntracers; ++i)
			res.tracers[i] = upwind.tracers[i] * res.mass;
		if (PassiveFateTracers::HasFateSimplex())
			PassiveFateTracers::RenormalizeFateFaceFlux(upwind, res);
		for(size_t i = 0; i < ENERGY_GROUPS_NUM; ++i)
			res.Eg[i] = upwind.Eg[i] * res.mass;
}

namespace
{
	// The flux that solve gives for the face's velocity along its normal, with the tracers added
	template<class Solve>
	void SolveWithTracers(Vector3D const& normal, ComputationalCell3D const& left, ComputationalCell3D const& right,
		Vector3D const& face_velocity, Conserved3D &res, Solve const& solve)
	{
		res = solve(hllc::NormalVelocity(normal.x, normal.y, normal.z, face_velocity.x, face_velocity.y, face_velocity.z));
		AddTracers3D(left, right, res);
	}
}

void RotateSolveBack3D(Vector3D const& normal, ComputationalCell3D const& left, ComputationalCell3D const& right,
	Vector3D const& face_velocity,RiemannSolver3D const& rs, Conserved3D &res,EquationOfState const& eos)
{
	SolveWithTracers(normal, left, right, face_velocity, res,
		[&](double velocity) { return rs(left, right, velocity, eos, normal); });
}

void RotateSolveBack3D(Vector3D const& normal, ComputationalCell3D const& left, ComputationalCell3D const& right,
	Vector3D const& face_velocity, LagrangianHLLC3D const& rs, Conserved3D &res, EquationOfState const& eos,
	double &contactSpeed)
{
	SolveWithTracers(normal, left, right, face_velocity, res,
		[&](double velocity) { return rs.Solve(left, right, velocity, eos, normal, contactSpeed); });
}
