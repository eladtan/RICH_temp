#include "Lagrangian3D.hpp"
#include "VOLT/Host.hpp"

void Lagrangian3D::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
	double /*time*/, vector<Vector3D> &res) const
{
	res.resize(tess.GetPointNo());
	size_t N = res.size();
	VOLT::HostParallelFor("rich.hydro.motion", N, [&](size_t i)
	{
		res[i] = cells[i].velocity;
	});
}
