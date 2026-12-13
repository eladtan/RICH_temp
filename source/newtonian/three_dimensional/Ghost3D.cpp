#include "Ghost3D.hpp"
#include "misc/utils.hpp"
#include "VOLT/Host.hpp"

Ghost3D::~Ghost3D(void) {}

vector<std::pair<size_t, size_t> > Ghost3D::GetOuterFacesIndeces(Tessellation3D const& tess)const
{
	// Each face's ghost side (0 when it is not an outer face) on the host's threads, then the outer faces in order
	const size_t N = tess.GetTotalFacesNumber();
	const size_t Npoints = tess.GetPointNo();
	vector<char> side(N);
	VOLT::HostParallelFor("rich.hydro.slopes", N, [&](size_t i)
	{
		side[i] = !tess.BoundaryFace(i) ? 0 : (tess.GetFaceNeighbors(i).first >= Npoints ? 1 : 2);
	});
	vector<std::pair<size_t, size_t> > res;
	for (size_t i = 0; i < N; ++i)
	{
		if (side[i] != 0)
			res.push_back(std::pair<size_t, size_t>(i, static_cast<size_t>(side[i])));
	}
	return res;
}

void Ghost3D::BuildGhostCells(Tessellation3D const& tess, const vector<ComputationalCell3D>& cells,
	std::function<ComputationalCell3D(size_t ghost, size_t real)> const& ghostCell,
	boost::container::flat_map<size_t, ComputationalCell3D> &res) const
{
	const vector<std::pair<size_t, size_t> > faces = GetOuterFacesIndeces(tess);
	const size_t N = faces.size();
	vector<size_t> ghosts(N), reals(N);
	vector<ComputationalCell3D> ghostCells(N);
	VOLT::HostParallelFor("rich.hydro.slopes", N, [&](size_t i)
	{
		const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(faces[i].first);
		ghosts[i] = faces[i].second == 1 ? neighbors.first : neighbors.second;
		reals[i] = faces[i].second == 1 ? neighbors.second : neighbors.first;
		ghostCells[i] = ghostCell(ghosts[i], reals[i]);
	});
	vector<size_t> order;
	sort_index(ghosts, order);
	vector<std::pair<size_t, ComputationalCell3D> > sorted(N);
	VOLT::HostParallelFor("rich.hydro.slopes", N, [&](size_t i)
	{
		sorted[i] = std::pair<size_t, ComputationalCell3D>(ghosts[order[i]], ghostCells[order[i]]);
	});
	// A ghost point on two outer faces would get two cells
	for (size_t i = 1; i < N; ++i)
	{
		if (sorted[i].first == sorted[i - 1].first)
		{
			UniversalError eo("bad insert in ghost generator");
			eo.addEntry("ID", cells[reals[order[i]]].ID);
			eo.addEntry("Ghost point", static_cast<double>(sorted[i].first));
			// The two faces, each with its real cell, vertices and area
			for (const size_t k : {order[i - 1], order[i]})
			{
				eo.addEntry("Face", static_cast<double>(faces[k].first));
				eo.addEntry("Real cell", static_cast<double>(reals[k]));
				eo.addEntry("Real cell ID", static_cast<double>(cells[reals[k]].ID));
				eo.addEntry("Face vertices", static_cast<double>(tess.GetPointsInFace(faces[k].first).size()));
				eo.addEntry("Face area", tess.GetArea(faces[k].first));
			}
			throw eo;
		}
	}
	res.clear();
	res.insert(boost::container::ordered_unique_range, sorted.begin(), sorted.end());
}

void RigidWallGenerator3D::operator()(const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells, double /*time*/, boost::container::flat_map<size_t, ComputationalCell3D> &res) const
{
	BuildGhostCells(tess, cells, [&](size_t ghost, size_t real)
	{
		ComputationalCell3D cell = cells[real];
		const Vector3D normal = normalize(tess.GetMeshPoint(ghost) - tess.GetMeshPoint(real));
		cell.velocity -= 2 * normal * ScalarProd(normal, cell.velocity);
		return cell;
	}, res);
}

Slope3D RigidWallGenerator3D::GetGhostGradient(const Tessellation3D& /*tess*/, const vector<ComputationalCell3D>& /*cells*/,
	const vector<Slope3D>& /*gradients*/, size_t /*ghost_index*/, double /*time*/, size_t /*face_index*/) const
{
	Slope3D res;
//	res.xderivative.tracers.resize(cells[0].tracers.size(), 0);
//	res.yderivative.tracers.resize(cells[0].tracers.size(), 0);
//	res.zderivative.tracers.resize(cells[0].tracers.size(), 0);
	return res;
}

void FreeFlowGenerator3D::operator()(const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells, double /*time*/, boost::container::flat_map<size_t, ComputationalCell3D> &res) const
{
	BuildGhostCells(tess, cells, [&](size_t /*ghost*/, size_t real) { return cells[real]; }, res);
}

Slope3D FreeFlowGenerator3D::GetGhostGradient(const Tessellation3D& /*tess*/, const vector<ComputationalCell3D>& /*cells*/,
	const vector<Slope3D>& /*gradients*/, size_t /*ghost_index*/, double /*time*/, size_t /*face_index*/) const
{
	Slope3D res;
//	res.xderivative.tracers.resize(cells[0].tracers.size(), 0);
	//res.yderivative.tracers.resize(cells[0].tracers.size(), 0);
	//res.zderivative.tracers.resize(cells[0].tracers.size(), 0);
	return res;
}

ConstantPrimitiveGenerator3D::ConstantPrimitiveGenerator3D(ComputationalCell3D const & cell):cell_(cell) {}

void ConstantPrimitiveGenerator3D::operator()(const Tessellation3D & tess, const vector<ComputationalCell3D>& cells,
	double /*time*/, boost::container::flat_map<size_t, 
	ComputationalCell3D>& res) const
{
	BuildGhostCells(tess, cells, [&](size_t /*ghost*/, size_t /*real*/) { return cell_; }, res);
}

Slope3D ConstantPrimitiveGenerator3D::GetGhostGradient(const Tessellation3D & /*tess*/, 
						       const vector<ComputationalCell3D>& /*cells*/, 
						       const vector<Slope3D>& /*gradients*/, size_t /*ghost_index*/, 
	double /*time*/, size_t /*face_index*/) const
{
	Slope3D res;
//	res.xderivative.tracers.resize(cells[0].tracers.size(), 0);
//	res.yderivative.tracers.resize(cells[0].tracers.size(), 0);
//	res.zderivative.tracers.resize(cells[0].tracers.size(), 0);
	return res;
}

SeveralGhostGenerator3D::GhostCriteria3D::~GhostCriteria3D(void){}


SeveralGhostGenerator3D::SeveralGhostGenerator3D(const vector<Ghost3D*>& ghosts, GhostCriteria3D const& ghostchooser) :
	ghosts_(ghosts), ghost_chooser_(ghostchooser){}

void SeveralGhostGenerator3D::operator() (const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells, double time, boost::container::flat_map<size_t, ComputationalCell3D> &res) const 
{
	size_t nghosts = ghosts_.size();
	vector< boost::container::flat_map<size_t, ComputationalCell3D> > ghost_cells(nghosts);
	for (size_t i = 0; i < nghosts; ++i)
		ghosts_[i]->operator()(tess, cells, time, ghost_cells[i]);
	size_t N = ghost_cells[0].size();
	res.clear();
	res.reserve(N);
	for (boost::container::flat_map<size_t, ComputationalCell3D>::const_iterator it = ghost_cells[0].begin(); 
		it != ghost_cells[0].end(); ++it)
	{
		res.insert(std::pair<size_t, ComputationalCell3D>(it->first,
			ghost_cells[ghost_chooser_.GhostChoose(tess, it->first)][it->first]));
	}
}

Slope3D SeveralGhostGenerator3D::GetGhostGradient(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
	const vector<Slope3D>& gradients, size_t ghost_index, double time, size_t face_index) const
{
	return ghosts_[ghost_chooser_.GhostChoose(tess,
		ghost_index)]->GetGhostGradient(tess, cells, gradients, ghost_index, time, face_index);
}

