#ifndef SNAPSHOT_3D_HPP
#define SNAPSHOT_3D_HPP

#include <vector>
#include <string>
#include "newtonian/three_dimensional/computational_cell.hpp"
#include "3D/elementary/Vector3D.hpp"

using namespace std;

//! \brief Container for snapshot data
class Snapshot3D
{
public:

	//! \brief Default constructor
	Snapshot3D(void): mesh_points(), volumes(), cells(), time(0.0), cycle(0), tracerstickernames(), ll(Vector3D()), ur(Vector3D()){}

	//! \brief Copy/move constructors and assignment operators
	Snapshot3D(const Snapshot3D&) = default;
	Snapshot3D& operator=(const Snapshot3D&) = default;
	Snapshot3D(Snapshot3D&&) = default;
	Snapshot3D& operator=(Snapshot3D&&) = default;

	//! \brief Mesh points
	std::vector<Vector3D> mesh_points;

	//! \brief Volume of cells
	std::vector<double> volumes;

	//! \brief Computational cells
	std::vector<ComputationalCell3D> cells;

	//! \brief Time
	double time;

	//! \brief Cycle number
	int cycle;

	//! \brief THe names of the tracers and stickers
    std::pair<std::vector<std::string>, std::vector<std::string>> tracerstickernames;

	//! \brief Lower left corner
	Vector3D ll;

  //! \brief Upper right corner
	Vector3D ur;
};

#endif // SNAPSHOT_3D_HPP