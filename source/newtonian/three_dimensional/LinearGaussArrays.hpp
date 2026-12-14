/*! \file LinearGaussArrays.hpp
  \brief The flat arrays LinearGauss3D computes in, kept between calls. The flux kernels read its face values.
*/
#ifndef LINEAR_GAUSS_ARRAYS_HPP
#define LINEAR_GAUSS_ARRAYS_HPP 1

#include <cstddef>
#include <cstdint>
#include <vector>
#include "VOLT/Host.hpp"
#include "LinearGaussKernels.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "computational_cell.hpp"

/* The flat arrays the kernels use (see LinearGaussKernels.hpp), kept between calls, in VOLT vectors. MeshView() and
   StateView() are the kernels' views of the host's elements; MeshView(stage) and StateView(stage) their views where a
   stage of the feature rich.hydro.slopes runs. */
struct LinearGaussArrays
{
	gauss::Config config;
	std::size_t cellsNum = 0;
	std::size_t pointsNum = 0;
	std::size_t facesNum = 0;
	std::size_t wallsNum = 0; // box faces with one owned cell and a ghost
	TessellationStamp meshStamp; // the tessellation the mesh arrays (cellFaceOffsets ... width) were packed from
	std::uint64_t limiterSkipGeneration = 0;
	bool hasLimiterSkip = false;
	VOLT::vector<std::size_t> cellFaceOffsets, cellFaces, faceNeighbors, stateIndex, wallSlot, wallFaces;
	VOLT::vector<std::uint8_t> limiterSkipFace;
	VOLT::vector<double> faceCM, faceArea, meshPoint, pointCM, volume, width;
	VOLT::vector<double> states, wallStates;
	VOLT::vector<std::uint8_t> skip, wallSkip;
	std::vector<ComputationalCell3D> wallCells; // host-side full cells for wall faces (preserves non-sloped fields)
	/* The cells' slopes stay where the slopes' stage wrote them; the ghosts' (exchanged on the host) have their own
	   array, so that writing them does not send the cells' slopes again */
	VOLT::vector<double> soundSpeeds, slopes, naive, ghostSlopes, wallSlopes, faceValues;
	VOLT::vector<std::uint8_t> soundSpeedStatus, cellStatus, faceStatus;
	// Compact ITS active-subset staging (populated when activeSubset == true, i.e. InterpolateIndividual)
	bool activeSubset = false;
	VOLT::vector<std::size_t> activeCells, activeFaces;
	VOLT::vector<double> activeCellStates, activeFaceValues;
	VOLT::vector<std::uint8_t> activeFaceStatus;
	// Generation stamps for O(M_c + M_f) state/wall deduplication on static meshes
	std::vector<std::uint32_t> pointStamp, wallStamp;
	std::uint32_t touchGeneration = 0;
	bool naivePending = false; // the unlimited slopes are not yet in naive_rslopes_ (GetSlopesUnlimited unpacks them)
	bool sr = false; // the face values' velocities are the special-relativistic u = gamma v

	gauss::Mesh MeshView(void) const
	{
		return this->MakeMesh([](const auto &values) { return values.empty() ? nullptr : values.data(); });
	}

	template<typename Stage>
	gauss::Mesh MeshView(Stage &stage) const
	{
		return this->MakeMesh([&stage](const auto &values) { return values.empty() ? nullptr : stage.Read(values).data(); });
	}

	gauss::State StateView(void) const
	{
		return this->MakeState([](const auto &values) { return values.empty() ? nullptr : values.data(); });
	}

	template<typename Stage>
	gauss::State StateView(Stage &stage) const
	{
		return this->MakeState([&stage](const auto &values) { return values.empty() ? nullptr : stage.Read(values).data(); });
	}

private:
	template<typename Elements>
	gauss::Mesh MakeMesh(const Elements &elements) const
	{
		gauss::Mesh mesh;
		mesh.cellFaceOffsets = elements(this->cellFaceOffsets);
		mesh.cellFaces = elements(this->cellFaces);
		mesh.faceNeighbors = elements(this->faceNeighbors);
		mesh.faceCM = elements(this->faceCM);
		mesh.faceArea = elements(this->faceArea);
		mesh.wallSlot = elements(this->wallSlot);
		mesh.limiterSkipFace = elements(this->limiterSkipFace);
		mesh.meshPoint = elements(this->meshPoint);
		mesh.pointCM = elements(this->pointCM);
		mesh.volume = elements(this->volume);
		mesh.width = elements(this->width);
		mesh.stateIndex = elements(this->stateIndex);
		mesh.cellsNum = this->cellsNum;
		mesh.pointsNum = this->pointsNum;
		return mesh;
	}

	template<typename Elements>
	gauss::State MakeState(const Elements &elements) const
	{
		gauss::State state;
		state.values = elements(this->states);
		state.skip = elements(this->skip);
		state.wallValues = elements(this->wallStates);
		state.wallSkip = elements(this->wallSkip);
		return state;
	}
};

#endif // LINEAR_GAUSS_ARRAYS_HPP
