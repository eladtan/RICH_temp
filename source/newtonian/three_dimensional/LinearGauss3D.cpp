#include "LinearGauss3D.hpp"
#include "Hllc3D.hpp"
#include "VOLT/VOLT.hpp"
#include "../../misc/utils.hpp"
#include "LinearGaussKernels.hpp"
#include "LinearGaussArrays.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif


namespace
{
	void CheckCell(ComputationalCell3D const& cell)
	{
		if (!(cell.density > 0) || !std::isfinite(cell.density) ||
			!(cell.pressure > 0) || !std::isfinite(cell.pressure) ||
			!(cell.internal_energy > 0) || !std::isfinite(cell.internal_energy) ||
			!std::isfinite(cell.velocity.x) || !std::isfinite(cell.velocity.y) ||
			!std::isfinite(cell.velocity.z))
			throw UniversalError("Bad cell after interpolation in LinearGauss3D");
	}

	// new_cells = cells, then default cells up to `total` (as assign and resize), copied in parallel
	void CopyCells(vector<ComputationalCell3D> &new_cells, vector<ComputationalCell3D> const& cells, size_t total)
	{
		new_cells.resize(total);
		const size_t copied = std::min(cells.size(), total);
		VOLT::HostParallelFor("rich.hydro.slopes", total, [&](size_t i)
		{
			if(i < copied)
			{
				new_cells[i] = cells[i];
			}
			else
			{
				new_cells[i] = ComputationalCell3D();
			}
		});
	}

	void ApplySRVelocityScale(vector<ComputationalCell3D> &cells)
	{
		VOLT::HostParallelFor("rich.hydro.slopes", cells.size(), [&](size_t j)
		{
			const double gamma = 1.0 / std::sqrt(1.0 - ScalarProd(cells[j].velocity, cells[j].velocity));
			cells[j].velocity *= gamma;
		});
	}

	// The arrays kept between calls, made on first use
	LinearGaussArrays &KeptArrays(std::shared_ptr<LinearGaussArrays> &arrays)
	{
		if(not arrays)
		{
			arrays = std::make_shared<LinearGaussArrays>();
		}
		return *arrays;
	}

	vector<bool> BuildMPIGhostMask(Tessellation3D const& tess)
	{
		if(!tess.HasPeriodic())
		{
			return vector<bool>();
		}
		vector<bool> result(tess.GetTotalPointNumber(), false);
#ifdef RICH_MPI
		const vector<vector<size_t> > &ghostIndices = tess.GetGhostIndeces();
		for(const vector<size_t> &indices : ghostIndices)
		{
			for(size_t index : indices)
			{
				if(index < result.size())
				{
					result[index] = true;
				}
			}
		}
#endif
		return result;
	}

	size_t ResolveStateIndex(Tessellation3D const& tess, size_t meshIndex,
		size_t cellNumber, bool hasPeriodic, const vector<bool> &mpiGhostMask)
	{
		if(!hasPeriodic || meshIndex < cellNumber)
		{
			return meshIndex;
		}
		if(meshIndex < mpiGhostMask.size() && mpiGhostMask[meshIndex])
		{
			return meshIndex;
		}
		if(!tess.IsPeriodicImage(meshIndex))
		{
			return meshIndex;
		}
		const size_t physical = tess.ResolvePeriodicImageIndex(meshIndex);
		return physical < cellNumber ? physical : meshIndex;
	}

	void FillLocalPeriodicImagePrimitives(Tessellation3D const& tess, size_t cellNumber,
		const vector<bool> &mpiGhostMask, vector<ComputationalCell3D> &allCells)
	{
		if(!tess.HasPeriodic())
		{
			return;
		}
		const size_t total = tess.GetTotalPointNumber();
		for(size_t index = cellNumber; index < total; ++index)
		{
			if(!tess.IsPeriodicImage(index) ||
				(index < mpiGhostMask.size() && mpiGhostMask[index]))
			{
				continue;
			}
			const size_t physical = ResolveStateIndex(tess, index, cellNumber, true, mpiGhostMask);
			if(physical < cellNumber)
			{
				ReplaceComputationalCell(allCells[index], allCells[physical]);
			}
		}
	}

	void close_interpolated_thermodynamics(ComputationalCell3D& cell,
		EquationOfState const& eos, bool pressure_calc,
		double source_density, double source_pressure,
		double source_internal_energy, tvector const& source_tracers)
	{
		auto close_state = [&cell, &eos, pressure_calc]()
		{
			if(!(cell.density > 0) || !std::isfinite(cell.density) ||
			   (pressure_calc &&
			    (!(cell.pressure > 0) || !std::isfinite(cell.pressure))) ||
			   (!pressure_calc &&
			    (!(cell.internal_energy > 0) ||
			     !std::isfinite(cell.internal_energy))))
				throw UniversalError(
					"Invalid interpolated state before EOS closure");
			if(pressure_calc)
				cell.internal_energy = eos.dp2e(cell.density, cell.pressure,
					cell.tracers, ComputationalCell3D::tracerNames);
			else
				cell.pressure = eos.de2p(cell.density, cell.internal_energy,
					cell.tracers, ComputationalCell3D::tracerNames);
			CheckCell(cell);
		};

		try
		{
			close_state();
			return;
		}
		catch(UniversalError& face_error)
		{
			const double face_density = cell.density;
			const double face_pressure = cell.pressure;
			const double face_internal_energy = cell.internal_energy;
			const tvector face_tracers = cell.tracers;

			// Verify that the EOS supports the requested closure and that the
			// cell-center state is valid before treating this as a slope problem.
			cell.density = source_density;
			cell.pressure = source_pressure;
			cell.internal_energy = source_internal_energy;
			cell.tracers = source_tracers;
			try
			{
				close_state();
			}
			catch(UniversalError& source_error)
			{
				source_error.Append2ErrorMessage(
					"; interpolated and cell-center EOS closure both failed");
				source_error.join(face_error);
				throw source_error;
			}
			const double closed_source_pressure = cell.pressure;
			const double closed_source_internal_energy = cell.internal_energy;

			// The thermodynamic variables and EOS tracers are limited separately.
			// Contract their face increments together until the EOS accepts the
			// state.  Only this face loses order; stored slopes are unchanged.
			double slope_factor = 0.5;
			for(size_t retry = 0; retry < 20; ++retry)
			{
				cell.density = source_density + slope_factor *
					(face_density - source_density);
				cell.pressure = source_pressure + slope_factor *
					(face_pressure - source_pressure);
				cell.internal_energy = source_internal_energy + slope_factor *
					(face_internal_energy - source_internal_energy);
				for(size_t tracer = 0; tracer < cell.tracers.size(); ++tracer)
					cell.tracers[tracer] = source_tracers[tracer] + slope_factor *
						(face_tracers[tracer] - source_tracers[tracer]);
				try
				{
					close_state();
					return;
				}
				catch(UniversalError&)
				{}
				slope_factor *= 0.5;
			}

			// The verified cell-center closure is the fail-safe first-order state.
			cell.density = source_density;
			cell.pressure = closed_source_pressure;
			cell.internal_energy = closed_source_internal_energy;
			cell.tracers = source_tracers;
		}
	}

	ComputationalCell3D interp(ComputationalCell3D const& cell, Slope3D const& slope,
		Vector3D const& target, Vector3D const& cm, EquationOfState const& eos,
		bool pressure_calc)
	{
		ComputationalCell3D res(cell);
		const double source_density = res.density;
		const double source_pressure = res.pressure;
		const double source_internal_energy = res.internal_energy;
		const double ox = target.x - cm.x, oy = target.y - cm.y, oz = target.z - cm.z;
		const auto add = [&](double &value, double dx, double dy, double dz)
		{
			value = gauss::InterpolateSequential(value, dx, dy, dz, ox, oy, oz);
		};
		const ComputationalCell3D &sx = slope.xderivative, &sy = slope.yderivative, &sz = slope.zderivative;
		add(res.density, sx.density, sy.density, sz.density);
		add(res.pressure, sx.pressure, sy.pressure, sz.pressure);
		add(res.internal_energy, sx.internal_energy, sy.internal_energy, sz.internal_energy);
		add(res.temperature, sx.temperature, sy.temperature, sz.temperature);
		add(res.Erad, sx.Erad, sy.Erad, sz.Erad);
		add(res.Erad_dt, sx.Erad_dt, sy.Erad_dt, sz.Erad_dt);
		add(res.Erad_dt_dt, sx.Erad_dt_dt, sy.Erad_dt_dt, sz.Erad_dt_dt);
		add(res.cs, sx.cs, sy.cs, sz.cs);
		add(res.dt, sx.dt, sy.dt, sz.dt);
		add(res.velocity.x, sx.velocity.x, sy.velocity.x, sz.velocity.x);
		add(res.velocity.y, sx.velocity.y, sy.velocity.y, sz.velocity.y);
		add(res.velocity.z, sx.velocity.z, sy.velocity.z, sz.velocity.z);
		for (size_t j = 0; j < MAX_TRACERS; ++j)
			add(res.tracers[j], sx.tracers[j], sy.tracers[j], sz.tracers[j]);
		for (size_t j = 0; j < res.Eg.size(); ++j)
			add(res.Eg[j], sx.Eg[j], sy.Eg[j], sz.Eg[j]);
		if (pressure_calc)
			try
		{
			close_interpolated_thermodynamics(res, eos, true,
				source_density, source_pressure, source_internal_energy,
				cell.tracers);
		}
		catch (UniversalError &eo)
		{
			eo.addEntry("density", res.density);
			eo.addEntry("internal energy", res.internal_energy);
			throw eo;
		}
		return res;
	}

	/* The equation of state's arrays for the items of a flat array with `fields` values each: density and `second`
	   (a field) are inputs; the output is field resultOffset of `result` with resultStride `fields`, or an array of
	   its own (resultOffset 0, resultStride 1). The call runs where "rich.hydro.slopes" does. */
	EosArrays FieldArrays(size_t n, size_t fields, size_t tracers, VOLT::vector<double> &values, size_t second,
		VOLT::vector<double> &result, size_t resultOffset, size_t resultStride, VOLT::vector<std::uint8_t> &status,
		std::uint8_t failure)
	{
		EosArrays arrays(values, result, &status);
		arrays.n = n;
		arrays.stride = fields;
		arrays.density = gauss::Density;
		arrays.second = second;
		arrays.tracers = gauss::FirstTracer;
		arrays.tracersNum = tracers;
		arrays.tracerNames = &ComputationalCell3D::tracerNames;
		arrays.resultOffset = resultOffset;
		arrays.resultStride = resultStride;
		arrays.failure = failure;
		arrays.feature = "rich.hydro.slopes";
		return arrays;
	}

	// Packs the sloped fields of one cell into flat storage
	void PackCellFields(ComputationalCell3D const& cell, double *values, size_t tracers)
	{
		values[gauss::Density] = cell.density;
		values[gauss::Pressure] = cell.pressure;
		values[gauss::InternalEnergy] = cell.internal_energy;
		values[gauss::VelocityX] = cell.velocity.x;
		values[gauss::VelocityY] = cell.velocity.y;
		values[gauss::VelocityZ] = cell.velocity.z;
		values[gauss::SoundSpeed] = cell.cs;
		values[gauss::TimeStep] = cell.dt;
		for(size_t j = 0; j < tracers; ++j)
		{
			values[gauss::FirstTracer + j] = cell.tracers[j];
		}
	}

	// Writes the fields that have slopes into a cell; its other fields are left as they are
	void SetFields(ComputationalCell3D &cell, const double *values, size_t tracers)
	{
		cell.density = values[gauss::Density];
		cell.pressure = values[gauss::Pressure];
		cell.internal_energy = values[gauss::InternalEnergy];
		cell.velocity.x = values[gauss::VelocityX];
		cell.velocity.y = values[gauss::VelocityY];
		cell.velocity.z = values[gauss::VelocityZ];
		cell.cs = values[gauss::SoundSpeed];
		cell.dt = values[gauss::TimeStep];
		for(size_t j = 0; j < tracers; ++j)
		{
			cell.tracers[j] = values[gauss::FirstTracer + j];
		}
	}

	// A slope from its flat x, y and z derivatives; the fields without slopes have zero slopes
	void SetSlope(Slope3D &slope, const double *values, size_t fields, size_t tracers)
	{
		ComputationalCell3D *derivatives[3] = {&slope.xderivative, &slope.yderivative, &slope.zderivative};
		for(size_t dim = 0; dim < 3; ++dim)
		{
			ComputationalCell3D &derivative = *derivatives[dim];
			derivative.temperature = 0;
			derivative.Erad = 0;
			derivative.Erad_dt = 0;
			derivative.Erad_dt_dt = 0;
			if(derivative.Eg.size() != ENERGY_GROUPS_NUM)
			{
				derivative.Eg.assign(ENERGY_GROUPS_NUM, 0.0);
			}
			else
			{
				std::fill(derivative.Eg.begin(), derivative.Eg.end(), 0.0);
			}
			for(size_t j = tracers; j < MAX_TRACERS; ++j)
			{
				derivative.tracers[j] = 0.0;
			}
			SetFields(derivative, values + dim * fields, tracers);
		}
	}

	bool SlopesRunSerial(void)
	{
		return VOLT::detail::Effective("rich.hydro.slopes", false).backend == VOLT::Backend::Serial;
	}

	bool FluxesRunSerial(void)
	{
		return VOLT::detail::Effective("rich.hydro.fluxes", false).backend == VOLT::Backend::Serial;
	}

	// The flat fields of a slope
	void GetSlope(const Slope3D &slope, double *values, size_t fields, size_t tracers)
	{
		const ComputationalCell3D *derivatives[3] = {&slope.xderivative, &slope.yderivative, &slope.zderivative};
		for(size_t dim = 0; dim < 3; ++dim)
		{
			const ComputationalCell3D &derivative = *derivatives[dim];
			PackCellFields(derivative, values + dim * fields, tracers);
		}
	}

	gauss::Config MakeConfig(const vector<string> &calc_tracers, bool slf, double shockratio, double diffusecoeff,
		double pressure_ratio, const string &skip_key, bool pressure_calc, bool apply_principal_limit,
		bool couple_thermodynamic_slopes)
	{
		const vector<string> &tracerNames = ComputationalCell3D::tracerNames;
		gauss::Config config;
		config.tracers = tracerNames.size();
		config.fields = gauss::FirstTracer + config.tracers;
		for(size_t i = 0; i < config.tracers; ++i)
		{
			if(std::find(calc_tracers.begin(), calc_tracers.end(), tracerNames[i]) != calc_tracers.end())
			{
				config.slopedTracers |= std::uint32_t(1) << i;
			}
		}
		config.limit = slf;
		config.principal = apply_principal_limit;
		config.pressureCalc = pressure_calc;
		config.skip = !skip_key.empty();
		config.coupleThermodynamicSlopes = couple_thermodynamic_slopes;
		config.shockRatio = shockratio;
		config.diffuseCoeff = diffusecoeff;
		config.pressureRatio = pressure_ratio;
		const vector<string>::const_iterator energy = binary_find(tracerNames.begin(), tracerNames.end(), string("Energy"));
		config.energyTracer = energy != tracerNames.end() ? static_cast<size_t>(energy - tracerNames.begin()) : MAX_TRACERS;
		return config;
	}

	size_t FindSkipStickerIndex(string const& skip_key)
	{
		if(skip_key.empty())
		{
			return MAX_STICKERS;
		}
		const vector<string> &stickerNames = ComputationalCell3D::stickerNames;
		const vector<string>::const_iterator sticker = binary_find(stickerNames.begin(), stickerNames.end(), skip_key);
		assert(sticker != stickerNames.end());
		if(sticker == stickerNames.end())
		{
			return MAX_STICKERS;
		}
		return static_cast<size_t>(sticker - stickerNames.begin());
	}

	// The flat mesh (the arrays stay on the device while the tessellation is not rebuilt)
	void PackMesh(LinearGaussArrays &data, Tessellation3D const& tess, bool hasPeriodic, const vector<bool> &mpiGhostMask)
	{
		const size_t CellNumber = tess.GetPointNo();
		const size_t total = tess.GetTotalPointNumber();
		const size_t faces = tess.GetTotalFacesNumber();
		data.cellsNum = CellNumber;
		data.pointsNum = total;
		data.facesNum = faces;
		data.cellFaceOffsets.resize(CellNumber + 1, VOLT::uninitialized);
		VOLT::vector<size_t> &offsets = data.cellFaceOffsets;
		offsets[0] = 0;
		for(size_t i = 0; i < CellNumber; ++i)
		{
			offsets[i + 1] = offsets[i] + tess.GetCellFaces(i).size();
		}
		data.cellFaces.resize(offsets[CellNumber], VOLT::uninitialized);
		VOLT::vector<size_t> &cellFaces = data.cellFaces;
		VOLT::HostParallelFor("rich.hydro.slopes", CellNumber, [&](size_t i)
		{
			std::copy(tess.GetCellFaces(i).begin(), tess.GetCellFaces(i).end(), cellFaces.begin() + static_cast<std::ptrdiff_t>(offsets[i]));
		});
		data.faceNeighbors.resize(2 * faces, VOLT::uninitialized);
		data.faceCM.resize(3 * faces, VOLT::uninitialized);
		data.faceArea.resize(faces, VOLT::uninitialized);
		data.wallSlot.resize(faces, VOLT::uninitialized);
		VOLT::vector<size_t> &faceNeighbors = data.faceNeighbors;
		VOLT::vector<double> &faceCM = data.faceCM;
		VOLT::vector<double> &faceArea = data.faceArea;
		VOLT::vector<size_t> &wallSlot = data.wallSlot;
		VOLT::HostParallelFor("rich.hydro.slopes", faces, [&](size_t f)
		{
			const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(f);
			faceNeighbors[2 * f] = neighbors.first;
			faceNeighbors[2 * f + 1] = neighbors.second;
			const Vector3D &cm = tess.FaceCM(f);
			faceCM[3 * f] = cm.x;
			faceCM[3 * f + 1] = cm.y;
			faceCM[3 * f + 2] = cm.z;
			faceArea[f] = tess.GetArea(f);
			const bool one_owned = (neighbors.first < CellNumber) != (neighbors.second < CellNumber);
			wallSlot[f] = (one_owned and tess.BoundaryFace(f)) ? 1 : 0;
		});
		data.wallsNum = 0;
		data.wallFaces.clear();
		for(size_t f = 0; f < faces; ++f)
		{
			if(wallSlot[f] != 0)
			{
				wallSlot[f] = ++data.wallsNum;
				data.wallFaces.push_back(f);
			}
		}
		data.meshPoint.resize(3 * total, VOLT::uninitialized);
		data.pointCM.resize(3 * total, VOLT::uninitialized);
		data.stateIndex.resize(total, VOLT::uninitialized);
		VOLT::vector<double> &meshPoint = data.meshPoint;
		VOLT::vector<double> &pointCM = data.pointCM;
		VOLT::vector<size_t> &stateIndex = data.stateIndex;
		VOLT::HostParallelFor("rich.hydro.slopes", total, [&](size_t p)
		{
			const Vector3D &point = tess.GetMeshPoint(p);
			const Vector3D &cm = tess.GetCellCM(p);
			meshPoint[3 * p] = point.x;
			meshPoint[3 * p + 1] = point.y;
			meshPoint[3 * p + 2] = point.z;
			pointCM[3 * p] = cm.x;
			pointCM[3 * p + 1] = cm.y;
			pointCM[3 * p + 2] = cm.z;
		});
		for(size_t p = 0; p < total; ++p)
		{
			stateIndex[p] = ResolveStateIndex(tess, p, CellNumber, hasPeriodic, mpiGhostMask);
		}
		data.volume.resize(CellNumber, VOLT::uninitialized);
		data.width.resize(CellNumber, VOLT::uninitialized);
		VOLT::vector<double> &volume = data.volume;
		VOLT::vector<double> &width = data.width;
		VOLT::HostParallelFor("rich.hydro.slopes", CellNumber, [&](size_t i)
		{
			volume[i] = tess.GetVolume(i);
			width[i] = tess.GetWidth(i);
		});
		data.pointStamp.assign(total, 0);
		data.wallStamp.assign(data.wallsNum, 0);
		data.touchGeneration = 0;
	}

	void EnsureMeshPacked(LinearGaussArrays &data, Tessellation3D const& tess, bool hasPeriodic,
		const vector<bool> &mpiGhostMask,
		std::function<bool(Tessellation3D const&, size_t)> const& limiter_face_skip,
		std::uint64_t limiter_skip_generation)
	{
		const bool meshChanged = data.meshStamp.Changed(tess);
		if(meshChanged)
		{
			PackMesh(data, tess, hasPeriodic, mpiGhostMask);
		}
		const bool hasSkip = static_cast<bool>(limiter_face_skip);
		if(meshChanged || data.limiterSkipGeneration != limiter_skip_generation || data.hasLimiterSkip != hasSkip)
		{
			data.limiterSkipGeneration = limiter_skip_generation;
			data.hasLimiterSkip = hasSkip;
			if(hasSkip)
			{
				data.limiterSkipFace.resize(data.facesNum, VOLT::uninitialized);
				VOLT::vector<std::uint8_t> &skipFace = data.limiterSkipFace;
				for(size_t f = 0; f < data.facesNum; ++f)
				{
					skipFace[f] = limiter_face_skip(tess, f) ? 1 : 0;
				}
			}
			else
			{
				data.limiterSkipFace.clear();
			}
		}
	}

	// Populates one wall face's ghost cell (with SR gamma scaling applied when SR is true)
	void PackWallSlot(LinearGaussArrays &data, Tessellation3D const& tess, vector<ComputationalCell3D> const& raw_cells,
		Ghost3D const& ghost, double time, bool sr, size_t skip_idx, size_t w)
	{
		const size_t face = data.wallFaces[w];
		const size_t n0 = data.faceNeighbors[2 * face];
		const size_t n1 = data.faceNeighbors[2 * face + 1];
		const bool first_owned = n0 < data.cellsNum;
		const size_t real_index = first_owned ? n0 : n1;
		const size_t ghost_index = first_owned ? n1 : n0;
		ComputationalCell3D wall_cell = ghost.GetGhostCell(tess, raw_cells, real_index, ghost_index, time, face);
		if(sr)
		{
			const double gamma = 1.0 / std::sqrt(1.0 - ScalarProd(wall_cell.velocity, wall_cell.velocity));
			wall_cell.velocity *= gamma;
		}
		data.wallCells[w] = wall_cell;
		PackCellFields(wall_cell, data.wallStates.data() + w * data.config.fields, data.config.tracers);
		if(data.config.skip)
		{
			data.wallSkip[w] = (skip_idx < MAX_STICKERS && wall_cell.stickers[skip_idx]) ? 1 : 0;
		}
	}

	// Full-mesh pack: mesh when changed, all point states from new_cells, and per-face wall states from raw_cells
	void PackMeshAndStates(LinearGaussArrays &data, Tessellation3D const& tess,
		vector<ComputationalCell3D> const& new_cells, vector<ComputationalCell3D> const& raw_cells,
		Ghost3D const& ghost, double time, bool sr, bool hasPeriodic, const vector<bool> &mpiGhostMask,
		const string &skip_key, std::function<bool(Tessellation3D const&, size_t)> const& limiter_face_skip,
		std::uint64_t limiter_skip_generation)
	{
		EnsureMeshPacked(data, tess, hasPeriodic, mpiGhostMask, limiter_face_skip, limiter_skip_generation);
		const size_t total = data.pointsNum;
		assert(new_cells.size() == total);
		const size_t fields = data.config.fields;
		const size_t tracers = data.config.tracers;
		data.states.resize(total * fields, VOLT::uninitialized);
		VOLT::vector<double> &states = data.states;
		VOLT::HostParallelFor("rich.hydro.slopes", total, [&](size_t p)
		{
			PackCellFields(new_cells[p], states.data() + p * fields, tracers);
		});
		const size_t skip_idx = data.config.skip ? FindSkipStickerIndex(skip_key) : MAX_STICKERS;
		data.skip.assign(data.config.skip ? total : 0, 0);
		if(data.config.skip && skip_idx < MAX_STICKERS)
		{
			VOLT::vector<std::uint8_t> &skip = data.skip;
			VOLT::HostParallelFor("rich.hydro.slopes", total, [&](size_t p)
			{
				skip[p] = new_cells[p].stickers[skip_idx] ? 1 : 0;
			});
		}
		data.wallCells.resize(data.wallsNum);
		data.wallStates.resize(data.wallsNum * fields, VOLT::uninitialized);
		data.wallSkip.assign(data.config.skip ? data.wallsNum : 0, 0);
		VOLT::HostParallelFor("rich.hydro.slopes", data.wallsNum, [&](size_t w)
		{
			PackWallSlot(data, tess, raw_cells, ghost, time, sr, skip_idx, w);
		});
	}

	// Compact O(M_c + M_f) state and wall pack for ITS: updates every point and wall that activeCells or activeFaces can read
	void PackActiveStatesAndWalls(LinearGaussArrays &data, Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cell_source, vector<ComputationalCell3D> const& raw_cells,
		Ghost3D const& ghost, double time, bool sr, const string &skip_key)
	{
		const size_t total = data.pointsNum;
		const size_t fields = data.config.fields;
		const size_t tracers = data.config.tracers;
		const size_t activeCellsNum = data.activeCells.size();
		const size_t activeFacesNum = data.activeFaces.size();

		if(data.states.size() != total * fields)
		{
			data.states.resize(total * fields, VOLT::uninitialized);
		}
		if(data.config.skip)
		{
			if(data.skip.size() != total)
			{
				data.skip.assign(total, 0);
			}
		}
		else
		{
			data.skip.clear();
		}
		if(data.wallCells.size() != data.wallsNum)
		{
			data.wallCells.resize(data.wallsNum);
		}
		if(data.wallStates.size() != data.wallsNum * fields)
		{
			data.wallStates.resize(data.wallsNum * fields, VOLT::uninitialized);
		}
		if(data.config.skip)
		{
			if(data.wallSkip.size() != data.wallsNum)
			{
				data.wallSkip.assign(data.wallsNum, 0);
			}
		}
		else
		{
			data.wallSkip.clear();
		}
		if(data.pointStamp.size() != total)
		{
			data.pointStamp.assign(total, 0);
		}
		if(data.wallStamp.size() != data.wallsNum)
		{
			data.wallStamp.assign(data.wallsNum, 0);
		}
		++data.touchGeneration;
		if(data.touchGeneration == 0)
		{
			std::fill(data.pointStamp.begin(), data.pointStamp.end(), 0);
			std::fill(data.wallStamp.begin(), data.wallStamp.end(), 0);
			data.touchGeneration = 1;
		}
		const std::uint32_t gen = data.touchGeneration;

		std::vector<size_t> touchedPoints;
		std::vector<size_t> touchedWalls;
		touchedPoints.reserve(activeCellsNum * 16 + activeFacesNum * 2);
		auto touchPoint = [&](size_t p)
		{
			if(p < total && data.pointStamp[p] != gen)
			{
				data.pointStamp[p] = gen;
				touchedPoints.push_back(p);
			}
		};
		auto touchWall = [&](size_t slot)
		{
			const size_t w = slot - 1;
			if(w < data.wallsNum && data.wallStamp[w] != gen)
			{
				data.wallStamp[w] = gen;
				touchedWalls.push_back(w);
			}
		};

		const size_t *offsets = data.cellFaceOffsets.data();
		const size_t *cFaces = data.cellFaces.data();
		const size_t *fNeigh = data.faceNeighbors.data();
		const size_t *wSlot = data.wallSlot.data();
		const size_t *sIndex = data.stateIndex.data();
		const size_t cellsNum = data.cellsNum;

		for(size_t k = 0; k < activeCellsNum; ++k)
		{
			const size_t cell = data.activeCells[k];
			touchPoint(cell);
			for(size_t e = offsets[cell]; e < offsets[cell + 1]; ++e)
			{
				const size_t face = cFaces[e];
				const size_t other = fNeigh[2 * face] == cell ? fNeigh[2 * face + 1] : fNeigh[2 * face];
				if(other >= cellsNum && wSlot[face] != 0)
				{
					touchWall(wSlot[face]);
				}
				else
				{
					const size_t src = other < cellsNum ? other : sIndex[other];
					touchPoint(src);
				}
			}
		}
		for(size_t m = 0; m < activeFacesNum; ++m)
		{
			const size_t face = data.activeFaces[m];
			for(size_t side = 0; side < 2; ++side)
			{
				const size_t pt = fNeigh[2 * face + side];
				if(pt >= cellsNum && wSlot[face] != 0)
				{
					touchWall(wSlot[face]);
				}
				else
				{
					const size_t src = pt < cellsNum ? pt : sIndex[pt];
					touchPoint(src);
				}
			}
		}

		const size_t skip_idx = data.config.skip ? FindSkipStickerIndex(skip_key) : MAX_STICKERS;
		VOLT::vector<double> &states = data.states;
		VOLT::vector<std::uint8_t> &skip = data.skip;
		VOLT::HostParallelFor("rich.hydro.slopes", touchedPoints.size(), [&](size_t idx)
		{
			const size_t p = touchedPoints[idx];
			PackCellFields(cell_source[p], states.data() + p * fields, tracers);
			if(data.config.skip)
			{
				skip[p] = (skip_idx < MAX_STICKERS && cell_source[p].stickers[skip_idx]) ? 1 : 0;
			}
		});

		data.activeCellStates.resize(activeCellsNum * fields, VOLT::uninitialized);
		VOLT::vector<double> &activeStates = data.activeCellStates;
		VOLT::HostParallelFor("rich.hydro.slopes", activeCellsNum, [&](size_t idx)
		{
			const size_t cell = data.activeCells[idx];
			PackCellFields(cell_source[cell], activeStates.data() + idx * fields, tracers);
		});

		VOLT::HostParallelFor("rich.hydro.slopes", touchedWalls.size(), [&](size_t idx)
		{
			PackWallSlot(data, tess, raw_cells, ghost, time, sr, skip_idx, touchedWalls[idx]);
		});
	}

	bool HasBoundaryFace(Tessellation3D const& tess, size_t cell)
	{
		for(size_t face : tess.GetCellFaces(cell))
		{
			if(tess.BoundaryFace(face))
			{
				return true;
			}
		}
		return false;
	}

	// Each cell's slope and unlimited slope, in the flat arrays; throws the first failure, in the cells' order
	void ComputeSlopes(LinearGaussArrays &data, Tessellation3D const& tess, EquationOfState const& eos,
		vector<ComputationalCell3D> const& cell_source, bool active_subset)
	{
		const gauss::Config &config = data.config;
		const size_t CellNumber = data.cellsNum;
		const size_t count = active_subset ? data.activeCells.size() : CellNumber;
		const size_t size = 3 * config.fields;
		if(active_subset)
		{
			if(data.slopes.size() != CellNumber * size)
			{
				data.slopes.resize(CellNumber * size, VOLT::uninitialized);
			}
			if(data.naive.size() != CellNumber * size)
			{
				data.naive.resize(CellNumber * size, VOLT::uninitialized);
			}
		}
		else
		{
			data.slopes.resize(CellNumber * size);
			data.naive.resize(CellNumber * size);
		}
		data.cellStatus.clear(); // the slopes' stage writes every status
		data.cellStatus.resize(count, VOLT::uninitialized);
		data.soundSpeeds.resize(config.limit ? count : 0);
		data.soundSpeedStatus.assign(config.limit ? count : 0, 0);
		if(count == 0)
		{
			return;
		}
		// The cells' sound speeds, for the limiter
		if(config.limit)
		{
			VOLT::vector<double> &eosInput = active_subset ? data.activeCellStates : data.states;
			eos.de2cArrays(FieldArrays(count, config.fields, config.tracers, eosInput, gauss::InternalEnergy,
				data.soundSpeeds, 0, 1, data.soundSpeedStatus, 1));
		}
		{
			VOLT::Stage stage("rich.hydro.slopes");
			gauss::CellSlopes kernel;
			kernel.mesh = data.MeshView(stage);
			kernel.state = data.StateView(stage);
			kernel.config = data.config;
			kernel.cells = active_subset ? stage.Read(data.activeCells).data() : nullptr;
			kernel.soundSpeeds = data.soundSpeeds.empty() ? nullptr : stage.Read(data.soundSpeeds).data();
			kernel.soundSpeedStatus = data.soundSpeedStatus.empty() ? nullptr : stage.Read(data.soundSpeedStatus).data();
			kernel.slopes = stage.Write(data.slopes).data();
			kernel.naive = stage.Write(data.naive).data();
			kernel.status = stage.Write(data.cellStatus).data();
			stage.For(count, kernel);
		}

		const VOLT::vector<std::uint8_t> &status = data.cellStatus;
		for(size_t item = 0; item < count; ++item)
		{
			if(status[item] == gauss::Ok)
			{
				continue;
			}
			const size_t i = active_subset ? std::as_const(data.activeCells)[item] : item;
			const Vector3D &center = tess.GetMeshPoint(i);
			if(status[item] & gauss::ManyNeighbors)
			{
				std::cout << "Cell has too many neighbors in calc naive slope, Cell x cor " << center.x <<
					" Cell y cor " << center.y << " Cell z cor " << center.z << std::endl;
			}
			const ComputationalCell3D &cell = cell_source[i];
			switch(gauss::Failure(status[item]))
			{
				case gauss::Ok:
					break;
				case gauss::UnresolvedNeighbor:
					for(size_t face : tess.GetCellFaces(i))
					{
						const size_t neighbor = tess.GetFaceNeighbors(face).first == i ? tess.GetFaceNeighbors(face).second :
							tess.GetFaceNeighbors(face).first;
						if(neighbor >= CellNumber && std::as_const(data.wallSlot)[face] != 0)
						{
							continue;
						}
						const size_t other_cell = neighbor < CellNumber ? neighbor : std::as_const(data.stateIndex)[neighbor];
						if(other_cell >= cell_source.size())
						{
							UniversalError error("Unable to resolve periodic neighbor in LinearGauss3D");
							error.addEntry("Cell", static_cast<double>(i));
							error.addEntry("Face", static_cast<double>(face));
							error.addEntry("Resolved neighbor", static_cast<double>(other_cell));
							error.addEntry("Cell array size", static_cast<double>(cell_source.size()));
							throw error;
						}
					}
					throw UniversalError("Unable to resolve periodic neighbor in LinearGauss3D");
				case gauss::BadNeighborDensity:
					throw UniversalError("Bad density getneighborcell");
				case gauss::SingularMatrix:
				{
					// The matrix, again, for the report
					std::vector<double> slope(size), naive(size);
					std::array<double, 10> matrix{};
					gauss::CellSlope(data.MeshView(), data.StateView(), config, i, 0.0, false,
						slope.data(), naive.data(), matrix.data());
					const Vector3D &cell_cm = tess.GetCellCM(i);
					UniversalError eo("Singular matrix");
					eo.addEntry("Cell x cor", center.x);
					eo.addEntry("Cell y cor", center.y);
					eo.addEntry("Cell z cor", center.z);
					eo.addEntry("Cell CMx cor", cell_cm.x);
					eo.addEntry("Cell CMy cor", cell_cm.y);
					eo.addEntry("Cell CMz cor", cell_cm.z);
					eo.addEntry("Cell volume", tess.GetVolume(i));
					eo.addEntry("Det was", matrix[9]);
					for(size_t face : tess.GetCellFaces(i))
					{
						const size_t other = tess.GetFaceNeighbors(face).first == i ? tess.GetFaceNeighbors(face).second :
							tess.GetFaceNeighbors(face).first;
						const Vector3D c_ij = tess.FaceCM(face) - 0.5 * (tess.GetCellCM(other) + cell_cm);
						eo.addEntry("Neighbor x", tess.GetMeshPoint(other).x);
						eo.addEntry("Neighbor y", tess.GetMeshPoint(other).y);
						eo.addEntry("Neighbor z", tess.GetMeshPoint(other).z);
						eo.addEntry("Face", static_cast<double>(face));
						eo.addEntry("Neighbor Cx", c_ij.x);
						eo.addEntry("Neighbor Cy", c_ij.y);
						eo.addEntry("Neighbor Cz", c_ij.z);
						eo.addEntry("Face Cx", tess.FaceCM(face).x);
						eo.addEntry("Face Cy", tess.FaceCM(face).y);
						eo.addEntry("Face Cz", tess.FaceCM(face).z);
						eo.addEntry("Face area", tess.GetArea(face));
					}
					for (size_t j = 0; j < 9; ++j)
						eo.addEntry("M", matrix[j]);
					throw eo;
				}
				case gauss::BadSlope:
				{
					UniversalError eo("Bad slope");
					eo.addEntry("boundary_slope", HasBoundaryFace(tess, i));
					throw eo;
				}
				case gauss::BadEos:
#ifdef RICH_DEBUG
					try
					{
#endif
						eos.de2c(cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
						throw UniversalError("LinearGauss3D: the equation of state failed at a cell");
#ifdef RICH_DEBUG
					}
					catch (UniversalError &eo)
					{
						eo.addEntry("Error LinearGauss3D", 0);
						eo.addEntry("Cell number", i);
						throw eo;
					}
#endif
				case gauss::BadLimitedSlope:
				{
					UniversalError eo("Bad slope limited");
					eo.addEntry("boundary_slope", HasBoundaryFace(tess, i));
#ifdef RICH_DEBUG
					eo.addEntry("Error LinearGauss3D", 0);
					eo.addEntry("Cell number", i);
#endif
					throw eo;
				}
				default:
					throw UniversalError("LinearGauss3D: unknown slope status");
			}
		}
	}

	// Copies the cells' flat slopes into rslopes (sized for the cells); the unlimited ones wait for GetSlopesUnlimited
	void UnpackSlopes(LinearGaussArrays &data, vector<Slope3D> &rslopes, bool active_subset)
	{
		const size_t size = 3 * data.config.fields;
		const VOLT::vector<double> &slopes = data.slopes;
		if(active_subset)
		{
			const VOLT::vector<size_t> &activeCells = data.activeCells;
			VOLT::HostParallelFor("rich.hydro.slopes", activeCells.size(), [&](size_t item)
			{
				const size_t i = activeCells[item];
				SetSlope(rslopes[i], slopes.data() + i * size, data.config.fields, data.config.tracers);
			});
		}
		else
		{
			VOLT::HostParallelFor("rich.hydro.slopes", data.cellsNum, [&](size_t i)
			{
				SetSlope(rslopes[i], slopes.data() + i * size, data.config.fields, data.config.tracers);
			});
		}
		data.naivePending = true;
	}

	// Copies the cells' unlimited slopes into naive_rslopes (sized for the cells)
	void UnpackNaiveSlopes(LinearGaussArrays &data, vector<Slope3D> &naive_rslopes)
	{
		const size_t size = 3 * data.config.fields;
		const VOLT::vector<double> &naive = data.naive;
		if(data.activeSubset)
		{
			const VOLT::vector<size_t> &activeCells = data.activeCells;
			VOLT::HostParallelFor("rich.hydro.slopes", activeCells.size(), [&](size_t item)
			{
				const size_t i = activeCells[item];
				SetSlope(naive_rslopes[i], naive.data() + i * size, data.config.fields, data.config.tracers);
			});
		}
		else
		{
			VOLT::HostParallelFor("rich.hydro.slopes", data.cellsNum, [&](size_t i)
			{
				SetSlope(naive_rslopes[i], naive.data() + i * size, data.config.fields, data.config.tracers);
			});
		}
		data.naivePending = false;
	}

	/* The flat slopes from rslopes (which has the exchanged ghosts): the ghosts' (zero past rslopes), and with cells
	   the cells' too */
	void PackSlopes(LinearGaussArrays &data, vector<Slope3D> const& rslopes, bool cells)
	{
		const size_t size = 3 * data.config.fields;
		const auto pack = [&](VOLT::vector<double> &flat, size_t first, size_t count)
		{
			flat.resize(count * size, VOLT::uninitialized);
			VOLT::vector<double> &slopes = flat;
			const size_t known = std::min(count, rslopes.size() > first ? rslopes.size() - first : 0);
			VOLT::HostParallelFor("rich.hydro.slopes", known, [&](size_t k)
			{
				GetSlope(rslopes[first + k], slopes.data() + k * size, data.config.fields, data.config.tracers);
			});
			std::fill(slopes.begin() + static_cast<std::ptrdiff_t>(known * size), slopes.end(), 0.0);
		};
		if(cells)
		{
			pack(data.slopes, 0, data.cellsNum);
		}
		pack(data.ghostSlopes, data.cellsNum, data.pointsNum - data.cellsNum);
	}

	// O(M_f) ghost slope packing for ITS: packs only the non-wall ghost endpoints of activeFaces
	void PackActiveGhostSlopes(LinearGaussArrays &data, vector<Slope3D> const& rslopes,
		size_t validSlopeBound = std::numeric_limits<size_t>::max())
	{
		const size_t size = 3 * data.config.fields;
		const size_t ghostsNum = data.pointsNum - data.cellsNum;
		if(data.ghostSlopes.size() != ghostsNum * size)
		{
			data.ghostSlopes.resize(ghostsNum * size, VOLT::uninitialized);
		}
		if(ghostsNum == 0 || data.activeFaces.empty())
		{
			return;
		}
		++data.touchGeneration;
		if(data.touchGeneration == 0)
		{
			std::fill(data.pointStamp.begin(), data.pointStamp.end(), 0);
			std::fill(data.wallStamp.begin(), data.wallStamp.end(), 0);
			data.touchGeneration = 1;
		}
		const std::uint32_t gen = data.touchGeneration;
		std::vector<size_t> ghostSources;
		const size_t *fNeigh = data.faceNeighbors.data();
		const size_t *wSlot = data.wallSlot.data();
		const size_t *sIndex = data.stateIndex.data();
		const size_t cellsNum = data.cellsNum;
		for(size_t m = 0; m < data.activeFaces.size(); ++m)
		{
			const size_t face = data.activeFaces[m];
			const size_t n0 = fNeigh[2 * face];
			const size_t n1 = fNeigh[2 * face + 1];
			if(n0 >= cellsNum && n1 >= cellsNum)
			{
				continue;
			}
			if(wSlot[face] != 0)
			{
				continue;
			}
			for(size_t side = 0; side < 2; ++side)
			{
				const size_t pt = fNeigh[2 * face + side];
				if(pt < cellsNum)
				{
					continue;
				}
				const size_t src = sIndex[pt];
				if(src >= cellsNum && src < data.pointsNum && data.pointStamp[src] != gen)
				{
					data.pointStamp[src] = gen;
					ghostSources.push_back(src);
				}
			}
		}
		VOLT::vector<double> &ghostSlopes = data.ghostSlopes;
		VOLT::HostParallelFor("rich.hydro.slopes", ghostSources.size(), [&](size_t idx)
		{
			const size_t src = ghostSources[idx];
			double *dst = ghostSlopes.data() + (src - cellsNum) * size;
			if(src < validSlopeBound && src < rslopes.size())
			{
				GetSlope(rslopes[src], dst, data.config.fields, data.config.tracers);
			}
			else
			{
				std::fill(dst, dst + size, 0.0);
			}
		});
	}

	// Both sides of each face (or each active face) in the flat arrays, with the equation of state applied
	void ComputeFaceValues(LinearGaussArrays &data, Tessellation3D const& tess, EquationOfState const& eos,
		Ghost3D const& ghost, vector<ComputationalCell3D> const& raw_cells, vector<Slope3D> const& rslopes,
		double time, bool active_subset)
	{
		const gauss::Config &config = data.config;
		const size_t CellNumber = data.cellsNum;
		const size_t faceCount = active_subset ? data.activeFaces.size() : data.facesNum;
		const size_t size = 3 * config.fields;

		// The ghosts' slopes at the box
		if(active_subset)
		{
			if(data.wallSlopes.size() != data.wallsNum * size)
			{
				data.wallSlopes.resize(data.wallsNum * size, VOLT::uninitialized);
			}
			VOLT::vector<double> &wallSlopes = data.wallSlopes;
			const VOLT::vector<size_t> &wallSlot = data.wallSlot;
			for(size_t m = 0; m < faceCount; ++m)
			{
				const size_t f = data.activeFaces[m];
				const size_t slot = wallSlot[f];
				if(slot == 0)
				{
					continue;
				}
				const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(f);
				const size_t N0 = neighbors.first >= CellNumber ? neighbors.first : neighbors.second;
				GetSlope(ghost.GetGhostGradient(tess, raw_cells, rslopes, N0, time, f),
					wallSlopes.data() + (slot - 1) * size, config.fields, config.tracers);
			}
		}
		else
		{
			data.wallSlopes.resize(data.wallsNum * size);
			VOLT::vector<double> &wallSlopes = data.wallSlopes;
			for(size_t w = 0; w < data.wallsNum; ++w)
			{
				const size_t f = data.wallFaces[w];
				const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(f);
				const size_t N0 = neighbors.first >= CellNumber ? neighbors.first : neighbors.second;
				GetSlope(ghost.GetGhostGradient(tess, raw_cells, rslopes, N0, time, f),
					wallSlopes.data() + w * size, config.fields, config.tracers);
			}
		}

		VOLT::vector<double> &valuesVec = active_subset ? data.activeFaceValues : data.faceValues;
		VOLT::vector<std::uint8_t> &statusVec = active_subset ? data.activeFaceStatus : data.faceStatus;
		valuesVec.resize(2 * faceCount * config.fields);
		statusVec.clear(); // the sides' stage writes every status
		statusVec.resize(2 * faceCount, VOLT::uninitialized);
		if(faceCount == 0)
		{
			return;
		}
		{
			VOLT::Stage stage("rich.hydro.slopes");
			gauss::FaceSides sides;
			sides.mesh = data.MeshView(stage);
			sides.state = data.StateView(stage);
			sides.config = data.config;
			sides.faces = active_subset ? stage.Read(data.activeFaces).data() : nullptr;
			sides.slopes = data.slopes.empty() ? nullptr : stage.Read(data.slopes).data();
			sides.ghostSlopes = data.ghostSlopes.empty() ? nullptr : stage.Read(data.ghostSlopes).data();
			sides.wallSlopes = data.wallSlopes.empty() ? nullptr : stage.Read(data.wallSlopes).data();
			sides.values = stage.Write(valuesVec).data();
			sides.status = stage.Write(statusVec).data();
			stage.For(faceCount, sides);
		}
		// The equation of state of the sides, then their checks
		if(config.pressureCalc)
		{
			eos.dp2eArrays(FieldArrays(2 * faceCount, config.fields, config.tracers, valuesVec, gauss::Pressure,
				valuesVec, gauss::InternalEnergy, config.fields, statusVec, gauss::BadEos));
		}
		else
		{
			eos.de2pArrays(FieldArrays(2 * faceCount, config.fields, config.tracers, valuesVec, gauss::InternalEnergy,
				valuesVec, gauss::Pressure, config.fields, statusVec, gauss::BadEos));
		}
		VOLT::Stage stage("rich.hydro.slopes");
		gauss::FaceChecks checks;
		checks.config = data.config;
		checks.values = stage.Write(valuesVec).data();
		checks.status = stage.Write(statusVec).data();
		stage.For(2 * faceCount, checks);
	}

	// Source cell for a face side (wallCells for box boundary ghost sides, cell_source otherwise)
	ComputationalCell3D const& SideSourceCell(const LinearGaussArrays &data,
		vector<ComputationalCell3D> const& cell_source, size_t face, size_t side)
	{
		const size_t point = data.faceNeighbors[2 * face + side];
		if(point >= data.cellsNum && data.wallSlot[face] != 0)
		{
			return data.wallCells[data.wallSlot[face] - 1];
		}
		const size_t source = point < data.cellsNum ? point : data.stateIndex[point];
		return cell_source[source];
	}

	// A face side as a cell: its point's state, with the interpolated fields from `values`
	void SetSideFromBuffer(const LinearGaussArrays &data, vector<ComputationalCell3D> const& cell_source,
		size_t face, size_t side, const double *values, ComputationalCell3D &out)
	{
		ReplaceComputationalCell(out, SideSourceCell(data, cell_source, face, side));
		SetFields(out, values, data.config.tracers);
	}

	void SetSide(const LinearGaussArrays &data, vector<ComputationalCell3D> const& cell_source, size_t face, size_t side,
		ComputationalCell3D &value)
	{
		SetSideFromBuffer(data, cell_source, face, side,
			data.faceValues.data() + (2 * face + side) * data.config.fields, value);
	}

	ComputationalCell3D SideCellFromBuffer(const LinearGaussArrays &data, vector<ComputationalCell3D> const& cell_source,
		size_t face, size_t side, const double *values)
	{
		ComputationalCell3D value;
		SetSideFromBuffer(data, cell_source, face, side, values, value);
		return value;
	}

	// Rare-face host repair after FaceChecks: contracts thermodynamic & tracer increments together via
	// close_interpolated_thermodynamics on any failed side, writing repaired values back to the flat VOLT buffer.
	void RepairFailedFaceSides(LinearGaussArrays &data, EquationOfState const& eos,
		vector<ComputationalCell3D> const& cell_source, bool active_subset)
	{
		VOLT::vector<double> &valuesVec = active_subset ? data.activeFaceValues : data.faceValues;
		VOLT::vector<std::uint8_t> &status = active_subset ? data.activeFaceStatus : data.faceStatus;
		const auto failed = [](std::uint8_t s) { return s == gauss::BadEos or s == gauss::BadFace; };
		if(std::none_of(status.begin(), status.end(), failed))
		{
			return;
		}
		const gauss::Mesh mesh = data.MeshView();
		const gauss::State state = data.StateView();
		const gauss::Config &config = data.config;
		const double *slopes = data.slopes.empty() ? nullptr : data.slopes.data();
		const double *ghostSlopes = data.ghostSlopes.empty() ? nullptr : data.ghostSlopes.data();
		const double *wallSlopes = data.wallSlopes.empty() ? nullptr : data.wallSlopes.data();
		const size_t faceCount = active_subset ? data.activeFaces.size() : data.facesNum;
		std::array<double, gauss::maxFields> pre_eos{};
		ComputationalCell3D repaired;

		for(size_t item = 0; item < faceCount; ++item)
		{
			for(size_t side = 0; side < 2; ++side)
			{
				const size_t idx = 2 * item + side;
				if(not failed(status[idx]))
				{
					continue;
				}
				const size_t face = active_subset ? data.activeFaces[item] : item;
				if(gauss::FaceSide(mesh, state, config, slopes, ghostSlopes, wallSlopes,
					face, side, pre_eos.data()) == gauss::NoSide)
				{
					continue;
				}
				ComputationalCell3D const& source = SideSourceCell(data, cell_source, face, side);
				ReplaceComputationalCell(repaired, source);
				SetFields(repaired, pre_eos.data(), config.tracers);
				try
				{
					close_interpolated_thermodynamics(repaired, eos, config.pressureCalc,
						source.density, source.pressure, source.internal_energy, source.tracers);
					if(not config.pressureCalc && config.energyTracer < config.tracers)
					{
						repaired.tracers[config.energyTracer] = repaired.internal_energy;
					}
					CheckCell(repaired);
				}
				catch(UniversalError &)
				{
					continue;
				}
				PackCellFields(repaired, valuesVec.data() + idx * config.fields, config.tracers);
				status[idx] = gauss::Ok;
			}
		}
	}

	/* The error of an equation of state that failed at a face: calls it again, on the host, with the face's values
	   (before the equation of state), and returns what it throws */
	UniversalError FaceEosError(EquationOfState const& eos, bool pressure_calc, ComputationalCell3D const& value)
	{
		try
		{
			if(pressure_calc)
			{
				eos.dp2e(value.density, value.pressure, value.tracers, ComputationalCell3D::tracerNames);
			}
			else
			{
				eos.de2p(value.density, value.internal_energy, value.tracers, ComputationalCell3D::tracerNames);
			}
		}
		catch(UniversalError &eo)
		{
			eo.addEntry("density", value.density);
			eo.addEntry("internal energy", value.internal_energy);
			return eo;
		}
		UniversalError eo("LinearGauss3D: the equation of state failed at a face");
		eo.addEntry("density", value.density);
		eo.addEntry("pressure", value.pressure);
		eo.addEntry("internal energy", value.internal_energy);
		return eo;
	}

	void ThrowOwnedSideError(const LinearGaussArrays &data, EquationOfState const& eos, bool pressure_calc,
		vector<ComputationalCell3D> const& cell_source, vector<Slope3D> const& rslopes,
		size_t cell, size_t face, size_t side, std::uint8_t st, const double *valPtr)
	{
		const ComputationalCell3D &source_cell = cell_source[cell];
		const Slope3D &cell_slope = rslopes[cell];
		const ComputationalCell3D value = SideCellFromBuffer(data, cell_source, face, side, valPtr);
		UniversalError eo = st == gauss::BadEos ? FaceEosError(eos, pressure_calc, value) :
			UniversalError("Bad cell after interpolation in LinearGauss3D");
		eo.addEntry(side == 0 ? "dslope_x" : "dslope_x1",  cell_slope.xderivative.density);
		eo.addEntry(side == 0 ? "dslope_y" : "dslope_y1",  cell_slope.yderivative.density);
		eo.addEntry(side == 0 ? "dslope_z" : "dslope_z1",  cell_slope.zderivative.density);
		eo.addEntry("Old density", source_cell.density);
		eo.addEntry("Old internal energy", source_cell.internal_energy);
		eo.addEntry("Face", static_cast<double>(face));
		eo.addEntry("Cell", static_cast<double>(cell));
		eo.addEntry("Vx", source_cell.velocity.x);
		eo.addEntry("Vy", source_cell.velocity.y);
		eo.addEntry("Vz", source_cell.velocity.z);
		eo.addEntry("Cell id", static_cast<double>(source_cell.ID));
		eo.addEntry("Interpolated density",value.density);
		eo.addEntry("Interpolated pressure",value.pressure);
		eo.addEntry("Interpolated internal energy",value.internal_energy);
		eo.addEntry("Interpolated Vx",value.velocity.x);
		eo.addEntry("Interpolated Vy",value.velocity.y);
		eo.addEntry("Interpolated Vz",value.velocity.z);
		throw eo;
	}

	void ThrowGhostSideError(const LinearGaussArrays &data, Tessellation3D const& tess, EquationOfState const& eos,
		bool pressure_calc, vector<ComputationalCell3D> const& cell_source, vector<Slope3D> const& rslopes,
		size_t face, size_t side, size_t N0, std::uint8_t st, const double *valPtr)
	{
		const size_t stateIndex = data.wallSlot[face] != 0 ? N0 : data.stateIndex[N0];
		const ComputationalCell3D &source_cell = SideSourceCell(data, cell_source, face, side);
		const ComputationalCell3D value = SideCellFromBuffer(data, cell_source, face, side, valPtr);
		UniversalError eo = st == gauss::BadEos ? FaceEosError(eos, pressure_calc, value) :
			UniversalError("Bad cell after interpolation in LinearGauss3D");
		eo.addEntry("old density", source_cell.density);
		eo.addEntry("old internal energy", source_cell.internal_energy);
		eo.addEntry("Boundary Face", static_cast<double>(face));
		eo.addEntry("Cell", static_cast<double>(N0));
		eo.addEntry("Vx", source_cell.velocity.x);
		eo.addEntry("Vy", source_cell.velocity.y);
		eo.addEntry("Vz", source_cell.velocity.z);
		eo.addEntry("Cell id", static_cast<double>(source_cell.ID));
		eo.addEntry("Interpolated density",value.density);
		eo.addEntry("Interpolated pressure",value.pressure);
		eo.addEntry("Interpolated internal energy",value.internal_energy);
		eo.addEntry("Interpolated Vx",value.velocity.x);
		eo.addEntry("Interpolated Vy",value.velocity.y);
		eo.addEntry("Interpolated Vz",value.velocity.z);
		eo.addEntry("Face CMx", tess.FaceCM(face).x);
		eo.addEntry("Face CMy", tess.FaceCM(face).y);
		eo.addEntry("Face CMz", tess.FaceCM(face).z);
		eo.addEntry("Cell CMx", tess.GetCellCM(N0).x);
		eo.addEntry("Cell CMy", tess.GetCellCM(N0).y);
		eo.addEntry("Cell CMz", tess.GetCellCM(N0).z);
		const size_t N1 = side == 0 ? tess.GetFaceNeighbors(face).second : tess.GetFaceNeighbors(face).first;
		eo.addEntry("Other cell ID", static_cast<double>(cell_source[N1].ID));
		eo.addEntry("Other Cell CMx", tess.GetCellCM(N1).x);
		eo.addEntry("Other Cell CMy", tess.GetCellCM(N1).y);
		eo.addEntry("Other Cell CMz", tess.GetCellCM(N1).z);
		eo.addEntry("Other Cell density", cell_source[N1].density);
		eo.addEntry("Other Cell pressure", cell_source[N1].pressure);
		if(side == 0 && stateIndex < rslopes.size())
		{
			eo.addEntry("Slopex", rslopes[stateIndex].xderivative.density);
			eo.addEntry("Slopey", rslopes[stateIndex].yderivative.density);
			eo.addEntry("Slopez", rslopes[stateIndex].zderivative.density);
		}
#ifdef RICH_MPI
		int rank = 0;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		eo.addEntry("Rank", static_cast<double>(rank));
		for (size_t j = 0; j < tess.GetGhostIndeces().size(); ++j)
			for (size_t k = 0; k < tess.GetGhostIndeces()[j].size(); ++k)
				if (tess.GetGhostIndeces()[j][k] == N0)
				{
					eo.addEntry("Point recv from proc", static_cast<double>(tess.GetDuplicatedProcs()[j]));
					eo.addEntry("Point recv index", static_cast<double>(k));
					eo.addEntry("Point proc index", static_cast<double>(j));
				}
#endif
		throw eo;
	}

	// Throws the first failed face side, in the order of the original loops: each cell's own faces, then the ghosts' sides
	void ReportFaceErrors(const LinearGaussArrays &data, Tessellation3D const& tess, EquationOfState const& eos,
		bool pressure_calc, vector<ComputationalCell3D> const& cell_source, vector<Slope3D> const& rslopes,
		bool active_subset)
	{
		const VOLT::vector<double> &valuesVec = active_subset ? data.activeFaceValues : data.faceValues;
		const VOLT::vector<std::uint8_t> &status = active_subset ? data.activeFaceStatus : data.faceStatus;
		const auto failed = [](std::uint8_t s) { return s == gauss::BadEos or s == gauss::BadFace; };
		if(std::none_of(status.begin(), status.end(), failed))
		{
			return;
		}
		const size_t CellNumber = data.cellsNum;
		if(active_subset)
		{
			const size_t faceCount = data.activeFaces.size();
			for(size_t m = 0; m < faceCount; ++m)
			{
				const size_t face = data.activeFaces[m];
				for(size_t side = 0; side < 2; ++side)
				{
					const size_t pt = data.faceNeighbors[2 * face + side];
					if(pt >= CellNumber or not failed(status[2 * m + side]))
					{
						continue;
					}
					ThrowOwnedSideError(data, eos, pressure_calc, cell_source, rslopes, pt, face, side,
						status[2 * m + side], valuesVec.data() + (2 * m + side) * data.config.fields);
				}
			}
			for(size_t m = 0; m < faceCount; ++m)
			{
				const size_t face = data.activeFaces[m];
				for(size_t side = 0; side < 2; ++side)
				{
					const size_t pt = data.faceNeighbors[2 * face + side];
					if(pt < CellNumber or not failed(status[2 * m + side]))
					{
						continue;
					}
					ThrowGhostSideError(data, tess, eos, pressure_calc, cell_source, rslopes, face, side, pt,
						status[2 * m + side], valuesVec.data() + (2 * m + side) * data.config.fields);
				}
			}
			return;
		}
		for(size_t i = 0; i < CellNumber; ++i)
		{
			for(size_t face : tess.GetCellFaces(i))
			{
				const size_t side = tess.GetFaceNeighbors(face).first == i ? 0 : 1;
				if(not failed(status[2 * face + side]))
				{
					continue;
				}
				ThrowOwnedSideError(data, eos, pressure_calc, cell_source, rslopes, i, face, side,
					status[2 * face + side], valuesVec.data() + (2 * face + side) * data.config.fields);
			}
		}
		for(size_t i = 0; i < CellNumber; ++i)
		{
			for(size_t face : tess.GetCellFaces(i))
			{
				const size_t side = tess.GetFaceNeighbors(face).first == i ? 1 : 0;
				const size_t N0 = side == 0 ? tess.GetFaceNeighbors(face).first : tess.GetFaceNeighbors(face).second;
				if(N0 < CellNumber or not failed(status[2 * face + side]))
				{
					continue;
				}
				ThrowGhostSideError(data, tess, eos, pressure_calc, cell_source, rslopes, face, side, N0,
					status[2 * face + side], valuesVec.data() + (2 * face + side) * data.config.fields);
			}
		}
	}

	// Zero-copy L1-resident scratch for bit-exact Backend::Serial slope calculation via gauss::CellSlope
	struct SerialCellScratch
	{
		size_t capK = 0;
		size_t capFields = 0;
		std::array<size_t, 2> cellFaceOffsets{0, 0};
		std::vector<size_t> cellFaces;
		std::vector<size_t> faceNeighbors;
		std::vector<size_t> wallSlot;
		std::vector<size_t> stateIndex;
		std::vector<std::uint8_t> limiterSkipFace;
		std::vector<double> faceCM;
		std::vector<double> faceArea;
		std::vector<double> meshPoint;
		std::vector<double> pointCM;
		double volume = 0.0;
		double width = 0.0;
		std::vector<double> values;
		std::vector<std::uint8_t> skip;
		std::array<double, 3 * gauss::maxFields> slopeBuf{};
		std::array<double, 3 * gauss::maxFields> naiveBuf{};
		ComputationalCell3D wallCell;

		void Ensure(size_t K, size_t fields)
		{
			const size_t needK = K > 0 ? K : 1;
			if(needK > capK)
			{
				cellFaces.resize(needK);
				faceNeighbors.resize(2 * needK);
				wallSlot.assign(needK, 0);
				for(size_t k = 0; k < needK; ++k)
				{
					cellFaces[k] = k;
					faceNeighbors[2 * k] = 0;
					faceNeighbors[2 * k + 1] = 1 + k;
				}
				stateIndex.resize(1 + needK);
				limiterSkipFace.resize(needK);
				faceCM.resize(3 * needK);
				faceArea.resize(needK);
				meshPoint.resize(3 * (1 + needK));
				pointCM.resize(3 * (1 + needK));
				skip.resize(1 + needK);
				capK = needK;
			}
			if(fields > capFields || values.size() < (1 + capK) * fields)
			{
				values.resize((1 + capK) * fields);
				capFields = fields;
			}
		}
	};

	// Computes one cell's limited & unlimited slopes directly into rslope/naive_rslope via unmodified gauss::CellSlope
	void ComputeCellSlopeSerial(Tessellation3D const& tess, vector<ComputationalCell3D> const& cell_source,
		vector<ComputationalCell3D> const& raw_cells, Ghost3D const& ghost, EquationOfState const& eos,
		gauss::Config const& config, double time, bool sr, bool hasPeriodic, vector<bool> const& mpiGhostMask,
		size_t skip_idx, std::function<bool(Tessellation3D const&, size_t)> const& limiter_face_skip,
		size_t i, SerialCellScratch &s, Slope3D &rslope, Slope3D &naive_rslope)
	{
		const size_t CellNumber = tess.GetPointNo();
		face_vec const& faces = tess.GetCellFaces(i);
		const size_t K = faces.size();
		const size_t fields = config.fields;
		const size_t tracers = config.tracers;
		const bool hasSkip = config.skip && skip_idx < MAX_STICKERS;
		const bool hasLimiterSkip = static_cast<bool>(limiter_face_skip);

		s.Ensure(K, fields);
		s.cellFaceOffsets[0] = 0;
		s.cellFaceOffsets[1] = K;
		const Vector3D &center = tess.GetMeshPoint(i);
		const Vector3D &cell_cm = tess.GetCellCM(i);
		s.meshPoint[0] = center.x;
		s.meshPoint[1] = center.y;
		s.meshPoint[2] = center.z;
		s.pointCM[0] = cell_cm.x;
		s.pointCM[1] = cell_cm.y;
		s.pointCM[2] = cell_cm.z;
		s.volume = tess.GetVolume(i);
		s.width = tess.GetWidth(i);
		s.stateIndex[0] = 0;

		const ComputationalCell3D &cell = cell_source[i];
		PackCellFields(cell, s.values.data(), tracers);
		if(config.skip)
		{
			s.skip[0] = (hasSkip && cell.stickers[skip_idx]) ? 1 : 0;
		}

		for(size_t k = 0; k < K; ++k)
		{
			const size_t face = faces[k];
			const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(face);
			const size_t other = neighbors.first == i ? neighbors.second : neighbors.first;
			const Vector3D &fcm = tess.FaceCM(face);
			s.faceCM[3 * k] = fcm.x;
			s.faceCM[3 * k + 1] = fcm.y;
			s.faceCM[3 * k + 2] = fcm.z;
			s.faceArea[k] = tess.GetArea(face);
			const Vector3D &otherPt = tess.GetMeshPoint(other);
			const Vector3D &otherCM = tess.GetCellCM(other);
			s.meshPoint[3 * (1 + k)] = otherPt.x;
			s.meshPoint[3 * (1 + k) + 1] = otherPt.y;
			s.meshPoint[3 * (1 + k) + 2] = otherPt.z;
			s.pointCM[3 * (1 + k)] = otherCM.x;
			s.pointCM[3 * (1 + k) + 1] = otherCM.y;
			s.pointCM[3 * (1 + k) + 2] = otherCM.z;
			if(hasLimiterSkip)
			{
				s.limiterSkipFace[k] = limiter_face_skip(tess, face) ? 1 : 0;
			}
			if(other >= CellNumber && tess.BoundaryFace(face))
			{
				s.wallCell = ghost.GetGhostCell(tess, raw_cells, i, other, time, face);
				if(sr)
				{
					const double gamma = 1.0 / std::sqrt(1.0 - ScalarProd(s.wallCell.velocity, s.wallCell.velocity));
					s.wallCell.velocity *= gamma;
				}
				s.stateIndex[1 + k] = 1 + k;
				PackCellFields(s.wallCell, s.values.data() + (1 + k) * fields, tracers);
				if(config.skip)
				{
					s.skip[1 + k] = (hasSkip && s.wallCell.stickers[skip_idx]) ? 1 : 0;
				}
			}
			else
			{
				const size_t src = other < CellNumber ? other :
					ResolveStateIndex(tess, other, CellNumber, hasPeriodic, mpiGhostMask);
				if(src >= cell_source.size())
				{
					s.stateIndex[1 + k] = 1 + K;
					if(config.skip)
					{
						s.skip[1 + k] = 0;
					}
				}
				else
				{
					s.stateIndex[1 + k] = 1 + k;
					PackCellFields(cell_source[src], s.values.data() + (1 + k) * fields, tracers);
					if(config.skip)
					{
						s.skip[1 + k] = (hasSkip && cell_source[src].stickers[skip_idx]) ? 1 : 0;
					}
				}
			}
		}

		gauss::Mesh localMesh;
		localMesh.cellFaceOffsets = s.cellFaceOffsets.data();
		localMesh.cellFaces = s.cellFaces.data();
		localMesh.faceNeighbors = s.faceNeighbors.data();
		localMesh.faceCM = s.faceCM.data();
		localMesh.faceArea = s.faceArea.data();
		localMesh.wallSlot = s.wallSlot.data();
		localMesh.limiterSkipFace = hasLimiterSkip ? s.limiterSkipFace.data() : nullptr;
		localMesh.meshPoint = s.meshPoint.data();
		localMesh.pointCM = s.pointCM.data();
		localMesh.volume = &s.volume;
		localMesh.width = &s.width;
		localMesh.stateIndex = s.stateIndex.data();
		localMesh.cellsNum = 1;
		localMesh.pointsNum = 1 + K;

		gauss::State localState;
		localState.values = s.values.data();
		localState.skip = config.skip ? s.skip.data() : nullptr;

		double soundSpeed = 0.0;
		bool soundSpeedFailed = false;
		if(config.limit)
		{
			try
			{
				soundSpeed = eos.de2c(cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
			}
			catch(UniversalError &)
			{
				soundSpeedFailed = true;
			}
		}

		const std::uint8_t status = gauss::CellSlope(localMesh, localState, config, 0, soundSpeed, soundSpeedFailed,
			s.slopeBuf.data(), s.naiveBuf.data());
		if(status != gauss::Ok)
		{
			if(status & gauss::ManyNeighbors)
			{
				std::cout << "Cell has too many neighbors in calc naive slope, Cell x cor " << center.x <<
					" Cell y cor " << center.y << " Cell z cor " << center.z << std::endl;
			}
			switch(gauss::Failure(status))
			{
				case gauss::Ok:
					break;
				case gauss::UnresolvedNeighbor:
					for(size_t face : faces)
					{
						const size_t neighbor = tess.GetFaceNeighbors(face).first == i ?
							tess.GetFaceNeighbors(face).second : tess.GetFaceNeighbors(face).first;
						if(neighbor >= CellNumber && tess.BoundaryFace(face))
						{
							continue;
						}
						const size_t other_cell = neighbor < CellNumber ? neighbor :
							ResolveStateIndex(tess, neighbor, CellNumber, hasPeriodic, mpiGhostMask);
						if(other_cell >= cell_source.size())
						{
							UniversalError error("Unable to resolve periodic neighbor in LinearGauss3D");
							error.addEntry("Cell", static_cast<double>(i));
							error.addEntry("Face", static_cast<double>(face));
							error.addEntry("Resolved neighbor", static_cast<double>(other_cell));
							error.addEntry("Cell array size", static_cast<double>(cell_source.size()));
							throw error;
						}
					}
					throw UniversalError("Unable to resolve periodic neighbor in LinearGauss3D");
				case gauss::BadNeighborDensity:
					throw UniversalError("Bad density getneighborcell");
				case gauss::SingularMatrix:
				{
					std::array<double, 10> matrix{};
					gauss::CellSlope(localMesh, localState, config, 0, 0.0, false,
						s.slopeBuf.data(), s.naiveBuf.data(), matrix.data());
					UniversalError eo("Singular matrix");
					eo.addEntry("Cell x cor", center.x);
					eo.addEntry("Cell y cor", center.y);
					eo.addEntry("Cell z cor", center.z);
					eo.addEntry("Cell CMx cor", cell_cm.x);
					eo.addEntry("Cell CMy cor", cell_cm.y);
					eo.addEntry("Cell CMz cor", cell_cm.z);
					eo.addEntry("Cell volume", s.volume);
					eo.addEntry("Det was", matrix[9]);
					for(size_t face : faces)
					{
						const size_t other = tess.GetFaceNeighbors(face).first == i ?
							tess.GetFaceNeighbors(face).second : tess.GetFaceNeighbors(face).first;
						const Vector3D c_ij = tess.FaceCM(face) - 0.5 * (tess.GetCellCM(other) + cell_cm);
						eo.addEntry("Neighbor x", tess.GetMeshPoint(other).x);
						eo.addEntry("Neighbor y", tess.GetMeshPoint(other).y);
						eo.addEntry("Neighbor z", tess.GetMeshPoint(other).z);
						eo.addEntry("Face", static_cast<double>(face));
						eo.addEntry("Neighbor Cx", c_ij.x);
						eo.addEntry("Neighbor Cy", c_ij.y);
						eo.addEntry("Neighbor Cz", c_ij.z);
						eo.addEntry("Face Cx", tess.FaceCM(face).x);
						eo.addEntry("Face Cy", tess.FaceCM(face).y);
						eo.addEntry("Face Cz", tess.FaceCM(face).z);
						eo.addEntry("Face area", tess.GetArea(face));
					}
					for(size_t j = 0; j < 9; ++j)
					{
						eo.addEntry("M", matrix[j]);
					}
					throw eo;
				}
				case gauss::BadSlope:
				{
					UniversalError eo("Bad slope");
					eo.addEntry("boundary_slope", HasBoundaryFace(tess, i));
					throw eo;
				}
				case gauss::BadEos:
#ifdef RICH_DEBUG
					try
					{
#endif
						eos.de2c(cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
						throw UniversalError("LinearGauss3D: the equation of state failed at a cell");
#ifdef RICH_DEBUG
					}
					catch(UniversalError &eo)
					{
						eo.addEntry("Error LinearGauss3D", 0);
						eo.addEntry("Cell number", i);
						throw eo;
					}
#endif
				case gauss::BadLimitedSlope:
				{
					UniversalError eo("Bad slope limited");
					eo.addEntry("boundary_slope", HasBoundaryFace(tess, i));
#ifdef RICH_DEBUG
					eo.addEntry("Error LinearGauss3D", 0);
					eo.addEntry("Cell number", i);
#endif
					throw eo;
				}
				default:
					throw UniversalError("LinearGauss3D: unknown slope status");
			}
		}

		SetSlope(rslope, s.slopeBuf.data(), fields, tracers);
		SetSlope(naive_rslope, s.naiveBuf.data(), fields, tracers);
	}

	struct SerialFailedFaceSide
	{
		size_t face = 0;
		size_t side = 0;
		size_t point = 0;
		std::uint8_t status = gauss::Ok;
	};

	// Interpolates one side of a face directly on host (bit-exact with gauss::FaceSide + EOS + RepairFailedFaceSides)
	std::uint8_t InterpolateFaceSideSerial(Tessellation3D const& tess, vector<ComputationalCell3D> const& cell_source,
		vector<ComputationalCell3D> const& raw_cells, vector<Slope3D> const& rslopes, Ghost3D const& ghost,
		EquationOfState const& eos, gauss::Config const& config, double time, bool sr, bool hasPeriodic,
		vector<bool> const& mpiGhostMask, size_t face, size_t side, ComputationalCell3D &out,
		ComputationalCell3D &wallCellBuf, Slope3D &wallSlopeBuf,
		size_t validSlopeBound = std::numeric_limits<size_t>::max())
	{
		const size_t CellNumber = tess.GetPointNo();
		const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(face);
		const size_t point = side == 0 ? neighbors.first : neighbors.second;
		const size_t other = side == 0 ? neighbors.second : neighbors.first;
		if(point >= CellNumber && other >= CellNumber)
		{
			if(CellNumber > 0)
			{
				out = raw_cells[0];
			}
			return gauss::NoSide;
		}
		const bool isWall = point >= CellNumber && tess.BoundaryFace(face);
		const ComputationalCell3D *sourceCell = nullptr;
		const Slope3D *slopePtr = nullptr;
		if(isWall)
		{
			wallCellBuf = ghost.GetGhostCell(tess, raw_cells, other, point, time, face);
			if(sr)
			{
				const double gamma = 1.0 / std::sqrt(1.0 - ScalarProd(wallCellBuf.velocity, wallCellBuf.velocity));
				wallCellBuf.velocity *= gamma;
			}
			sourceCell = &wallCellBuf;
			wallSlopeBuf = ghost.GetGhostGradient(tess, raw_cells, rslopes, point, time, face);
			slopePtr = &wallSlopeBuf;
		}
		else
		{
			const size_t source = point < CellNumber ? point :
				ResolveStateIndex(tess, point, CellNumber, hasPeriodic, mpiGhostMask);
			sourceCell = &cell_source[source];
			slopePtr = (source < validSlopeBound && source < rslopes.size()) ? &rslopes[source] : nullptr;
		}

		const Vector3D &cm = tess.GetCellCM(point);
		const Vector3D &target = tess.FaceCM(face);
		const double ox = target.x - cm.x;
		const double oy = target.y - cm.y;
		const double oz = target.z - cm.z;

		ReplaceComputationalCell(out, *sourceCell);
		if(slopePtr != nullptr)
		{
			const ComputationalCell3D &sx = slopePtr->xderivative;
			const ComputationalCell3D &sy = slopePtr->yderivative;
			const ComputationalCell3D &sz = slopePtr->zderivative;
			out.density = gauss::InterpolateFused(sourceCell->density, sx.density, sy.density, sz.density, ox, oy, oz);
			out.pressure = gauss::InterpolateFused(sourceCell->pressure, sx.pressure, sy.pressure, sz.pressure, ox, oy, oz);
			out.internal_energy = gauss::InterpolateFused(sourceCell->internal_energy, sx.internal_energy, sy.internal_energy, sz.internal_energy, ox, oy, oz);
			out.velocity.x = gauss::InterpolateFused(sourceCell->velocity.x, sx.velocity.x, sy.velocity.x, sz.velocity.x, ox, oy, oz);
			out.velocity.y = gauss::InterpolateFused(sourceCell->velocity.y, sx.velocity.y, sy.velocity.y, sz.velocity.y, ox, oy, oz);
			out.velocity.z = gauss::InterpolateFused(sourceCell->velocity.z, sx.velocity.z, sy.velocity.z, sz.velocity.z, ox, oy, oz);
			out.cs = gauss::InterpolateFused(sourceCell->cs, sx.cs, sy.cs, sz.cs, ox, oy, oz);
			out.dt = gauss::InterpolateFused(sourceCell->dt, sx.dt, sy.dt, sz.dt, ox, oy, oz);
			for(size_t t = 0; t < config.tracers; ++t)
			{
				out.tracers[t] = gauss::InterpolateFused(sourceCell->tracers[t], sx.tracers[t], sy.tracers[t], sz.tracers[t], ox, oy, oz);
			}
		}
		else
		{
			out.density = gauss::InterpolateFused(sourceCell->density, 0.0, 0.0, 0.0, ox, oy, oz);
			out.pressure = gauss::InterpolateFused(sourceCell->pressure, 0.0, 0.0, 0.0, ox, oy, oz);
			out.internal_energy = gauss::InterpolateFused(sourceCell->internal_energy, 0.0, 0.0, 0.0, ox, oy, oz);
			out.velocity.x = gauss::InterpolateFused(sourceCell->velocity.x, 0.0, 0.0, 0.0, ox, oy, oz);
			out.velocity.y = gauss::InterpolateFused(sourceCell->velocity.y, 0.0, 0.0, 0.0, ox, oy, oz);
			out.velocity.z = gauss::InterpolateFused(sourceCell->velocity.z, 0.0, 0.0, 0.0, ox, oy, oz);
			out.cs = gauss::InterpolateFused(sourceCell->cs, 0.0, 0.0, 0.0, ox, oy, oz);
			out.dt = gauss::InterpolateFused(sourceCell->dt, 0.0, 0.0, 0.0, ox, oy, oz);
			for(size_t t = 0; t < config.tracers; ++t)
			{
				out.tracers[t] = gauss::InterpolateFused(sourceCell->tracers[t], 0.0, 0.0, 0.0, ox, oy, oz);
			}
		}

		const double pre_p = out.pressure;
		const double pre_e = out.internal_energy;
		std::uint8_t status = gauss::Ok;
		const bool eosInputOk = (out.density > 0) && std::isfinite(out.density) &&
			(config.pressureCalc ? ((out.pressure > 0) && std::isfinite(out.pressure))
			                     : ((out.internal_energy > 0) && std::isfinite(out.internal_energy)));
		if(eosInputOk)
		{
			try
			{
				if(config.pressureCalc)
				{
					out.internal_energy = eos.dp2e(out.density, out.pressure, out.tracers, ComputationalCell3D::tracerNames);
				}
				else
				{
					out.pressure = eos.de2p(out.density, out.internal_energy, out.tracers, ComputationalCell3D::tracerNames);
				}
			}
			catch(UniversalError &)
			{
				status = gauss::BadEos;
			}
		}
		else
		{
			status = gauss::BadFace;
		}
		if(status == gauss::Ok)
		{
			if(!config.pressureCalc && config.energyTracer < config.tracers)
			{
				out.tracers[config.energyTracer] = out.internal_energy;
			}
			if(!(out.density > 0) || !std::isfinite(out.density) ||
			   !(out.pressure > 0) || !std::isfinite(out.pressure) ||
			   !(out.internal_energy > 0) || !std::isfinite(out.internal_energy) ||
			   !std::isfinite(out.velocity.x) || !std::isfinite(out.velocity.y) ||
			   !std::isfinite(out.velocity.z))
			{
				status = gauss::BadFace;
			}
		}
		if(status != gauss::Ok)
		{
			// Rare host repair matching RepairFailedFaceSides bit-for-bit
			ComputationalCell3D repaired;
			ReplaceComputationalCell(repaired, out);
			repaired.pressure = pre_p;
			repaired.internal_energy = pre_e;
			try
			{
				close_interpolated_thermodynamics(repaired, eos, config.pressureCalc,
					sourceCell->density, sourceCell->pressure, sourceCell->internal_energy, sourceCell->tracers);
				if(!config.pressureCalc && config.energyTracer < config.tracers)
				{
					repaired.tracers[config.energyTracer] = repaired.internal_energy;
				}
				CheckCell(repaired);
				ReplaceComputationalCell(out, repaired);
				status = gauss::Ok;
			}
			catch(UniversalError &)
			{
				// If unrecoverable, distinguish EOS throw vs BadFace for exact error message parity
				if(!eosInputOk)
				{
					try
					{
						if(config.pressureCalc)
						{
							(void)eos.dp2e(out.density, out.pressure, out.tracers, ComputationalCell3D::tracerNames);
						}
						else
						{
							(void)eos.de2p(out.density, out.internal_energy, out.tracers, ComputationalCell3D::tracerNames);
						}
					}
					catch(UniversalError &)
					{
						status = gauss::BadEos;
					}
				}
			}
		}
		return status;
	}

	void ThrowOwnedSideErrorSerial(EquationOfState const& eos, bool pressure_calc,
		vector<ComputationalCell3D> const& cell_source, vector<Slope3D> const& rslopes,
		size_t cell, size_t face, size_t side, std::uint8_t st, ComputationalCell3D const& value)
	{
		const ComputationalCell3D &source_cell = cell_source[cell];
		const Slope3D &cell_slope = rslopes[cell];
		UniversalError eo = st == gauss::BadEos ? FaceEosError(eos, pressure_calc, value) :
			UniversalError("Bad cell after interpolation in LinearGauss3D");
		eo.addEntry(side == 0 ? "dslope_x" : "dslope_x1", cell_slope.xderivative.density);
		eo.addEntry(side == 0 ? "dslope_y" : "dslope_y1", cell_slope.yderivative.density);
		eo.addEntry(side == 0 ? "dslope_z" : "dslope_z1", cell_slope.zderivative.density);
		eo.addEntry("Old density", source_cell.density);
		eo.addEntry("Old internal energy", source_cell.internal_energy);
		eo.addEntry("Face", static_cast<double>(face));
		eo.addEntry("Cell", static_cast<double>(cell));
		eo.addEntry("Vx", source_cell.velocity.x);
		eo.addEntry("Vy", source_cell.velocity.y);
		eo.addEntry("Vz", source_cell.velocity.z);
		eo.addEntry("Cell id", static_cast<double>(source_cell.ID));
		eo.addEntry("Interpolated density", value.density);
		eo.addEntry("Interpolated pressure", value.pressure);
		eo.addEntry("Interpolated internal energy", value.internal_energy);
		eo.addEntry("Interpolated Vx", value.velocity.x);
		eo.addEntry("Interpolated Vy", value.velocity.y);
		eo.addEntry("Interpolated Vz", value.velocity.z);
		throw eo;
	}

	void ThrowGhostSideErrorSerial(Tessellation3D const& tess, EquationOfState const& eos, Ghost3D const& ghost,
		bool pressure_calc, bool sr, bool hasPeriodic, vector<bool> const& mpiGhostMask,
		vector<ComputationalCell3D> const& cell_source, vector<ComputationalCell3D> const& raw_cells,
		vector<Slope3D> const& rslopes, double time, size_t face, size_t side, size_t N0, std::uint8_t st,
		ComputationalCell3D const& value)
	{
		const size_t CellNumber = tess.GetPointNo();
		const size_t N1 = side == 0 ? tess.GetFaceNeighbors(face).second : tess.GetFaceNeighbors(face).first;
		const bool isWall = tess.BoundaryFace(face);
		ComputationalCell3D wallCell;
		const ComputationalCell3D *sourcePtr = nullptr;
		size_t stateIdx = N0;
		if(isWall)
		{
			wallCell = ghost.GetGhostCell(tess, raw_cells, N1, N0, time, face);
			if(sr)
			{
				const double gamma = 1.0 / std::sqrt(1.0 - ScalarProd(wallCell.velocity, wallCell.velocity));
				wallCell.velocity *= gamma;
			}
			sourcePtr = &wallCell;
		}
		else
		{
			stateIdx = ResolveStateIndex(tess, N0, CellNumber, hasPeriodic, mpiGhostMask);
			sourcePtr = &cell_source[stateIdx];
		}
		const ComputationalCell3D &source_cell = *sourcePtr;
		UniversalError eo = st == gauss::BadEos ? FaceEosError(eos, pressure_calc, value) :
			UniversalError("Bad cell after interpolation in LinearGauss3D");
		eo.addEntry("old density", source_cell.density);
		eo.addEntry("old internal energy", source_cell.internal_energy);
		eo.addEntry("Boundary Face", static_cast<double>(face));
		eo.addEntry("Cell", static_cast<double>(N0));
		eo.addEntry("Vx", source_cell.velocity.x);
		eo.addEntry("Vy", source_cell.velocity.y);
		eo.addEntry("Vz", source_cell.velocity.z);
		eo.addEntry("Cell id", static_cast<double>(source_cell.ID));
		eo.addEntry("Interpolated density", value.density);
		eo.addEntry("Interpolated pressure", value.pressure);
		eo.addEntry("Interpolated internal energy", value.internal_energy);
		eo.addEntry("Interpolated Vx", value.velocity.x);
		eo.addEntry("Interpolated Vy", value.velocity.y);
		eo.addEntry("Interpolated Vz", value.velocity.z);
		eo.addEntry("Face CMx", tess.FaceCM(face).x);
		eo.addEntry("Face CMy", tess.FaceCM(face).y);
		eo.addEntry("Face CMz", tess.FaceCM(face).z);
		eo.addEntry("Cell CMx", tess.GetCellCM(N0).x);
		eo.addEntry("Cell CMy", tess.GetCellCM(N0).y);
		eo.addEntry("Cell CMz", tess.GetCellCM(N0).z);
		eo.addEntry("Other cell ID", static_cast<double>(cell_source[N1].ID));
		eo.addEntry("Other Cell CMx", tess.GetCellCM(N1).x);
		eo.addEntry("Other Cell CMy", tess.GetCellCM(N1).y);
		eo.addEntry("Other Cell CMz", tess.GetCellCM(N1).z);
		eo.addEntry("Other Cell density", cell_source[N1].density);
		eo.addEntry("Other Cell pressure", cell_source[N1].pressure);
		if(side == 0 && stateIdx < rslopes.size())
		{
			eo.addEntry("Slopex", rslopes[stateIdx].xderivative.density);
			eo.addEntry("Slopey", rslopes[stateIdx].yderivative.density);
			eo.addEntry("Slopez", rslopes[stateIdx].zderivative.density);
		}
#ifdef RICH_MPI
		int rank = 0;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		eo.addEntry("Rank", static_cast<double>(rank));
		for(size_t j = 0; j < tess.GetGhostIndeces().size(); ++j)
			for(size_t k = 0; k < tess.GetGhostIndeces()[j].size(); ++k)
				if(tess.GetGhostIndeces()[j][k] == N0)
				{
					eo.addEntry("Point recv from proc", static_cast<double>(tess.GetDuplicatedProcs()[j]));
					eo.addEntry("Point recv index", static_cast<double>(k));
					eo.addEntry("Point proc index", static_cast<double>(j));
				}
#endif
		throw eo;
	}

	void ReportSerialFaceErrors(Tessellation3D const& tess, EquationOfState const& eos, Ghost3D const& ghost,
		bool pressure_calc, bool sr, bool hasPeriodic, vector<bool> const& mpiGhostMask,
		vector<ComputationalCell3D> const& cell_source, vector<ComputationalCell3D> const& raw_cells,
		vector<Slope3D> const& rslopes, double time, vector<pair<ComputationalCell3D, ComputationalCell3D> > const& res,
		vector<SerialFailedFaceSide> const& failed, bool active_subset)
	{
		if(failed.empty())
		{
			return;
		}
		const size_t CellNumber = tess.GetPointNo();
		if(active_subset)
		{
			for(SerialFailedFaceSide const& f : failed)
			{
				if(f.point < CellNumber)
				{
					ComputationalCell3D const& val = f.side == 0 ? res[f.face].first : res[f.face].second;
					ThrowOwnedSideErrorSerial(eos, pressure_calc, cell_source, rslopes, f.point, f.face, f.side, f.status, val);
				}
			}
			for(SerialFailedFaceSide const& f : failed)
			{
				if(f.point >= CellNumber)
				{
					ComputationalCell3D const& val = f.side == 0 ? res[f.face].first : res[f.face].second;
					ThrowGhostSideErrorSerial(tess, eos, ghost, pressure_calc, sr, hasPeriodic, mpiGhostMask,
						cell_source, raw_cells, rslopes, time, f.face, f.side, f.point, f.status, val);
				}
			}
			return;
		}
		// Match ReportFaceErrors cell-major owned-then-ghost ordering on full mesh
		std::map<std::pair<size_t, size_t>, std::uint8_t> failMap;
		for(SerialFailedFaceSide const& f : failed)
		{
			failMap[{f.face, f.side}] = f.status;
		}
		for(size_t i = 0; i < CellNumber; ++i)
		{
			for(size_t face : tess.GetCellFaces(i))
			{
				const size_t side = tess.GetFaceNeighbors(face).first == i ? 0 : 1;
				auto it = failMap.find({face, side});
				if(it != failMap.end())
				{
					ComputationalCell3D const& val = side == 0 ? res[face].first : res[face].second;
					ThrowOwnedSideErrorSerial(eos, pressure_calc, cell_source, rslopes, i, face, side, it->second, val);
				}
			}
		}
		for(size_t i = 0; i < CellNumber; ++i)
		{
			for(size_t face : tess.GetCellFaces(i))
			{
				const size_t side = tess.GetFaceNeighbors(face).first == i ? 1 : 0;
				const size_t N0 = side == 0 ? tess.GetFaceNeighbors(face).first : tess.GetFaceNeighbors(face).second;
				if(N0 < CellNumber)
				{
					continue;
				}
				auto it = failMap.find({face, side});
				if(it != failMap.end())
				{
					ComputationalCell3D const& val = side == 0 ? res[face].first : res[face].second;
					ThrowGhostSideErrorSerial(tess, eos, ghost, pressure_calc, sr, hasPeriodic, mpiGhostMask,
						cell_source, raw_cells, rslopes, time, face, side, N0, it->second, val);
				}
			}
		}
	}

	bool CheckAllActiveIdentityFullMesh(
		Tessellation3D const& tess,
		vector<unsigned char> const& active_mask)
	{
		size_t const CellNumber = tess.GetPointNo();
		bool local_ok = active_mask.size() >= CellNumber &&
			CellNumber == tess.GetAllPointsNo();
		for(size_t c = 0; local_ok && c < CellNumber; ++c)
		{
			if(active_mask[c] == 0)
			{
				local_ok = false;
			}
		}
		if(local_ok)
		{
			Tessellation3D::AllPointsMap const& indices_in_all = tess.GetIndicesInAllPoints();
			if(indices_in_all.size() < CellNumber)
			{
				local_ok = false;
			}
			else
			{
				size_t const mesh_points = tess.getMeshPoints().size();
				auto it = indices_in_all.begin();
				for(size_t c = 0; c < CellNumber; ++c, ++it)
				{
					if(it == indices_in_all.end() || it->first != c || it->second != c ||
					   tess.GetInputIndexForAllPoint(c) != c)
					{
						local_ok = false;
						break;
					}
				}
				for(; local_ok && it != indices_in_all.end(); ++it)
				{
					if(it->first >= mesh_points || it->second >= CellNumber)
					{
						local_ok = false;
					}
				}
			}
		}
#ifdef RICH_MPI
		if(local_ok)
		{
			vector<int> const dup_procs = tess.GetDuplicatedProcs();
			vector<vector<size_t> > const& dup_all = tess.GetDuplicatedAllPointIndices();
			vector<vector<size_t> > const& ghost_indices = tess.GetGhostIndeces();
			size_t const mesh_points = tess.getMeshPoints().size();
			if(dup_procs.size() != dup_all.size() || dup_procs.size() != ghost_indices.size())
			{
				local_ok = false;
			}
			for(size_t p = 0; local_ok && p < dup_all.size(); ++p)
			{
				for(size_t idx : dup_all[p])
				{
					if(idx >= CellNumber)
					{
						local_ok = false;
						break;
					}
				}
				for(size_t g : ghost_indices[p])
				{
					if(g >= mesh_points)
					{
						local_ok = false;
						break;
					}
				}
			}
		}
		int ok_int = local_ok ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &ok_int, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		return ok_int != 0;
#else
		return local_ok;
#endif
	}

	struct LinearGaussIndScratch
	{
		static constexpr size_t kSoftCap = 262144;
		std::vector<size_t> activeFaces;
		std::vector<unsigned char> reconstruct;
		std::vector<size_t> reconstructCells;
		std::vector<size_t> boundaryedges;
		std::vector<std::uint8_t> faceActive;
		SerialCellScratch cellScratch;
#ifdef RICH_MPI
		std::vector<size_t> readGhosts;
		std::vector<size_t> readIds;
		std::vector<size_t> canonicalToLocal;
		std::vector<std::pair<size_t, size_t> > expected;
		std::vector<std::pair<size_t, size_t> > peerIdLocal;
#endif
	};

	template<class Vec>
	void CapScratchVector(Vec& v, size_t maxElements)
	{
		if(v.capacity() > maxElements)
		{
			Vec empty;
			v.swap(empty);
		}
		else
		{
			v.clear();
		}
	}

	struct LinearGaussIndScratchGuard
	{
		LinearGaussIndScratch& s;
		~LinearGaussIndScratchGuard()
		{
			CapScratchVector(s.activeFaces, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.reconstruct, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.reconstructCells, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.boundaryedges, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.faceActive, LinearGaussIndScratch::kSoftCap);
#ifdef RICH_MPI
			CapScratchVector(s.readGhosts, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.readIds, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.canonicalToLocal, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.expected, LinearGaussIndScratch::kSoftCap);
			CapScratchVector(s.peerIdLocal, LinearGaussIndScratch::kSoftCap);
#endif
		}
	};

#ifdef RICH_MPI

	// Flat-vector replacement for CollectIndividualGhostSourceIndices: avoids
	// allocating one std::map RB-tree node per owned cell and folds metadata_valid
	// into exchange_active_ghost_slopes's single collective validation reduction.
	void CollectLinearGaussGhostSources(
		Tessellation3D const& tess,
		std::vector<size_t>& canonical_to_local,
		vector<vector<size_t> >& sources,
		bool& metadata_valid)
	{
		const size_t owned_count = tess.GetPointNo();
		auto const peers = tess.GetDuplicatedProcs();
		auto const& duplicated_all_points = tess.GetDuplicatedAllPointIndices();
		auto const& local_to_canonical = tess.GetIndicesInAllPoints();
		metadata_valid = peers.size() == duplicated_all_points.size() &&
			local_to_canonical.size() >= owned_count;
		constexpr size_t kInvalid = std::numeric_limits<size_t>::max();
		size_t max_canonical = 0;
		bool has_canonical = false;
		for(auto const& mapping : local_to_canonical)
		{
			if(mapping.first >= owned_count)
				continue;
			if(mapping.second == kInvalid)
			{
				metadata_valid = false;
				continue;
			}
			if(!has_canonical || mapping.second > max_canonical)
			{
				max_canonical = mapping.second;
				has_canonical = true;
			}
		}
		size_t const all_points_no = tess.GetAllPointsNo();
		size_t const flat_limit =
			std::max(all_points_no, owned_count) <= std::numeric_limits<size_t>::max() - 1048576
			? std::max(all_points_no, owned_count) + 1048576
			: std::numeric_limits<size_t>::max();
		bool const use_flat_table = has_canonical && max_canonical < flat_limit;
		std::unordered_map<size_t, size_t> sparse_canonical_to_local;
		if(use_flat_table)
		{
			canonical_to_local.assign(max_canonical + 1, kInvalid);
			for(auto const& mapping : local_to_canonical)
			{
				if(mapping.first >= owned_count || mapping.second == kInvalid)
					continue;
				size_t& slot = canonical_to_local[mapping.second];
				if(slot != kInvalid && slot != mapping.first)
					metadata_valid = false;
				else
					slot = mapping.first;
			}
		}
		else if(has_canonical)
		{
			sparse_canonical_to_local.reserve(owned_count);
			for(auto const& mapping : local_to_canonical)
			{
				if(mapping.first >= owned_count || mapping.second == kInvalid)
					continue;
				auto const inserted = sparse_canonical_to_local.emplace(mapping.second, mapping.first);
				if(!inserted.second && inserted.first->second != mapping.first)
					metadata_valid = false;
			}
		}

		sources.assign(peers.size(), vector<size_t>());
		for(size_t peer = 0; peer < duplicated_all_points.size() && peer < sources.size(); ++peer)
		{
			auto const& peer_points = duplicated_all_points[peer];
			if(peer_points.empty())
				continue;
			auto& peer_sources = sources[peer];
			peer_sources.reserve(peer_points.size());
			for(size_t all_point : peer_points)
			{
				if(all_point >= all_points_no)
				{
					metadata_valid = false;
					continue;
				}
				size_t const canonical = tess.GetInputIndexForAllPoint(all_point);
				if(use_flat_table)
				{
					if(canonical < canonical_to_local.size() &&
					   canonical_to_local[canonical] != kInvalid)
						peer_sources.push_back(canonical_to_local[canonical]);
				}
				else if(has_canonical)
				{
					auto const found = sparse_canonical_to_local.find(canonical);
					if(found != sparse_canonical_to_local.end())
						peer_sources.push_back(found->second);
				}
			}
			if(peer_sources.size() > 1)
			{
				std::sort(peer_sources.begin(), peer_sources.end());
				peer_sources.erase(std::unique(peer_sources.begin(), peer_sources.end()),
					peer_sources.end());
			}
		}
	}

	void exchange_ghost_slopes(Tessellation3D const& tess, vector<Slope3D> & slopes)
	{
		// Same output and peer messages as syncing through a discarded empty
		// canonical array, without allocating one Slope3D per canonical cell.
		tess.SyncPartialBuildDataWithoutCanonical(slopes);
	}

	// Direct identity full-mesh ghost-slope exchange: skips TargetByCanonical hash map
	// and SendValues Slope3D copy when CheckAllActiveIdentityFullMesh succeeded globally.
	void exchange_ghost_slopes_identity(Tessellation3D const& tess, vector<Slope3D> & slopes)
	{
		size_t const Norg = tess.GetPointNo();
		size_t const sizeOfMeshPoints = tess.getMeshPoints().size();
		if(slopes.size() > Norg)
			slopes.resize(Norg);
		slopes.resize(sizeOfMeshPoints);
		Tessellation3D::AllPointsMap const& indicesInAll = tess.GetIndicesInAllPoints();
		if(indicesInAll.size() > Norg)
		{
			for(auto it = indicesInAll.begin() + static_cast<std::ptrdiff_t>(Norg);
				it != indicesInAll.end(); ++it)
			{
				slopes[it->first] = slopes[it->second];
			}
		}
		vector<int> const dupProcs = tess.GetDuplicatedProcs();
		vector<vector<size_t> > const& duplicatedAllPoints =
			tess.GetDuplicatedAllPointIndices();
		vector<vector<Slope3D> > const incoming = MPI_exchange_data_indexed(
			dupProcs, slopes, duplicatedAllPoints);
		vector<vector<size_t> > const& Nghost = tess.GetGhostIndeces();
		size_t const incomingSize = incoming.size();
		bool sizes_valid = dupProcs.size() == Nghost.size() && incomingSize == Nghost.size();
		for(size_t i = 0; sizes_valid && i < incomingSize; ++i)
		{
			if(incoming[i].size() != Nghost[i].size())
			{
				sizes_valid = false;
				break;
			}
			for(size_t g : Nghost[i])
			{
				if(g >= slopes.size())
				{
					sizes_valid = false;
					break;
				}
			}
		}
		int sizes_valid_int = sizes_valid ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &sizes_valid_int, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		if(sizes_valid_int == 0)
			throw UniversalError("LinearGauss3D: ghost slope exchange size or index mismatch");
		for(size_t i = 0; i < incomingSize; ++i)
		{
			size_t const count = incoming[i].size();
			for(size_t j = 0; j < count; ++j)
			{
				slopes[Nghost[i][j]] = incoming[i][j];
			}
		}
	}

	// Use the tessellation's canonical duplicated-point map for sends.  Partial
	// boundary-face topology is rank-local and cannot safely infer the remote
	// owner of every ghost slope after a restart or partial rebuild.
	// RequestValid carries the local checks of CollectLinearGaussGhostSources and
	// RequestGhostSlopeSources into the single fused post-exchange metadata reduction.
	void exchange_active_ghost_slopes(
		Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cells,
		vector<Slope3D>& slopes,
		vector<size_t> const& boundary_faces,
		vector<vector<size_t> > const& source_cells,
		bool RequestValid,
		bool hasPeriodic,
		vector<bool> const& mpiGhostMask,
		std::vector<std::pair<size_t, size_t> >& expected,
		std::vector<std::pair<size_t, size_t> >& peer_id_local)
	{
		using TaggedSlope = std::pair<size_t, Slope3D>;
		struct ReceivedSlopeRef
		{
			size_t id;
			size_t peer;
			size_t idx;
		};
		const size_t owned_cell_count = tess.GetPointNo();
		const size_t total_point_count = tess.GetTotalPointNumber();
		auto const peers = tess.GetDuplicatedProcs();

		bool metadata_valid = peers.size() == source_cells.size() &&
			slopes.size() >= owned_cell_count &&
			cells.size() >= total_point_count && RequestValid;
		if(slopes.size() > owned_cell_count)
			slopes.resize(owned_cell_count);
		slopes.resize(total_point_count);

		expected.clear();
		if(!boundary_faces.empty())
		{
			expected.reserve(boundary_faces.size());
			auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
			bool const use_bulk_neighbors = all_face_neighbors.size() >= tess.GetTotalFacesNumber();
			for(size_t face : boundary_faces)
			{
				if(tess.BoundaryFace(face))
					continue;
				auto const neighbors = use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
				bool const first_owned = neighbors.first < owned_cell_count;
				bool const second_owned = neighbors.second < owned_cell_count;
				if(first_owned == second_owned)
				{
					metadata_valid = false;
					continue;
				}
				size_t const ghost = first_owned ? neighbors.second : neighbors.first;
				if(hasPeriodic && !(ghost < mpiGhostMask.size() && mpiGhostMask[ghost]))
					continue;
				if(ghost >= cells.size())
				{
					metadata_valid = false;
					continue;
				}
				expected.emplace_back(cells[ghost].ID, ghost);
			}
			if(expected.size() > 1)
			{
				std::sort(expected.begin(), expected.end());
				expected.erase(std::unique(expected.begin(), expected.end()),
					expected.end());
			}
		}

		// Sort and deduplicate lightweight (id, local_index) pairs before
		// copying 600B Slope3D objects into outgoing peer buffers.
		vector<vector<TaggedSlope> > outgoing(peers.size());
		size_t const send_peer_count = std::min(source_cells.size(), outgoing.size());
		for(size_t peer = 0; peer < send_peer_count; ++peer)
		{
			if(source_cells[peer].empty())
				continue;
			peer_id_local.clear();
			peer_id_local.reserve(source_cells[peer].size());
			for(size_t local : source_cells[peer])
			{
				if(local >= owned_cell_count || local >= cells.size() ||
				   local >= slopes.size())
				{
					metadata_valid = false;
					continue;
				}
				peer_id_local.emplace_back(cells[local].ID, local);
			}
			if(peer_id_local.size() > 1)
			{
				std::sort(peer_id_local.begin(), peer_id_local.end(),
					[](std::pair<size_t, size_t> const& left, std::pair<size_t, size_t> const& right)
					{
						return left.first < right.first;
					});
				peer_id_local.erase(std::unique(peer_id_local.begin(), peer_id_local.end(),
					[](std::pair<size_t, size_t> const& left, std::pair<size_t, size_t> const& right)
					{
						return left.first == right.first;
					}), peer_id_local.end());
			}
			auto& tagged = outgoing[peer];
			tagged.reserve(peer_id_local.size());
			for(auto const& entry : peer_id_local)
			{
				tagged.emplace_back(entry.first, slopes[entry.second]);
			}
		}

		int metadata_valid_int = metadata_valid ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &metadata_valid_int, 1, MPI_INT, MPI_MIN,
			MPI_COMM_WORLD);
		if(metadata_valid_int == 0)
			throw UniversalError(
				"LinearGauss3D: invalid active ghost-slope exchange metadata");

		vector<vector<TaggedSlope> > const incoming =
			MPI_exchange_data(peers, outgoing);
		if(incoming.size() != peers.size())
			metadata_valid = false;

		bool incoming_valid = true;
		size_t total_received = 0;
		if(metadata_valid)
		{
			for(auto const& received : incoming)
			{
				total_received += received.size();
				for(size_t i = 1; i < received.size(); ++i)
					if(received[i - 1].first >= received[i].first)
						incoming_valid = false;
			}
		}

		// Match SyncPartialBuildData when several communication paths provide
		// the same stable cell ID: the final peer with a value wins.
		// Index into incoming via a flat sorted ref vector (zero Slope3D copies,
		// zero RB-tree allocations).
		bool ids_match = true;
		size_t missing_id = 0;
		size_t unique_received = 0;
		if(metadata_valid && incoming_valid && !expected.empty())
		{
			vector<ReceivedSlopeRef> received_refs;
			received_refs.reserve(total_received);
			for(size_t peer = 0; peer < incoming.size(); ++peer)
			{
				auto const& received = incoming[peer];
				for(size_t idx = 0; idx < received.size(); ++idx)
				{
					received_refs.push_back(ReceivedSlopeRef{received[idx].first, peer, idx});
				}
			}
			std::sort(received_refs.begin(), received_refs.end(),
				[](ReceivedSlopeRef const& a, ReceivedSlopeRef const& b)
				{
					return a.id != b.id ? a.id < b.id : a.peer < b.peer;
				});
			for(size_t i = 0; i < received_refs.size(); )
			{
				size_t j = i + 1;
				while(j < received_refs.size() && received_refs[j].id == received_refs[i].id)
					++j;
				received_refs[unique_received++] = received_refs[j - 1];
				i = j;
			}
			received_refs.resize(unique_received);

			size_t recv_index = 0;
			for(size_t expected_index = 0; expected_index < expected.size(); )
			{
				size_t const id = expected[expected_index].first;
				while(recv_index < unique_received && received_refs[recv_index].id < id)
					++recv_index;
				if(recv_index >= unique_received || received_refs[recv_index].id != id)
				{
					ids_match = false;
					missing_id = id;
					break;
				}
				Slope3D const& matched_slope =
					incoming[received_refs[recv_index].peer][received_refs[recv_index].idx].second;
				do
				{
					slopes[expected[expected_index].second] = matched_slope;
					++expected_index;
				}
				while(expected_index < expected.size() &&
				      expected[expected_index].first == id);
			}
		}

		// Single fused collective check covering source metadata, request validity,
		// incoming ordering, and expected-ID matching.
		int valid_flags[3] = {
			metadata_valid ? 1 : 0,
			incoming_valid ? 1 : 0,
			ids_match ? 1 : 0
		};
		MPI_Allreduce(MPI_IN_PLACE, valid_flags, 3, MPI_INT, MPI_MIN,
			MPI_COMM_WORLD);
		if(valid_flags[0] == 0)
			throw UniversalError(
				"LinearGauss3D: invalid active ghost-slope exchange metadata");
		if(valid_flags[1] == 0)
			throw UniversalError(
				"LinearGauss3D: active ghost-slope IDs are not strictly increasing");
		if(valid_flags[2] == 0)
		{
			UniversalError error(
				"LinearGauss3D: active ghost-slope cell ID mismatch");
			error.addEntry("Expected ghost slots",
				static_cast<double>(expected.size()));
			error.addEntry("Received unique slope IDs",
				static_cast<double>(unique_received));
			if(!ids_match)
				error.addEntry("Missing expected cell ID",
					static_cast<double>(missing_id));
			throw error;
		}
	}

    // Demand-driven ghost slope requests for individual events: ReadGhosts are the ghost endpoints whose slopes this
    // rank reads (one owned endpoint, an active endpoint, not a boundary face).  Each rank names to every
    // duplicated-point peer the stable IDs of those ghosts held in that peer's ghost slots, then keeps the entries of
    // its own ghost-slope sources that a peer named.  Collective; every rank enters it (empty requests if none).
    vector<vector<size_t> > RequestGhostSlopeSources(Tessellation3D const& Tess, vector<ComputationalCell3D> const& Cells,
        vector<size_t> const& ReadGhosts, vector<vector<size_t> > const& Sources,
        std::vector<size_t>& ReadIds, bool& RequestValid)
    {
        vector<int> const Peers = Tess.GetDuplicatedProcs();
        vector<vector<size_t> > const& GhostSlots = Tess.GetGhostIndeces();
        if(GhostSlots.size() != Peers.size() || Sources.size() != Peers.size())
            RequestValid = false;
        ReadIds.clear();
        if(!ReadGhosts.empty())
        {
            ReadIds.reserve(ReadGhosts.size());
            for(size_t Ghost : ReadGhosts) {
                if(Ghost < Cells.size())
                    ReadIds.push_back(Cells[Ghost].ID);
                else
                    RequestValid = false;
            }
            if(ReadIds.size() > 1)
            {
                std::sort(ReadIds.begin(), ReadIds.end());
                ReadIds.erase(std::unique(ReadIds.begin(), ReadIds.end()), ReadIds.end());
            }
        }
        vector<vector<size_t> > Requests(Peers.size());
        if(!ReadIds.empty())
        {
            for(size_t Peer = 0; Peer < Peers.size() && Peer < GhostSlots.size(); ++Peer) {
                auto& PeerReqs = Requests[Peer];
                for(size_t Slot : GhostSlots[Peer]) {
                    if(Slot >= Cells.size()) {
                        RequestValid = false;
                        continue;
                    }
                    if(std::binary_search(ReadIds.begin(), ReadIds.end(), Cells[Slot].ID))
                        PeerReqs.push_back(Cells[Slot].ID);
                }
                if(PeerReqs.size() > 1)
                {
                    std::sort(PeerReqs.begin(), PeerReqs.end());
                    PeerReqs.erase(std::unique(PeerReqs.begin(), PeerReqs.end()), PeerReqs.end());
                }
            }
        }
        vector<vector<size_t> > Named = MPI_exchange_data(Peers, Requests);
        vector<vector<size_t> > Requested(Sources.size());
        for(size_t Peer = 0; Peer < Sources.size() && Peer < Named.size(); ++Peer) {
            if(Named[Peer].empty() || Sources[Peer].empty())
                continue;
            if(!std::is_sorted(Named[Peer].begin(), Named[Peer].end()))
                std::sort(Named[Peer].begin(), Named[Peer].end());
            auto& PeerRequested = Requested[Peer];
            for(size_t Local : Sources[Peer]) {
                if(Local >= Cells.size()) {
                    RequestValid = false;
                    continue;
                }
                if(std::binary_search(Named[Peer].begin(), Named[Peer].end(), Cells[Local].ID))
                    PeerRequested.push_back(Local);
            }
        }
        return Requested;
    }
#endif//RICH_MPI
}

void LinearGauss3D::Interp(ComputationalCell3D &res, ComputationalCell3D const& cell, size_t cell_index, Vector3D const& cm,
	Vector3D const& target, EquationOfState const& eos)const
{
	try
	{
		res = interp(cell, rslopes_[cell_index], target, cm, eos, true);
	}
	catch (UniversalError &eo)
	{
		eo.addEntry("Cell density", cell.density);
		eo.addEntry("Cell internal energy", cell.internal_energy);
		eo.addEntry("cell index", static_cast<double>(cell_index));
		eo.addEntry("CMx", cm.x);
		eo.addEntry("CMy", cm.y);
		eo.addEntry("CMz", cm.z);
		eo.addEntry("Targetx", target.x);
		eo.addEntry("Targety", target.y);
		eo.addEntry("Targetz", target.z);
		throw eo;
	}
}

LinearGauss3D::LinearGauss3D(EquationOfState const& eos, Ghost3D const& ghost, bool slf, double delta_v, double theta,
	double delta_P, bool SR, const vector<string>& calc_tracers, const string& skip_key,
	bool pressure_calc, bool apply_principal_limit) : eos_(eos), ghost_(ghost), rslopes_(),
	naive_rslopes_(), slf_(slf), shockratio_(delta_v), diffusecoeff_(theta), pressure_ratio_(delta_P), SR_(SR),
	calc_tracers_(calc_tracers), skip_key_(skip_key), to_skip_(), pressure_calc_(pressure_calc),
	apply_principal_limit_(apply_principal_limit) {}

void LinearGauss3D::BuildSlopes(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, double time)
{
	const size_t CellNumber = tess.GetPointNo();
	bool const hasPeriodic = tess.HasPeriodic();
	const vector<bool> mpiGhostMask = BuildMPIGhostMask(tess);
	// Reuse persistent buffer instead of allocating a new vector each call
	CopyCells(new_cells_, cells, tess.GetTotalPointNumber());
	if(hasPeriodic)
		FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
	if (SR_)
		ApplySRVelocityScale(new_cells_);
	if (CellNumber > 0)
		rslopes_.resize(CellNumber, Slope3D(cells[0], cells[0], cells[0]));
	else
		rslopes_.clear();
	conditional_shrink(rslopes_);
	naive_rslopes_.resize(CellNumber);
	conditional_shrink(naive_rslopes_);

	if(SlopesRunSerial())
	{
		arrays_.reset();
		const gauss::Config config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_,
			skip_key_, pressure_calc_, apply_principal_limit_, false);
		const size_t skip_idx = config.skip ? FindSkipStickerIndex(skip_key_) : MAX_STICKERS;
		SerialCellScratch scratch;
		for(size_t i = 0; i < CellNumber; ++i)
		{
			ComputeCellSlopeSerial(tess, new_cells_, cells, ghost_, eos_, config, time, SR_, hasPeriodic,
				mpiGhostMask, skip_idx, limiter_face_skip_, i, scratch, rslopes_[i], naive_rslopes_[i]);
		}
#ifdef RICH_MPI
		exchange_ghost_slopes(tess, rslopes_);
#endif //RICH_MPI
		return;
	}

	LinearGaussArrays &data = KeptArrays(arrays_);
	data.activeSubset = false;
	data.sr = SR_;
	data.config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_, skip_key_, pressure_calc_,
		apply_principal_limit_, false);
	PackMeshAndStates(data, tess, new_cells_, cells, ghost_, time, SR_, hasPeriodic, mpiGhostMask, skip_key_,
		limiter_face_skip_, limiter_skip_generation_);
	ComputeSlopes(data, tess, eos_, new_cells_, false);
	UnpackSlopes(data, rslopes_, false);
#ifdef RICH_MPI
	// communicate ghost slopes
	exchange_ghost_slopes(tess, rslopes_);
#endif //RICH_MPI
}

void LinearGauss3D::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells, double time,
	vector<pair<ComputationalCell3D, ComputationalCell3D> > &res) const
{
	InterpolateImpl(tess, cells, time, nullptr, res);
}

void LinearGauss3D::InterpolateIndividual(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	double time,
	const vector<unsigned char>& active_mask,
	vector<pair<ComputationalCell3D, ComputationalCell3D> >& res) const
{
	InterpolateImpl(tess, cells, time, &active_mask, res);
}

void LinearGauss3D::InterpolateImpl(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	double time,
	const vector<unsigned char>* active_mask,
	vector<pair<ComputationalCell3D, ComputationalCell3D> >& res) const
{
	const size_t CellNumber = tess.GetPointNo();
	const size_t TotalPoints = tess.GetTotalPointNumber();
	const size_t FacesNumber = tess.GetTotalFacesNumber();
	bool const hasPeriodic = tess.HasPeriodic();
	const vector<bool> mpiGhostMask = BuildMPIGhostMask(tess);

	// Zero-copy bit-exact Backend::Serial fast path (active when both slopes and fluxes run Serial so
	// mixed slopes=Serial / fluxes=OpenMP|Device still populates LinearGaussArrays for flux kernels)
	if(SlopesRunSerial() && FluxesRunSerial())
	{
		if(active_mask == nullptr)
		{
			arrays_.reset();
			bool const CellsInPlace = !SR_ && !hasPeriodic && cells.size() == TotalPoints;
			if(!CellsInPlace)
			{
				CopyCells(new_cells_, cells, TotalPoints);
				if(hasPeriodic)
					FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
				if(SR_)
					ApplySRVelocityScale(new_cells_);
			}
			vector<ComputationalCell3D> const& CellSource = CellsInPlace ? cells : new_cells_;
			if(CellNumber > 0)
				rslopes_.resize(CellNumber, Slope3D(cells[0], cells[0], cells[0]));
			else
				rslopes_.clear();
			conditional_shrink(rslopes_);
			naive_rslopes_.resize(CellNumber);
			conditional_shrink(naive_rslopes_);

			const gauss::Config config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_,
				skip_key_, pressure_calc_, apply_principal_limit_, false);
			const size_t skip_idx = config.skip ? FindSkipStickerIndex(skip_key_) : MAX_STICKERS;
			SerialCellScratch scratch;
			for(size_t i = 0; i < CellNumber; ++i)
			{
				ComputeCellSlopeSerial(tess, CellSource, cells, ghost_, eos_, config, time, SR_, hasPeriodic,
					mpiGhostMask, skip_idx, limiter_face_skip_, i, scratch, rslopes_[i], naive_rslopes_[i]);
			}
#ifdef RICH_MPI
			exchange_ghost_slopes(tess, rslopes_);
#endif //RICH_MPI

			if(CellNumber > 0)
				res.resize(FacesNumber, pair<ComputationalCell3D, ComputationalCell3D>(cells[0], cells[0]));
			else
				res.clear();
			ComputationalCell3D wallCellBuf;
			Slope3D wallSlopeBuf;
			std::vector<SerialFailedFaceSide> failed;
			for(size_t face = 0; face < FacesNumber; ++face)
			{
				const std::pair<size_t, size_t> &neighbors = tess.GetFaceNeighbors(face);
				const std::uint8_t s0 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
					config, time, SR_, hasPeriodic, mpiGhostMask, face, 0, res[face].first, wallCellBuf, wallSlopeBuf);
				if(s0 == gauss::BadEos || s0 == gauss::BadFace)
					failed.push_back(SerialFailedFaceSide{face, 0, neighbors.first, s0});
				const std::uint8_t s1 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
					config, time, SR_, hasPeriodic, mpiGhostMask, face, 1, res[face].second, wallCellBuf, wallSlopeBuf);
				if(s1 == gauss::BadEos || s1 == gauss::BadFace)
					failed.push_back(SerialFailedFaceSide{face, 1, neighbors.second, s1});
			}
			if(!failed.empty())
			{
				ReportSerialFaceErrors(tess, eos_, ghost_, pressure_calc_, SR_, hasPeriodic, mpiGhostMask,
					CellSource, cells, rslopes_, time, res, failed, false);
			}
			if(SR_)
			{
				for(size_t i = 0; i < res.size(); ++i)
				{
					double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].first.velocity, res[i].first.velocity));
					res[i].first.velocity *= factor;
					factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].second.velocity, res[i].second.velocity));
					res[i].second.velocity *= factor;
				}
			}
			return;
		}

		// Serial ITS O(M_c + M_f) zero-copy path: no PackMesh / no persistent LinearGaussArrays
		if(arrays_ && arrays_->naivePending)
		{
			UnpackNaiveSlopes(*arrays_, naive_rslopes_);
		}
		arrays_.reset();
		const gauss::Config config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_,
			skip_key_, pressure_calc_, apply_principal_limit_, true);
		const size_t skip_idx = config.skip ? FindSkipStickerIndex(skip_key_) : MAX_STICKERS;
		thread_local LinearGaussIndScratch indScratch;
		LinearGaussIndScratchGuard scratchGuard{indScratch};
#ifdef RICH_MPI
		const size_t validSlopeBound = TotalPoints;
#else
		const size_t validSlopeBound = CellNumber;
#endif

		// All-active identity full-mesh fast path: skip activeFaces/reconstruct/boundaryedges
		// collection, CollectLinearGaussGhostSources, RequestGhostSlopeSources, and
		// tagged ID-matched exchange in favor of direct indexed ghost-slope exchange.
		if(CheckAllActiveIdentityFullMesh(tess, *active_mask))
		{
			bool const CellsInPlace = !SR_ && !hasPeriodic && cells.size() == TotalPoints;
			if(!CellsInPlace)
			{
				CopyCells(new_cells_, cells, TotalPoints);
				if(hasPeriodic)
					FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
				if(SR_)
					ApplySRVelocityScale(new_cells_);
			}
			vector<ComputationalCell3D> const& CellSource = CellsInPlace ? cells : new_cells_;
			rslopes_.resize(CellNumber);
			naive_rslopes_.resize(CellNumber);

			for(size_t c = 0; c < CellNumber; ++c)
			{
				ComputeCellSlopeSerial(tess, CellSource, cells, ghost_, eos_, config, time, SR_, hasPeriodic,
					mpiGhostMask, skip_idx, limiter_face_skip_, c, indScratch.cellScratch, rslopes_[c], naive_rslopes_[c]);
			}
#ifdef RICH_MPI
			exchange_ghost_slopes_identity(tess, rslopes_);
#endif //RICH_MPI

			if(CellNumber > 0)
				res.resize(FacesNumber);
			else
				res.clear();
			auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
			bool const use_bulk_neighbors = all_face_neighbors.size() >= FacesNumber;
			ComputationalCell3D wallCellBuf;
			Slope3D wallSlopeBuf;
			std::vector<SerialFailedFaceSide> failed;
			for(size_t face = 0; face < FacesNumber; ++face)
			{
				const std::pair<size_t, size_t> &neighbors =
					use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
				if(neighbors.first >= CellNumber && neighbors.second >= CellNumber)
				{
					if(CellNumber > 0)
					{
						res[face].first = cells[0];
						res[face].second = cells[0];
					}
					continue;
				}
				const std::uint8_t s0 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
					config, time, SR_, hasPeriodic, mpiGhostMask, face, 0, res[face].first, wallCellBuf, wallSlopeBuf,
					validSlopeBound);
				if(s0 == gauss::BadEos || s0 == gauss::BadFace)
					failed.push_back(SerialFailedFaceSide{face, 0, neighbors.first, s0});
				const std::uint8_t s1 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
					config, time, SR_, hasPeriodic, mpiGhostMask, face, 1, res[face].second, wallCellBuf, wallSlopeBuf,
					validSlopeBound);
				if(s1 == gauss::BadEos || s1 == gauss::BadFace)
					failed.push_back(SerialFailedFaceSide{face, 1, neighbors.second, s1});
			}
			if(!failed.empty())
			{
				ReportSerialFaceErrors(tess, eos_, ghost_, pressure_calc_, SR_, hasPeriodic, mpiGhostMask,
					CellSource, cells, rslopes_, time, res, failed, true);
			}
			if(SR_)
			{
				for(size_t face = 0; face < FacesNumber; ++face)
				{
					const std::pair<size_t, size_t> &neighbors =
						use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
					if(neighbors.first < CellNumber || neighbors.second < CellNumber)
					{
						double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].first.velocity, res[face].first.velocity));
						res[face].first.velocity *= factor;
						factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].second.velocity, res[face].second.velocity));
						res[face].second.velocity *= factor;
					}
				}
			}
			return;
		}

		std::vector<size_t>& activeFaces = indScratch.activeFaces;
		std::vector<unsigned char>& reconstruct = indScratch.reconstruct;
		std::vector<size_t>& reconstructCells = indScratch.reconstructCells;
		std::vector<size_t>& boundaryedges = indScratch.boundaryedges;
		activeFaces.clear();
		reconstruct.assign(CellNumber, 0);
		reconstructCells.clear();
		boundaryedges.clear();
#ifdef RICH_MPI
		std::vector<size_t>& ReadGhosts = indScratch.readGhosts;
		ReadGhosts.clear();
#endif
		auto const markReconstruct = [&](size_t idx)
		{
			if(idx < CellNumber && reconstruct[idx] == 0)
			{
				reconstruct[idx] = 1;
				reconstructCells.push_back(idx);
			}
		};
		auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
		bool const use_bulk_neighbors = all_face_neighbors.size() >= FacesNumber;
		const size_t maskSize = active_mask->size();
		const unsigned char *maskData = active_mask->data();
		for(size_t face = 0; face < FacesNumber; ++face)
		{
			const std::pair<size_t, size_t> &neighbors =
				use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
			const size_t n0 = neighbors.first;
			const size_t n1 = neighbors.second;
			size_t first_state = n0;
			size_t second_state = n1;
			if(hasPeriodic && !tess.BoundaryFace(face))
			{
				first_state = ResolveStateIndex(tess, n0, CellNumber, true, mpiGhostMask);
				second_state = ResolveStateIndex(tess, n1, CellNumber, true, mpiGhostMask);
			}
			const bool first_active = first_state < maskSize && maskData[first_state] != 0;
			const bool second_active = second_state < maskSize && maskData[second_state] != 0;
			if(!first_active && !second_active)
			{
				continue;
			}
			activeFaces.push_back(face);
			markReconstruct(first_state);
			markReconstruct(second_state);
			if((n0 < CellNumber) != (n1 < CellNumber))
			{
				boundaryedges.push_back(face);
#ifdef RICH_MPI
				if(!tess.BoundaryFace(face))
				{
					const size_t ghost = n0 < CellNumber ? n1 : n0;
					if(!hasPeriodic || (ghost < mpiGhostMask.size() && mpiGhostMask[ghost]))
					{
						ReadGhosts.push_back(ghost);
					}
				}
#endif
			}
		}

#ifdef RICH_MPI
		bool RequestValid = true;
		vector<vector<size_t> > ghost_slope_sources;
		CollectLinearGaussGhostSources(tess, indScratch.canonicalToLocal, ghost_slope_sources, RequestValid);
#endif
		bool const CellsInPlace = !SR_ && !hasPeriodic && cells.size() == TotalPoints;
		if(!CellsInPlace)
		{
			CopyCells(new_cells_, cells, TotalPoints);
			if(hasPeriodic)
				FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
			if(SR_)
				ApplySRVelocityScale(new_cells_);
		}
		vector<ComputationalCell3D> const& CellSource = CellsInPlace ? cells : new_cells_;
#ifdef RICH_MPI
		vector<vector<size_t> > const RequestedSources =
			RequestGhostSlopeSources(tess, CellSource, ReadGhosts, ghost_slope_sources, indScratch.readIds, RequestValid);
		for(auto const& PeerSources : RequestedSources)
			for(size_t Local : PeerSources)
				markReconstruct(Local);
#endif
		rslopes_.resize(CellNumber);
		naive_rslopes_.resize(CellNumber);

		if(reconstructCells.size() > 1)
			std::sort(reconstructCells.begin(), reconstructCells.end());
		for(size_t c : reconstructCells)
		{
			ComputeCellSlopeSerial(tess, CellSource, cells, ghost_, eos_, config, time, SR_, hasPeriodic,
				mpiGhostMask, skip_idx, limiter_face_skip_, c, indScratch.cellScratch, rslopes_[c], naive_rslopes_[c]);
		}
#ifdef RICH_MPI
		exchange_active_ghost_slopes(
			tess, CellSource, rslopes_, boundaryedges,
			RequestedSources, RequestValid, hasPeriodic, mpiGhostMask,
			indScratch.expected, indScratch.peerIdLocal);
#endif //RICH_MPI

		if(CellNumber > 0)
		{
			res.resize(FacesNumber);
			if(!activeFaces.empty())
			{
				ComputationalCell3D wallCellBuf;
				Slope3D wallSlopeBuf;
				std::vector<SerialFailedFaceSide> failed;
				for(size_t face : activeFaces)
				{
					const std::pair<size_t, size_t> &neighbors =
						use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
					const std::uint8_t s0 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
						config, time, SR_, hasPeriodic, mpiGhostMask, face, 0, res[face].first, wallCellBuf, wallSlopeBuf,
						validSlopeBound);
					if(s0 == gauss::BadEos || s0 == gauss::BadFace)
						failed.push_back(SerialFailedFaceSide{face, 0, neighbors.first, s0});
					const std::uint8_t s1 = InterpolateFaceSideSerial(tess, CellSource, cells, rslopes_, ghost_, eos_,
						config, time, SR_, hasPeriodic, mpiGhostMask, face, 1, res[face].second, wallCellBuf, wallSlopeBuf,
						validSlopeBound);
					if(s1 == gauss::BadEos || s1 == gauss::BadFace)
						failed.push_back(SerialFailedFaceSide{face, 1, neighbors.second, s1});
				}
				if(!failed.empty())
				{
					ReportSerialFaceErrors(tess, eos_, ghost_, pressure_calc_, SR_, hasPeriodic, mpiGhostMask,
						CellSource, cells, rslopes_, time, res, failed, true);
				}
				if(SR_)
				{
					for(size_t face : activeFaces)
					{
						const std::pair<size_t, size_t> &neighbors =
							use_bulk_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
						if(neighbors.first < CellNumber || neighbors.second < CellNumber)
						{
							double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].first.velocity, res[face].first.velocity));
							res[face].first.velocity *= factor;
							factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].second.velocity, res[face].second.velocity));
							res[face].second.velocity *= factor;
						}
					}
				}
			}
		}
		else
		{
			res.clear();
		}
		return;
	}

	LinearGaussArrays &data = KeptArrays(arrays_);

	if(active_mask == nullptr)
	{
		// Full-mesh VOLT path
		CopyCells(new_cells_, cells, TotalPoints);
		if(hasPeriodic)
			FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
		if (SR_)
			ApplySRVelocityScale(new_cells_);
		if (CellNumber > 0)
			rslopes_.resize(CellNumber, Slope3D(cells[0], cells[0], cells[0]));
		else
			rslopes_.clear();
		conditional_shrink(rslopes_);
		naive_rslopes_.resize(CellNumber);
		conditional_shrink(naive_rslopes_);

		data.activeSubset = false;
		data.sr = SR_;
		data.config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_, skip_key_,
			pressure_calc_, apply_principal_limit_, false);
		PackMeshAndStates(data, tess, new_cells_, cells, ghost_, time, SR_, hasPeriodic, mpiGhostMask, skip_key_,
			limiter_face_skip_, limiter_skip_generation_);
		ComputeSlopes(data, tess, eos_, new_cells_, false);
		UnpackSlopes(data, rslopes_, false);
#ifdef RICH_MPI
		exchange_ghost_slopes(tess, rslopes_);
#endif //RICH_MPI
		PackSlopes(data, rslopes_, false);
		ComputeFaceValues(data, tess, eos_, ghost_, cells, rslopes_, time, false);
		RepairFailedFaceSides(data, eos_, new_cells_, false);
		ReportFaceErrors(data, tess, eos_, pressure_calc_, new_cells_, rslopes_, false);

		if (CellNumber > 0)
			res.resize(FacesNumber, pair<ComputationalCell3D, ComputationalCell3D>(cells[0], cells[0]));
		else
			res.clear();
		const LinearGaussArrays &flat = data;
		VOLT::HostParallelFor("rich.hydro.slopes", data.facesNum, [&](size_t face)
		{
			for (size_t side = 0; side < 2; ++side)
			{
				ComputationalCell3D &value = side == 0 ? res[face].first : res[face].second;
				if (flat.faceStatus[2 * face + side] != gauss::NoSide)
					SetSide(flat, new_cells_, face, side, value);
				else if (CellNumber > 0)
					value = cells[0];
			}
		});
		if (SR_)
		{
			VOLT::HostParallelFor("rich.hydro.slopes", res.size(), [&](size_t i)
			{
				double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].first.velocity, res[i].first.velocity));
				res[i].first.velocity *= factor;
				factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].second.velocity, res[i].second.velocity));
				res[i].second.velocity *= factor;
			});
		}
		return;
	}

	// Individual Time Steps (ITS) all-active identity full-mesh VOLT fast path
	thread_local LinearGaussIndScratch indScratch;
	LinearGaussIndScratchGuard scratchGuard{indScratch};
#ifdef RICH_MPI
	const size_t validSlopeBound = TotalPoints;
#else
	const size_t validSlopeBound = CellNumber;
#endif
	if(CheckAllActiveIdentityFullMesh(tess, *active_mask))
	{
		CopyCells(new_cells_, cells, TotalPoints);
		if(hasPeriodic)
			FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
		if(SR_)
			ApplySRVelocityScale(new_cells_);
		rslopes_.resize(CellNumber);
		naive_rslopes_.resize(CellNumber);

		data.activeSubset = false;
		data.sr = SR_;
		data.config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_, skip_key_,
			pressure_calc_, apply_principal_limit_, true);
		PackMeshAndStates(data, tess, new_cells_, cells, ghost_, time, SR_, hasPeriodic, mpiGhostMask, skip_key_,
			limiter_face_skip_, limiter_skip_generation_);
		ComputeSlopes(data, tess, eos_, new_cells_, false);
		UnpackSlopes(data, rslopes_, false);
#ifdef RICH_MPI
		exchange_ghost_slopes_identity(tess, rslopes_);
#endif //RICH_MPI
		PackSlopes(data, rslopes_, false);
		ComputeFaceValues(data, tess, eos_, ghost_, cells, rslopes_, time, false);
		RepairFailedFaceSides(data, eos_, new_cells_, false);
		ReportFaceErrors(data, tess, eos_, pressure_calc_, new_cells_, rslopes_, false);

		if(CellNumber > 0)
		{
			res.resize(FacesNumber);
			const LinearGaussArrays &flat = data;
			VOLT::HostParallelFor("rich.hydro.slopes", data.facesNum, [&](size_t face)
			{
				for(size_t side = 0; side < 2; ++side)
				{
					ComputationalCell3D &value = side == 0 ? res[face].first : res[face].second;
					if(flat.faceStatus[2 * face + side] != gauss::NoSide)
						SetSide(flat, new_cells_, face, side, value);
					else
						value = cells[0];
				}
			});
			if(SR_)
			{
				VOLT::HostParallelFor("rich.hydro.slopes", data.facesNum, [&](size_t i)
				{
					double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].first.velocity, res[i].first.velocity));
					res[i].first.velocity *= factor;
					factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[i].second.velocity, res[i].second.velocity));
					res[i].second.velocity *= factor;
				});
			}
		}
		else
		{
			res.clear();
		}
		return;
	}

	// Individual Time Steps (ITS) compact O(M_c) / O(M_f) VOLT active-subset path
	data.activeSubset = true;
	data.sr = SR_;
	data.config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_, skip_key_,
		pressure_calc_, apply_principal_limit_, true);
	EnsureMeshPacked(data, tess, hasPeriodic, mpiGhostMask, limiter_face_skip_, limiter_skip_generation_);

	std::vector<std::uint8_t>& face_active = indScratch.faceActive;
	face_active.assign(FacesNumber, 0);
	const size_t *fNeigh = data.faceNeighbors.data();
	const size_t *sIndex = data.stateIndex.data();
	const size_t maskSize = active_mask->size();
	const unsigned char *maskData = active_mask->data();
	VOLT::HostParallelFor("rich.hydro.slopes", FacesNumber, [&](size_t face)
	{
		const size_t n0 = fNeigh[2 * face];
		const size_t n1 = fNeigh[2 * face + 1];
		const bool is_boundary = hasPeriodic && tess.BoundaryFace(face);
		const size_t first_state = (hasPeriodic && !is_boundary) ? sIndex[n0] : n0;
		const size_t second_state = (hasPeriodic && !is_boundary) ? sIndex[n1] : n1;
		const bool first_active = first_state < maskSize && maskData[first_state] != 0;
		const bool second_active = second_state < maskSize && maskData[second_state] != 0;
		if(first_active || second_active)
		{
			face_active[face] = 1;
		}
	});

	data.activeFaces.clear();
	std::vector<unsigned char>& reconstruct = indScratch.reconstruct;
	std::vector<size_t>& boundaryedges = indScratch.boundaryedges;
	reconstruct.assign(CellNumber, 0);
	boundaryedges.clear();
#ifdef RICH_MPI
	std::vector<size_t>& ReadGhosts = indScratch.readGhosts;
	ReadGhosts.clear();
#endif
	for(size_t face = 0; face < FacesNumber; ++face)
	{
		if(face_active[face] == 0)
		{
			continue;
		}
		data.activeFaces.push_back(face);
		const size_t n0 = fNeigh[2 * face];
		const size_t n1 = fNeigh[2 * face + 1];
		const bool is_boundary = hasPeriodic && tess.BoundaryFace(face);
		const size_t first_state = (hasPeriodic && !is_boundary) ? sIndex[n0] : n0;
		const size_t second_state = (hasPeriodic && !is_boundary) ? sIndex[n1] : n1;
		if(first_state < CellNumber)
		{
			reconstruct[first_state] = 1;
		}
		if(second_state < CellNumber)
		{
			reconstruct[second_state] = 1;
		}
		if((n0 < CellNumber) != (n1 < CellNumber))
		{
			boundaryedges.push_back(face);
#ifdef RICH_MPI
			if(!tess.BoundaryFace(face))
			{
				const size_t ghost = n0 < CellNumber ? n1 : n0;
				if(!hasPeriodic || (ghost < mpiGhostMask.size() && mpiGhostMask[ghost]))
				{
					ReadGhosts.push_back(ghost);
				}
			}
#endif
		}
	}

#ifdef RICH_MPI
	bool RequestValid = true;
	vector<vector<size_t> > ghost_slope_sources;
	CollectLinearGaussGhostSources(tess, indScratch.canonicalToLocal, ghost_slope_sources, RequestValid);
#endif
	// Without special relativity or periodic local image copies, read the input cells directly in place.
	bool const CellsInPlace = !SR_ && !hasPeriodic && cells.size() == TotalPoints;
	if(!CellsInPlace)
	{
		CopyCells(new_cells_, cells, TotalPoints);
		if(hasPeriodic)
			FillLocalPeriodicImagePrimitives(tess, CellNumber, mpiGhostMask, new_cells_);
		if (SR_)
			ApplySRVelocityScale(new_cells_);
	}
	vector<ComputationalCell3D> const& CellSource = CellsInPlace ? cells : new_cells_;
#ifdef RICH_MPI
	vector<vector<size_t> > const RequestedSources =
		RequestGhostSlopeSources(tess, CellSource, ReadGhosts, ghost_slope_sources, indScratch.readIds, RequestValid);
	for(auto const& PeerSources : RequestedSources)
		for(size_t Local : PeerSources)
			if(Local < CellNumber)
				reconstruct[Local] = 1;
#endif
	data.activeCells.clear();
	for(size_t c = 0; c < CellNumber; ++c)
	{
		if(reconstruct[c] != 0)
		{
			data.activeCells.push_back(c);
		}
	}

	rslopes_.resize(CellNumber);
	naive_rslopes_.resize(CellNumber);

	PackActiveStatesAndWalls(data, tess, CellSource, cells, ghost_, time, SR_, skip_key_);
	ComputeSlopes(data, tess, eos_, CellSource, true);
	UnpackSlopes(data, rslopes_, true);
#ifdef RICH_MPI
	exchange_active_ghost_slopes(
		tess, CellSource, rslopes_, boundaryedges,
		RequestedSources, RequestValid, hasPeriodic, mpiGhostMask,
		indScratch.expected, indScratch.peerIdLocal);
#endif //RICH_MPI
	PackActiveGhostSlopes(data, rslopes_, validSlopeBound);
	ComputeFaceValues(data, tess, eos_, ghost_, cells, rslopes_, time, true);
	RepairFailedFaceSides(data, eos_, CellSource, true);
	ReportFaceErrors(data, tess, eos_, pressure_calc_, CellSource, rslopes_, true);

	const LinearGaussArrays &flat = data;
	const size_t activeFacesNum = flat.activeFaces.size();
	if(CellNumber > 0)
	{
		res.resize(FacesNumber);
		VOLT::HostParallelFor("rich.hydro.slopes", activeFacesNum, [&](size_t m)
		{
			const size_t face = flat.activeFaces[m];
			for (size_t side = 0; side < 2; ++side)
			{
				ComputationalCell3D &value = side == 0 ? res[face].first : res[face].second;
				if (flat.activeFaceStatus[2 * m + side] != gauss::NoSide)
					SetSideFromBuffer(flat, CellSource, face, side,
						flat.activeFaceValues.data() + (2 * m + side) * flat.config.fields, value);
				else
					value = cells[0];
			}
		});
		// In SR convert back to velocities
		if (SR_)
		{
			VOLT::HostParallelFor("rich.hydro.slopes", activeFacesNum, [&](size_t m)
			{
				const size_t face = flat.activeFaces[m];
				if (flat.activeFaceStatus[2 * m] != gauss::NoSide)
				{
					const double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].first.velocity, res[face].first.velocity));
					res[face].first.velocity *= factor;
				}
				if (flat.activeFaceStatus[2 * m + 1] != gauss::NoSide)
				{
					const double factor = 1.0 / std::sqrt(1.0 + ScalarProd(res[face].second.velocity, res[face].second.velocity));
					res[face].second.velocity *= factor;
				}
			});
		}
	}
	else
	{
		res.clear();
	}
}


vector<Slope3D>& LinearGauss3D::GetSlopes(void)
{
	return rslopes_;
}

vector<Slope3D>& LinearGauss3D::GetSlopesUnlimited(void)const
{
	if(arrays_ and arrays_->naivePending)
		UnpackNaiveSlopes(*arrays_, naive_rslopes_);
	return naive_rslopes_;
}

std::vector<double> LinearGauss3D::CalcDissipationStreamingFromPreparedSlopes(
	const Tessellation3D& tess,
	const std::vector<ComputationalCell3D>& cells,
	double time,
	Hllc3D const& rs,
	const EquationOfState& eos) const
{
	const size_t N = tess.GetPointNo();
	const size_t Nfaces = tess.GetTotalFacesNumber();
	std::vector<double> result(N, 0.0);
	bool const hasPeriodic = tess.HasPeriodic();
	const vector<bool> mpiGhostMask = BuildMPIGhostMask(tess);

	if(SlopesRunSerial())
	{
		arrays_.reset();
		const gauss::Config config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_,
			skip_key_, pressure_calc_, apply_principal_limit_, false);
		ComputationalCell3D left, right, wallCellBuf;
		Slope3D wallSlopeBuf;
		for(size_t i = 0; i < Nfaces; ++i)
		{
			auto neigh = tess.GetFaceNeighbors(i);
			bool is_first = neigh.first < N;
			bool is_second = neigh.second < N;
			if(!is_first && !is_second)
				continue;

			const std::uint8_t s0 = InterpolateFaceSideSerial(tess, new_cells_, cells, rslopes_, ghost_, eos_,
				config, time, SR_, hasPeriodic, mpiGhostMask, i, 0, left, wallCellBuf, wallSlopeBuf);
			if(s0 == gauss::BadEos)
				throw FaceEosError(eos_, pressure_calc_, left);
			const std::uint8_t s1 = InterpolateFaceSideSerial(tess, new_cells_, cells, rslopes_, ghost_, eos_,
				config, time, SR_, hasPeriodic, mpiGhostMask, i, 1, right, wallCellBuf, wallSlopeBuf);
			if(s1 == gauss::BadEos)
				throw FaceEosError(eos_, pressure_calc_, right);

			if(SR_)
			{
				double factor = 1.0 / std::sqrt(1.0 + ScalarProd(left.velocity, left.velocity));
				left.velocity *= factor;
				factor = 1.0 / std::sqrt(1.0 + ScalarProd(right.velocity, right.velocity));
				right.velocity *= factor;
			}

			const Vector3D normal = normalize(tess.Normal(i));
			const double A = tess.GetArea(i);
			auto UstarPstar = rs.GetUstarPstar(left, right, eos, normal);

			if(is_first)
				result[neigh.first] -= A * ((UstarPstar.first - ScalarProd(normal, cells[neigh.first].velocity)) * UstarPstar.second
					- cells[neigh.first].pressure * UstarPstar.first);
			if(is_second)
				result[neigh.second] += A * ((UstarPstar.first - ScalarProd(normal, cells[neigh.second].velocity)) * UstarPstar.second
					- cells[neigh.second].pressure * UstarPstar.first);
		}
		for(size_t i = 0; i < N; ++i)
			result[i] /= tess.GetVolume(i);
		return result;
	}

	LinearGaussArrays &data = KeptArrays(arrays_);
	data.activeSubset = false;
	data.sr = SR_;
	data.config = MakeConfig(calc_tracers_, slf_, shockratio_, diffusecoeff_, pressure_ratio_, skip_key_, pressure_calc_,
		apply_principal_limit_, false);
	PackMeshAndStates(data, tess, new_cells_, cells, ghost_, time, SR_, hasPeriodic, mpiGhostMask, skip_key_,
		limiter_face_skip_, limiter_skip_generation_);
	PackSlopes(data, rslopes_, true);
	ComputeFaceValues(data, tess, eos_, ghost_, cells, rslopes_, time, false);
	RepairFailedFaceSides(data, eos_, new_cells_, false);

	const LinearGaussArrays &flat = data;
	auto reconstruct_side = [&](ComputationalCell3D& out, size_t face_idx, size_t cell_idx)
	{
		const size_t side = flat.faceNeighbors[2 * face_idx] == cell_idx ? 0 : 1;
		SetSide(flat, new_cells_, face_idx, side, out);
		if(flat.faceStatus[2 * face_idx + side] == gauss::BadEos)
			throw FaceEosError(eos_, pressure_calc_, out);
	};

	ComputationalCell3D left, right;

	for(size_t i = 0; i < Nfaces; ++i)
	{
		auto neigh = tess.GetFaceNeighbors(i);
		bool is_first = neigh.first < N;
		bool is_second = neigh.second < N;
		if(!is_first && !is_second)
			continue;

		reconstruct_side(left, i, neigh.first);
		reconstruct_side(right, i, neigh.second);

		if(SR_)
		{
			double factor = 1.0 / std::sqrt(1.0 + ScalarProd(left.velocity, left.velocity));
			left.velocity *= factor;
			factor = 1.0 / std::sqrt(1.0 + ScalarProd(right.velocity, right.velocity));
			right.velocity *= factor;
		}

		const Vector3D normal = normalize(tess.Normal(i));
		const double A = tess.GetArea(i);
		auto UstarPstar = rs.GetUstarPstar(left, right, eos, normal);

		if(is_first)
			result[neigh.first] -= A * ((UstarPstar.first - ScalarProd(normal, cells[neigh.first].velocity)) * UstarPstar.second
				- cells[neigh.first].pressure * UstarPstar.first);
		if(is_second)
			result[neigh.second] += A * ((UstarPstar.first - ScalarProd(normal, cells[neigh.second].velocity)) * UstarPstar.second
				- cells[neigh.second].pressure * UstarPstar.first);
	}

	for(size_t i = 0; i < N; ++i)
		result[i] /= tess.GetVolume(i);

	return result;
}
