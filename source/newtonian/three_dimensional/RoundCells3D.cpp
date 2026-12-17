#include "RoundCells3D.hpp"
#include "../../misc/utils.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif

namespace
{
    // Marks every owned target whose velocity the velocity sync after the kicks sends to a peer.  Individual path:
    // SyncPartialBuildData sends the canonical entries of the duplicated all-points, and a target's entry holds the
    // target's velocity after the write-back.  Full path: MPI_exchange_data sends the duplicated points' entries.
    void MarkSentTargets(Tessellation3D const& tess, bool Individual, size_t CanonicalSize, size_t n,
        std::vector<unsigned char>& Mark)
    {
#ifdef RICH_MPI
        if(Individual) {
            std::vector<size_t> SentCanonical;
            for(auto const& Peer : tess.GetDuplicatedAllPointIndices())
                for(size_t const AllPoint : Peer)
                    if(AllPoint < tess.GetAllPointsNo())
                        SentCanonical.push_back(tess.GetInputIndexForAllPoint(AllPoint));
            size_t Size = CanonicalSize;
            for(size_t const Canonical : SentCanonical)
                if(Canonical != std::numeric_limits<size_t>::max())
                    Size = std::max(Size, Canonical + 1);
            std::vector<unsigned char> Sent(Size, 0);
            for(size_t const Canonical : SentCanonical)
                if(Canonical < Size)
                    Sent[Canonical] = 1;
            for(auto const& Entry : tess.GetIndicesInAllPoints())
                if(Entry.first < n && Entry.second < Size && Sent[Entry.second] != 0)
                    Mark[Entry.first] = 1;
        }
        else
            for(auto const& Peer : tess.GetDuplicatedPoints())
                for(size_t const Local : Peer)
                    if(Local < n)
                        Mark[Local] = 1;
#else
        (void)tess;
        (void)Individual;
        (void)CanonicalSize;
        (void)n;
        (void)Mark;
#endif
    }
}

RoundCells3D::RoundCells3D(const PointMotion3D& pm, const EquationOfState& eos,
	double chi, double eta, bool cold, double min_dw, double dt_speed, const vector<std::string>& no_move, double max_velocity) : pm_(pm), eos_(eos), chi_(chi),
	eta_(eta), cold_(cold), min_dw_(min_dw),dt_speed_(dt_speed),no_move_(no_move),max_velocity_(max_velocity) {}

namespace
{
	void SlowDown(Vector3D &velocity, Tessellation3D const& tess, double R, size_t index, const vector<Vector3D> & velocities,
		vector<char> const& nomove, vector<size_t> &neigh_buf)
	{
		if (nomove[index] == 1)
			return;
		Vector3D const& point = tess.GetMeshPoint(index);
		tess.GetNeighbors(index, neigh_buf);
		vector<size_t> &neigh = neigh_buf;
		size_t N = neigh.size();
		size_t min_loc = 0;
		double min_d = fastabs(point - tess.GetMeshPoint(neigh[0]));
		for (size_t i = 1; i < N; ++i)
		{
			double d = fastabs(point - tess.GetMeshPoint(neigh[i]));
			if (d < min_d)
			{
				min_d = d;
				min_loc = i;
			}
		}
		// A neighbour past the velocity and no-move arrays (MPI ghosts are
		// inside them once synchronized) is, on a serial partial
		// (individual-event) mesh, an unbuilt support point: it has no cell
		// geometry or velocity here, so it slows nothing down.
		size_t const nearest = neigh[min_loc];
		double other_width = tess.IsPointOutsideBox(nearest) ||
			nearest >= velocities.size() || nearest >= nomove.size() ?
			0.0 : tess.GetWidth(nearest);
		if (min_d < 0.4 * std::min(R, other_width))
		{
			size_t face = tess.GetCellFaces(index)[min_loc];
			size_t other = tess.GetFaceNeighbors(face).first == index ? tess.GetFaceNeighbors(face).second :
				tess.GetFaceNeighbors(face).first;
			Vector3D parallel = tess.FaceCM(face) - 0.5*(tess.GetMeshPoint(index) + tess.GetMeshPoint(other));
			parallel *= (1.0 / (fastabs(parallel) + 1e-20));
			Vector3D v_par = parallel * ScalarProd(velocity, parallel);
			Vector3D v_norm = velocity - parallel * ScalarProd(velocity, parallel);
			if (!tess.IsPointOutsideBox(other))
			{
				if (nomove.at(other) == 1)
				{
					v_par = Vector3D();
				}
				else
				{
					double d_over_R_self = fastabs(tess.GetCellCM(index) - tess.GetMeshPoint(index)) / R;
					double R_other = tess.GetWidth(other);
					double d_over_R_other = fastabs(tess.GetCellCM(other) - tess.GetMeshPoint(other)) / R_other;
					double d_over_R_max = std::max(d_over_R_self, d_over_R_other);
					if (d_over_R_max < 0.5)
					{
						if (d_over_R_self < d_over_R_other)
							v_par = parallel * ScalarProd(velocities[other], parallel);
					}
				}
			}
			velocity = v_norm + v_par;
		}
	}

    // The overshoot limit of one target; it reads and writes v[i] only.
    void CorrectPointOverShoot(vector<Vector3D>& v, double dt, Tessellation3D const& tess, size_t n, size_t i,
        std::vector<size_t>& neighbors)
    {
		Vector3D const point(tess.GetMeshPoint(i));
		tess.GetNeighbors(i, neighbors);
		size_t const Nneighbors = neighbors.size();
		for(size_t j = 0; j < Nneighbors; ++j)
		{
			size_t const neighbor = neighbors[j];
			if(neighbor >= n)
			{
				if(tess.IsPointOutsideBox(neighbor))
				{
					Vector3D const diff = tess.GetMeshPoint(neighbor) - point;
					double const R_diff = fastabs(diff);
					if(R_diff > 0.0)
					{
						double const v_diff = ScalarProd(v[i] * dt, diff) / R_diff;
						if(v_diff > 0.3 * R_diff)
							v[i] *= R_diff * 0.3 / v_diff;
					}
				}
			}
		}
    }

	void CorrectPointsOverShoot(vector<Vector3D> &v, double dt, Tessellation3D const& tess)
	{
		// check that we don't go outside grid
		size_t const n = tess.GetPointNo();
		VOLT::HostParallelFor("rich.hydro.motion", n, [&](size_t i)
		{
			thread_local std::vector<size_t> neighbors;
			CorrectPointOverShoot(v, dt, tess, n, i, neighbors);
		});
		return;
	}

    // The only point whose velocity SlowDown(index) can read: the face neighbour of its nearest neighbouring
    // generator, chosen as SlowDown chooses it, or SIZE_MAX when SlowDown returns before reading.  Geometry and the
    // no-move flags only; the distance test that gates the read is left out, so the dependency set is a superset.
    size_t SlowDownPartner(Tessellation3D const& tess, size_t index, vector<char> const& nomove,
        vector<size_t>& neigh)
    {
        if(nomove[index] == 1)
            return std::numeric_limits<size_t>::max();
        Vector3D const& point = tess.GetMeshPoint(index);
        tess.GetNeighbors(index, neigh);
        if(neigh.empty())
            return std::numeric_limits<size_t>::max();
        size_t min_loc = 0;
        double min_d = fastabs(point - tess.GetMeshPoint(neigh[0]));
        for(size_t i = 1; i < neigh.size(); ++i) {
            double const d = fastabs(point - tess.GetMeshPoint(neigh[i]));
            if(d < min_d) {
                min_d = d;
                min_loc = i;
            }
        }
        size_t const face = tess.GetCellFaces(index)[min_loc];
        return tess.GetFaceNeighbors(face).first == index ? tess.GetFaceNeighbors(face).second :
            tess.GetFaceNeighbors(face).first;
    }
}

double RoundCells3D::LookupSoundSpeed(size_t CellIndex,
    vector<ComputationalCell3D> const& cells) const
{
    if(CellIndex < CachedCsStamp_.size() && CachedCsStamp_[CellIndex] == CachedCsGeneration_)
        return CachedCs_[CellIndex];
    return eos_.dp2c(cells[CellIndex].density, cells[CellIndex].pressure,
        cells[CellIndex].tracers, ComputationalCell3D::tracerNames);
}

void RoundCells3D::calc_dw(Vector3D &velocity, size_t i, const Tessellation3D& tess, const vector<ComputationalCell3D>& cells, const vector<Vector3D> & velocities, vector<char> const& nomove, vector<size_t> &neigh, double cap_dt) const
{
	const Vector3D r = tess.GetMeshPoint(i);
	const Vector3D s = tess.GetCellCM(i);
	const double d = fastabs(s - r);
	const double R = tess.GetWidth(i);
	if (d < 0.9*eta_*R)
		return;
	double cs = 0;
#ifdef RICH_DEBUG
	try
	{
#endif
	tess.GetNeighbors(i, neigh);
	size_t N = neigh.size();
	for (size_t j = 0; j < N; ++j)
	{
		if (tess.IsPointOutsideBox(neigh[j]))
		{
			if (relative_velocity_speed_)
			{
				// A box face: the speed of the gas and of the mesh point towards it (outward normal, towards the ghost), so
				// that gas running into the boundary is matched by the correction (2026-10-23)
				Vector3D const diff = tess.GetMeshPoint(neigh[j]) - r;
				double const dist = fastabs(diff);
				if (dist > 0.0)
				{
					Vector3D const normal = diff / dist;
					cs = std::max(cs, std::max(ScalarProd(cells[i].velocity, normal), ScalarProd(velocities[i], normal)));
				}
			}
			continue;
		}
#ifdef RICH_DEBUG
		try
		{
#endif
			cs = std::max(cs, LookupSoundSpeed(neigh[j], cells));
			if (relative_velocity_speed_)
			{
				// The relative speeds to the neighbor, of the gas and of the mesh points, not the bulk gas speed: that one depends
				// on the frame and let a slow cell next to fast gas move at the fast gas's speed (a star crossing a disk at 0.1c:
				// generators at ~22 code units around gas at 0.3 crushed a cell at the bow shock, 2026-10-22)
				cs = std::max(cs, fastabs(cells[neigh[j]].velocity - cells[i].velocity));
				if (neigh[j] < velocities.size())
					cs = std::max(cs, fastabs(velocities[neigh[j]] - velocities[i]));
			}
			else
			{
				cs = std::max(cs, fastabs(cells[neigh[j]].velocity));
			}
#ifdef RICH_DEBUG
			if (!std::isfinite(cs))
				throw UniversalError("Bad cs in roundcells");
		}
		catch (UniversalError &eo)
		{
			eo.addEntry("Error RoundCells3D::calc_dw", 0);
			eo.addEntry("Neigh Cell number", neigh[j]);
			eo.addEntry("Neigh index", j);
			throw eo;
	}
#endif
		
}
	if (relative_velocity_speed_)
		cs = std::max(cs, std::max(LookupSoundSpeed(i, cells), min_dw_));
	else
		cs = std::max(cs, std::max(fastabs(cells[i].velocity), std::max(LookupSoundSpeed(i, cells), min_dw_)));
	if (boundary_speed_)
		cs = std::max(cs, boundary_speed_(tess, i, cells[i].velocity, velocities[i]));
#ifdef RICH_DEBUG
	}
	catch (UniversalError &eo)
	{
		eo.addEntry("Error RoundCells3D::calc_dw", 0);
		eo.addEntry("Cell number", i);
		throw eo;
	}
#endif
	Vector3D dw = chi_ * cs * (s - r) / std::max(R, d);
	const double dw_mag = fastabs(dw);
	double effective_max_velocity = max_velocity_;
	if (cap_dt > 0.0 && std::isfinite(cap_dt))
	{
		// Bound centroid-rounding displacement over this cell's individual
		// interval: |dw| * cap_dt <= 0.75 * d < d (monotone contraction without
		// multi-bin overshoot), applied before SlowDownAll & CorrectPointOverShoot.
		double const max_disp = 0.75 * d;
		if (cap_dt >= 1.0 || max_disp < std::numeric_limits<double>::max() * cap_dt)
			effective_max_velocity = std::min(effective_max_velocity, max_disp / cap_dt);
	}
	if (dw_mag > effective_max_velocity && dw_mag > 0.0)
		dw *= effective_max_velocity / dw_mag;
	velocity += dw;
	// SlowDown(velocity, tess, R, i, velocities, nomove, slowdown_neigh_buf_);
}

void RoundCells3D::calc_dw(Vector3D &velocity, size_t i, const Tessellation3D& tess, double dt, vector<ComputationalCell3D> const& cells,
 vector<Vector3D> const& velocities, vector<char> const& nomove, vector<size_t> &neigh, bool cap_dw_by_dt)const
{
	const Vector3D r = tess.GetMeshPoint(i);
	const Vector3D s = tess.GetCellCM(i);
	const double d = fastabs(s - r);
	const double R = tess.GetWidth(i);
	if (d < 0.9*eta_*R)
		return;
	tess.GetNeighbors(i, neigh);
	size_t N = neigh.size();
	double cs = 0;
	double min_R = R;
#ifdef RICH_DEBUG
	try
	{
#endif
	  cs = std::max(min_dw_, LookupSoundSpeed(i, cells));
#ifdef RICH_DEBUG
	}
	catch (UniversalError &eo)
	{
		eo.addEntry("Error RoundCells3D::calc_dw", 0);
		eo.addEntry("Cell number", i);
		throw eo;
	}
#endif
	for (size_t j = 0; j < N; ++j)
	{
		if (tess.IsPointOutsideBox(neigh[j]))
		{
			if (relative_velocity_speed_)
			{
				Vector3D const diff = tess.GetMeshPoint(neigh[j]) - r;
				double const dist = fastabs(diff);
				if (dist > 0.0)
				{
					Vector3D const normal = diff / dist;
					cs = std::max(cs, std::max(ScalarProd(cells[i].velocity, normal), ScalarProd(velocities[i], normal)));
				}
			}
			continue;
		}
#ifdef RICH_DEBUG
		try
		{
#endif
			cs = std::max(cs, LookupSoundSpeed(neigh[j], cells));
			if (relative_velocity_speed_)
			{
				cs = std::max(cs, fastabs(cells[neigh[j]].velocity - cells[i].velocity));
				if (neigh[j] < velocities.size())
					cs = std::max(cs, fastabs(velocities[neigh[j]] - velocities[i]));
			}
			else
			{
				cs = std::max(cs, fastabs(cells[neigh[j]].velocity));
			}
#ifndef RICH_MPI
			// A serial partial (individual-event) mesh has no cell geometry for
			// its support points past the built cells; their primitives count.
			if(neigh[j] < tess.GetPointNo())
#endif
			min_R = std::min(min_R, tess.GetWidth(neigh[j]));
#ifdef RICH_DEBUG
			if (!std::isfinite(cs))
				throw UniversalError("Bad cs in roundcells");
		}
		catch (UniversalError &eo)
		{
			eo.addEntry("Error RoundCells3D::calc_dw", 0);
			eo.addEntry("Neigh Cell number", neigh[j]);
			eo.addEntry("Neigh index", j);
			throw eo;
	}
#endif
		
}
	if (boundary_speed_)
		cs = std::max(cs, boundary_speed_(tess, i, cells[i].velocity, velocities[i]));
	const double c_dt = std::max(std::max(dt_speed_*std::min(d, min_R) / dt, cs), min_dw_);
	Vector3D dw = chi_ * c_dt*(s - r) / std::max(R, d);
	const double dw_mag = fastabs(dw);
	double effective_max_velocity = max_velocity_;
	if (cap_dw_by_dt && dt > 0.0 && std::isfinite(dt))
	{
		double const max_disp = 0.75 * d;
		if (dt >= 1.0 || max_disp < std::numeric_limits<double>::max() * dt)
			effective_max_velocity = std::min(effective_max_velocity, max_disp / dt);
	}
	if (dw_mag > effective_max_velocity && dw_mag > 0.0)
		dw *= effective_max_velocity / dw_mag;
	velocity += dw;
	// SlowDown(velocity, tess, R, i, velocities, nomove, slowdown_neigh_buf_);
}

void RoundCells3D::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
	double time, vector<Vector3D> &res) const
{
	pm_(tess, cells, time, res);
	const size_t n = tess.GetPointNo();
	if (n == 0)
		return;
	size_t Nstick = ComputationalCell3D::stickerNames.size();
	vector<char> nomove(n, 0);
	vector<size_t> no_move_indeces;
	for (size_t i = 0; i < Nstick; ++i)
	{
		vector<std::string>::const_iterator it = std::find(no_move_.begin(), no_move_.end(),
								   ComputationalCell3D::stickerNames.at(i));
		if (it != no_move_.end())
			no_move_indeces.push_back(i);
	}
	Nstick = no_move_indeces.size();
	for (size_t i = 0; i < n; ++i)
	{
		for (size_t j = 0; j < Nstick; ++j)
		{
			if (cells[i].stickers[no_move_indeces[j]])
			{
				res[i] = Vector3D();
				nomove[i] = 1;
				break;
			}
		}
	}
#ifndef RICH_MPI
	SlowDownAll(tess, res, nomove);
#endif
}

void RoundCells3D::SlowDownAll(Tessellation3D const& tess, vector<Vector3D> &velocities, vector<char> const& nomove,
	vector<size_t> const* targets) const
{
	// Jacobi pass: each cell reads its neighbors' velocities from before the pass (not those already corrected),
	// so cells are independent across threads and global == ITS bit-for-bit.
	if (targets != nullptr)
	{
		vector<Vector3D> updated(targets->size());
		VOLT::HostParallelFor("rich.hydro.motion", targets->size(), [&](size_t k)
		{
			thread_local vector<size_t> neigh;
			size_t const i = (*targets)[k];
			Vector3D v = velocities[i];
			SlowDown(v, tess, tess.GetWidth(i), i, velocities, nomove, neigh);
			updated[k] = v;
		});
		VOLT::HostParallelFor("rich.hydro.motion", targets->size(), [&](size_t k)
		{
			velocities[(*targets)[k]] = updated[k];
		});
		return;
	}
	slowdown_velocities_.resize(velocities.size());
	VOLT::HostParallelFor("rich.hydro.motion", velocities.size(), [&](size_t i)
	{
		slowdown_velocities_[i] = velocities[i];
	});
	VOLT::HostParallelFor("rich.hydro.motion", tess.GetPointNo(), [&](size_t i)
	{
		thread_local vector<size_t> neigh;
		SlowDown(velocities[i], tess, tess.GetWidth(i), i, slowdown_velocities_, nomove, neigh);
	});
}

void RoundCells3D::ApplyFix(Tessellation3D const& tess, vector<ComputationalCell3D> const& cells, double time,
	double dt, vector<Vector3D> &velocities)const
{
	ApplyFixImpl(tess, cells, nullptr, time, dt, velocities, nullptr, nullptr);
}

void RoundCells3D::ApplyFixIndividual(
	Tessellation3D const& tess,
	vector<ComputationalCell3D> const& cells,
	vector<ComputationalCell3D> const& all_cells, double time, double dt,
	vector<Vector3D>& velocities,
	vector<Vector3D>& all_velocities) const
{
	ApplyFixImpl(tess, cells, &all_cells, time, dt, velocities,
		&all_velocities, nullptr);
}

void RoundCells3D::ApplyFixWithCellTimeSteps(
	Tessellation3D const& tess,
	vector<ComputationalCell3D> const& cells, double time, double dt,
	vector<double> const& cell_dts, vector<Vector3D>& velocities) const
{
	ApplyFixImpl(tess, cells, nullptr, time, dt, velocities, nullptr, &cell_dts);
}

void RoundCells3D::ApplyFixIndividualWithCellTimeSteps(
	Tessellation3D const& tess,
	vector<ComputationalCell3D> const& cells,
	vector<ComputationalCell3D> const& all_cells, double time, double dt,
	vector<double> const& cell_dts,
	vector<Vector3D>& velocities,
	vector<Vector3D>& all_velocities) const
{
	ApplyFixImpl(tess, cells, &all_cells, time, dt, velocities,
		&all_velocities, &cell_dts);
}

bool RoundCells3D::NoMoveStickerOnNoRank(size_t LocalStickerCount) const
{
    if(NoStickerAgreed_ < 0)
    {
        int NoSticker = LocalStickerCount == 0 ? 1 : 0;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &NoSticker, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        NoStickerAgreed_ = NoSticker;
        AgreedLocalStickerCount_ = LocalStickerCount;
    }
    else if(LocalStickerCount != AgreedLocalStickerCount_)
        throw std::logic_error("RoundCells3D: the no-move sticker configuration changed after it was agreed");
    return NoStickerAgreed_ == 1;
}

void RoundCells3D::ApplyFixImpl(
	Tessellation3D const& tess,
	vector<ComputationalCell3D> const& cells,
	vector<ComputationalCell3D> const* all_cells, double time, double dt,
	vector<Vector3D>& velocities,
	vector<Vector3D>* all_velocities,
	vector<double> const* cell_dts) const
{
	std::vector<size_t> const* Active = ActiveTargets_;
	if(all_cells != nullptr)
		pm_.ApplyFixIndividual(tess, cells, *all_cells, time, dt,
			velocities, *all_velocities);
	else
	{
		pm_.ApplyFix(tess, cells, time, dt, velocities);
#ifdef RICH_MPI
		MPI_exchange_data(tess, velocities, true);
#endif
	}
	const size_t n = tess.GetPointNo();
	if(cell_dts != nullptr && cell_dts->size() < n)
		throw std::invalid_argument("RoundCells3D: cell_dts size is smaller than local point count");
	auto const effective_cell_dt = [&](size_t i) -> double
	{
		if(cell_dts != nullptr && i < cell_dts->size())
		{
			double const candidate = (*cell_dts)[i];
			if(candidate > 0.0 && std::isfinite(candidate))
				return std::max(dt, candidate);
		}
		return dt;
	};
	vector<char> nomove(n, 0);
	size_t Nstick = ComputationalCell3D::stickerNames.size();
	vector<size_t> no_move_indeces;
	for (size_t i = 0; i < Nstick; ++i)
	{
		vector<std::string>::const_iterator it = std::find(no_move_.begin(), no_move_.end(),
								   ComputationalCell3D::stickerNames.at(i));
		if (it != no_move_.end())
			no_move_indeces.push_back(i);
	}
	Nstick = no_move_indeces.size();
    bool const NoStickers = NoMoveStickerOnNoRank(Nstick);
#ifdef RICH_MPI
    size_t const SyncedSize = all_cells != nullptr ? tess.getMeshPoints().size() : tess.GetTotalPointNumber();
#else
    size_t const SyncedSize = all_cells != nullptr ? tess.getMeshPoints().size() : n;
#endif
    if(NoStickers)
        nomove.resize(SyncedSize, 0);
    else {
		for (size_t i = 0; i < n; ++i)
		{
			for (size_t j = 0; j < Nstick; ++j)
			{
				if (cells[i].stickers[no_move_indeces[j]])
				{
					velocities[i] = Vector3D();
					nomove[i] = 1;
					break;
				}
			}
		}
		if(all_cells != nullptr)
		{
			vector<char> all_nomove(all_cells->size(), 0);
			for(size_t i = 0; i < all_cells->size(); ++i)
				for(size_t j = 0; j < Nstick; ++j)
					if(all_cells->at(i).stickers[no_move_indeces[j]])
					{
						all_nomove[i] = 1;
						all_velocities->at(i) = Vector3D();
						break;
					}
            auto const Stuck = [](char Value) { return Value != 0; };
            int AnyStuck = std::any_of(nomove.begin(), nomove.end(), Stuck) ||
                std::any_of(all_nomove.begin(), all_nomove.end(), Stuck) ? 1 : 0;
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &AnyStuck, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(AnyStuck == 0)
                nomove.resize(SyncedSize, 0);
            else {
				tess.SyncPartialBuildData(nomove, all_nomove);
				for(size_t i = 0; i < std::min(nomove.size(), velocities.size()); ++i)
					if(nomove[i] != 0)
						velocities[i] = Vector3D();
            }
		}
		else
		{
#ifdef RICH_MPI
			MPI_exchange_data(tess, nomove, true);
#endif
		}
    }

    // Target-restricted passes for individual events: with Jacobi SlowDownAll, an active target's
    // SlowDown only reads the pre-SlowDown (post-kick) velocity of its nearest-neighbor partner.
    // So Kick needs only active targets, their immediate SlowDownPartner, and peer-sent targets.
    if(Active != nullptr && Active->size() >= n)
        Active = nullptr;
    std::vector<unsigned char> Kick;
    std::vector<size_t> SlowedCells;
    std::vector<size_t> KickCells;
    if(Active != nullptr) {
        Kick.assign(n, 0);
        MarkSentTargets(tess, all_cells != nullptr, all_velocities != nullptr ? all_velocities->size() : 0, n, Kick);
        std::vector<unsigned char> Slow(n, 0);
        SlowedCells.reserve(Active->size());
        std::vector<size_t> partner_neigh;
        for(size_t const Target : *Active) {
            if(Target >= n)
                throw std::logic_error("RoundCells3D: an active target is outside the owned targets");
            if(Slow[Target] == 0) {
                Slow[Target] = 1;
                SlowedCells.push_back(Target);
                Kick[Target] = 1;
                size_t const Partner = SlowDownPartner(tess, Target, nomove, partner_neigh);
                if(Partner < n)
                    Kick[Partner] = 1;
            }
        }
        for(size_t Cell = 0; Cell < n; ++Cell)
            if(Kick[Cell] != 0)
                KickCells.push_back(Cell);
    }

    // Precompute all needed sound speeds before parallel calc_dw so CachedCs_ is strictly read-only in calc_dw.
    {
        size_t const CellCount = cells.size();
        if(CachedCs_.size() < CellCount)
        {
            CachedCs_.resize(CellCount, 0.0);
            CachedCsStamp_.resize(CellCount, 0);
        }
        ++CachedCsGeneration_;
        if(CachedCsGeneration_ == 0)
        {
            std::fill(CachedCsStamp_.begin(), CachedCsStamp_.end(), 0);
            CachedCsGeneration_ = 1;
        }
        std::vector<size_t> CsIndices;
        if(Active != nullptr)
        {
            std::vector<size_t> neigh;
            for(size_t const i : KickCells)
            {
                if(nomove[i] != 0)
                    continue;
                const double d = fastabs(tess.GetCellCM(i) - tess.GetMeshPoint(i));
                const double R = tess.GetWidth(i);
                if(d < 0.9 * eta_ * R)
                    continue;
                if(i < CellCount && CachedCsStamp_[i] != CachedCsGeneration_)
                {
                    CachedCsStamp_[i] = CachedCsGeneration_;
                    CsIndices.push_back(i);
                }
                tess.GetNeighbors(i, neigh);
                for(size_t const nb : neigh)
                {
                    if(!tess.IsPointOutsideBox(nb) && nb < CellCount && CachedCsStamp_[nb] != CachedCsGeneration_)
                    {
                        CachedCsStamp_[nb] = CachedCsGeneration_;
                        CsIndices.push_back(nb);
                    }
                }
            }
        }
        else if(CellCount > 0)
        {
            std::unique_ptr<std::atomic<unsigned char>[]> CsNeeded(new std::atomic<unsigned char>[CellCount]);
            VOLT::HostParallelFor("rich.hydro.motion", CellCount, [&](size_t idx)
            {
                CsNeeded[idx].store(0, std::memory_order_relaxed);
            });
            VOLT::HostParallelFor("rich.hydro.motion", n, [&](size_t i)
            {
                if(nomove[i] != 0)
                    return;
                const double d = fastabs(tess.GetCellCM(i) - tess.GetMeshPoint(i));
                const double R = tess.GetWidth(i);
                if(d < 0.9 * eta_ * R)
                    return;
                if(i < CellCount)
                    CsNeeded[i].store(1, std::memory_order_relaxed);
                thread_local vector<size_t> neigh;
                tess.GetNeighbors(i, neigh);
                for(size_t const nb : neigh)
                {
                    if(!tess.IsPointOutsideBox(nb) && nb < CellCount)
                        CsNeeded[nb].store(1, std::memory_order_relaxed);
                }
            });
            CsIndices.reserve(CellCount);
            for(size_t idx = 0; idx < CellCount; ++idx)
            {
                if(CsNeeded[idx].load(std::memory_order_relaxed) != 0)
                {
                    CachedCsStamp_[idx] = CachedCsGeneration_;
                    CsIndices.push_back(idx);
                }
            }
        }
        VOLT::HostParallelFor("rich.hydro.motion", CsIndices.size(), [&](size_t k)
        {
            size_t const idx = CsIndices[k];
#ifdef RICH_DEBUG
            try
            {
#endif
                CachedCs_[idx] = eos_.dp2c(cells[idx].density, cells[idx].pressure,
                    cells[idx].tracers, ComputationalCell3D::tracerNames);
#ifdef RICH_DEBUG
            }
            catch (UniversalError &eo)
            {
                eo.addEntry("Error RoundCells3D::CachedCs", 0);
                eo.addEntry("Cell number", idx);
                throw eo;
            }
#endif
        }, eos_.ThreadSafe());
    }

	// Snapshot pre-correction velocities only when calc_dw reads neighbor/self mesh velocities
	// (relative-velocity mode or boundary_speed_ callback), keeping results independent of cell order
	// and race-free across threads while avoiding an unnecessary copy in the default bulk-speed mode.
	bool const need_base_velocities = relative_velocity_speed_ || static_cast<bool>(boundary_speed_);
	if (need_base_velocities)
	{
		base_velocities_buf_.resize(velocities.size());
		VOLT::HostParallelFor("rich.hydro.motion", velocities.size(), [&](size_t i)
		{
			base_velocities_buf_[i] = velocities[i];
		});
	}
	vector<Vector3D> const& base_velocities = need_base_velocities ? base_velocities_buf_ : velocities;

	// Each cell's correction is its own (sound speeds are already precomputed in CachedCs_)
	auto const apply_kick = [&](size_t i)
	{
		thread_local vector<size_t> neigh;
		if (nomove[i] == 0)
		{
			if (cold_)
				calc_dw(velocities.at(i), i, tess,
					cell_dts != nullptr ? effective_cell_dt(i) : dt,
					cells, base_velocities, nomove, neigh, cell_dts != nullptr);
			else
				calc_dw(velocities.at(i), i, tess, cells, base_velocities, nomove, neigh,
					cell_dts != nullptr ? effective_cell_dt(i) : 0.0);
		}
		else
			velocities.at(i) = Vector3D();
	};
	if (Active == nullptr)
	{
		VOLT::HostParallelFor("rich.hydro.motion", n, apply_kick);
	}
	else
	{
		VOLT::HostParallelFor("rich.hydro.motion", KickCells.size(), [&](size_t k)
		{
			apply_kick(KickCells[k]);
		});
	}
	if(all_velocities != nullptr)
		tess.SyncPartialBuildData(velocities, *all_velocities);
#ifdef RICH_MPI
	else
		MPI_exchange_data(tess, velocities, true);
	SlowDownAll(tess, velocities, nomove, Active == nullptr ? nullptr : &SlowedCells);
#endif
	velocities.resize(n);
    if(Active == nullptr)
    {
        if(cell_dts == nullptr)
            CorrectPointsOverShoot(velocities, dt, tess);
        else
        {
            VOLT::HostParallelFor("rich.hydro.motion", n, [&](size_t i)
            {
                thread_local std::vector<size_t> neighbors;
                CorrectPointOverShoot(velocities, effective_cell_dt(i), tess, n, i, neighbors);
            });
        }
    }
    else {
        VOLT::HostParallelFor("rich.hydro.motion", SlowedCells.size(), [&](size_t k)
        {
            thread_local std::vector<size_t> neighbors;
            size_t const idx = SlowedCells[k];
            CorrectPointOverShoot(velocities, effective_cell_dt(idx), tess, n, idx, neighbors);
        });
    }
}
