/*! \file RoundCells3D.hpp
\author Elad Steinberg
\brief Correction to point velocities that keeps cells round
*/

#ifndef ROUND_CELLS3D_HPP
#define ROUND_CELLS3D_HPP 1

#include <functional>
#include "point_motion_3d.hpp"
#include "../common/equation_of_state.hpp"
#include "../two_dimensional/computational_cell_2d.hpp"
#include <cstdint>

//! \brief Correction to point velocities that keeps cells round
//! \details Based on equation 63 in the Arepo paper
class RoundCells3D : public PointMotion3D
{
public:

	/*! \brief Class constructor
	\param pm Base point motion
	\param eos Equation of state
	\param chi chi parameter in equation 63
	\param eta eta parameter in equation 63
	\param cold Switch for cold flows
	\param min_dw The minimum magnitude for the cell' velocity scale
	\param dt_speed The speed in units of radius/dt
	\param no_move List of stickers not to move the cells for
	\param max_velocity The maximum velocity that dw can have
	*/
	RoundCells3D(const PointMotion3D& pm, const EquationOfState& eos,
		double chi = 1.25, double eta = 0.02, bool cold = false,double min_dw=0,double dt_speed=0.01,
		const vector<std::string>& no_move=vector<std::string>(), double max_velocity=1e100);

	void operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
		double time, vector<Vector3D> &res) const override;

	void ApplyFix(Tessellation3D const& tess, vector<ComputationalCell3D> const& cells, double time,
		double dt, vector<Vector3D> &velocities)const override;

	void ApplyFixIndividual(Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cells,
		vector<ComputationalCell3D> const& all_cells, double time, double dt,
		vector<Vector3D>& velocities,
		vector<Vector3D>& all_velocities) const override;

	/*! \brief ApplyFix variant using per-cell time steps for individual-time-step
	  centroid-rounding kick capping (|dw| * dt_i <= 0.75 * d) before SlowDown and
	  box-boundary overshoot protection over dt_i.
	*/
	void ApplyFixWithCellTimeSteps(Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cells, double time, double dt,
		vector<double> const& cell_dts, vector<Vector3D>& velocities) const;

	/*! \brief ApplyFixIndividual variant using per-cell time steps for
	  individual-time-step centroid-rounding kick capping before SlowDown and
	  box-boundary overshoot protection over dt_i.
	*/
	void ApplyFixIndividualWithCellTimeSteps(Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cells,
		vector<ComputationalCell3D> const& all_cells, double time, double dt,
		vector<double> const& cell_dts,
		vector<Vector3D>& velocities,
		vector<Vector3D>& all_velocities) const;

    /*! \brief The active targets (mesh-local indices, ascending) of the next individual event's ApplyFix or
      ApplyFixIndividual call; nullptr (the default) fixes every target.  With a list, the RoundCells kick, SlowDown
      and overshoot passes run only where they can reach an active target's velocity on this rank or, through the
      velocity sync, on a peer.  Set on every rank or on none.
    */
    void SetIndividualActiveTargets(std::vector<size_t> const* ActiveTargets) const {ActiveTargets_ = ActiveTargets;}

	/*! \brief Extra speed scale per cell for boundaries the tessellation does not represent with a ghost,
	e.g. the axis of a wedge, where the walls meet along a line. It gets the cell, its gas velocity
	and its mesh-point velocity before the correction; the correction speed is the maximum of it and the other scales.
	\param boundary_speed The function (empty: none)
	*/
	void SetBoundarySpeed(std::function<double(Tessellation3D const&, size_t, Vector3D const&, Vector3D const&)> boundary_speed)
	{
		boundary_speed_ = std::move(boundary_speed);
	}

	/*! \brief Switch between bulk-velocity rounding (false, default, matching pre-merge RICH) and
	Galilean-invariant relative neighbor/box-wall rounding (true, for star-disk / wedge drivers).
	\param enabled True to use relative-velocity speed scaling; false for bulk-velocity scaling
	*/
	void SetRelativeVelocitySpeed(bool enabled)
	{
		relative_velocity_speed_ = enabled;
	}

	bool GetRelativeVelocitySpeed(void) const
	{
		return relative_velocity_speed_;
	}

	bool MovedPoints(void) const override
	{
		return pm_.MovedPoints();
	}
private:
	void ApplyFixImpl(Tessellation3D const& tess,
		vector<ComputationalCell3D> const& cells,
		vector<ComputationalCell3D> const* all_cells, double time, double dt,
		vector<Vector3D>& velocities,
		vector<Vector3D>* all_velocities,
		vector<double> const* cell_dts = nullptr) const;

	double LookupSoundSpeed(size_t CellIndex, vector<ComputationalCell3D> const& cells) const;

	// neigh: a buffer for the cell's neighbors (one per thread)
	void calc_dw(Vector3D &velocty, size_t i, const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
		const vector<Vector3D> & velocities, vector<char> const& nomove, vector<size_t> &neigh,
		double cap_dt = 0.0) const;

	void calc_dw(Vector3D &velocty, size_t i, const Tessellation3D& tess, double dt, vector<ComputationalCell3D> const& cells,
		vector<Vector3D> const& velocities, vector<char> const& nomove, vector<size_t> &neigh,
		bool cap_dw_by_dt = false)const;

    // True when no rank configures a no-move sticker.  Agreed in one reduction on its first call, which must be
    // collective; the sticker configuration is fixed at setup.
    bool NoMoveStickerOnNoRank(size_t LocalStickerCount) const;

	const PointMotion3D& pm_;
	const EquationOfState& eos_;
	const double chi_;
	const double eta_;
	const bool cold_;
	const double min_dw_;
	const double dt_speed_;
	const vector<std::string> no_move_;
	const double max_velocity_;
	mutable vector<Vector3D> base_velocities_buf_;
    // NoMoveStickerOnNoRank: -1 not agreed yet, 0 some rank has a no-move sticker, 1 no rank has one; and this
    // rank's sticker count when it was agreed.
    mutable int NoStickerAgreed_ = -1;
    mutable size_t AgreedLocalStickerCount_ = 0;
    mutable std::vector<size_t> const* ActiveTargets_ = nullptr;
    mutable vector<double> CachedCs_;
    mutable vector<std::uint32_t> CachedCsStamp_;
    mutable std::uint32_t CachedCsGeneration_ = 0;
	std::function<double(Tessellation3D const&, size_t, Vector3D const&, Vector3D const&)> boundary_speed_;
	bool relative_velocity_speed_ = false;
	// The velocities before a SlowDown pass, which each cell's correction reads its neighbors' from
	mutable vector<Vector3D> slowdown_velocities_;

	//! \brief Slows down the points that come too close to a neighbor (Jacobi: every cell reads pre-pass velocities)
	void SlowDownAll(Tessellation3D const& tess, vector<Vector3D> &velocities, vector<char> const& nomove,
		vector<size_t> const* targets = nullptr) const;
};

#endif // ROUND_CELLS3D_HPP
