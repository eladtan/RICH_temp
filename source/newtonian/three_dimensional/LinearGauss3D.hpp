/*! \file LinearGauss3D.hpp
\brief Linear interpolation that guarantees compliance with the equation of state and calcualtes the GG gradient from the CM of the cell
\author Elad Steinberg
*/

#ifndef LINEAR_GAUSS3D_HPP
#define LINEAR_GAUSS3D_HPP 1

#include "../common/equation_of_state.hpp"
#include "SpatialReconstruction3D.hpp"
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include "../../misc/universal_error.hpp"
#include "Ghost3D.hpp"

// The flat arrays the slopes and face values are computed in (LinearGauss3D.cpp)
struct LinearGaussArrays;

//! \brief Linear gauss interpolation
class LinearGauss3D : public SpatialReconstruction3D
{
public:

	/*! \brief Class constructor
	\param eos Equation of state
	\param slf Slope limiter flag
	\param delta_v The GradV*L/Cs ratio needed for slope limiter
	\param theta The theta from tess in slope limiter.
	\param delta_P The pressure ratio for shock detection
	\param ghost The ghost point generator
	\param SR Flag for SR
	\param calc_tracers Names of tracers for which to calc the slope for
	\param skip_key The sticker name to skip cells for taking them into account for the slope limit
	\param tsn The names of the stickers and tracers
	\param pressure_calc Determine whether the pressure should be recalculated
	\param apply_principal_limit Enable principal-frame velocity limiting
	*/
	LinearGauss3D(EquationOfState const& eos, Ghost3D const& ghost,bool slf = true,double delta_v = 0.2,
		double theta = 0.5,double delta_P = 0.7,bool SR=false,const vector<string>& calc_tracers = vector<string>(),
		const string& skip_key = string(),bool pressure_calc=true, bool apply_principal_limit=false);


	/*! \brief The flat arrays of the last call, or null before the first (the flux kernels read the face values)
	\return The arrays
	*/
	LinearGaussArrays *GetArrays(void) const { return arrays_.get(); }

	void operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells, double time,
		vector<pair<ComputationalCell3D, ComputationalCell3D> > &res) const override;

	void InterpolateIndividual(
		const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells,
		double time,
		const vector<unsigned char>& active_mask,
		vector<pair<ComputationalCell3D, ComputationalCell3D> >& res) const override;

	/*! \brief Interpolates a cell
	\param cell The primitives of the cell
	\param cell_index The index of the cell
	\param cm The cell's center of mass
	\param target The location of the interpolation
	\param res The interpolated value
	\param tsn The names of the stickers and tracers
	\param eos The equation of state
	*/
	void Interp(ComputationalCell3D &res,ComputationalCell3D const& cell, size_t cell_index, Vector3D const& cm, Vector3D const& target,
		EquationOfState const& eos)const;

	/*!
	\brief Returns the gradients
	\return The gradients
	*/
	vector<Slope3D>& GetSlopes(void) override;

	const vector<Slope3D>* GetSlopesForTimePrediction(void) const override
	{return &rslopes_;}

	/*!
	\brief Returns the unsloped limtied gradients
	\return The gradients
	*/
	vector<Slope3D>& GetSlopesUnlimited(void)const;

	void BuildSlopes(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, double time) override;

	/*! \brief Faces for which the predicate returns true are limited by the Barth-Jespersen bound alone (no blend with
	    the shock limiter), so values reconstructed there stay inside the neighbor range even in shocked cells.
	    Empty by default. Wedge runs use it for the wall faces, whose mirror neighbor equals the cell and would
	    otherwise switch every shocked cell to first order.
	*/
	void SetLimiterFaceSkip(std::function<bool(Tessellation3D const&, size_t)> skip)
	{
		limiter_face_skip_ = std::move(skip);
		++limiter_skip_generation_;
	}

	bool HasLimiterFaceSkip(void) const
	{
		return static_cast<bool>(limiter_face_skip_);
	}

	Ghost3D const& GetGhost(void) const
	{
		return ghost_;
	}

	/*! \brief Compute per-cell dissipation without materializing face pairs.
	    Precondition: BuildSlopes(tess, cells, time) must have been called
	    for the same tessellation/cells/time before this method.
	    Reuses new_cells_ and rslopes_ prepared by that call.
	*/
	std::vector<double> CalcDissipationStreamingFromPreparedSlopes(
		const Tessellation3D& tess,
		const std::vector<ComputationalCell3D>& cells,
		double time,
		class Hllc3D const& rs,
		const EquationOfState& eos) const;

private:
	void InterpolateImpl(
		const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells,
		double time,
		const vector<unsigned char>* active_mask,
		vector<pair<ComputationalCell3D, ComputationalCell3D> >& res) const;

	EquationOfState const& eos_;
	Ghost3D const& ghost_;
	mutable vector<Slope3D> rslopes_;
	mutable vector<Slope3D> naive_rslopes_;
	mutable vector<ComputationalCell3D> new_cells_;
	const bool slf_;
	const double shockratio_;
	const double diffusecoeff_;
	const double pressure_ratio_;
	const bool SR_;
	const vector<string> calc_tracers_;
	const string skip_key_;
	mutable vector<size_t> to_skip_;
	const bool pressure_calc_;
	const bool apply_principal_limit_;
	std::function<bool(Tessellation3D const&, size_t)> limiter_face_skip_;
	std::uint64_t limiter_skip_generation_ = 0;
	mutable std::shared_ptr<LinearGaussArrays> arrays_;

	LinearGauss3D(const LinearGauss3D& origin);

	LinearGauss3D& operator=(const LinearGauss3D& origin);
};

#endif //LINEAR_GAUSS3D_HPP
