/*! \file ConditionActionFlux1.hpp
  \brief First order flux calculator based on a series of conditions and actions
  \author Elad Steinberg
 */

#ifndef CONDITION_ACTION_FLUX1_HPP
#define CONDITION_ACTION_FLUX1_HPP 1


#include "flux_calculator_3d.hpp"
#include "../common/riemann_solver.hpp"
#include "../../misc/utils.hpp"
#include "SpatialReconstruction3D.hpp"
#include "../common/LagrangianHLLC3D.hpp"
#include <memory>

// The flat arrays of the flux kernel (ConditionActionFlux1.cpp)
struct ConditionActionFluxArrays;

//using namespace std;

//! \brief First order flux calculator based on a series of conditions and actions
class ConditionActionFlux1 : public FluxCalculator3D
{
public:

	//! \brief Determines the kind of interface
	class Condition3D
	{
	public:

		/*! \brief Checks if an interface satisfies a condition
		\param face_index The index of the face to check
		\param tess Tessellation
		\param cells Computational cells
		\param tracerstickernames The names of the tracers and stickers
		\return A pair of booleans. The first is whether the face satisfies a condition, and the second is an auxiliary variable.
		*/
		virtual pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
			const vector<ComputationalCell3D>& cells) const = 0;

		//! \brief Whether several threads may call the condition at once (it keeps no state between calls)
		virtual bool ThreadSafe(void) const { return false; }

		virtual ~Condition3D(void);
	};

	//! \brief Action taken to calculate flux
	class Action3D
	{
	public:

		/*! \brief Calculates flux
		\param face_index The index of the face
		\param tess Tessellation
		\param cells Computational cells
		\param eos Equation of state
		\param aux Auxiliary variable for assymetric problems (true means the relevant cell is on the left side, false mean right)
		\param face_velocity Velocity of the face
		\param res The flux
		\param time The time
		\param tracerstickernames The names of the tracers and stickers
		\param face_values The values of the primitives at the face
		*/
		virtual void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
			const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D &res,
			double time, std::pair<ComputationalCell3D,ComputationalCell3D>
			const& face_values) const = 0;

		//! \brief Whether several threads may call the action at once, each for its own face
		virtual bool ThreadSafe(void) const { return false; }

		virtual ~Action3D(void);

	  /*! \brief Resets data before the faces' fluxes are computed (from one thread, before the faces' calls)
	  \param faces The number of faces
	   */
		virtual void Reset(size_t /*faces*/) const {}
	};

	/*!
	\brief Class constructor
	 \param sequence Series of condition and action action pairs. Both have to be dynamically allocated pointers, and will be explicitly destructed upon descruction of the class
	 \param interp The interpolation class
	*/
	explicit ConditionActionFlux1(const vector<pair<const Condition3D*, const Action3D*> >& sequence,
		SpatialReconstruction3D const& interp);

	//! \brief Class destructor
	~ConditionActionFlux1(void) override;

	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > operator()(vector<Conserved3D> &fluxes, const Tessellation3D& tess, const vector<Vector3D>& edge_velocities,
		const vector<ComputationalCell3D>& cells, const vector<Conserved3D>& extensives, const EquationOfState& eos,
		const double time, const double dt) const override
;

	void Calculate(vector<Conserved3D> &fluxes, const Tessellation3D& tess, const vector<Vector3D>& edge_velocities,
		const vector<ComputationalCell3D>& cells, const vector<Conserved3D>& extensives, const EquationOfState& eos,
		const double time, const double dt,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values) const override;

	void CalculateIndividual(vector<Conserved3D>& fluxes,
		const Tessellation3D& tess,
		const vector<Vector3D>& edge_velocities,
		const vector<ComputationalCell3D>& cells,
		const vector<Conserved3D>& extensives,
		const EquationOfState& eos,
		const IndividualStepContext& context,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& face_values) const override;

	bool SupportsIndividualTimeSteps(void) const override
	{return interp_.GetSlopesForTimePrediction() != nullptr;}

private:
	const vector<pair<const Condition3D*, const Action3D*> > sequence_;
	SpatialReconstruction3D const& interp_;
	mutable std::shared_ptr<ConditionActionFluxArrays> arrays_;

	/* Computes the faces' fluxes in the kernel where it can: the reconstruction is LinearGauss3D and the face's
	   action is RegularFlux3D or RigidWallFlux3D with Hllc3D. Returns the arrays, or null if no face qualifies. */
	const ConditionActionFluxArrays *KernelFluxes(const Tessellation3D& tess, const vector<Vector3D>& face_velocities,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos) const;
	// Whether every condition may run on several threads at once
	bool ConditionsThreadSafe(void) const;
	// Whether every condition and action, and the equation of state, may run on several threads at once
	bool ActionsThreadSafe(const EquationOfState& eos) const;
};

//! \brief Calculates flux between two regular bulk cells
class RegularFlux3D : public ConditionActionFlux1::Action3D
{
public:

	/*! \brief Class constructor
	\param rs Riemann solver
	*/
	explicit RegularFlux3D(const RiemannSolver3D& rs);

	//! \brief The Riemann solver
	const RiemannSolver3D &GetRiemannSolver(void) const { return rs_; }

	void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D &res,
		double time,std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values)const override;

	bool ThreadSafe(void) const override { return rs_.ThreadSafe(); }

private:

	const RiemannSolver3D& rs_;
};

//! \brief Calculates flux assuming rigid wall boundary conditions
class RigidWallFlux3D : public ConditionActionFlux1::Action3D
{
public:

	/*! \brief Class constructor
	\param rs Riemann solver
	*/
	explicit RigidWallFlux3D(const RiemannSolver3D& rs);

	//! \brief The Riemann solver
	const RiemannSolver3D &GetRiemannSolver(void) const { return rs_; }

	void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D &res,
		double time,std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values) const override;

	bool ThreadSafe(void) const override { return rs_.ThreadSafe(); }

private:
	const RiemannSolver3D& rs_;
};
//! \brief Calculates zero flux
class ZeroFlux3D : public ConditionActionFlux1::Action3D
{
public:

	/*! \brief Class constructor
	*/
	explicit ZeroFlux3D() { ; }

	void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D& res,
		double time, std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values) const override;

	bool ThreadSafe(void) const override { return true; }

};

//! \brief Estimate flux assuming free flow boundary conditions
class FreeFlowFlux3D : public ConditionActionFlux1::Action3D
{
public:

	/*! \brief Class constructor
	\param rs Riemann solver
	*/
	explicit FreeFlowFlux3D(const RiemannSolver3D& rs);

	void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D &res,
		double time,std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values) const override;

	bool ThreadSafe(void) const override { return rs_.ThreadSafe(); }

private:
	const RiemannSolver3D& rs_;
};

//! \brief A flux scheme that minimises mass transfer between cells
class LagrangianFlux3D : public ConditionActionFlux1::Action3D
{
public:

	//! \brief Condition on when to apply mass transfer fix
	class LagrangianCriteria3D
	{
	public:
		/*! \brief Criteria for calculating mass flux or not
		\param index The index of the face
		\param tess Tessellation
		\param cells Computational cells
		\param eos Equation of state
		\param aux Auxiliary variable for assymetric problems (true means the relevant cell is on the left side, false mean right)
		\param edge_values The interpolated values at the edge
		\param edge_velocity Velocity of the edges
		\param time The time
		\param tracerstickernames The names of the tracers and stickers
		\return True if there is no mass flux false otherwise
		*/
		virtual bool operator()(const size_t index,const Tessellation3D& tess,const Vector3D& edge_velocity,
			const vector<ComputationalCell3D>& cells,const EquationOfState& eos,const bool aux,	
			const pair<ComputationalCell3D, ComputationalCell3D> & edge_values,	double time) const = 0;

		//! \brief Whether several threads may call the criteria at once
		virtual bool ThreadSafe(void) const { return false; }

		virtual ~LagrangianCriteria3D();
	};

	/*! \brief Class constructor
	\param rs Riemann solver with no mass flux
	\param rs2 Riemann solver with mass flux
	\param criteria The criteria for calculating mass flux
	*/
	LagrangianFlux3D(const LagrangianHLLC3D& rs, const LagrangianHLLC3D& rs2, LagrangianCriteria3D const& criteria);

	void operator()(size_t face_index, const Tessellation3D& tess, const Vector3D& face_velocity,
		const vector<ComputationalCell3D>& cells, const EquationOfState& eos, const bool aux, Conserved3D &res,
		double time, std::pair<ComputationalCell3D, ComputationalCell3D>
		const& face_values) const override;

	/*! \brief Sizes the per-face data for the faces and clears it
	\param faces The number of faces
	*/
	void Reset(size_t faces) const override;

	bool ThreadSafe(void) const override
	{
		return rs_.ThreadSafe() and rs2_.ThreadSafe() and criteria_.ThreadSafe();
	}

	// Each face's call writes only the face's own elements, so faces can be computed concurrently
	//! \brief Velocity of the interfaces
	mutable vector<double> ws_;
	//! \brief Velocity of the edges
	mutable vector<double> edge_vel_;
	//! \brief Was this edge calculated Lagrangialy (char, not bool: a bit vector's elements share bytes)
	mutable vector<char> Lag_calc_;
private:
	const LagrangianHLLC3D& rs_, rs2_;
	LagrangianCriteria3D const& criteria_;
};

//! \brief Checks if a certain face is a boundary face
class IsBoundaryFace3D : public ConditionActionFlux1::Condition3D
{
public:

	IsBoundaryFace3D(void);

	pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells)const override;

	bool ThreadSafe(void) const override { return true; }
};

//! \brief Check if an interface is inside the domain
class IsBulkFace3D : public ConditionActionFlux1::Condition3D
{
public:

	IsBulkFace3D(void);

	pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells)const override;

	bool ThreadSafe(void) const override { return true; }
};

//! \brief Determines if the interface is between a regular and a special cell
class RegularSpecialEdge3D : public ConditionActionFlux1::Condition3D
{
public:

	/*! \brief Class constructor
	\param sticker_name Sticker name
	*/
	explicit RegularSpecialEdge3D(const string& sticker_name);

	pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells) const override;

	bool ThreadSafe(void) const override { return true; }

private:
	const string sticker_name_;
};

//! \brief Determines if the interface is between two special cells
class BothSpecialEdge3D : public ConditionActionFlux1::Condition3D
{
public:

	/*! \brief Class constructor
	\param sticker_name Sticker name
	*/
	explicit BothSpecialEdge3D(const string& sticker_name);

	pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells) const override;

	bool ThreadSafe(void) const override { return true; }

private:
	const string sticker_name_;
};

//! \brief Determines if the interface is between two special cells
class TwoSpecialEdge3D : public ConditionActionFlux1::Condition3D
{
public:

	/*! \brief Class constructor
	\param sticker_name1 First sticker name
	\param sticker_name2 Second sticker name
	*/
	explicit TwoSpecialEdge3D(const string& sticker_name1, const string& sticker_name2);

	pair<bool, bool> operator()(size_t face_index, const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells) const override;

	bool ThreadSafe(void) const override { return true; }

private:
	const string sticker_name1_;
	const string sticker_name2_;
};


#endif //CONDITION_ACTION_FLUX1_HPP
