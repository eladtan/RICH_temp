/*! \file CourantFriedrichsLewy.hpp
  \brief Calculates the time step according to the CFL criterion
  \author Almog Yalinewich
 */

#ifndef COURANT_FRIEDRICHS_LEWY_HPP
#define COURANT_FRIEDRICHS_LEWY_HPP 1

#include "time_step_function3D.hpp"
#include "SourceTerm3D.hpp"

 //! \brief Calculates the time step according to the CFL criterion
class CourantFriedrichsLewy : public TimeStepFunction3D
{
public:

	/*! \brief Class constructor
	  \param cfl CFL number
	  \param source The source term for the simulation
	  \param SourceCFL CFL number for the source term
	  \param no_calc Name of stickers of cells not to take into account for dt calculation
	 */
	explicit CourantFriedrichsLewy(double cfl, double SourceCFL, SourceTerm3D const& source,
		std::vector<std::string> no_calc = std::vector<std::string> (),	bool debug = false);

	double operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells, const EquationOfState& eos,
		const vector<Vector3D>& face_velocities, const double time);

	void SetTimeStep(double dt) override;

	double GetTimeStep(void) const override;

	double SuggestTimeStep(void) const override;

	void SuggestIndividualTimeSteps(const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells,
		const EquationOfState& eos,
		const vector<Vector3D>& face_velocities,
		double time,
		const IndividualStepContext& context,
		vector<double>& time_step_limits) const override;

	void SetPointVelocities(const vector<Vector3D>* pv) { point_velocities_ = pv; }

	/*! \brief Per-cell CFL timestep limits on the current mesh
	  The wave-speed rule of the individual limiter evaluated for every owned
	  cell and capped by the source term's global limit, without touching the
	  stored step or communicating.  Lets a caller judge how much individual
	  timesteps could gain from the current distribution.
	  \param tess Tessellation
	  \param cells Primitives (owned cells first)
	  \param eos Equation of state
	  \param face_velocities Face velocities of this mesh
	  \param limits Output, one entry per owned cell
	  \param include_source_limit Cap every cell by the source term's global
	  limit (the global step's rule); false gives the wave-speed limit alone
	*/
	void CellTimeSteps(const Tessellation3D& tess,
		const vector<ComputationalCell3D>& cells,
		const EquationOfState& eos,
		const vector<Vector3D>& face_velocities,
		vector<double>& limits,
		bool include_source_limit = true) const;

	//! CFL number applied to hydro wave-speed limits.
	double GetCFL(void) const {return cfl_;}

	//! Factor applied to source-term limits (individual and global rules).
	double GetSourceCFL(void) const {return sourcecfl_;}

	//! Source term queried by this timestep function.
	SourceTerm3D const& GetSource(void) const {return source_;}

private:
	const double cfl_, sourcecfl_;
	SourceTerm3D const& source_;
	std::vector<std::string> const no_calc_;
	const bool debug_;
	bool first_try_;
	double dt_;
	double dt_first_;
	double dt_suggest_;
	double last_time_;
	const vector<Vector3D>* point_velocities_ = nullptr;
};

#endif // COURANT_FRIEDRICHS_LEWY_HPP
