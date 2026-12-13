/*! \file flux_calculator_3d.hpp
  \brief Abstract class for flux calculator
  \author Almog Yalinewich
 */

#ifndef FLUX_CALCULATOR_HPP
#define FLUX_CALCULATOR_HPP 1

#include "conserved_3d.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "computational_cell.hpp"
#include "../common/equation_of_state.hpp"
#include "RiemannSolver3D.hpp"
#include "newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"

class LagrangianHLLC3D;

//! \brief Abstract class for flux calculator
class FluxCalculator3D
{
public:

  /*! \brief Calculates the fluxes
  \param extensives The extensive variables
    \param tess Tessellation
    \param cells Computational cells
    \param eos Equation of state
    \param edge_velocities Velocities of the edges
    \param fluxes THe fluxes given as output
    \param dt The timestep
    \param time The time
    \return List of riemann problem conditions
   */
	virtual std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > operator()(vector<Conserved3D>& fluxes, const Tessellation3D& tess, const vector<Vector3D>& edge_velocities,
	  const vector<ComputationalCell3D>& cells,const vector<Conserved3D>& extensives,const EquationOfState& eos,
	  const double time, const double dt) const = 0;

	virtual void Calculate(vector<Conserved3D>& fluxes, const Tessellation3D& tess, const vector<Vector3D>& edge_velocities,
	  const vector<ComputationalCell3D>& cells,const vector<Conserved3D>& extensives,const EquationOfState& eos,
	  const double time, const double dt, std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values) const
	{
	  face_values = (*this)(fluxes, tess, edge_velocities, cells, extensives, eos, time, dt);
	}

	virtual void CalculateIndividual(vector<Conserved3D>& fluxes,
	  const Tessellation3D& tess,
	  const vector<Vector3D>& edge_velocities,
	  const vector<ComputationalCell3D>& cells,
	  const vector<Conserved3D>& extensives,
	  const EquationOfState& eos,
	  const IndividualStepContext& context,
	  std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& face_values) const;

	virtual bool SupportsIndividualTimeSteps(void) const { return false; }

  //! \brief Class destructor
  virtual ~FluxCalculator3D(void);
};

/*! \brief Fills a flux's radiation energies, tracers and energy groups from the upwind side (by the sign of its mass flux)
\param left The left side
\param right The right side
\param res The flux
*/
void AddTracers3D(ComputationalCell3D const& left, ComputationalCell3D const& right, Conserved3D &res);

/*! \brief Rotate, solve riemann problem and rotate back
  \param normal Normal direction
  \param left Cell on one side
  \param right Cell on the other side
  \param face_velocity Face velocity
  \param rs Riemann solver
  \param res Result
  \param eos Equation of state
  \param tsn Tracers and stickers names
 */
void RotateSolveBack3D(Vector3D const& normal, ComputationalCell3D const& left, ComputationalCell3D const& right,
	Vector3D const& face_velocity,RiemannSolver3D const& rs, Conserved3D &res,EquationOfState const& eos);

/*! \brief As RotateSolveBack3D, with a LagrangianHLLC3D, also giving the speed of its contact wave
  \param contactSpeed The speed of the contact wave
 */
void RotateSolveBack3D(Vector3D const& normal, ComputationalCell3D const& left, ComputationalCell3D const& right,
	Vector3D const& face_velocity, LagrangianHLLC3D const& rs, Conserved3D &res, EquationOfState const& eos,
	double &contactSpeed);

#endif // FLUX_CALCULATOR_HPP
