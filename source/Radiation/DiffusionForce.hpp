#ifndef DIFFUSION_FORCE_HPP
#define DIFFUSION_FORCE_HPP 1
#include "../newtonian/three_dimensional/SourceTerm3D.hpp"
#include "Diffusion.hpp"

class DiffusionForce : public SourceTerm3D
{
public:

    DiffusionForce(Diffusion const& diffusion, EquationOfState const& eos, bool const momentum_limit = true): diffusion_(diffusion),
      next_dt_(1e-6 * std::numeric_limits<double>::max()), eos_(eos), momentum_limit_(momentum_limit){}

	    void operator()(const Tessellation3D& tess,const vector<ComputationalCell3D>& cells,
	      const vector<Conserved3D>& fluxes,const vector<Vector3D>& point_velocities, const double t, double dt,
	      vector<Conserved3D> &extensives) const;

	    double SuggestInverseTimeStep(void) const;

	    bool SupportsIndividualTimeSteps(void) const override { return true; }
	    bool SupportsPartialMesh(void) const override { return true; }

	    void ApplyIndividual(const Tessellation3D& tess,
	      const vector<ComputationalCell3D>& cells,
	      const vector<Conserved3D>& fluxes,
	      const vector<Vector3D>& point_velocities,
	      double time,
	      const IndividualStepContext& context,
	      IndividualSourcePhase phase,
	      vector<Conserved3D>& extensives) const override;

	    bool IndividualFirstHalfCanRunOnEventMesh(
	      const IndividualStepContext& context) const override;

	    void ApplyIndividualFirstHalfFromCache(
	      const vector<ComputationalCell3D>& cells,
	      const vector<Vector3D>& point_velocities,
	      double time,
	      const IndividualStepContext& context,
	      vector<Conserved3D>& extensives) const override;

	    void ApplyIndividualFirstHalfOnEventMesh(
	      const Tessellation3D& tess,
	      const vector<ComputationalCell3D>& cells,
	      const vector<Conserved3D>& fluxes,
	      const vector<Vector3D>& point_velocities,
	      double time,
	      const IndividualStepContext& context,
	      vector<Conserved3D>& extensives) const override;

	    void SuggestIndividualTimeSteps(const Tessellation3D& tess,
	      const vector<ComputationalCell3D>& cells,
	      const IndividualStepContext& context,
	      vector<double>& time_step_limits) const override;

	    // Evaluates the dt-independent radiation-enthalpy-advection rate limit
	    // on every owned cell of a synchronized full mesh (entry bound or
	    // rebuilt mesh after box growth), reducing into `limits` by minimum.
	    void SynchronizedIndividualLimits(const Tessellation3D& tess,
	      const vector<ComputationalCell3D>& cells,
	      const vector<Conserved3D>& extensives,
	      double time,
	      vector<double>& limits,
	      vector<Vector3D>& accelerations) const override;

	private:
	    void ApplyImpl(const Tessellation3D& tess,
	      const vector<ComputationalCell3D>& cells,
	      double dt,
	      const IndividualStepContext* context,
	      IndividualSourcePhase phase,
	      vector<Conserved3D>& extensives) const;

	    Diffusion const& diffusion_;
	    mutable double next_dt_;
	    mutable vector<double> individual_time_step_limits_;
	    EquationOfState const& eos_;
	    bool const momentum_limit_;
};

#endif
