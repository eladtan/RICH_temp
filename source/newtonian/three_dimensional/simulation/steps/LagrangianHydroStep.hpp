#ifndef LAGRANGIAN_HYDRO_STEP_HPP
#define LAGRANGIAN_HYDRO_STEP_HPP

#include "HydroStep.hpp"

//! \brief A hydro step of the second order time advance with Lagrangian x-boundaries (timeAdvanceLagrangian1D)
class LagrangianHydroStep : public HydroStep
{
public:
    /*! \brief Class constructor
      \param sim The simulation
      \param left_external Exterior state at the left x-boundary (nullptr = vacuum)
      \param right_external Exterior state at the right x-boundary (nullptr = vacuum)
     */
    LagrangianHydroStep(HDSim3D &sim, const ComputationalCell3D* left_external = nullptr,
                        const ComputationalCell3D* right_external = nullptr);

    void step(double dt) override;

private:
    const ComputationalCell3D* left_external_;
    const ComputationalCell3D* right_external_;
};

#endif // LAGRANGIAN_HYDRO_STEP_HPP
