#include "LagrangianHydroStep.hpp"

LagrangianHydroStep::LagrangianHydroStep(HDSim3D &sim, const ComputationalCell3D* left_external,
                                         const ComputationalCell3D* right_external)
    : HydroStep(sim, TIMEADVANCE_1D_LAGRANGIAN), left_external_(left_external), right_external_(right_external)
{}

void LagrangianHydroStep::step(double /*dt*/)
{
    this->sim.timeAdvanceLagrangian1D(left_external_, right_external_);
}
