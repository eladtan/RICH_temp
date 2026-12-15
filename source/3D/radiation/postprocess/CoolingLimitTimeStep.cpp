#include "CoolingLimitTimeStep.hpp"

namespace imc_postprocess_tde {

StartupDtResult ComputeStartupPerCellDt(
    Config const& cfg,
    Tessellation3D const& /*tess*/,
    std::vector<ComputationalCell3D>& /*cells*/,
    EquationOfState const& /*eos*/,
    int /*rank*/,
    std::vector<double> const& /*Er_vol*/,
    std::vector<double> const& /*D_cell*/,
    std::vector<Vector3D> const& /*gradEr*/)
{
    StartupDtResult result;
    result.resolvedMode = cfg.volumeEmissionCoolingLimitTimeMode;
    return result;
}

} // namespace imc_postprocess_tde
