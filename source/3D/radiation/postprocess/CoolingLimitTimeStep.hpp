#ifndef IMC_POSTPROCESS_TDE_COOLING_LIMIT_TIME_STEP_HPP
#define IMC_POSTPROCESS_TDE_COOLING_LIMIT_TIME_STEP_HPP

#include <cstddef>
#include <vector>

#include "PostProcessConfig.hpp"
#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/tessellation/Tessellation3D.hpp"
#include "source/newtonian/common/equation_of_state.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"

namespace imc_postprocess_tde {

struct StartupDtResult
{
    CoolingLimitTimeMode resolvedMode = CoolingLimitTimeMode::GlobalCourant;
    double globalMinDt = 0.0;
    size_t minDtCellID = 0;
    double minDtCellRadius = 0.0;
    double minDtCellDensity = 0.0;
    double minDtCellTemperature = 0.0;
};

// One-shot startup computation of per-cell hydro time steps stored directly
// into cells[i].dt before releasing temporary startup FLD arrays (Component 2).
// Collective across MPI ranks.
StartupDtResult ComputeStartupPerCellDt(
    Config const& cfg,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D>& cells,
    EquationOfState const& eos,
    int rank,
    std::vector<double> const& Er_vol,
    std::vector<double> const& D_cell,
    std::vector<Vector3D> const& gradEr);

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TDE_COOLING_LIMIT_TIME_STEP_HPP
