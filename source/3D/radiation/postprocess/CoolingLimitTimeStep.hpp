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
    double globalMaxDt = 0.0;
    double globalCourantDt = 0.0;
    size_t minDtCellID = 0;
    double minDtCellRadius = 0.0;
    double minDtCellDensity = 0.0;
    double minDtCellTemperature = 0.0;
};

// Resolves CoolingLimitTimeMode::Auto safely across MPI ranks (including
// empty ranks with nOwned == 0 and mpiSize != fileRanks).
// Collective across MPI ranks.
CoolingLimitTimeMode ResolveCoolingLimitTimeMode(
    CoolingLimitTimeMode requested,
    std::vector<ComputationalCell3D> const& cells,
    size_t nOwned,
    bool legacyRestartGlobalCourant = false);

// Dimensionally exact, NaN-free CGS flux-limited radiation acceleration:
//   a_rad = -(tilde_lambda / (3 * rho)) * grad(E_r)   [cm/s^2]
// where tilde_lambda = CG::CalcSingleFluxLimiter(gradEr, D, Er_vol) in (0, 1].
// Returns (0, 0, 0) whenever Er_vol <= 0, density <= 0, D <= 0, or any input
// is non-finite (smoothly approaches 0 with zero Inf/Inf = NaN as D -> inf).
Vector3D ComputeFluxLimitedRadiationAcceleration(
    Vector3D const& gradEr,
    double D,
    double Er_vol,
    double density);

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
    std::vector<Vector3D> const& gradEr,
    bool legacyRestartGlobalCourant = false);

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TDE_COOLING_LIMIT_TIME_STEP_HPP
