#ifndef IMC_POSTPROCESS_TEMPERATURE_RELAXATION_HPP
#define IMC_POSTPROCESS_TEMPERATURE_RELAXATION_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "PostProcessConfig.hpp"
#include "PostProcessRuntime.hpp"

namespace imc_postprocess_tde {

// Dimensionless LTE eligibility check: outside cells with
// max(T_gas / T_rad, T_rad / T_gas) <= maxLteRatio are part of the thermally
// coupled envelope and eligible for radiative-equilibrium relaxation. Setting
// maxLteRatio = +inf relaxes every outside cell.
bool IsCellLteEligible(double gasTemperature, double radiationTemperature, double maxLteRatio);

// Lucy (1999) fixed-point radiative-equilibrium temperature for one cell:
//   T_eq = [ sum_g sigma_{a,g}(T) E_g / (a * sum_g sigma_{a,g}(T) b_g(T)) ]^(1/4).
// Evaluating both numerator and denominator at the current temperature makes
// common ionization jumps cancel while converging to the exact Fleck=1
// volume-emission / absorption balance a T^4 kappa_P^MG(T) = sum_g sigma_{a,g}(T) E_g.
// Falls back to (totalEnergyDensity / a)^(1/4) when group opacities vanish.
double ComputeLucyEquilibriumTemperature(
    double currentTemperature,
    std::vector<double> const& sigmaAbsByGroup,
    std::vector<double> const& planckFractionsByGroup,
    std::vector<double> const& groupEnergyDensity,
    double totalEnergyDensity);

// Smooth confidence-weighted log-space temperature update:
//   lambda = baseDamping * crossings / (crossings + minCrossings)
//   T_next = clamp(T_current^(1 - lambda) * T_eq^lambda, T_current / maxStepFactor, T_current * maxStepFactor).
double ApplyConfidenceDampedTemperatureStep(
    double currentTemperature,
    double equilibriumTemperature,
    double crossings,
    double baseDamping,
    double minCrossings,
    double maxStepFactor,
    double minTemperature = 100.0,
    double maxTemperature = 1.0e11);

// Automatic target packet count per relaxation iteration when
// temperature-relaxation.packets-per-iteration == 0:
//   max(25 * cerFaceCells, ceil(300 * outsideCells^(2/3))).
// Scales with the envelope shell area (outsideCells^(2/3)) so crossings per
// envelope cell remain constant across mesh sizes, with a per-CER-cell floor
// so every boundary cell emits multiple packets.
size_t ComputeAutoTemperatureRelaxationPackets(
    uint64_t outsideCells,
    size_t cerFaceCells);

// Phase B: runs cfg.temperatureRelaxationIterations stratified per-cell
// Fleck=0 Lucy iterations on kLteEligible outside cells (keeping !kLteEligible
// shock cells at Fleck=1 with their Stage-1 cooling-limit caps and frozen
// alpha_i(T_snap)), updating rank-local localCellState (cumulativeLambda,
// effectiveElectronT, kPhaseBUpdated) and localComptonEg.
// Collective across MPI ranks. No-op when cfg.temperatureRelaxationIterations == 0.
void ApplyTemperatureRelaxation(
    Config const& cfg,
    PostprocessRuntime& runtime);

// O(N_owned) rank-local restore of original snapshot (temperature, Erad) from
// runtime.localCellState and reset of fluxSourceLuminosityScale to 1.0.
// Collective across MPI ranks. Safe to call when relaxation was not applied or
// was already restored.
void RestoreSnapshotAfterTemperatureRelaxation(
    PostprocessRuntime& runtime);

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TEMPERATURE_RELAXATION_HPP
