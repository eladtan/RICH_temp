// Regression checks for Fleck=0 Lucy radiative-equilibrium temperature
// relaxation (temperature-relaxation.*) before the multigroup Fleck=1 pass:
//
// 1. Unit checks of the pure helpers:
//    - IsCellLteEligible (near-LTE bounds, decoupled hot/cold, infinite bound)
//    - ComputeLucyEquilibriumTemperature (exact recovery of Planck equilibrium
//      with non-grey group opacities, plus non-grey spectral weighting)
//    - ApplyConfidenceDampedTemperatureStep (confidence weighting, geometric
//      log-space interpolation, multiplicative cap, zero-crossing no-op)
// 2. End-to-end 3D spherical RunPostProcess on a thick core + overheated LTE
//    scattering/absorbing envelope with opacity-scaling.mode=none:
//    R0      unrelaxed (iterations=0): overheated envelope emits far more than
//            the CER luminosity under Fleck=1
//    R1      relaxed (iterations=6, cer-flux=hydro): Phase B (Fleck=0)
//            conserves flux (L_out ~ L_in, low timed_out), cools the overheated
//            envelope, brings Phase C (Fleck=1) L_MG close to L_PhaseB (far
//            below R0), and restores the original snapshot for the grey pass
//            so R1.grey matches R0.grey
//    R1_hot  same with 8 planted decoupled hot cells (T_gas >> T_rad):
//            eligibleCells excludes the 8 decoupled cells and they remain
//            untouched (adding their emission above R1)
//    R2      relaxed (iterations=6, cer-flux=fld): Phase B rescales the CER
//            uniformly so L_out matches outer L_FLD(R_obs) and Phase C tracks
//            L_FLD closely while the grey pass still restores cer_scale=1.

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "source/3D/radiation/postprocess/IMCPostProcess.hpp"
#include "source/3D/radiation/postprocess/TemperatureRelaxation.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

static_assert(ENERGY_GROUPS_NUM == 4,
              "imc_postprocess_temperature_relaxation is built with --energy_groups_num=4");

namespace
{

constexpr double kHalfBox = 1.0e14;          // cm
constexpr double kCoreRadius = 0.35 * kHalfBox;
constexpr std::array<double, 4> kGroupAbsorptionFactor = {0.2, 0.5, 1.5, 4.0};
constexpr double kAbsorptionKappa = 0.2;     // cm^2/g
constexpr double kScatteringKappa = 0.34;    // cm^2/g
constexpr double kGamma = 5.0 / 3.0;
constexpr double kMuMp = 0.6 * 1.67262192e-24;
constexpr double kCoreTemperature = 8.0e4;
constexpr double kEnvelopeBaseTemperature = 5.5e4;
constexpr double kDecoupledHotTemperature = 1.5e6;
constexpr size_t kDecoupledHotCells = 8;

double SpecificHeatF() { return CG::boltzmann_constant / ((kGamma - 1.0) * kMuMp); }

double RelDiff(double a, double b)
{
    double const scale = std::max({std::abs(a), std::abs(b), std::numeric_limits<double>::min()});
    return std::abs(a - b) / scale;
}

class SyntheticOpacity final : public OpacityCalculator
{
public:
    explicit SyntheticOpacity(bool multigroup) : multigroup_(multigroup)
    {
        double const eV = 1.602176634e-12;
        if (multigroup_) {
            energy_groups_boundary = {1e-3 * eV, 3.0 * eV, 10.0 * eV, 30.0 * eV, 1e4 * eV};
            for (size_t g = 0; g + 1 < energy_groups_boundary.size(); ++g)
                energy_groups_center.push_back(
                    std::sqrt(energy_groups_boundary[g] * energy_groups_boundary[g + 1]));
        }
    }
    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    { return CalcPlanckOpacityAtTemperature(cell, cell.temperature); }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double) const override
    { return kAbsorptionKappa * cell.density; }
    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    { return kScatteringKappa * cell.density; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double) const override
    { return kScatteringKappa * cell.density; }
    double CalcScatteringOpacity(ComputationalCell3D const& cell, double) const override
    { return kScatteringKappa * cell.density; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double, double) const override
    { return kScatteringKappa * cell.density; }
    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    { return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature); }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        double const factor = multigroup_ ? kGroupAbsorptionFactor[findGroup(energy)] : 1.0;
        return factor * kAbsorptionKappa * cell.density;
    }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    { return CG::speed_of_light / (3.0 * (kAbsorptionKappa + kScatteringKappa) * cell.density); }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        return CG::speed_of_light /
            (3.0 * (CalcAbsorptionOpacity(cell, energy) + kScatteringKappa * cell.density));
    }

private:
    bool multigroup_;
};

Snapshot3D MakeSnapshot(bool plantDecoupledHot)
{
    size_t const n = 12;
    double const spacing = 2.0 * kHalfBox / static_cast<double>(n);
    std::mt19937_64 rng(20261211);
    std::uniform_real_distribution<double> jitter(-0.2, 0.2);
    double const a = CG::radiation_constant;

    Snapshot3D snapshot;
    snapshot.ll = Vector3D(-kHalfBox, -kHalfBox, -kHalfBox);
    snapshot.ur = Vector3D(kHalfBox, kHalfBox, kHalfBox);
    snapshot.time = 1.0;
    snapshot.cycle = 1;
    size_t candidates = 0;
    size_t hotCount = 0;

    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            for (size_t k = 0; k < n; ++k) {
                Vector3D const point(
                    -kHalfBox + (static_cast<double>(i) + 0.5 + jitter(rng)) * spacing,
                    -kHalfBox + (static_cast<double>(j) + 0.5 + jitter(rng)) * spacing,
                    -kHalfBox + (static_cast<double>(k) + 0.5 + jitter(rng)) * spacing);
                double const r = abs(point);
                bool const core = r < kCoreRadius;
                ComputationalCell3D cell;
                cell.density = core ? 1.0e-11 : 1.0e-13 * std::pow(kCoreRadius / r, 2.0);
                double const tRad = core
                    ? kCoreTemperature
                    : kEnvelopeBaseTemperature * std::pow(kCoreRadius / r, 0.3);
                cell.temperature = tRad;
                if (plantDecoupledHot && r > 0.55 * kHalfBox && r < 0.82 * kHalfBox &&
                    (candidates++ % 9) == 0 && hotCount < kDecoupledHotCells) {
                    // Optically thin decoupled shocked gas: T_gas >> T_rad.
                    cell.density *= 0.05;
                    cell.temperature = kDecoupledHotTemperature;
                    ++hotCount;
                }
                cell.internal_energy = SpecificHeatF() * cell.temperature;
                cell.pressure = (kGamma - 1.0) * cell.density * cell.internal_energy;
                cell.velocity = Vector3D(0.0, 0.0, 0.0);
                cell.Erad = a * std::pow(tRad, 4) / cell.density;
                cell.ID = snapshot.cells.size();
                snapshot.mesh_points.push_back(point);
                snapshot.cells.push_back(cell);
            }
    if (plantDecoupledHot && hotCount != kDecoupledHotCells)
        throw UniversalError("imc_postprocess_temperature_relaxation: failed to plant decoupled hot cells");
    return snapshot;
}

PostProcessIMC::PostProcessScenario MakeScenario(bool plantDecoupledHot)
{
    using namespace PostProcessIMC;
    PostProcessScenario scenario = MakeStaSnapshotScenario("imc-postprocess-temperature-relaxation");
    scenario.factories.loadSnapshot = [plantDecoupledHot](
        PostProcessConfig::Input const&, ParallelContext const& parallel) {
        Snapshot3D snapshot = MakeSnapshot(plantDecoupledHot);
        if (parallel.rank != 0) {
            snapshot.mesh_points.clear();
            snapshot.cells.clear();
        }
        return snapshot;
    };
    scenario.factories.transformSnapshot = [](Snapshot3D&, ParallelContext const&) {};
    scenario.factories.createEquationOfState = [](PostProcessConfig::Input const&) {
        return std::static_pointer_cast<EquationOfState>(
            std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));
    };
    scenario.factories.createMultigroupOpacity = [](PostProcessConfig::Input const&) {
        return std::static_pointer_cast<OpacityCalculator>(std::make_shared<SyntheticOpacity>(true));
    };
    scenario.factories.createGreyOpacity = [](PostProcessConfig::Input const&) {
        return std::static_pointer_cast<OpacityCalculator>(std::make_shared<SyntheticOpacity>(false));
    };
    scenario.factories.applyOpacityScaleFactors =
        [](OpacityCalculator&, std::unordered_map<size_t, double>) {};

    PostProcessConfig& c = scenario.defaults;
    c.input.snapshot = "synthetic-overheated-envelope";
    c.input.multigroupOpacityDirectory = "synthetic";
    c.input.greyOpacityDirectory = "synthetic";
    c.input.eosDirectory = "synthetic";
    c.output.writeVtk = false;
    c.observer.radius = 0.9 * kHalfBox;
    c.observer.count = 48;
    c.transport.sourceDt = 100.0;
    c.transport.duration = 2.0e5;
    c.transport.photonsPerCell = 10;
    c.transport.generations = 4;
    c.transport.useCellVelocities = false;
    c.transport.ddmc = true;
    c.transport.ddmcMinCellOpticalDepth = 5.0;
    c.transport.randomWalk = false;
    c.transport.compton.enabled = false;
    c.polarization.enabled = true;
    c.photosphere.enabled = true;
    c.fluxSource.enabled = true;
    c.fluxSource.thermalizationTau = 5.0;
    c.fluxSource.constructionRays = 256;
    c.fluxSource.ddmcFaceOpticalDepth = 5.0;
    c.fluxSource.surfaceMode = FluxSourceSurfaceMode::MultigroupInnermost;
    c.fluxSource.faceFlux = FluxSourceFaceFlux::Hydro;
    c.fluxSource.spectrumTemperature = FluxSourceSpectrumTemperature::Radiation;
    c.volumeEmission.enabled = true;
    c.volumeEmission.cutoffFraction = 1e-10;
    c.volumeEmission.burninPacketsTarget = 20000;
    c.volumeEmission.gateGroups = false;
    c.volumeEmission.burninExact = true;
    c.volumeEmission.explorationWeightFraction = 0.05;
    c.volumeEmission.learnedPhotonsPerCellBudget = 25;
    c.volumeEmission.learnedMinPhotons = 1;
    c.volumeEmission.learnedMaxPhotons = 200;
    c.volumeEmission.explorationWeightFractionGrey = -1.0;
    c.volumeEmission.learnedPhotonsPerCellBudgetGrey = 0;
    c.volumeEmission.coolingLimit = false;
    c.opacityScaling.mode = OpacityScaleMode::None;
    c.adaptive.source.enabled = true;
    c.adaptive.source.learnedPhotonsPerCellBudget = 25;
    c.adaptive.source.learnedMinPhotons = 2;
    c.adaptive.source.learnedMaxPhotons = 200;
    c.adaptive.source.scorePower = 0.5;
    c.adaptive.observer.equity = true;
    c.adaptive.observer.targetPolarizationSigma = 1e-2;
    c.adaptive.observer.normalizeDeficits = true;
    c.loadBalance.measured = false;
    return scenario;
}

std::string const kOutputDir = "imc_postprocess_temperature_relaxation_output";
int gRank = 0;
int gSize = 1;

PostProcessIMC::PostProcessResult RunCase(
    std::string const& name,
    bool plantDecoupledHot,
    size_t relaxIterations,
    PostProcessIMC::TemperatureRelaxationCerFlux cerFlux)
{
    PostProcessIMC::PostProcessScenario scenario = MakeScenario(plantDecoupledHot);
    PostProcessIMC::PostProcessConfig config = scenario.defaults;
    config.output.stem = kOutputDir + "/" + name;
    config.temperatureRelaxation.iterations = relaxIterations;
    config.temperatureRelaxation.packetsPerIteration = 150000;
    config.temperatureRelaxation.damping = 0.5;
    config.temperatureRelaxation.minCrossings = 5.0;
    config.temperatureRelaxation.maxStepFactor = 2.0;
    config.temperatureRelaxation.maxLteRatio = 3.0;
    config.temperatureRelaxation.transportTime = 0.0;
    config.temperatureRelaxation.cerFlux = cerFlux;
    return PostProcessIMC::RunPostProcess(
        config, scenario, PostProcessIMC::ParallelContext{gRank, gSize});
}

} // namespace

int main(int argc, char* argv[])
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &gRank);
    MPI_Comm_size(MPI_COMM_WORLD, &gSize);
#else
    (void)argc;
    (void)argv;
#endif
    int const rank = gRank;

    bool pass = true;
    auto check = [&](bool cond, std::string const& msg) {
        if (rank == 0)
            std::cout << (cond ? "[PASS] " : "[FAIL] ") << msg << std::endl;
        if (!cond)
            pass = false;
    };

    std::ofstream metrics;
    if (rank == 0) {
        std::filesystem::create_directories(kOutputDir);
        metrics.open("imc_postprocess_temperature_relaxation_metrics.txt");
    }

    try {
        // ------------------------------------------------------------------
        // 1. Unit checks of pure helpers
        // ------------------------------------------------------------------
        using namespace imc_postprocess_tde;
        check(IsCellLteEligible(2.0e4, 1.0e4, 3.0), "LTE eligible: T_g = 2 T_r <= 3");
        check(IsCellLteEligible(3.0e4, 1.0e4, 3.0), "LTE eligible: boundary T_g = 3 T_r");
        check(!IsCellLteEligible(1.0e6, 1.0e4, 3.0), "LTE excluded: hot decoupled T_g = 100 T_r");
        check(!IsCellLteEligible(1.0e3, 1.0e4, 3.0), "LTE excluded: cold decoupled T_g = 0.1 T_r");
        check(IsCellLteEligible(1.0e7, 0.0, std::numeric_limits<double>::infinity()),
              "LTE eligible: maxLteRatio = inf includes all finite T_g > 0");

        // Exact recovery of Planck radiative equilibrium with non-grey sigma_a
        double const tStar = 3.5e4;
        double const eV = 1.602176634e-12;
        std::vector<double> const edges = {1e-3 * eV, 3.0 * eV, 10.0 * eV, 30.0 * eV, 1e4 * eV};
        std::vector<double> const sigma = {0.1, 0.4, 2.0, 9.0};
        std::vector<double> b(4, 0.0), eg(4, 0.0);
        double const aT4 = CG::radiation_constant * std::pow(tStar, 4);
        double const kT = CG::boltzmann_constant * tStar;
        double eTot = 0.0;
        for (size_t g = 0; g < 4; ++g) {
            b[g] = planck_integral::planck_integral(edges[g] / kT, std::min(edges[g + 1] / kT, 500.0));
            eg[g] = aT4 * b[g];
            eTot += eg[g];
        }
        double const tRecovered = ComputeLucyEquilibriumTemperature(1.0e5, sigma, b, eg, eTot);
        double const unitRel = RelDiff(tRecovered, tStar);
        if (rank == 0)
            metrics << "lucy_exact_rel " << std::setprecision(12) << unitRel << "\n";
        check(unitRel < 1e-12, "Lucy solver recovers exact T_star for Planck field with non-grey opacity");

        // Spectral weighting check: concentrate all energy into high-opacity group 3
        std::vector<double> egBlue = {0.0, 0.0, 0.0, eTot};
        double const tBlue = ComputeLucyEquilibriumTemperature(tStar, sigma, b, egBlue, eTot);
        check(tBlue > tStar * 1.2, "Lucy solver heats T_eq when radiation sits in high-opacity band");

        // Confidence-weighted damping and multiplicative clamp
        double const tZero = ApplyConfidenceDampedTemperatureStep(5.0e4, 2.0e4, 0.0, 0.5, 10.0, 2.0);
        check(tZero == 5.0e4, "Damped step: zero crossings leaves T unchanged");
        double const tSmallN = ApplyConfidenceDampedTemperatureStep(5.0e4, 2.0e4, 1.0, 0.5, 10.0, 2.0);
        double const tLargeN = ApplyConfidenceDampedTemperatureStep(5.0e4, 2.0e4, 1000.0, 0.5, 10.0, 2.0);
        check(tSmallN < 5.0e4 && tLargeN < tSmallN && tLargeN > 2.0e4,
              "Damped step: larger crossing count moves closer to T_eq");
        double const tClamped = ApplyConfidenceDampedTemperatureStep(1.0e5, 1.0e3, 1e6, 1.0, 0.0, 2.0);
        check(RelDiff(tClamped, 5.0e4) < 1e-12,
              "Damped step: respects maxStepFactor=2 lower bound");

        // ------------------------------------------------------------------
        // 2. End-to-end 3D spherical RunPostProcess checks
        // ------------------------------------------------------------------
        using PostProcessIMC::TemperatureRelaxationCerFlux;
        auto const R0 = RunCase("R0_unrelaxed", false, 0, TemperatureRelaxationCerFlux::Hydro);
        auto const R1 = RunCase("R1_relaxed_hydro", false, 6, TemperatureRelaxationCerFlux::Hydro);
        auto const R1Hot = RunCase("R1_relaxed_hot", true, 6, TemperatureRelaxationCerFlux::Hydro);
        auto const R2 = RunCase("R2_relaxed_fld", false, 6, TemperatureRelaxationCerFlux::Fld);

        if (rank == 0) {
            double const l0Mg = R0.forward.crossingLuminosity;
            double const l1Mg = R1.forward.crossingLuminosity;
            double const l1HotMg = R1Hot.forward.crossingLuminosity;
            double const l2Mg = R2.forward.crossingLuminosity;
            double const l0Grey = R0.grey.crossingLuminosity;
            double const l1Grey = R1.grey.crossingLuminosity;
            double const l2Grey = R2.grey.crossingLuminosity;
            double const l1In = R1.temperatureRelaxation.finalLuminosityIn;
            double const l1Out = R1.temperatureRelaxation.finalLuminosityOut;
            double const l2Out = R2.temperatureRelaxation.finalLuminosityOut;

            metrics << "L_MG R0 " << l0Mg << " R1 " << l1Mg << " R1Hot " << l1HotMg << " R2 " << l2Mg << "\n"
                    << "L_PhaseB R1_in " << l1In << " R1_out " << l1Out << " R2_out " << l2Out << "\n"
                    << "L_grey R0 " << l0Grey << " R1 " << l1Grey << " R2 " << l2Grey << "\n"
                    << "R1_rel_dT_med " << R1.temperatureRelaxation.finalMedianRelDeltaT
                    << " R1_T_ratio_med " << R1.temperatureRelaxation.finalMedianTempRatio
                    << " R1_timed_out " << R1.temperatureRelaxation.finalTimedOutFraction << "\n"
                    << "R1_eligible " << R1.temperatureRelaxation.eligibleCells
                    << " R1Hot_eligible " << R1Hot.temperatureRelaxation.eligibleCells << "\n";

            check(!R0.temperatureRelaxation.applied, "R0 runs without temperature relaxation");
            check(R1.temperatureRelaxation.applied && R1.temperatureRelaxation.updatedCells > 0,
                  "R1 applied temperature relaxation and updated cells");
            check(R1.temperatureRelaxation.finalTimedOutFraction < 0.05,
                  "R1 Phase B timed_out fraction < 5% (got " +
                  std::to_string(R1.temperatureRelaxation.finalTimedOutFraction) + ")");
            double const consRatio = (l1In > 0.0) ? (l1Out / l1In) : 0.0;
            check(consRatio > 0.85 && consRatio < 1.15,
                  "R1 Phase B Fleck=0 conserves CER flux (L_out/L_in = " +
                  std::to_string(consRatio) + ")");
            check(R1.temperatureRelaxation.finalMedianTempRatio < 0.85,
                  "R1 cools overheated envelope (median T/T_snap = " +
                  std::to_string(R1.temperatureRelaxation.finalMedianTempRatio) + ")");
            check(l0Mg > 2.5 * l1Out,
                  "R0 overheated envelope emits far more than CER flux (L0/L_CER = " +
                  std::to_string(l0Mg / l1Out) + ")");
            check(l1Mg < 0.5 * l0Mg,
                  "R1 relaxed Fleck=1 luminosity drops strongly below R0 (" +
                  std::to_string(l1Mg / l0Mg) + "x R0)");
            double const mgToPhaseB = (l1Out > 0.0) ? (l1Mg / l1Out) : 0.0;
            check(mgToPhaseB > 0.65 && mgToPhaseB < 1.45,
                  "R1 Fleck=1 L_MG agrees with Phase B Fleck=0 L_out (ratio = " +
                  std::to_string(mgToPhaseB) + ")");

            // Decoupled hot cells excluded from LTE relaxation
            check(R1Hot.temperatureRelaxation.eligibleCells + kDecoupledHotCells ==
                      R1.temperatureRelaxation.eligibleCells,
                  "R1Hot excludes exactly the " + std::to_string(kDecoupledHotCells) +
                  " decoupled hot cells from LTE relaxation (" +
                  std::to_string(R1Hot.temperatureRelaxation.eligibleCells) + " vs " +
                  std::to_string(R1.temperatureRelaxation.eligibleCells) + ")");
            check(l1HotMg > l1Mg * 1.05,
                  "R1Hot keeps decoupled hot-cell emission intact (R1Hot/R1 = " +
                  std::to_string(l1HotMg / l1Mg) + ")");

            // Grey pass restores original snapshot (T, Erad) and cerScale=1
            double const greyRel1 = RelDiff(l1Grey, l0Grey);
            double const greyRel2 = RelDiff(l2Grey, l0Grey);
            check(greyRel1 < 0.12,
                  "R1 grey pass matches R0 grey pass after snapshot restore (rel = " +
                  std::to_string(greyRel1) + ")");
            check(greyRel2 < 0.12,
                  "R2 grey pass matches R0 grey pass after cerScale+snapshot restore (rel = " +
                  std::to_string(greyRel2) + ")");

            // Fld CER mode tracks outer L_FLD cleanly
            check(R2.temperatureRelaxation.applied && R2.temperatureRelaxation.cerLuminosityScale > 0.0,
                  "R2 cer-flux=fld applied with positive cer_scale (" +
                  std::to_string(R2.temperatureRelaxation.cerLuminosityScale) + ")");
            double const r2MgToPhaseB = (l2Out > 0.0) ? (l2Mg / l2Out) : 0.0;
            check(r2MgToPhaseB > 0.65 && r2MgToPhaseB < 1.45,
                  "R2 cer-flux=fld Fleck=1 L_MG agrees with Phase B L_out (ratio = " +
                  std::to_string(r2MgToPhaseB) + ")");
        }
    } catch (UniversalError const& eo) {
        reportError(eo, std::cerr);
        pass = false;
    } catch (std::exception const& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        pass = false;
    }

    int passFlag = pass ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &passFlag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (rank == 0) {
        metrics << "pass " << passFlag << "\n";
        std::cout << (passFlag
            ? "imc_postprocess_temperature_relaxation PASSED"
            : "imc_postprocess_temperature_relaxation FAILED") << std::endl;
    }
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return passFlag ? 0 : 1;
}
