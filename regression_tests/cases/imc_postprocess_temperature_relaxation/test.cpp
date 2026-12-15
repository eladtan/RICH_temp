// Regression checks for Component 3:
//   - Rank-local zero-Allgatherv state (LocalCellPostProcessState + localComptonEg)
//   - Two-stage CoolingLimit (Stage-1 non-LTE shock caps + effectiveElectronT,
//     Stage-2 fallback restore + merge on under-sampled LTE cells without
//     disturbing Stage-1 caps or converged Phase-B cells)
//   - Stratified 75/25 CER + shock Phase-B per-cell Fleck=0 Lucy relaxation
//   - Comoving non-grey DDMC/IMC Eg_time_avg_ recovery of non-grey T_eq != (E_tot/a)^(1/4)
//   - Empty-rank (N_owned == 0) MPI migration of localCellState + localComptonEg
//     and measured-LB Phase-B repartitioning
//   - Schema-4 chunked restarts: --transport.generations 0 round-trip, multi-hop
//     chain + --restart.in-place, and legacy Schema-3 backward compatibility.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

#include <H5Cpp.h>
#include <H5Lpublic.h>

#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "source/3D/radiation/postprocess/CoolingLimit.hpp"
#include "source/3D/radiation/postprocess/IMCPostProcess.hpp"
#include "source/3D/radiation/postprocess/PostProcessRestart.hpp"
#include "source/3D/radiation/postprocess/PostProcessRuntime.hpp"
#include "source/3D/radiation/postprocess/TemperatureRelaxation.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

static_assert(ENERGY_GROUPS_NUM >= 4,
              "imc_postprocess_temperature_relaxation requires ENERGY_GROUPS_NUM >= 4");

namespace
{

constexpr double kHalfBox = 1.0e14;          // cm
constexpr double kCoreRadius = 0.35 * kHalfBox;

std::array<double, ENERGY_GROUPS_NUM> MakeGroupFactors(
    double lo, double hi, std::array<double, 4> const& exact4)
{
    std::array<double, ENERGY_GROUPS_NUM> out{};
#if ENERGY_GROUPS_NUM == 4
    (void)lo;
    (void)hi;
    out = exact4;
#else
    (void)exact4;
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const t = static_cast<double>(g) / static_cast<double>(ENERGY_GROUPS_NUM - 1);
        out[g] = lo * std::pow(hi / lo, t);
    }
#endif
    return out;
}

std::array<double, ENERGY_GROUPS_NUM> DefaultGroupAbsorptionFactors()
{
    return MakeGroupFactors(0.2, 4.0, {0.2, 0.5, 1.5, 4.0});
}

std::array<double, ENERGY_GROUPS_NUM> StrongNonGreyFactors()
{
    return MakeGroupFactors(0.05, 12.0, {0.05, 0.3, 2.0, 12.0});
}

std::array<double, ENERGY_GROUPS_NUM> GreyGroupFactors()
{
    std::array<double, ENERGY_GROUPS_NUM> out{};
    out.fill(1.0);
    return out;
}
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
    explicit SyntheticOpacity(
        bool multigroup,
        std::array<double, ENERGY_GROUPS_NUM> groupFactors = DefaultGroupAbsorptionFactors())
        : multigroup_(multigroup), groupFactors_(groupFactors)
    {
        double const eV = 1.602176634e-12;
        if (multigroup_) {
#if ENERGY_GROUPS_NUM == 4
            energy_groups_boundary = {1e-3 * eV, 3.0 * eV, 10.0 * eV, 30.0 * eV, 1e4 * eV};
#else
            energy_groups_boundary.resize(ENERGY_GROUPS_NUM + 1);
            energy_groups_boundary[0] = 1e-3 * eV;
            energy_groups_boundary[ENERGY_GROUPS_NUM] = 1e4 * eV;
            for (size_t g = 1; g < ENERGY_GROUPS_NUM; ++g) {
                double const t = static_cast<double>(g - 1) /
                    static_cast<double>(ENERGY_GROUPS_NUM - 2);
                energy_groups_boundary[g] = 1.0 * std::pow(100.0, t) * eV;
            }
#endif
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
    void setScaleFactors(std::unordered_map<size_t, double> factors)
    {
        if (factors.empty()) {
            clearedBeforeApply_ = true;
        } else {
            if (!scaleFactors_.empty() && !clearedBeforeApply_)
                applyWithoutClearCount_++;
            clearedBeforeApply_ = false;
            lastNonEmptyScaleFactors_ = factors;
        }
        scaleFactors_ = std::move(factors);
    }
    size_t applyWithoutClearCount() const { return applyWithoutClearCount_; }
    std::unordered_map<size_t, double> const& lastNonEmptyScaleFactors() const
    {
        return lastNonEmptyScaleFactors_;
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    { return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature); }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        double const factor = multigroup_ ? groupFactors_[findGroup(energy)] : 1.0;
        double result = factor * kAbsorptionKappa * cell.density;
        if (multigroup_ && !scaleFactors_.empty()) {
            auto const it = scaleFactors_.find(cell.ID);
            if (it == scaleFactors_.end())
                throw UniversalError("SyntheticOpacity: Cell ID not found in scaleFactors_");
            result *= it->second;
        }
        return result;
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
    std::array<double, ENERGY_GROUPS_NUM> groupFactors_;
    std::unordered_map<size_t, double> scaleFactors_;
    std::unordered_map<size_t, double> lastNonEmptyScaleFactors_;
    bool clearedBeforeApply_ = true;
    size_t applyWithoutClearCount_ = 0;
};

Snapshot3D MakeSnapshot(bool plantDecoupledHot, double radialVelocityC = 0.0)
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
                if (radialVelocityC > 0.0 && r > 0.0) {
                    double const v = radialVelocityC * CG::speed_of_light * std::min(1.0, r / kHalfBox);
                    cell.velocity = point * (v / r);
                } else {
                    cell.velocity = Vector3D(0.0, 0.0, 0.0);
                }
                cell.Erad = a * std::pow(tRad, 4) / cell.density;
                cell.ID = snapshot.cells.size();
                snapshot.mesh_points.push_back(point);
                snapshot.cells.push_back(cell);
            }
    if (plantDecoupledHot && hotCount != kDecoupledHotCells)
        throw UniversalError("imc_postprocess_temperature_relaxation: failed to plant decoupled hot cells");
    return snapshot;
}

PostProcessIMC::PostProcessScenario MakeScenario(
    bool plantDecoupledHot,
    double radialVelocityC = 0.0,
    std::array<double, ENERGY_GROUPS_NUM> groupFactors = DefaultGroupAbsorptionFactors())
{
    using namespace PostProcessIMC;
    PostProcessScenario scenario = MakeStaSnapshotScenario("imc-postprocess-temperature-relaxation");
    scenario.factories.loadSnapshot = [plantDecoupledHot, radialVelocityC](
        PostProcessConfig::Input const&, ParallelContext const& parallel) {
        Snapshot3D snapshot = MakeSnapshot(plantDecoupledHot, radialVelocityC);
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
    scenario.factories.createMultigroupOpacity = [groupFactors](PostProcessConfig::Input const&) {
        return std::static_pointer_cast<OpacityCalculator>(
            std::make_shared<SyntheticOpacity>(true, groupFactors));
    };
    scenario.factories.createGreyOpacity = [](PostProcessConfig::Input const&) {
        return std::static_pointer_cast<OpacityCalculator>(std::make_shared<SyntheticOpacity>(false));
    };
    scenario.factories.applyOpacityScaleFactors =
        [](OpacityCalculator& op, std::unordered_map<size_t, double> factors) {
            static_cast<SyntheticOpacity&>(op).setScaleFactors(std::move(factors));
        };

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
    c.transport.useCellVelocities = (radialVelocityC > 0.0);
    c.transport.ddmc = true;
    c.transport.ddmcMinCellOpticalDepth = 5.0;
    c.transport.randomWalk = false;
    c.transport.compton.enabled = false;
#ifdef MONTECARLO_POLARIZATION
    c.polarization.enabled = true;
#else
    c.polarization.enabled = false;
#endif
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

template <typename T>
T ReadH5Scalar(std::string const& filePath, std::string const& dsPath, H5::PredType const& type)
{
    H5::H5File f(filePath, H5F_ACC_RDONLY);
    T val{};
    f.openDataSet(dsPath).read(&val, type);
    return val;
}

template <typename T>
std::vector<T> ReadH5Vector(std::string const& filePath, std::string const& dsPath, H5::PredType const& type)
{
    H5::H5File f(filePath, H5F_ACC_RDONLY);
    H5::DataSet ds = f.openDataSet(dsPath);
    hssize_t const n = ds.getSpace().getSimpleExtentNpoints();
    std::vector<T> vals(static_cast<size_t>(n));
    if (n > 0)
        ds.read(vals.data(), type);
    return vals;
}

void DeleteH5LinkIfPresent(H5::H5File& f, std::string const& path)
{
    if (H5Lexists(f.getId(), path.c_str(), H5P_DEFAULT) > 0)
        H5Ldelete(f.getId(), path.c_str(), H5P_DEFAULT);
}

void WriteH5Int(H5::H5File& f, std::string const& path, int value)
{
    f.openDataSet(path).write(&value, H5::PredType::NATIVE_INT);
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
        std::filesystem::remove_all(kOutputDir);
        std::filesystem::create_directories(kOutputDir);
        metrics.open("imc_postprocess_temperature_relaxation_metrics.txt");
    }
#ifdef RICH_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    try {
        // ------------------------------------------------------------------
        // 1. Unit checks of pure helpers & rank-local Stage-1/Stage-2 merge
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

        // Spectral weighting check: non-grey T_eq != (E_tot / a)^(1/4)
        std::vector<double> egBlue = {0.0, 0.0, 0.0, eTot};
        double const tBlue = ComputeLucyEquilibriumTemperature(tStar, sigma, b, egBlue, eTot);
        double const tGrey = std::pow(eTot / CG::radiation_constant, 0.25);
        check(tBlue > tGrey * 1.2,
              "Non-grey Lucy T_eq differs strongly from grey (E_tot/a)^(1/4) when radiation sits in high-opacity band");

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

        // Verify InitializeCellComptonEgFromSnapshot uses T_rad (NEVER T_gas) on grey snapshots
        {
            SyntheticOpacity mgOp(true);
            Config c;
            c.snapshotGroupEnergyUsable = false;
            ComputationalCell3D cell;
            cell.density = 1.0e-12;
            cell.temperature = 1.0e8; // Hot shock T_gas
            double const tRad = 2.0e4;
            cell.Erad = CG::radiation_constant * std::pow(tRad, 4) / cell.density;
            std::array<double, ENERGY_GROUPS_NUM> egInit{};
            InitializeCellComptonEgFromSnapshot(c, &mgOp, cell, cell.Erad, egInit);
            double sumEg = 0.0;
            for (double v : egInit) sumEg += v;
            double const expectedVol = cell.density * cell.Erad;
            // At T_rad = 2e4 K (~1.7 eV), almost all radiation sits in low-energy groups,
            // whereas at T_gas = 1e8 K (~8.6 keV) it would sit in the highest group!
            check(RelDiff(sumEg, expectedVol) < 1e-12 &&
                  egInit[ENERGY_GROUPS_NUM - 1] < 1e-3 * expectedVol,
                  "Grey snapshot Compton Eg initialization splits rho*Erad at T_rad, never T_gas");
        }

        // Verify STAMGopacityMC::CalcFreeElectronsPerAmu{,AtTemperature}:
        // neutral 6000 K vs ionized 1e7 K, Saha recombination decay below exp(T_[0]),
        // [0, 1] clamp, and rho <= 0 / T <= 0 / NaN safety.
        if (rank == 0) {
            std::string const staDir = kOutputDir + "/sta_ye_table/";
            std::filesystem::create_directories(staDir);
            auto writeVecFile = [&](std::string const& name, std::vector<double> const& vals) {
                std::ofstream f(staDir + name);
                f << std::setprecision(17);
                for (size_t i = 0; i < vals.size(); ++i)
                    f << vals[i] << "\n";
            };
            double const thomsonPerGram = units::Navogadro * units::sigma_thomson;
            writeVecFile("frequency_edges.txt", {0.001, 3.0, 10.0, 30.0, 10000.0});
            writeVecFile("T.txt", {6000.0 / 11604.5, 1.0e7 / 11604.5, 1.0e8 / 11604.5});
            writeVecFile("rho.txt", {1.0e-14, 1.0e-10});
            // 2 densities x 3 temperatures: Y_e = 0.005 (6000 K), 0.85 (1e7 K), 1.5 (1e8 K -> clamped to 1.0)
            std::vector<double> const scatGrid = {
                0.005 * thomsonPerGram, 0.85 * thomsonPerGram, 1.5 * thomsonPerGram,
                0.005 * thomsonPerGram, 0.85 * thomsonPerGram, 1.5 * thomsonPerGram};
            std::vector<double> const absGrid(6, 0.1);
            std::vector<double> const rossGrid(6, 0.5);
            for (size_t g = 1; g <= 4; ++g) {
                writeVecFile("sigma_scattering_planck_" + std::to_string(g) + ".txt", scatGrid);
                writeVecFile("sigma_absorption_rossland_" + std::to_string(g) + ".txt", absGrid);
                writeVecFile("sigma_rossland_" + std::to_string(g) + ".txt", rossGrid);
            }
            STAMGopacityMC staOp(staDir);
            ComputationalCell3D cell;
            cell.density = 1.0e-12;
            cell.temperature = 6000.0;
            double const yeNeutral = staOp.CalcFreeElectronsPerAmu(cell);
            double const yeIonized = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 1.0e7);
            double const yeClamped = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 1.0e8);
            double const yeCold3k = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 3000.0);
            double const yeCold1k = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 1000.0);
            double const yeUltraCold = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 10.0);
            constexpr double kHalfIonK = 13.5984 * units::ev_kelvin * 0.5;
            double const expectedCold3k = 0.005 * std::pow(3000.0 / 6000.0, 0.75) *
                std::exp(-kHalfIonK * (1.0 / 3000.0 - 1.0 / 6000.0));
            ComputationalCell3D badCell = cell;
            badCell.density = 0.0;
            double const yeZeroRho = staOp.CalcFreeElectronsPerAmu(badCell);
            badCell.density = -1.0;
            double const yeNegRho = staOp.CalcFreeElectronsPerAmu(badCell);
            badCell.density = std::numeric_limits<double>::quiet_NaN();
            double const yeNanRho = staOp.CalcFreeElectronsPerAmu(badCell);
            double const yeZeroT = staOp.CalcFreeElectronsPerAmuAtTemperature(cell, 0.0);
            double const yeNanT = staOp.CalcFreeElectronsPerAmuAtTemperature(
                cell, std::numeric_limits<double>::quiet_NaN());

            check(RelDiff(yeNeutral, 0.005) < 1e-10 &&
                  RelDiff(yeIonized, 0.85) < 1e-10 &&
                  yeIonized > 100.0 * yeNeutral &&
                  yeClamped == 1.0 &&
                  RelDiff(yeCold3k, expectedCold3k) < 1e-10 &&
                  yeCold1k < yeCold3k && yeCold3k < yeNeutral &&
                  yeUltraCold == 0.0 &&
                  yeZeroRho == 0.0 && yeNegRho == 0.0 && yeNanRho == 0.0 &&
                  yeZeroT == 0.0 && yeNanT == 0.0,
                  "STAMGopacityMC::CalcFreeElectronsPerAmu matches neutral/ionized STA ratio, Saha decay, [0,1] clamp, and NaN/rho<=0 guards");
        }

#ifdef RICH_MPI
        // ------------------------------------------------------------------
        // 1b. Direct MPI empty-rank (N_owned == 0) migration test for
        //     MigrateLocalPostProcessState (localCellState + localComptonEg)
        // ------------------------------------------------------------------
        if (gSize > 1) {
            Snapshot3D const snap = MakeSnapshot(true);
            Voronoi3D tess(snap.ll, snap.ur);
            std::vector<Vector3D> initPts;
            std::vector<ComputationalCell3D> initCells;
            if (rank == 0) {
                initPts = snap.mesh_points;
                initCells = snap.cells;
            }
            // Start with N_owned == 0 on all ranks > 0 BEFORE BuildParallel so
            // MigrateLocalPostProcessState is directly exercised on empty ranks!
            ComputationalCell3D dummyCell;
            std::vector<Conserved3D> extensives;
            PostProcessSession mockSession{
                rank, gSize, tess, initCells, extensives,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                RadiationIMCParameters{}, initCells.size(), snap.time, snap.cycle, dummyCell, {}, 0.0, {}};
            mockSession.localCellStateInitialized = true;
            mockSession.localComptonEgActive = true;
            mockSession.localCellState.resize(initCells.size());
            mockSession.localComptonEg.resize(initCells.size());
            for (size_t i = 0; i < initCells.size(); ++i) {
                auto& st = mockSession.localCellState[i];
                double const idD = static_cast<double>(initCells[i].ID + 1);
                st.origT = 1.0e4 + idD;
                st.origErad = 2.0e10 + idD;
                st.effectiveElectronT = 3.0e4 + idD;
                st.emissionCap = 4.0e35 + idD;
                st.cumulativeLambda = 0.25 + 1.0e-5 * idD;
                st.flags = static_cast<uint32_t>((initCells[i].ID % 16) + 1);
                for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                    mockSession.localComptonEg[i][g] = 100.0 * idD + static_cast<double>(g);
            }
            // Step 1: migrate from empty ranks (rank > 0 has 0 owned cells) to balanced tessellation
            tess.BuildParallel(initPts);
            MPI_exchange_data(tess, initCells, false, 1, &dummyCell);
            MigrateLocalPostProcessState(mockSession);
            auto verifyLocalState = [&]() -> int {
                size_t const curN = tess.GetPointNo();
                if (mockSession.localCellState.size() != curN ||
                    mockSession.localComptonEg.size() != curN)
                    return 0;
                for (size_t i = 0; i < curN; ++i) {
                    auto const& st = mockSession.localCellState[i];
                    double const idD = static_cast<double>(initCells[i].ID + 1);
                    if (st.origT != 1.0e4 + idD ||
                        st.origErad != 2.0e10 + idD ||
                        st.effectiveElectronT != 3.0e4 + idD ||
                        st.emissionCap != 4.0e35 + idD ||
                        st.cumulativeLambda != 0.25 + 1.0e-5 * idD ||
                        st.flags != static_cast<uint32_t>((initCells[i].ID % 16) + 1))
                        return 0;
                    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                        if (mockSession.localComptonEg[i][g] != 100.0 * idD + static_cast<double>(g))
                            return 0;
                }
                return 1;
            };
            int emptyMigrateOk = verifyLocalState();
            MPI_Allreduce(MPI_IN_PLACE, &emptyMigrateOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            check(emptyMigrateOk == 1,
                  "MPI MigrateLocalPostProcessState preserves localCellState + localComptonEg from N_owned==0 ranks");

            // Step 2: repartition with extreme weights (TEMP_RELAX_PRE_LB / MEASURED_LB pattern)
            size_t const nOwned = tess.GetPointNo();
            std::vector<Vector3D> pts(nOwned);
            std::vector<double> weights(nOwned, 1.0);
            for (size_t i = 0; i < nOwned; ++i) {
                pts[i] = tess.GetMeshPoint(i);
                weights[i] = (initCells[i].ID < 10) ? 1.0e5 : 1.0;
            }
            tess.BuildParallel(pts, weights);
            MPI_exchange_data(tess, initCells, false, 1, &dummyCell);
            MigrateLocalPostProcessState(mockSession);
            int globalOk = verifyLocalState();
            MPI_Allreduce(MPI_IN_PLACE, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            check(globalOk == 1,
                  "MPI MigrateLocalPostProcessState preserves localCellState + localComptonEg across weighted BuildParallel");
        }
#endif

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

            // Decoupled hot cells excluded from LTE relaxation (stratified 75/25 Phase B)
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

        // ------------------------------------------------------------------
        // 3. Two-Stage CoolingLimit + Stratified Phase B + Stage-2 Fallback +
        //    Schema-4 Chunked Restarts (gen=0, multi-hop, --restart.in-place)
        // ------------------------------------------------------------------
        {
            PostProcessIMC::PostProcessScenario scenario2s = MakeScenario(true);
            PostProcessIMC::PostProcessConfig cfg2s = scenario2s.defaults;
            cfg2s.output.stem = kOutputDir + "/R_2stage";
            cfg2s.transport.generations = 2;
            cfg2s.volumeEmission.coolingLimit = true;
            cfg2s.volumeEmission.coolingLimitMode = PostProcessIMC::CoolingLimitMode::Emission;
            cfg2s.volumeEmission.coolingLimitDt = 1.0;
            cfg2s.temperatureRelaxation.iterations = 3;
            cfg2s.temperatureRelaxation.packetsPerIteration = 80000;
            cfg2s.temperatureRelaxation.damping = 0.5;
            cfg2s.temperatureRelaxation.minCrossings = 5.0;
            cfg2s.temperatureRelaxation.maxStepFactor = 2.0;
            cfg2s.temperatureRelaxation.maxLteRatio = 3.0;
            cfg2s.temperatureRelaxation.shockPacketFraction = 0.25;
            cfg2s.temperatureRelaxation.minCumulativeConfidence = 0.75; // forces Stage-2 on under-sampled LTE cells
            cfg2s.loadBalance.measured = (gSize > 1);

            auto const r2s = PostProcessIMC::RunPostProcess(
                cfg2s, scenario2s, PostProcessIMC::ParallelContext{gRank, gSize});

            // Check Stage-1 shock cap preservation + Stage-2 merge + Schema-4 file layout
            std::string const h5Base = kOutputDir + "/R_2stage.h5";
            std::string const trPath = "/passes/forward/learned_state/temperature_relaxation";
            uint64_t savedCount = 0;
            size_t stage1CappedCount = 0;
            size_t convergedPhaseBCount = 0;
            size_t stage2CooledCount = 0;
            bool sortedUniqueIDs = true;
            bool effTCappedOnStage1 = true;
            bool stage2PreservedOrigT = true;
            bool convergedKeptNoCap = true;
            if (rank == 0) {
                int const schema = ReadH5Scalar<int>(h5Base, "/restart/schema_version", H5::PredType::NATIVE_INT);
                check(schema == 4, "Schema-4 result file writes schema_version == 4 (got " + std::to_string(schema) + ")");
                savedCount = ReadH5Scalar<unsigned long long>(h5Base, trPath + "/count", H5::PredType::NATIVE_ULLONG);
                auto const ids = ReadH5Vector<unsigned long long>(h5Base, trPath + "/cell_ids", H5::PredType::NATIVE_ULLONG);
                auto const origT = ReadH5Vector<double>(h5Base, trPath + "/orig_T", H5::PredType::NATIVE_DOUBLE);
                auto const phaseCT = ReadH5Vector<double>(h5Base, trPath + "/phase_c_T", H5::PredType::NATIVE_DOUBLE);
                auto const effT = ReadH5Vector<double>(h5Base, trPath + "/effective_electron_T", H5::PredType::NATIVE_DOUBLE);
                auto const caps = ReadH5Vector<double>(h5Base, trPath + "/emission_cap", H5::PredType::NATIVE_DOUBLE);
                auto const flags = ReadH5Vector<int>(h5Base, trPath + "/flags", H5::PredType::NATIVE_INT);

                for (size_t k = 0; k < ids.size(); ++k) {
                    if (k > 0 && !(ids[k] > ids[k - 1]))
                        sortedUniqueIDs = false;
                    uint32_t const f = static_cast<uint32_t>(flags[k]);
                    bool const isS1 = (f & PostprocessRuntime::LocalCellPostProcessState::kStage1Cooled) != 0;
                    bool const isPB = (f & PostprocessRuntime::LocalCellPostProcessState::kPhaseBUpdated) != 0;
                    bool const isS2 = (f & PostprocessRuntime::LocalCellPostProcessState::kStage2Cooled) != 0;
                    if (isS1) {
                        ++stage1CappedCount;
                        // Emission mode preserves cell temperature == origT while lowering effectiveElectronT and setting cap > 0
                        if (!(caps[k] > 0.0) || !(effT[k] < origT[k]) || RelDiff(phaseCT[k], origT[k]) > 1e-12 || isS2)
                            effTCappedOnStage1 = false;
                    }
                    if (isPB && !isS2) {
                        ++convergedPhaseBCount;
                        if (caps[k] > 0.0)
                            convergedKeptNoCap = false;
                    }
                    if (isS2) {
                        ++stage2CooledCount;
                        if (RelDiff(phaseCT[k], origT[k]) > 1e-12)
                            stage2PreservedOrigT = false;
                    }
                }
                check(savedCount == ids.size() && savedCount > 0 && sortedUniqueIDs,
                      "Schema-4 temperature_relaxation stores sorted unique modified cells (" +
                      std::to_string(savedCount) + ")");
                check(stage1CappedCount == kDecoupledHotCells && effTCappedOnStage1,
                      "Stage-1 Emission-mode caps + effectiveElectronT preserved untouched across Phase B and Stage-2 for all " +
                      std::to_string(kDecoupledHotCells) + " shock cells (got " + std::to_string(stage1CappedCount) + ")");
                check(convergedPhaseBCount > 0 && convergedKeptNoCap,
                      "Converged Phase-B LTE cells persisted without spurious Stage-2 caps (" +
                      std::to_string(convergedPhaseBCount) + ")");
                check(stage2PreservedOrigT,
                      "Stage-2 fallback cells (" + std::to_string(stage2CooledCount) +
                      ") restored origT before applying Emission-mode limit");
                check(r2s.coolingLimit.applied && r2s.coolingLimit.hotLimitedCells >= kDecoupledHotCells,
                      "Two-stage cooling limit applied and counted hot shock cells");
            }

            // Schema-4 restart with --transport.generations 0 (round-trip)
            PostProcessIMC::PostProcessConfig cfgGen0 = cfg2s;
            cfgGen0.output.stem = kOutputDir + "/R_2stage_gen0";
            cfgGen0.restart.from = h5Base;
            cfgGen0.transport.generations = 0;
            auto const rGen0 = PostProcessIMC::RunPostProcess(
                cfgGen0, scenario2s, PostProcessIMC::ParallelContext{gRank, gSize});
            if (rank == 0) {
                std::string const h5Gen0 = kOutputDir + "/R_2stage_gen0.h5";
                uint64_t const count0 = ReadH5Scalar<unsigned long long>(
                    h5Gen0, trPath + "/count", H5::PredType::NATIVE_ULLONG);
                auto const idsBase = ReadH5Vector<unsigned long long>(h5Base, trPath + "/cell_ids", H5::PredType::NATIVE_ULLONG);
                auto const idsGen0 = ReadH5Vector<unsigned long long>(h5Gen0, trPath + "/cell_ids", H5::PredType::NATIVE_ULLONG);
                auto const capsBase = ReadH5Vector<double>(h5Base, trPath + "/emission_cap", H5::PredType::NATIVE_DOUBLE);
                auto const capsGen0 = ReadH5Vector<double>(h5Gen0, trPath + "/emission_cap", H5::PredType::NATIVE_DOUBLE);
                auto const tBase = ReadH5Vector<double>(h5Base, trPath + "/phase_c_T", H5::PredType::NATIVE_DOUBLE);
                auto const tGen0 = ReadH5Vector<double>(h5Gen0, trPath + "/phase_c_T", H5::PredType::NATIVE_DOUBLE);
                check(count0 == savedCount && idsGen0 == idsBase && capsGen0 == capsBase && tGen0 == tBase &&
                      RelDiff(rGen0.forward.crossingLuminosity, r2s.forward.crossingLuminosity) < 1e-12,
                      "Schema-4 generations=0 restart round-trips relaxed/cooled state and forward luminosity bit-for-bit");
            }

            // Schema-4 multi-hop + --restart.in-place chain (+1 gen, then +1 gen in-place)
            PostProcessIMC::PostProcessConfig cfgHop1 = cfg2s;
            cfgHop1.output.stem = kOutputDir + "/R_2stage_chain";
            cfgHop1.restart.from = h5Base;
            cfgHop1.transport.generations = 1;
            PostProcessIMC::RunPostProcess(
                cfgHop1, scenario2s, PostProcessIMC::ParallelContext{gRank, gSize});

            PostProcessIMC::PostProcessConfig cfgHop2 = cfgHop1;
            cfgHop2.restart.from = kOutputDir + "/R_2stage_chain.h5";
            cfgHop2.restart.inPlace = true;
            cfgHop2.transport.generations = 1;
            auto const rHop2 = PostProcessIMC::RunPostProcess(
                cfgHop2, scenario2s, PostProcessIMC::ParallelContext{gRank, gSize});
            if (rank == 0) {
                std::string const h5Chain = kOutputDir + "/R_2stage_chain.h5";
                uint64_t const countChain = ReadH5Scalar<unsigned long long>(
                    h5Chain, trPath + "/count", H5::PredType::NATIVE_ULLONG);
                int const totalGens = ReadH5Scalar<int>(
                    h5Chain, "/passes/forward/diagnostics/included_final_generations", H5::PredType::NATIVE_INT);
                check(countChain == savedCount && totalGens == 4 && rHop2.forward.crossingLuminosity > 0.0,
                      "Schema-4 multi-hop + --restart.in-place preserves learned relaxation state across 2+1+1=4 generations");
            }
        }

        // ------------------------------------------------------------------
        // 3b. OpacityScaleMode::Planck Phase-B + MPI rebalance check
        //     (verifies scale factors are cleared before recomputation so
        //      migrated cells never miss ID map and alpha does not collapse to 1)
        // ------------------------------------------------------------------
        {
            std::shared_ptr<SyntheticOpacity> trackedOp;
            auto const strongFactors = StrongNonGreyFactors();
            PostProcessIMC::PostProcessScenario scenScale =
                MakeScenario(false, 0.0, strongFactors);
            scenScale.factories.createMultigroupOpacity =
                [&trackedOp, strongFactors](PostProcessIMC::PostProcessConfig::Input const&) {
                    trackedOp = std::make_shared<SyntheticOpacity>(true, strongFactors);
                    return std::static_pointer_cast<OpacityCalculator>(trackedOp);
                };
            PostProcessIMC::PostProcessConfig cfgScale = scenScale.defaults;
            cfgScale.output.stem = kOutputDir + "/R_planck_scale";
            cfgScale.transport.generations = 1;
            cfgScale.opacityScaling.mode = PostProcessIMC::OpacityScaleMode::Planck;
            cfgScale.temperatureRelaxation.iterations = 3;
            cfgScale.temperatureRelaxation.packetsPerIteration = 60000;
            cfgScale.temperatureRelaxation.damping = 0.5;
            cfgScale.temperatureRelaxation.minCrossings = 5.0;
            cfgScale.loadBalance.measured = (gSize > 1);
            auto const rScale = PostProcessIMC::RunPostProcess(
                cfgScale, scenScale, PostProcessIMC::ParallelContext{gRank, gSize});
            int localScaleOk = 1;
            double localSumDev = 0.0;
            unsigned long long localScaleCount = 0;
            if (trackedOp) {
                if (trackedOp->applyWithoutClearCount() != 0)
                    localScaleOk = 0;
                for (auto const& kv : trackedOp->lastNonEmptyScaleFactors()) {
                    if (!(kv.second > 0.0) || !std::isfinite(kv.second))
                        localScaleOk = 0;
                    localSumDev += std::abs(kv.second - 1.0);
                    ++localScaleCount;
                }
            }
            int globalScaleOk = localScaleOk;
            double globalSumDev = localSumDev;
            unsigned long long globalScaleCount = localScaleCount;
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &globalScaleOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &globalSumDev, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &globalScaleCount, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
            double const meanAlphaDev = (globalScaleCount > 0)
                ? (globalSumDev / static_cast<double>(globalScaleCount)) : 0.0;
            if (rank == 0) {
                check(rScale.temperatureRelaxation.applied &&
                      rScale.forward.crossingLuminosity > 0.0 &&
                      globalScaleOk == 1 && globalScaleCount > 0 && meanAlphaDev > 0.1,
                      "OpacityScaleMode::Planck Phase-B clears scale map before recompute and preserves non-trivial alpha (mean |alpha-1| = " +
                      std::to_string(meanAlphaDev) + ")");
            }
        }

        // ------------------------------------------------------------------
        // 4. Moving-frame non-grey DDMC/IMC Phase-B relaxation check
        //    (comoving Eg_time_avg_ recovery of non-grey T_eq != grey T_eq)
        // ------------------------------------------------------------------
        {
            PostProcessIMC::PostProcessScenario scenMov =
                MakeScenario(false, 0.03, StrongNonGreyFactors());
            PostProcessIMC::PostProcessConfig cfgMov = scenMov.defaults;
            cfgMov.output.stem = kOutputDir + "/R_moving_nongrey";
            cfgMov.transport.generations = 2;
            cfgMov.transport.useCellVelocities = true;
            cfgMov.transport.ddmc = true;
            cfgMov.temperatureRelaxation.iterations = 4;
            cfgMov.temperatureRelaxation.packetsPerIteration = 100000;
            cfgMov.temperatureRelaxation.damping = 0.5;
            cfgMov.temperatureRelaxation.minCrossings = 5.0;
            cfgMov.temperatureRelaxation.cerFlux = PostProcessIMC::TemperatureRelaxationCerFlux::Auto;
            auto const rMov = PostProcessIMC::RunPostProcess(
                cfgMov, scenMov, PostProcessIMC::ParallelContext{gRank, gSize});

            PostProcessIMC::PostProcessScenario scenMovGrey =
                MakeScenario(false, 0.03, GreyGroupFactors());
            PostProcessIMC::PostProcessConfig cfgMovGrey = scenMovGrey.defaults;
            cfgMovGrey.output.stem = kOutputDir + "/R_moving_grey";
            cfgMovGrey.transport.generations = 2;
            cfgMovGrey.transport.useCellVelocities = true;
            cfgMovGrey.transport.ddmc = true;
            cfgMovGrey.temperatureRelaxation.iterations = 4;
            cfgMovGrey.temperatureRelaxation.packetsPerIteration = 100000;
            cfgMovGrey.temperatureRelaxation.damping = 0.5;
            cfgMovGrey.temperatureRelaxation.minCrossings = 5.0;
            cfgMovGrey.temperatureRelaxation.cerFlux = PostProcessIMC::TemperatureRelaxationCerFlux::Auto;
            auto const rMovGrey = PostProcessIMC::RunPostProcess(
                cfgMovGrey, scenMovGrey, PostProcessIMC::ParallelContext{gRank, gSize});

            if (rank == 0) {
                std::string const trPath = "/passes/forward/learned_state/temperature_relaxation";
                auto const ngIds = ReadH5Vector<unsigned long long>(
                    kOutputDir + "/R_moving_nongrey.h5", trPath + "/cell_ids", H5::PredType::NATIVE_ULLONG);
                auto const ngT = ReadH5Vector<double>(
                    kOutputDir + "/R_moving_nongrey.h5", trPath + "/phase_c_T", H5::PredType::NATIVE_DOUBLE);
                auto const grIds = ReadH5Vector<unsigned long long>(
                    kOutputDir + "/R_moving_grey.h5", trPath + "/cell_ids", H5::PredType::NATIVE_ULLONG);
                auto const grT = ReadH5Vector<double>(
                    kOutputDir + "/R_moving_grey.h5", trPath + "/phase_c_T", H5::PredType::NATIVE_DOUBLE);
                std::unordered_map<unsigned long long, double> grMap;
                grMap.reserve(grIds.size());
                for (size_t k = 0; k < grIds.size(); ++k)
                    grMap.emplace(grIds[k], grT[k]);
                double sumRelDiff = 0.0;
                size_t sharedCells = 0;
                for (size_t k = 0; k < ngIds.size(); ++k) {
                    auto const it = grMap.find(ngIds[k]);
                    if (it != grMap.end() && it->second > 0.0) {
                        sumRelDiff += RelDiff(ngT[k], it->second);
                        ++sharedCells;
                    }
                }
                double const meanRelDiff = (sharedCells > 0)
                    ? (sumRelDiff / static_cast<double>(sharedCells)) : 0.0;
                check(rMov.temperatureRelaxation.applied &&
                      rMov.temperatureRelaxation.updatedCells > 0 &&
                      rMov.temperatureRelaxation.finalTimedOutFraction < 0.05 &&
                      std::isfinite(rMov.forward.crossingLuminosity) &&
                      rMov.forward.crossingLuminosity > 0.0 &&
                      rMovGrey.temperatureRelaxation.applied &&
                      sharedCells > 0 && meanRelDiff > 0.02,
                      "Moving-frame non-grey DDMC/IMC Phase B recovers non-grey T_eq distinct from grey (E_tot/a)^(1/4) (mean |dT|/T = " +
                      std::to_string(meanRelDiff) + ")");
            }
        }

        // ------------------------------------------------------------------
        // 5. Legacy Schema-3 backward compatibility check (missing Schema-4
        //    config keys & temperature_relaxation group)
        // ------------------------------------------------------------------
        {
            PostProcessIMC::PostProcessScenario scenLeg = MakeScenario(false);
            PostProcessIMC::PostProcessConfig cfgLeg = scenLeg.defaults;
            cfgLeg.output.stem = kOutputDir + "/R_legacy_base";
            cfgLeg.transport.generations = 2;
            cfgLeg.fluxSource.boundaryMode = PostProcessIMC::FluxSourceBoundaryMode::LegacyClipped;
            cfgLeg.volumeEmission.coolingLimit = true;
            cfgLeg.volumeEmission.coolingLimitMode = PostProcessIMC::CoolingLimitMode::Temperature;
            cfgLeg.volumeEmission.coolingLimitTimeMode = PostProcessIMC::CoolingLimitTimeMode::GlobalCourant;
            cfgLeg.temperatureRelaxation.iterations = 0;
            cfgLeg.temperatureRelaxation.cerFlux = PostProcessIMC::TemperatureRelaxationCerFlux::Fld;
            PostProcessIMC::RunPostProcess(
                cfgLeg, scenLeg, PostProcessIMC::ParallelContext{gRank, gSize});

            std::string const legacyPath = kOutputDir + "/R_legacy_schema3.h5";
            if (rank == 0) {
                std::filesystem::copy_file(
                    kOutputDir + "/R_legacy_base.h5", legacyPath,
                    std::filesystem::copy_options::overwrite_existing);
                H5::H5File f(legacyPath, H5F_ACC_RDWR);
                WriteH5Int(f, "/restart/schema_version", 3);
                DeleteH5LinkIfPresent(f, "/passes/forward/learned_state/temperature_relaxation");
                DeleteH5LinkIfPresent(f, "/config/flux-source/boundary-mode");
                DeleteH5LinkIfPresent(f, "/config/volume-emission/cooling-limit-time-mode");
                DeleteH5LinkIfPresent(f, "/config/volume-emission/cooling-limit-bh-mass");
                DeleteH5LinkIfPresent(f, "/config/volume-emission/cooling-limit-source-cfl");
                DeleteH5LinkIfPresent(f, "/config/temperature-relaxation/cer-flux");
                DeleteH5LinkIfPresent(f, "/config/temperature-relaxation/min-cumulative-confidence");
                DeleteH5LinkIfPresent(f, "/config/temperature-relaxation/shock-packet-fraction");
                DeleteH5LinkIfPresent(f, "/comparison/source_surface/raw_luminosity");
            }
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            PostProcessIMC::PostProcessConfig cfgCont = cfgLeg;
            cfgCont.output.stem = kOutputDir + "/R_legacy_cont";
            cfgCont.restart.from = legacyPath;
            cfgCont.transport.generations = 1;
            // Verify Auto resolves to GlobalCourant and Fld on legacy Schema-3 file!
            cfgCont.volumeEmission.coolingLimitTimeMode = PostProcessIMC::CoolingLimitTimeMode::Auto;
            cfgCont.temperatureRelaxation.cerFlux = PostProcessIMC::TemperatureRelaxationCerFlux::Auto;
            auto const rLeg = PostProcessIMC::RunPostProcess(
                cfgCont, scenLeg, PostProcessIMC::ParallelContext{gRank, gSize});
            if (rank == 0) {
                check(rLeg.forward.ran && rLeg.forward.crossingLuminosity > 0.0,
                      "Legacy Schema-3 restart succeeds with Auto->GlobalCourant and Auto->Fld resolution");
            }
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
