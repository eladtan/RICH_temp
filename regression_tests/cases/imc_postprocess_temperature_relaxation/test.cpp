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
#include <chrono>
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
#include <utility>
#include <vector>

#include <H5Cpp.h>
#include <H5Lpublic.h>

#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "source/3D/monte/MonteCarloManager3D.hpp"
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/postprocess/CoolingLimit.hpp"
#include "source/3D/radiation/postprocess/IMCPostProcess.hpp"
#include "source/3D/radiation/postprocess/PostProcessCommunication.hpp"
#include "source/3D/radiation/postprocess/PostProcessRestart.hpp"
#include "source/3D/radiation/postprocess/PostProcessRuntime.hpp"
#include "source/3D/radiation/postprocess/TemperatureRelaxation.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/boundary/RigidBoundary.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"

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

std::vector<double> MakeSyntheticGroupBoundaries()
{
    double const eV = 1.602176634e-12;
#if ENERGY_GROUPS_NUM == 4
    return {1e-3 * eV, 3.0 * eV, 10.0 * eV, 30.0 * eV, 1e4 * eV};
#else
    std::vector<double> bounds(ENERGY_GROUPS_NUM + 1);
    bounds[0] = 1e-3 * eV;
    bounds[ENERGY_GROUPS_NUM] = 1e4 * eV;
    for (size_t g = 1; g < ENERGY_GROUPS_NUM; ++g) {
        double const t = static_cast<double>(g - 1) /
            static_cast<double>(ENERGY_GROUPS_NUM - 2);
        bounds[g] = 1.0 * std::pow(100.0, t) * eV;
    }
    return bounds;
#endif
}

std::array<double, ENERGY_GROUPS_NUM> NonMonotonicSigmaAbs()
{
    std::array<double, ENERGY_GROUPS_NUM> out{};
#if ENERGY_GROUPS_NUM == 4
    out = {5.0e-14, 1.5e-13, 1.5e-9, 1.2e-9};
#else
    double const eV = 1.602176634e-12;
    auto const bounds = MakeSyntheticGroupBoundaries();
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const eCenter = std::sqrt(bounds[g] * bounds[g + 1]);
        if (eCenter < 3.0 * eV)
            out[g] = 5.0e-14;
        else if (eCenter < 10.0 * eV)
            out[g] = 1.5e-13;
        else if (eCenter < 30.0 * eV)
            out[g] = 1.5e-9;
        else
            out[g] = 1.2e-9;
    }
#endif
    return out;
}

std::array<double, ENERGY_GROUPS_NUM> NonMonotonicGroupFactors()
{
    std::array<double, ENERGY_GROUPS_NUM> out{};
#if ENERGY_GROUPS_NUM == 4
    out = {0.02, 0.05, 600.0, 400.0};
#else
    double const eV = 1.602176634e-12;
    auto const bounds = MakeSyntheticGroupBoundaries();
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const eCenter = std::sqrt(bounds[g] * bounds[g + 1]);
        if (eCenter < 3.0 * eV)
            out[g] = 0.02;
        else if (eCenter < 10.0 * eV)
            out[g] = 0.05;
        else if (eCenter < 30.0 * eV)
            out[g] = 600.0;
        else
            out[g] = 400.0;
    }
#endif
    return out;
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
        std::array<double, ENERGY_GROUPS_NUM> groupFactors = DefaultGroupAbsorptionFactors(),
        double absorptionKappa = kAbsorptionKappa,
        double scatteringKappa = kScatteringKappa)
        : multigroup_(multigroup),
          groupFactors_(groupFactors),
          absorptionKappa_(absorptionKappa),
          scatteringKappa_(scatteringKappa)
    {
        if (multigroup_) {
            energy_groups_boundary = MakeSyntheticGroupBoundaries();
            for (size_t g = 0; g + 1 < energy_groups_boundary.size(); ++g)
                energy_groups_center.push_back(
                    std::sqrt(energy_groups_boundary[g] * energy_groups_boundary[g + 1]));
        }
    }
    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    { return CalcPlanckOpacityAtTemperature(cell, cell.temperature); }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double) const override
    { return absorptionKappa_ * cell.density; }
    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    { return scatteringKappa_ * cell.density; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double) const override
    { return scatteringKappa_ * cell.density; }
    double CalcScatteringOpacity(ComputationalCell3D const& cell, double) const override
    { return scatteringKappa_ * cell.density; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double, double) const override
    { return scatteringKappa_ * cell.density; }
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
        double result = factor * absorptionKappa_ * cell.density;
        if (multigroup_ && !scaleFactors_.empty()) {
            auto const it = scaleFactors_.find(cell.ID);
            if (it == scaleFactors_.end())
                throw UniversalError("SyntheticOpacity: Cell ID not found in scaleFactors_");
            result *= it->second;
        }
        return result;
    }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    { return CG::speed_of_light / (3.0 * (absorptionKappa_ + scatteringKappa_) * cell.density); }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        return CG::speed_of_light /
            (3.0 * (CalcAbsorptionOpacity(cell, energy) + scatteringKappa_ * cell.density));
    }

private:
    bool multigroup_;
    std::array<double, ENERGY_GROUPS_NUM> groupFactors_;
    double absorptionKappa_;
    double scatteringKappa_;
    std::unordered_map<size_t, double> scaleFactors_;
    std::unordered_map<size_t, double> lastNonEmptyScaleFactors_;
    bool clearedBeforeApply_ = true;
    size_t applyWithoutClearCount_ = 0;
};

// Constant per-group absorption + scattering opacity in cm^-1 for direct
// non-monotonic subset-RW verification (tau(g0) < 0.2, tau(gHigh) > 500).
class ConstantNonMonotonicOpacity final : public OpacityCalculator
{
public:
    ConstantNonMonotonicOpacity(std::array<double, ENERGY_GROUPS_NUM> sigmaAbs, double sigmaScat)
        : sigmaAbs_(sigmaAbs), sigmaScat_(sigmaScat)
    {
        energy_groups_boundary = MakeSyntheticGroupBoundaries();
        for (size_t g = 0; g + 1 < energy_groups_boundary.size(); ++g)
            energy_groups_center.push_back(
                std::sqrt(energy_groups_boundary[g] * energy_groups_boundary[g + 1]));
    }
    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    { return CalcPlanckOpacityAtTemperature(cell, cell.temperature); }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const&, double T) const override
    {
        double const kT = CG::boltzmann_constant * T;
        double sum = 0.0;
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            double const a = energy_groups_boundary[g] / kT;
            double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
            double const bg = (b > a && a < 500.0) ? planck_integral::planck_integral(a, b) : 0.0;
            sum += sigmaAbs_[g] * bg;
        }
        return sum;
    }
    double CalcScatteringOpacity(ComputationalCell3D const&) const override { return sigmaScat_; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double) const override { return sigmaScat_; }
    double CalcScatteringOpacity(ComputationalCell3D const&, double) const override { return sigmaScat_; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double, double) const override { return sigmaScat_; }
    double CalcAbsorptionOpacity(ComputationalCell3D const&, double energy) const override
    { return sigmaAbs_[findGroup(energy)]; }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const&, double energy, double) const override
    { return sigmaAbs_[findGroup(energy)]; }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    { return CG::speed_of_light / (3.0 * (CalcPlanckOpacity(cell) + sigmaScat_)); }
    double CalcDiffusionCoefficient(ComputationalCell3D const&, double energy) const override
    { return CG::speed_of_light / (3.0 * (sigmaAbs_[findGroup(energy)] + sigmaScat_)); }

private:
    std::array<double, ENERGY_GROUPS_NUM> sigmaAbs_;
    double sigmaScat_;
};

// Two-region per-group (sigmaAbs, sigmaScat) opacity in cm^-1 keyed by cell.density:
// density < threshold -> region A, density >= threshold -> region B (MPI ghost-safe!).
// Leaves GetPortableAbsorptionLaw() == Unsupported so IMCDDMC.hpp runs directly.
class PerGroupTwoRegionOpacity final : public OpacityCalculator
{
public:
    PerGroupTwoRegionOpacity(
        std::array<double, ENERGY_GROUPS_NUM> absA,
        std::array<double, ENERGY_GROUPS_NUM> scatA,
        std::array<double, ENERGY_GROUPS_NUM> absB,
        std::array<double, ENERGY_GROUPS_NUM> scatB,
        double densityThreshold = 1.5e-12)
        : absA_(absA), scatA_(scatA), absB_(absB), scatB_(scatB), threshold_(densityThreshold)
    {
        energy_groups_boundary = MakeSyntheticGroupBoundaries();
        for (size_t g = 0; g + 1 < energy_groups_boundary.size(); ++g)
            energy_groups_center.push_back(
                std::sqrt(energy_groups_boundary[g] * energy_groups_boundary[g + 1]));
    }
    PerGroupTwoRegionOpacity(
        std::array<double, ENERGY_GROUPS_NUM> absUniform,
        std::array<double, ENERGY_GROUPS_NUM> scatUniform)
        : PerGroupTwoRegionOpacity(absUniform, scatUniform, absUniform, scatUniform, 1.0e99) {}

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    { return CalcPlanckOpacityAtTemperature(cell, cell.temperature); }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double T) const override
    {
        auto const& absArr = (cell.density < threshold_) ? absA_ : absB_;
        double const kT = CG::boltzmann_constant * std::max(T, 1.0);
        double sum = 0.0;
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            double const a = energy_groups_boundary[g] / kT;
            double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
            double const bg = (b > a && a < 500.0) ? planck_integral::planck_integral(a, b) : 0.0;
            sum += absArr[g] * bg;
        }
        return sum;
    }
    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    { return CalcScatteringOpacityAtTemperature(cell, cell.temperature); }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double T) const override
    {
        auto const& scatArr = (cell.density < threshold_) ? scatA_ : scatB_;
        double const kT = CG::boltzmann_constant * std::max(T, 1.0);
        double sum = 0.0;
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            double const a = energy_groups_boundary[g] / kT;
            double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
            double const bg = (b > a && a < 500.0) ? planck_integral::planck_integral(a, b) : 0.0;
            sum += scatArr[g] * bg;
        }
        return sum;
    }
    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
    { return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature); }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        auto const& scatArr = (cell.density < threshold_) ? scatA_ : scatB_;
        return scatArr[findGroup(energy)];
    }
    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    { return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature); }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        auto const& absArr = (cell.density < threshold_) ? absA_ : absB_;
        return absArr[findGroup(energy)];
    }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        double const sig = std::max(CalcPlanckOpacity(cell) + CalcScatteringOpacity(cell), 1.0e-30);
        return CG::speed_of_light / (3.0 * sig);
    }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        double const sig = std::max(
            CalcAbsorptionOpacity(cell, energy) + CalcScatteringOpacity(cell, energy), 1.0e-30);
        return CG::speed_of_light / (3.0 * sig);
    }

private:
    std::array<double, ENERGY_GROUPS_NUM> absA_;
    std::array<double, ENERGY_GROUPS_NUM> scatA_;
    std::array<double, ENERGY_GROUPS_NUM> absB_;
    std::array<double, ENERGY_GROUPS_NUM> scatB_;
    double threshold_;
};

template <typename PopControlPtr, typename BoundaryPtr>
MonteCarloManager3D MakeManager(Tessellation3D const& tess,
                                std::shared_ptr<RadiationIMC> const& physics,
                                PopControlPtr const& popCtrl,
                                BoundaryPtr const& boundary,
                                MonteCarloConfig const& mcCfg = MonteCarloConfig())
{
#ifdef RICH_MPI
    auto engine = imc_postprocess_tde::MakeCommunicationEngine(
        tess, mcCfg, imc_postprocess_tde::CommunicationMode::Auto, MPI_COMM_WORLD);
    return MonteCarloManager3D(tess, physics, popCtrl, boundary, mcCfg, std::move(engine));
#else
    return MonteCarloManager3D(tess, physics, popCtrl, boundary, mcCfg);
#endif
}

struct DirectNonMonotonicResult
{
    std::size_t ddmcSteps = 0;
    std::size_t rwSteps = 0;
    double tauG0 = 0.0;
    double tauGHigh = 0.0;
    double energyRelErr = 0.0;
    double lucyTempRelErr = 0.0;
    double elapsedSeconds = 0.0;
};

// Direct RadiationIMC test with non-monotonic opacity (tau(g0) < 0.2,
// tau(gHigh) > 500). With withDdmc=true, Tier-3 Fix #1B non-prefix bitmask
// Fleck=0 DDMC accelerates the absorption-trapped high groups; with withDdmc=false,
// subset-RW fallback handles them cleanly. When moving=false, runs a closed
// reflecting 4x4x4 cavity; when moving=true, runs a 7x7x7 uniform v = 0.02 c x_hat
// medium for a causally interior dt << 2*dx/c and evaluates comoving energy
// conservation and Lucy T_eq on the causally isolated 3x3x3 core.
DirectNonMonotonicResult RunDirectNonMonotonicSubsetRW(bool moving, bool withDdmc = true)
{
    double const c = CG::speed_of_light;
    double const aRad = CG::radiation_constant;
    double const tStar = 5.0e4;
    size_t const nSide = moving ? 7 : 4;
    double const dx = moving ? 2.0e12 : 1.0e12;
    double const halfL = 0.5 * static_cast<double>(nSide) * dx;
    double const dt = moving ? 5.0 : 200.0;
    Vector3D const vel = moving ? Vector3D(0.02 * c, 0.0, 0.0) : Vector3D(0.0, 0.0, 0.0);
    double const beta = abs(vel) / c;
    double const gamma = 1.0 / std::sqrt(1.0 - beta * beta);

    // Choose opacities so mean-chord tau = sigma * (2*dx/3) satisfies
    // tau(g0) ~ 0.04-0.08 < 0.2 and tau(gHigh) ~ 1000-2000 > 500.
    std::array<double, ENERGY_GROUPS_NUM> const sigmaAbs = NonMonotonicSigmaAbs();
    double const sigmaScat = 1.0e-14;
    auto opacity = std::make_shared<ConstantNonMonotonicOpacity>(sigmaAbs, sigmaScat);
    auto eos = std::static_pointer_cast<EquationOfState>(
        std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));

    Voronoi3D tess(Vector3D(-halfL, -halfL, -halfL), Vector3D(halfL, halfL, halfL));
    std::vector<Vector3D> points;
    points.reserve(nSide * nSide * nSide);
    std::vector<unsigned char> isCoreCell;
    isCoreCell.reserve(nSide * nSide * nSide);
    for (size_t ix = 0; ix < nSide; ++ix)
        for (size_t iy = 0; iy < nSide; ++iy)
            for (size_t iz = 0; iz < nSide; ++iz) {
                points.emplace_back(
                    -halfL + (static_cast<double>(ix) + 0.5) * dx,
                    -halfL + (static_cast<double>(iy) + 0.5) * dx,
                    -halfL + (static_cast<double>(iz) + 0.5) * dx);
                bool const core = !moving ||
                    (ix >= 2 && ix < nSide - 2 &&
                     iy >= 2 && iy < nSide - 2 &&
                     iz >= 2 && iz < nSide - 2);
                isCoreCell.push_back(core ? 1 : 0);
            }
    tess.Build(points);

    size_t const nCells = tess.GetPointNo();
    std::vector<ComputationalCell3D> cells(nCells);
    std::vector<Conserved3D> extensives(nCells);
    double const rho = 1.0e-12;
    for (size_t i = 0; i < nCells; ++i) {
        cells[i].ID = i;
        cells[i].density = rho;
        cells[i].temperature = tStar;
        cells[i].internal_energy = SpecificHeatF() * tStar;
        cells[i].pressure = (kGamma - 1.0) * rho * cells[i].internal_energy;
        cells[i].velocity = vel;
        cells[i].Erad = aRad * std::pow(tStar, 4) / rho;
        PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
    }

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 1;
    params.withMultigroupOpacity = true;
    params.withDDMC = withDdmc;
    params.withMultigroupDDMC = withDdmc;
    params.withRandomWalk = false; // subset-RW must lazily initialize randomWalk_
    params.withCompton = false;
    params.withHydro = false;
    params.noHydroFeedback = true;
    params.withEgTimeAvg = true;
    params.ddmcMinCellOpticalDepth = 2.0;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = dt;
    params.postProcess.transportTime = dt;
    params.postProcess.useCellVelocities = moving;
    params.postProcess.polarization.enabled = false;
    for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
        params.energyBoundaries[g] = opacity->energy_groups_boundary[g];
    params.energyBoundariesProvided = true;

    std::shared_ptr<STORM::BoundaryCondition<Vector3D, Tessellation3D>> boundary;
    if (moving)
        boundary = std::make_shared<VacuumBoundaryCondition<Vector3D, Tessellation3D>>(tess);
    else
        boundary = std::make_shared<RigidBoundaryCondition<Vector3D, Tessellation3D>>(tess);

    auto physics = std::make_shared<RadiationIMC>(
        tess, boundary, cells, extensives, eos, opacity, params);
    physics->setPostProcessForceFleckZero(true);
    auto popControl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
    MonteCarloConfig mcCfg;
    auto manager = MakeManager(tess, physics, popControl, boundary, mcCfg);

    // Precompute Planck fractions b_g(T_star) for stratified equilibrium seeding.
    double const kT = CG::boltzmann_constant * tStar;
    std::vector<double> bg(ENERGY_GROUPS_NUM, 0.0);
    double bgSum = 0.0;
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const a = opacity->energy_groups_boundary[g] / kT;
        double const b = std::min(opacity->energy_groups_boundary[g + 1] / kT, 500.0);
        bg[g] = planck_integral::planck_integral(a, b);
        bgSum += bg[g];
    }
    for (double& v : bg)
        v /= bgSum;

    // Seed equilibrium comoving blackbody packets in every cell.
    // For moving=true, tag packets born in the core cells via sourceCellID so we can
    // check exact comoving energy conservation on the causally isolated core set.
    size_t const packetsPerCell = moving ? 60 : 80;
    std::mt19937_64 rng(moving ? 20261215ULL : 20261214ULL);
    std::uniform_real_distribution<double> u01(1e-9, 1.0 - 1e-9);
    std::uniform_real_distribution<double> uPos(-0.45 * dx, 0.45 * dx);
    double const pi = 3.14159265358979323846;

    auto& particles = manager.getParticles();
    particles.clear();
    particles.reserve(nCells * packetsPerCell);

    double trackedInitComovingEnergy = 0.0;
    size_t nextId = 1;
    for (size_t i = 0; i < nCells; ++i) {
        double const vol = tess.GetVolume(i);
        double const eCellCo = aRad * std::pow(tStar, 4) * vol;
        double const wCo = eCellCo / static_cast<double>(packetsPerCell);
        Vector3D const center = tess.GetMeshPoint(i);

        for (size_t p = 0; p < packetsPerCell; ++p) {
            // Stratified group draw matching exact b_g(T_star).
            double const q = (static_cast<double>(p) + 0.5) / static_cast<double>(packetsPerCell);
            size_t g = ENERGY_GROUPS_NUM - 1;
            double acc = 0.0;
            for (size_t k = 0; k < ENERGY_GROUPS_NUM; ++k) {
                acc += bg[k];
                if (q <= acc) { g = k; break; }
            }
            double const eLo = opacity->energy_groups_boundary[g];
            double const eHi = std::nextafter(opacity->energy_groups_boundary[g + 1], eLo);
            double const freqCo = eLo + u01(rng) * (eHi - eLo);

            double const mu = 2.0 * u01(rng) - 1.0;
            double const sinT = std::sqrt(std::max(0.0, 1.0 - mu * mu));
            double const phi = 2.0 * pi * u01(rng);
            Vector3D const nCo(sinT * std::cos(phi), sinT * std::sin(phi), mu);

            Vector3D velLab = nCo * c;
            double freqLab = freqCo;
            double wLab = wCo;
            if (moving && beta > 0.0) {
                Vector3D const betaVec = vel * (1.0 / c);
                double const bn = ScalarProd(betaVec, nCo);
                double const boost = gamma * (1.0 + bn);
                Vector3D const nLab = (nCo + betaVec * (((gamma - 1.0) / (beta * beta)) * bn + gamma)) * (1.0 / boost);
                velLab = nLab * c;
                freqLab = freqCo * boost;
                wLab = wCo * boost;
            }

            STORM::Particle<Vector3D> part;
            part.id = nextId++;
            part.sourceCellID = isCoreCell[i] ? 1 : 0; // mark causally isolated core packets
            part.cellIndex = i;
            part.cellID = cells[i].ID;
            part.location = center + Vector3D(uPos(rng), uPos(rng), uPos(rng));
            part.velocity = velLab;
            part.frequency = freqLab;
            part.weight = wLab;
            part.initialWeight = wLab;
            part.timeLeft = dt;
            part.rngKey = 0x9E3779B97F4A7C15ULL ^ (part.id * 0xBF58476D1CE4E5B9ULL);
            part.rngCounter = 0;
            particles.push_back(part);

            if (isCoreCell[i])
                trackedInitComovingEnergy += wCo;
        }
    }

    auto const t0 = std::chrono::steady_clock::now();
    manager.step(cells, dt);
    double const elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    double trackedFinalComovingEnergy = 0.0;
    for (auto const& part : manager.getParticles()) {
        if (part.sourceCellID != 1)
            continue;
        double doppler = 1.0;
        if (moving && beta > 0.0) {
            Vector3D const nLab = normalize(part.velocity);
            doppler = gamma * (1.0 - ScalarProd(vel, nLab) / c);
        }
        trackedFinalComovingEnergy += part.weight * doppler;
    }

    // Average Eg_time_avg and Erad_time_avg over the core cells and evaluate Lucy T_eq.
    auto const& egAvg = physics->getEgTimeAvg();
    auto const& eradAvg = physics->getEradTimeAvg();
    std::vector<double> meanEg(ENERGY_GROUPS_NUM, 0.0);
    double meanErad = 0.0;
    size_t coreCount = 0;
    for (size_t i = 0; i < nCells; ++i) {
        if (!isCoreCell[i])
            continue;
        meanErad += eradAvg[i];
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            meanEg[g] += egAvg[i][g];
        ++coreCount;
    }
    meanErad /= static_cast<double>(coreCount);
    for (double& v : meanEg)
        v /= static_cast<double>(coreCount);

    std::vector<double> const sigmaVec(sigmaAbs.begin(), sigmaAbs.end());
    double const tLucy = imc_postprocess_tde::ComputeLucyEquilibriumTemperature(
        tStar, sigmaVec, bg, meanEg, meanErad);

    size_t gHigh = 0;
    for (size_t g = 1; g < ENERGY_GROUPS_NUM; ++g)
        if (sigmaAbs[g] > sigmaAbs[gHigh])
            gHigh = g;
    double const meanChord = (2.0 / 3.0) * dx;
    DirectNonMonotonicResult res;
    res.ddmcSteps = physics->getDDMCStepCount();
    res.rwSteps = physics->getRandomWalkStepCount();
    res.tauG0 = (sigmaAbs[0] + sigmaScat) * meanChord;
    res.tauGHigh = (sigmaAbs[gHigh] + sigmaScat) * meanChord;
    res.energyRelErr = RelDiff(trackedFinalComovingEnergy, trackedInitComovingEnergy);
    res.lucyTempRelErr = RelDiff(tLucy, tStar);
    res.elapsedSeconds = elapsed;
    return res;
}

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
    std::array<double, ENERGY_GROUPS_NUM> groupFactors = DefaultGroupAbsorptionFactors(),
    bool nonMonotonicEnvelope = false)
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
    scenario.factories.createMultigroupOpacity = [groupFactors, nonMonotonicEnvelope](PostProcessConfig::Input const&) {
        if (nonMonotonicEnvelope) {
            // Envelope density ~1e-13 g/cm^3, dx ~1.67e13 cm -> rho*dx ~1.67 g/cm^2:
            // g0 has tau_cell ~ 0.06 < 0.2 (disabling prefix-only DDMC),
            // high-energy groups have tau_cell ~ 1000 > 500 (activating subset-RW).
            return std::static_pointer_cast<OpacityCalculator>(
                std::make_shared<SyntheticOpacity>(
                    true, NonMonotonicGroupFactors(), 1.0, 0.02));
        }
        return std::static_pointer_cast<OpacityCalculator>(
            std::make_shared<SyntheticOpacity>(true, groupFactors));
    };
    scenario.factories.createGreyOpacity = [nonMonotonicEnvelope](PostProcessConfig::Input const&) {
        if (nonMonotonicEnvelope) {
            return std::static_pointer_cast<OpacityCalculator>(
                std::make_shared<SyntheticOpacity>(false, DefaultGroupAbsorptionFactors(), 0.2, 0.02));
        }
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
    PostProcessIMC::TemperatureRelaxationCerFlux cerFlux,
    bool nonMonotonicEnvelope = false,
    double radialVelocityOverC = 0.0)
{
    PostProcessIMC::PostProcessScenario scenario = MakeScenario(
        plantDecoupledHot, radialVelocityOverC, DefaultGroupAbsorptionFactors(), nonMonotonicEnvelope);
    PostProcessIMC::PostProcessConfig config = scenario.defaults;
    config.output.stem = kOutputDir + "/" + name;
    config.temperatureRelaxation.iterations = relaxIterations;
    config.temperatureRelaxation.packetsPerIteration = nonMonotonicEnvelope ? 60000 : 150000;
    config.temperatureRelaxation.damping = 0.5;
    config.temperatureRelaxation.minCrossings = 5.0;
    config.temperatureRelaxation.maxStepFactor = 2.0;
    config.temperatureRelaxation.maxLteRatio = 3.0;
    config.temperatureRelaxation.transportTime = 0.0;
    config.temperatureRelaxation.cerFlux = cerFlux;
    if (nonMonotonicEnvelope) {
        // In v3, FluxSourceSpectrumTemperature::Radiation freezes the reflective
        // CER re-emission temperature at the unrelaxed snapshot T_rad (~52.6k K),
        // which exceeds the relaxed LTE gas temperature (~36k K) and up-converts
        // reflected thin-band photons into the tau ~ 1e5 EUV band (absorbed in
        // Fleck=1 Phase C). Use Gas spectrum temperature on the non-monotonic
        // LTE test so reflective CER re-emission stays in detailed balance with
        // the relaxed LTE gas (matching RICH_trelax_master's relaxed-Erad CER).
        config.fluxSource.spectrumTemperature =
            PostProcessIMC::FluxSourceSpectrumTemperature::Gas;
    }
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

        // Auto packet-count scaling checks: max(25 * N_cer, ceil(300 * N_outside^(2/3)))
        size_t const pktSmall = ComputeAutoTemperatureRelaxationPackets(1400, 120);
        size_t const pktSnap151 = ComputeAutoTemperatureRelaxationPackets(588243, 74400);
        size_t const pktSnap249 = ComputeAutoTemperatureRelaxationPackets(764458, 81500);
        size_t const pktHuge = ComputeAutoTemperatureRelaxationPackets(10000000, 500000);
        size_t const pktCerFloor = ComputeAutoTemperatureRelaxationPackets(1000, 10000);
        size_t const pktZero = ComputeAutoTemperatureRelaxationPackets(0, 0);
        check(pktSmall >= 37000 && pktSmall <= 38000,
              "Auto packet scaling on 1.4k-cell test mesh (" + std::to_string(pktSmall) + ")");
        check(pktSnap151 >= 2000000 && pktSnap151 <= 2200000,
              "Auto packet scaling on snap_151 size (" + std::to_string(pktSnap151) + ")");
        check(pktSnap249 >= 2400000 && pktSnap249 <= 2600000,
              "Auto packet scaling on snap_full_249 size (" + std::to_string(pktSnap249) + ")");
        check(pktHuge >= 13500000 && pktHuge <= 14500000,
              "Auto packet scaling scales smoothly to 10M-cell run (" + std::to_string(pktHuge) + ")");
        check(pktCerFloor == 250000,
              "Auto packet scaling enforces 25 * CER_cells floor (" + std::to_string(pktCerFloor) + ")");
        check(pktZero == 25,
              "Auto packet scaling handles degenerate zero counts safely (" + std::to_string(pktZero) + ")");

        // ObserverAdapter::minDistanceToSurface forwarding check (subset-RW observer guard)
        {
            auto obs = std::make_shared<SphericalObserver>(
                Vector3D(1.0, 2.0, -3.0), 10.0, 8, MakeSyntheticGroupBoundaries());
            RadiationIMC::ObserverAdapter adapter(obs);
            double const dIn = adapter.minDistanceToSurface(Vector3D(4.0, 2.0, -3.0));
            double const dOut = adapter.minDistanceToSurface(Vector3D(1.0, 15.0, -3.0));
            check(RelDiff(dIn, 7.0) < 1e-12 && RelDiff(dOut, 3.0) < 1e-12,
                  "ObserverAdapter::minDistanceToSurface forwards |r - R_obs| for subset-RW observer guard");
        }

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

        // R_auto: pure library auto defaults on a grey snapshot (opacity=auto -> none,
        // iterations=auto -> 8, packetsPerIteration=0 -> auto-scaled,
        // cerFlux=auto -> hydro on NetReflective).
        PostProcessIMC::PostProcessResult RAuto;
        {
            PostProcessIMC::PostProcessScenario autoScenario = MakeScenario(false);
            PostProcessIMC::PostProcessConfig autoConfig = autoScenario.defaults;
            autoConfig.output.stem = kOutputDir + "/R_auto_defaults";
            autoConfig.opacityScaling.mode = PostProcessIMC::OpacityScaleMode::Auto;
            autoConfig.temperatureRelaxation = PostProcessIMC::PostProcessConfig::TemperatureRelaxation{};
            RAuto = PostProcessIMC::RunPostProcess(
                autoConfig, autoScenario, PostProcessIMC::ParallelContext{gRank, gSize});
        }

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

            // Pure library auto defaults on grey snapshot
            double const lAutoOut = RAuto.temperatureRelaxation.finalLuminosityOut;
            double const lAutoMg = RAuto.forward.crossingLuminosity;
            double const lAutoGrey = RAuto.grey.crossingLuminosity;
            check(RAuto.temperatureRelaxation.applied &&
                  RAuto.temperatureRelaxation.iterations ==
                      PostProcessIMC::kDefaultAutoTemperatureRelaxationIterations,
                  "R_auto grey snapshot enables default auto iterations (" +
                  std::to_string(RAuto.temperatureRelaxation.iterations) + ")");
            check(RAuto.temperatureRelaxation.targetPacketsPerIteration >= 20000 &&
                  RAuto.temperatureRelaxation.targetPacketsPerIteration <= 100000,
                  "R_auto scales packets/iter automatically to mesh size (" +
                  std::to_string(RAuto.temperatureRelaxation.targetPacketsPerIteration) + ")");
            double const rAutoMgToPhaseB = (lAutoOut > 0.0) ? (lAutoMg / lAutoOut) : 0.0;
            check(rAutoMgToPhaseB > 0.65 && rAutoMgToPhaseB < 1.45,
                  "R_auto default Fleck=1 L_MG agrees with Phase B L_out (ratio = " +
                  std::to_string(rAutoMgToPhaseB) + ")");
            double const greyRelAuto = RelDiff(lAutoGrey, l0Grey);
            check(greyRelAuto < 0.12,
                  "R_auto grey pass matches R0 grey pass after restore (rel = " +
                  std::to_string(greyRelAuto) + ")");
        }

        // ------------------------------------------------------------------
        // 2A. Direct non-monotonic opacity checks: Fix #1B bitmask DDMC (static & moving)
        //     + explicit subset-RW fallback check (withDDMC=false)
        // ------------------------------------------------------------------
        if (gSize == 1) {
            auto const nmStatic = RunDirectNonMonotonicSubsetRW(false, true);
            auto const nmMoving = RunDirectNonMonotonicSubsetRW(true, true);
            auto const nmRwFallback = RunDirectNonMonotonicSubsetRW(false, false);

#if defined(__SANITIZE_ADDRESS__)
            double const kMaxDirectSeconds = 30.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
            double const kMaxDirectSeconds = 30.0;
#else
            double const kMaxDirectSeconds = 5.0;
#endif
#else
            double const kMaxDirectSeconds = 5.0;
#endif

            metrics << "nonmono_static tau0 " << nmStatic.tauG0
                    << " tauHigh " << nmStatic.tauGHigh
                    << " ddmc_steps " << nmStatic.ddmcSteps
                    << " rw_steps " << nmStatic.rwSteps
                    << " energy_rel " << nmStatic.energyRelErr
                    << " lucy_rel " << nmStatic.lucyTempRelErr
                    << " sec " << nmStatic.elapsedSeconds << "\n";
            metrics << "nonmono_moving tau0 " << nmMoving.tauG0
                    << " tauHigh " << nmMoving.tauGHigh
                    << " ddmc_steps " << nmMoving.ddmcSteps
                    << " rw_steps " << nmMoving.rwSteps
                    << " energy_rel " << nmMoving.energyRelErr
                    << " lucy_rel " << nmMoving.lucyTempRelErr
                    << " sec " << nmMoving.elapsedSeconds << "\n";
            metrics << "nonmono_rw_fallback ddmc_steps " << nmRwFallback.ddmcSteps
                    << " rw_steps " << nmRwFallback.rwSteps
                    << " energy_rel " << nmRwFallback.energyRelErr
                    << " lucy_rel " << nmRwFallback.lucyTempRelErr << "\n";

            check(nmStatic.tauG0 < 0.2 && nmStatic.tauGHigh > 500.0,
                  "Non-monotonic static regime: tau(g0)=" + std::to_string(nmStatic.tauG0) +
                  " < 0.2, tau(gHigh)=" + std::to_string(nmStatic.tauGHigh) + " > 500");
            check(nmStatic.ddmcSteps > 0,
                  "Non-monotonic static: bitmask Fleck=0 DDMC fired on absorption-trapped high groups (ddmc=" +
                  std::to_string(nmStatic.ddmcSteps) + ", rw=" + std::to_string(nmStatic.rwSteps) + ")");
            check(nmStatic.energyRelErr < 1e-12,
                  "Non-monotonic static: exact energy conservation (rel=" +
                  std::to_string(nmStatic.energyRelErr) + ")");
            check(nmStatic.lucyTempRelErr < 0.01,
                  "Non-monotonic static: Lucy T_eq matches analytic T_star < 1% (rel=" +
                  std::to_string(nmStatic.lucyTempRelErr) + ")");
            check(nmStatic.elapsedSeconds < kMaxDirectSeconds,
                  "Non-monotonic static: fast completion (" +
                  std::to_string(nmStatic.elapsedSeconds) + " s)");

            check(nmMoving.tauG0 < 0.2 && nmMoving.tauGHigh > 500.0,
                  "Non-monotonic moving regime: tau(g0)=" + std::to_string(nmMoving.tauG0) +
                  " < 0.2, tau(gHigh)=" + std::to_string(nmMoving.tauGHigh) + " > 500");
            check(nmMoving.ddmcSteps > 0,
                  "Non-monotonic moving: bitmask Fleck=0 DDMC fired on absorption-trapped high groups (ddmc=" +
                  std::to_string(nmMoving.ddmcSteps) + ", rw=" + std::to_string(nmMoving.rwSteps) + ")");
            check(nmMoving.energyRelErr < 1e-12,
                  "Non-monotonic moving: exact comoving energy conservation (rel=" +
                  std::to_string(nmMoving.energyRelErr) + ")");
            check(nmMoving.lucyTempRelErr < 0.01,
                  "Non-monotonic moving: Lucy T_eq matches analytic T_star < 1% (rel=" +
                  std::to_string(nmMoving.lucyTempRelErr) + ")");
            check(nmMoving.elapsedSeconds < kMaxDirectSeconds,
                  "Non-monotonic moving: fast completion (" +
                  std::to_string(nmMoving.elapsedSeconds) + " s)");

            check(nmRwFallback.ddmcSteps == 0 && nmRwFallback.rwSteps > 0 &&
                  nmRwFallback.energyRelErr < 1e-12 && nmRwFallback.lucyTempRelErr < 0.01,
                  "Non-monotonic withDDMC=false: subset-RW fallback fires cleanly (rw=" +
                  std::to_string(nmRwFallback.rwSteps) + ", lucy_rel=" +
                  std::to_string(nmRwFallback.lucyTempRelErr) + ")");
        }

        // ------------------------------------------------------------------
        // 2B. End-to-end 3D spherical RunPostProcess with non-monotonic opacity
        // ------------------------------------------------------------------
        {
            auto const tNm0 = std::chrono::steady_clock::now();
            auto const R3 = RunCase("R3_nonmono_static", false, 7, TemperatureRelaxationCerFlux::Hydro, true, 0.0);
            auto const R4 = RunCase("R4_nonmono_moving", false, 7, TemperatureRelaxationCerFlux::Hydro, true, 0.02);
            double const nmE2eSeconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - tNm0).count();

            if (rank == 0) {
                double const l3In = R3.temperatureRelaxation.finalLuminosityIn;
                double const l3Out = R3.temperatureRelaxation.finalLuminosityOut;
                double const l3Mg = R3.forward.crossingLuminosity;
                double const l4In = R4.temperatureRelaxation.finalLuminosityIn;
                double const l4Out = R4.temperatureRelaxation.finalLuminosityOut;
                double const l4Mg = R4.forward.crossingLuminosity;

                metrics << "R3_nonmono rw_steps " << R3.temperatureRelaxation.totalSubsetRandomWalkSteps
                        << " L_in " << l3In << " L_out " << l3Out << " L_MG " << l3Mg
                        << " timed_out " << R3.temperatureRelaxation.finalTimedOutFraction << "\n"
                        << "R4_nonmono rw_steps " << R4.temperatureRelaxation.totalSubsetRandomWalkSteps
                        << " L_in " << l4In << " L_out " << l4Out << " L_MG " << l4Mg
                        << " timed_out " << R4.temperatureRelaxation.finalTimedOutFraction
                        << " e2e_sec " << nmE2eSeconds << "\n";

                check(R3.temperatureRelaxation.applied && R3.temperatureRelaxation.updatedCells > 0,
                      "R3 non-monotonic static end-to-end applied relaxation cleanly (rw_steps=" +
                      std::to_string(R3.temperatureRelaxation.totalSubsetRandomWalkSteps) + ")");
                check(R3.temperatureRelaxation.finalTimedOutFraction < 0.05,
                      "R3 non-monotonic static timed_out < 5% (got " +
                      std::to_string(R3.temperatureRelaxation.finalTimedOutFraction) + ")");
                double const r3Cons = (l3In > 0.0) ? (l3Out / l3In) : 0.0;
                check(r3Cons > 0.85 && r3Cons < 1.15,
                      "R3 non-monotonic static Phase B conserves CER flux (L_out/L_in=" +
                      std::to_string(r3Cons) + ")");
                double const r3MgRatio = (l3Out > 0.0) ? (l3Mg / l3Out) : 0.0;
                check(r3MgRatio > 0.65 && r3MgRatio < 1.45,
                      "R3 non-monotonic static Phase C L_MG agrees with Phase B (ratio=" +
                      std::to_string(r3MgRatio) + ")");

                check(R4.temperatureRelaxation.applied && R4.temperatureRelaxation.updatedCells > 0,
                      "R4 non-monotonic moving end-to-end applied relaxation cleanly (rw_steps=" +
                      std::to_string(R4.temperatureRelaxation.totalSubsetRandomWalkSteps) + ")");
                check(R4.temperatureRelaxation.finalTimedOutFraction < 0.05,
                      "R4 non-monotonic moving timed_out < 5% (got " +
                      std::to_string(R4.temperatureRelaxation.finalTimedOutFraction) + ")");
                double const r4Cons = (l4In > 0.0) ? (l4Out / l4In) : 0.0;
                check(r4Cons > 0.60 && r4Cons < 1.15,
                      "R4 non-monotonic moving Phase B has bounded comoving flux ratio (L_out/L_in=" +
                      std::to_string(r4Cons) + ")");
                double const r4MgRatio = (l4Out > 0.0) ? (l4Mg / l4Out) : 0.0;
                check(r4MgRatio > 0.65 && r4MgRatio < 1.45,
                      "R4 non-monotonic moving Phase C L_MG agrees with Phase B (ratio=" +
                      std::to_string(r4MgRatio) + ")");
            }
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
            cfgLeg.temperatureRelaxation.packetsPerIteration = 0;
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
                DeleteH5LinkIfPresent(f, "/config/temperature-relaxation/iterations");
                DeleteH5LinkIfPresent(f, "/config/temperature-relaxation/packets-per-iteration");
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
            // Verify Auto resolves to GlobalCourant, Fld, and 0 iterations on legacy Schema-3 file!
            cfgCont.volumeEmission.coolingLimitTimeMode = PostProcessIMC::CoolingLimitTimeMode::Auto;
            cfgCont.temperatureRelaxation.iterations = PostProcessIMC::kAutoTemperatureRelaxationIterations;
            cfgCont.temperatureRelaxation.packetsPerIteration = 0;
            cfgCont.temperatureRelaxation.cerFlux = PostProcessIMC::TemperatureRelaxationCerFlux::Auto;
            auto const rLeg = PostProcessIMC::RunPostProcess(
                cfgCont, scenLeg, PostProcessIMC::ParallelContext{gRank, gSize});
            if (rank == 0) {
                check(rLeg.forward.ran && rLeg.forward.crossingLuminosity > 0.0 &&
                      !rLeg.temperatureRelaxation.applied,
                      "Legacy Schema-3 restart succeeds with Auto->GlobalCourant, Auto->Fld, and Auto->0 iterations resolution");
            }
        }

        // ------------------------------------------------------------------
        // 6. Tier-3 Fix #1A: IMCDDMC Eg_time_avg_ dwell weighting (bg, NOT sa*bg)
        //    with strongly non-uniform opacity (g3/g0 = 1000x >> 10) -> exact Lucy T_eq,
        //    plus sa == 0 pure-scattering exclusion guard
        // ------------------------------------------------------------------
        if (gSize == 1) {
            double const c = CG::speed_of_light;
            double const aRad = CG::radiation_constant;
            double const tStarDdmc = 5.0e4;
            size_t const nSide = 4;
            double const dx = 1.0e12;
            double const halfL = 0.5 * static_cast<double>(nSide) * dx;
            double const dt = 100.0; // c * sigma_a[0] * dt = 300 >> 1 -> thermalized wTh -> 1
            // All 4 groups have tau_a >= 66 >> 15 and g3/g0 = 1000x!
            std::array<double, ENERGY_GROUPS_NUM> const sigAbs = {1.0e-10, 5.0e-10, 1.0e-8, 1.0e-7};
            std::array<double, ENERGY_GROUPS_NUM> const sigScat = {1.0e-14, 1.0e-14, 1.0e-14, 1.0e-14};
            auto opacity = std::make_shared<PerGroupTwoRegionOpacity>(sigAbs, sigScat);
            auto eos = std::static_pointer_cast<EquationOfState>(
                std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));

            Voronoi3D tess(Vector3D(-halfL, -halfL, -halfL), Vector3D(halfL, halfL, halfL));
            std::vector<Vector3D> pts;
            for (size_t ix = 0; ix < nSide; ++ix)
                for (size_t iy = 0; iy < nSide; ++iy)
                    for (size_t iz = 0; iz < nSide; ++iz)
                        pts.emplace_back(
                            -halfL + (static_cast<double>(ix) + 0.5) * dx,
                            -halfL + (static_cast<double>(iy) + 0.5) * dx,
                            -halfL + (static_cast<double>(iz) + 0.5) * dx);
            tess.Build(pts);
            size_t const nCells = tess.GetPointNo();
            std::vector<ComputationalCell3D> cells(nCells);
            std::vector<Conserved3D> extensives(nCells);
            for (size_t i = 0; i < nCells; ++i) {
                cells[i].ID = i;
                cells[i].density = 1.0e-12;
                cells[i].temperature = tStarDdmc;
                cells[i].internal_energy = SpecificHeatF() * tStarDdmc;
                cells[i].pressure = (kGamma - 1.0) * cells[i].density * cells[i].internal_energy;
                cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
                cells[i].Erad = aRad * std::pow(tStarDdmc, 4) / cells[i].density;
                PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
            }

            RadiationIMCParameters params;
            params.newPhotonsPerCell = 1;
            params.withMultigroupOpacity = true;
            params.withDDMC = true;
            params.withMultigroupDDMC = true;
            params.withRandomWalk = false;
            params.withCompton = false;
            params.withHydro = false;
            params.noHydroFeedback = true;
            params.withEgTimeAvg = true;
            params.ddmcMinCellOpticalDepth = 15.0;
            params.postProcess.enabled = true;
            params.postProcess.sourceDt = dt;
            params.postProcess.transportTime = dt;
            params.postProcess.useCellVelocities = false;
#ifdef MONTECARLO_POLARIZATION
            params.withPolarization = false;
            params.postProcess.polarization.enabled = false;
#endif
            for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
                params.energyBoundaries[g] = opacity->energy_groups_boundary[g];
            params.energyBoundariesProvided = true;

            auto boundary = std::make_shared<RigidBoundaryCondition<Vector3D, Tessellation3D>>(tess);
            auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
            physics->setPostProcessForceFleckZero(true);
            auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
            auto manager = MakeManager(tess, physics, popCtrl, boundary);

            double const kT = CG::boltzmann_constant * tStarDdmc;
            std::vector<double> bg(ENERGY_GROUPS_NUM, 0.0);
            double bgSum = 0.0;
            for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                double const a = opacity->energy_groups_boundary[g] / kT;
                double const b = std::min(opacity->energy_groups_boundary[g + 1] / kT, 500.0);
                bg[g] = planck_integral::planck_integral(a, b);
                bgSum += bg[g];
            }
            for (double& v : bg) v /= bgSum;

            std::mt19937_64 rng(20264001ULL);
            std::uniform_real_distribution<double> u01(1e-6, 1.0 - 1e-6);
            std::uniform_real_distribution<double> uPos(-0.4 * dx, 0.4 * dx);
            auto& particles = manager.getParticles();
            particles.clear();
            size_t pid = 1;
            size_t const ppc = 40;
            for (size_t i = 0; i < nCells; ++i) {
                double const w = (aRad * std::pow(tStarDdmc, 4) * tess.GetVolume(i)) / static_cast<double>(ppc);
                Vector3D const ctr = tess.GetMeshPoint(i);
                for (size_t p = 0; p < ppc; ++p) {
                    double const q = (static_cast<double>(p) + 0.5) / static_cast<double>(ppc);
                    size_t g = ENERGY_GROUPS_NUM - 1;
                    double acc = 0.0;
                    for (size_t k = 0; k < ENERGY_GROUPS_NUM; ++k) {
                        acc += bg[k];
                        if (q <= acc) { g = k; break; }
                    }
                    double const freq = opacity->energy_groups_boundary[g] +
                        u01(rng) * (opacity->energy_groups_boundary[g + 1] - opacity->energy_groups_boundary[g]);
                    double const mu = 2.0 * u01(rng) - 1.0;
                    double const sinT = std::sqrt(std::max(0.0, 1.0 - mu * mu));
                    double const phi = 2.0 * 3.14159265358979323846 * u01(rng);
                    STORM::Particle<Vector3D> pt;
                    pt.id = pid++;
                    pt.sourceCellID = i;
                    pt.cellIndex = i;
                    pt.cellID = cells[i].ID;
                    pt.location = ctr + Vector3D(uPos(rng), uPos(rng), uPos(rng));
                    pt.velocity = Vector3D(sinT * std::cos(phi), sinT * std::sin(phi), mu) * c;
                    pt.frequency = freq;
                    pt.weight = w;
                    pt.initialWeight = w;
                    pt.timeLeft = dt;
                    pt.rngKey = 0x9E3779B97F4A7C15ULL ^ (pt.id * 0xBF58476D1CE4E5B9ULL);
                    pt.rngCounter = 0;
                    particles.push_back(pt);
                }
            }

            manager.step(cells, dt);

            auto const& egAvg = physics->getEgTimeAvg();
            auto const& eradAvg = physics->getEradTimeAvg();
            std::vector<double> meanEg(ENERGY_GROUPS_NUM, 0.0);
            double meanErad = 0.0;
            for (size_t i = 0; i < nCells; ++i) {
                meanErad += eradAvg[i];
                for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                    meanEg[g] += egAvg[i][g];
            }
            meanErad /= static_cast<double>(nCells);
            double egSum = 0.0;
            for (double& v : meanEg) {
                v /= static_cast<double>(nCells);
                egSum += v;
            }
            double maxBgFracDiff = 0.0;
            for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                maxBgFracDiff = std::max(maxBgFracDiff, std::abs(meanEg[g] / egSum - bg[g]));

            std::vector<double> const sigmaVec(sigAbs.begin(), sigAbs.end());
            double const tLucy = ComputeLucyEquilibriumTemperature(
                tStarDdmc, sigmaVec, bg, meanEg, meanErad);
            double const lucyRel = RelDiff(tLucy, tStarDdmc);

            // Compare against the old buggy sa*bg spectrum to confirm this test discriminates strongly.
            double saBgSum = 0.0;
            for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                saBgSum += sigAbs[g] * bg[g];
            double const buggyG3Frac = (sigAbs[3] * bg[3]) / saBgSum;
            double const actualG3Frac = meanEg[3] / egSum;

            check(physics->getDDMCStepCount() > 0 &&
                  maxBgFracDiff < 0.02 &&
                  std::abs(actualG3Frac - buggyG3Frac) > 0.20 &&
                  lucyRel < 0.01,
                  "Fix #1A IMCDDMC Eg_time_avg_ matches bg (maxFracDiff=" + std::to_string(maxBgFracDiff) +
                  ", g3=" + std::to_string(actualG3Frac) + " vs buggy_sa_bg=" + std::to_string(buggyG3Frac) +
                  ") and recovers exact Lucy T_eq (rel=" + std::to_string(lucyRel) + ")");

            // Pure-scattering sa == 0 guard in prefix DDMC (Fleck=1 with high scattering on g1, sa[1]=0):
            // inject ONLY in absorbing g0 and verify Eg_time_avg_[g1] == 0.0!
            {
                std::array<double, ENERGY_GROUPS_NUM> const absGuard = {1.0e-10, 0.0, 1.0e-10, 1.0e-10};
                std::array<double, ENERGY_GROUPS_NUM> const scatGuard = {1.0e-14, 1.0e-10, 1.0e-14, 1.0e-14};
                auto opGuard = std::make_shared<PerGroupTwoRegionOpacity>(absGuard, scatGuard);
                auto physGuard = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opGuard, params);
                physGuard->setPostProcessForceFleckZero(false); // prefix DDMC includes g0, g1, g2, g3
                auto mgrGuard = MakeManager(tess, physGuard, popCtrl, boundary);
                auto& pG = mgrGuard.getParticles();
                pG.clear();
                for (size_t i = 0; i < nCells; ++i) {
                    STORM::Particle<Vector3D> pt;
                    pt.id = i + 1;
                    pt.sourceCellID = i;
                    pt.cellIndex = i;
                    pt.cellID = cells[i].ID;
                    pt.location = tess.GetMeshPoint(i);
                    pt.velocity = Vector3D(c, 0.0, 0.0);
                    pt.frequency = 0.5 * (opGuard->energy_groups_boundary[0] + opGuard->energy_groups_boundary[1]);
                    pt.weight = 1.0e40;
                    pt.initialWeight = 1.0e40;
                    pt.timeLeft = dt;
                    pt.rngKey = 0xA5A5A5A5ULL ^ (pt.id * 0xBF58476D1CE4E5B9ULL);
                    pt.rngCounter = 0;
                    pG.push_back(pt);
                }
                mgrGuard.step(cells, dt);
                double sumG1 = 0.0;
                double sumG0 = 0.0;
                for (size_t i = 0; i < nCells; ++i) {
                    sumG0 += physGuard->getEgTimeAvg()[i][0];
                    sumG1 += physGuard->getEgTimeAvg()[i][1];
                }
                check(physGuard->getDDMCStepCount() > 0 && sumG0 > 0.0 && sumG1 == 0.0,
                      "Fix #1A IMCDDMC sa>0 guard keeps pure-scattering g1 at Eg_time_avg==0 (g1=" +
                      std::to_string(sumG1) + ")");
            }
        }

        // ------------------------------------------------------------------
        // 7. Tier-3 Fix #1B: Non-prefix absorption-trapped bitmask Fleck=0 DDMC
        //    7a: thin g0/g1, absorption-trapped g2 (tau_a>=15), pure-scattering g3 (tau_s>=15, tau_a<<1)
        //    7b: bidirectional per-run adiabatic shift on disjoint mask {1, 3} (div v > 0 & div v < 0)
        //    7c: partial-overlap neighbor face reciprocity & frequency resampling (serial + MPI!)
        // ------------------------------------------------------------------
        if (gSize == 1) {
            double const c = CG::speed_of_light;
            double const aRad = CG::radiation_constant;
            double const tCell = 5.0e4;

            // --- 7a: Absorption-trapped admission & zero X-ray destruction ---
            {
                size_t const nSide = 4;
                double const dx = 1.0e12; // mean chord = 2/3 dx = 6.67e11 cm
                double const halfL = 0.5 * static_cast<double>(nSide) * dx;
                // g0, g1: thin (tau_T < 0.2)
                // g2: absorption-trapped (tau_a ~ 100 >= 15, tau_eff ~ 100 >= 5) -> MUST enter DDMC
                // g3: pure-scattering X-ray (tau_s ~ 30 >= 15, tau_a ~ 6.7e-4, tau_eff ~ 0.14 < 5) -> MUST stay out!
                std::array<double, ENERGY_GROUPS_NUM> const abs7a = {1.0e-13, 2.0e-13, 1.5e-10, 1.0e-15};
                std::array<double, ENERGY_GROUPS_NUM> const scat7a = {1.0e-14, 1.0e-14, 1.0e-14, 4.5e-11};
                auto op7a = std::make_shared<PerGroupTwoRegionOpacity>(abs7a, scat7a);
                auto eos = std::static_pointer_cast<EquationOfState>(
                    std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));

                Voronoi3D tess(Vector3D(-halfL, -halfL, -halfL), Vector3D(halfL, halfL, halfL));
                std::vector<Vector3D> pts;
                for (size_t ix = 0; ix < nSide; ++ix)
                    for (size_t iy = 0; iy < nSide; ++iy)
                        for (size_t iz = 0; iz < nSide; ++iz)
                            pts.emplace_back(
                                -halfL + (static_cast<double>(ix) + 0.5) * dx,
                                -halfL + (static_cast<double>(iy) + 0.5) * dx,
                                -halfL + (static_cast<double>(iz) + 0.5) * dx);
                tess.Build(pts);
                size_t const nCells = tess.GetPointNo();
                std::vector<ComputationalCell3D> cells(nCells);
                std::vector<Conserved3D> extensives(nCells);
                for (size_t i = 0; i < nCells; ++i) {
                    cells[i].ID = i;
                    cells[i].density = 1.0e-12;
                    cells[i].temperature = tCell;
                    cells[i].internal_energy = SpecificHeatF() * tCell;
                    cells[i].pressure = (kGamma - 1.0) * cells[i].density * cells[i].internal_energy;
                    cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
                    cells[i].Erad = aRad * std::pow(tCell, 4) / cells[i].density;
                    PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
                }

                auto runGroupProbe = [&](std::vector<size_t> const& groups, double dtStep,
                                         size_t& ddmcStepsOut, double& g3SurvivalFracOut) {
                    RadiationIMCParameters params;
                    params.newPhotonsPerCell = 1;
                    params.withMultigroupOpacity = true;
                    params.withDDMC = true;
                    params.withMultigroupDDMC = true;
                    params.withRandomWalk = false;
                    params.withCompton = false;
                    params.withHydro = false;
                    params.noHydroFeedback = true;
                    params.withEgTimeAvg = true;
                    params.ddmcMinCellOpticalDepth = 15.0;
                    params.postProcess.enabled = true;
                    params.postProcess.sourceDt = dtStep;
                    params.postProcess.transportTime = dtStep;
                    params.postProcess.useCellVelocities = false;
#ifdef MONTECARLO_POLARIZATION
                    params.withPolarization = false;
                    params.postProcess.polarization.enabled = false;
#endif
                    for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
                        params.energyBoundaries[g] = op7a->energy_groups_boundary[g];
                    params.energyBoundariesProvided = true;

                    auto boundary = std::make_shared<RigidBoundaryCondition<Vector3D, Tessellation3D>>(tess);
                    auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, op7a, params);
                    physics->setPostProcessForceFleckZero(true);
                    auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
                    auto manager = MakeManager(tess, physics, popCtrl, boundary);

                    auto& ps = manager.getParticles();
                    ps.clear();
                    size_t pid = 1;
                    size_t nG3Init = 0;
                    for (size_t i = 0; i < nCells; ++i) {
                        for (size_t g : groups) {
                            STORM::Particle<Vector3D> pt;
                            pt.id = pid++;
                            pt.sourceCellID = g;
                            pt.cellIndex = i;
                            pt.cellID = cells[i].ID;
                            pt.location = tess.GetMeshPoint(i);
                            pt.velocity = Vector3D(c, 0.0, 0.0);
                            pt.frequency = std::sqrt(op7a->energy_groups_boundary[g] * op7a->energy_groups_boundary[g + 1]);
                            pt.weight = 1.0e40;
                            pt.initialWeight = 1.0e40;
                            pt.timeLeft = dtStep;
                            pt.rngKey = 0x123456789ABCDEFULL ^ (pt.id * 0xBF58476D1CE4E5B9ULL);
                            pt.rngCounter = 0;
                            ps.push_back(pt);
                            if (g == 3)
                                ++nG3Init;
                        }
                    }
                    manager.step(cells, dtStep);
                    ddmcStepsOut = physics->getDDMCStepCount();
                    size_t nG3Survived = 0;
                    for (auto const& pt : manager.getParticles()) {
                        if (pt.sourceCellID == 3 &&
                            pt.frequency >= op7a->energy_groups_boundary[3])
                            ++nG3Survived;
                    }
                    g3SurvivalFracOut = (nG3Init > 0)
                        ? (static_cast<double>(nG3Survived) / static_cast<double>(nG3Init)) : 1.0;
                };

                size_t ddmcG2 = 0, ddmcG03 = 0;
                double g3Dummy = 0.0, g3Survival = 0.0;
                runGroupProbe({2}, 20.0, ddmcG2, g3Dummy);
                runGroupProbe({0, 3}, 5.0, ddmcG03, g3Survival);
                check(ddmcG2 > 0 && ddmcG03 == 0 && g3Survival > 0.99,
                      "Fix #1B absorption-trapped g2 enters DDMC (steps=" + std::to_string(ddmcG2) +
                      ") while thin g0 & pure-scattering X-ray g3 stay out (steps=" + std::to_string(ddmcG03) +
                      ", g3_survival=" + std::to_string(g3Survival) + ")");
            }

            // --- 7b: Bidirectional per-run adiabatic shift on disjoint mask M = {1, 3} ---
            // g0, g2 transparent (sigma_a = 0 -> zero upscatter confusion!); g1, g3 absorption-trapped (tau ~ 6667).
            // Seed packets in g1 (contiguous run [1, 2)):
            //   - Expansion (div v > 0): MUST exit lower run edge E[1] into g0!
            //   - Compression (div v < 0): MUST exit upper run edge E[2] into g2 (NOT jump to E[4])!
            {
                size_t const nSide = 5;
                double const dx = 1.0e12;
                double const halfL = 0.5 * static_cast<double>(nSide) * dx;
                std::array<double, ENERGY_GROUPS_NUM> const abs7b = {0.0, 1.0e-8, 0.0, 1.0e-8};
                std::array<double, ENERGY_GROUPS_NUM> const scat7b = {1.0e-16, 1.0e-14, 1.0e-16, 1.0e-14};
                auto op7b = std::make_shared<PerGroupTwoRegionOpacity>(abs7b, scat7b);
                auto eos = std::static_pointer_cast<EquationOfState>(
                    std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));

                Voronoi3D tess(Vector3D(-halfL, -halfL, -halfL), Vector3D(halfL, halfL, halfL));
                std::vector<Vector3D> pts;
                size_t centerIdx = 0;
                for (size_t ix = 0; ix < nSide; ++ix)
                    for (size_t iy = 0; iy < nSide; ++iy)
                        for (size_t iz = 0; iz < nSide; ++iz) {
                            if (ix == 2 && iy == 2 && iz == 2)
                                centerIdx = pts.size();
                            pts.emplace_back(
                                -halfL + (static_cast<double>(ix) + 0.5) * dx,
                                -halfL + (static_cast<double>(iy) + 0.5) * dx,
                                -halfL + (static_cast<double>(iz) + 0.5) * dx);
                        }
                tess.Build(pts);
                size_t const nCells = tess.GetPointNo();
                double const hRate = 0.01 * c / halfL; // |H| = 1.2e-4 s^-1, |v| <= 0.01c
                double const dtShift = 470.0;          // tCutoff ~ 407s (exp) / 427s (comp) < 470s

                auto runShiftCase = [&](bool expansion, size_t& ddmcStepsOut, size_t& cutoffCountOut,
                                        size_t& expectedGroupCountOut, size_t& totalOut) {
                    double const H = expansion ? (+hRate) : (-hRate);
                    std::vector<ComputationalCell3D> cells(nCells);
                    std::vector<Conserved3D> extensives(nCells);
                    for (size_t i = 0; i < nCells; ++i) {
                        cells[i].ID = i;
                        cells[i].density = 1.0e-12;
                        cells[i].temperature = tCell;
                        cells[i].internal_energy = SpecificHeatF() * tCell;
                        cells[i].pressure = (kGamma - 1.0) * cells[i].density * cells[i].internal_energy;
                        cells[i].velocity = tess.GetMeshPoint(i) * H;
                        cells[i].Erad = aRad * std::pow(tCell, 4) / cells[i].density;
                        PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
                    }

                    RadiationIMCParameters params;
                    params.newPhotonsPerCell = 1;
                    params.withMultigroupOpacity = true;
                    params.withDDMC = true;
                    params.withMultigroupDDMC = true;
                    params.ddmcAdvection = false;
                    params.ddmcMinCellOpticalDepth = 15.0;
                    params.withRandomWalk = false;
                    params.withCompton = false;
                    params.withHydro = false;
                    params.noHydroFeedback = true;
                    params.withEgTimeAvg = false;
                    params.postProcess.enabled = true;
                    params.postProcess.sourceDt = dtShift;
                    params.postProcess.transportTime = dtShift;
                    params.postProcess.useCellVelocities = true;
                    params.postProcess.compressionMaxDynamicalTimes = 10.0;
#ifdef MONTECARLO_POLARIZATION
                    params.withPolarization = false;
                    params.postProcess.polarization.enabled = false;
#endif
                    for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
                        params.energyBoundaries[g] = op7b->energy_groups_boundary[g];
                    params.energyBoundariesProvided = true;

                    auto boundary = std::make_shared<RigidBoundaryCondition<Vector3D, Tessellation3D>>(tess);
                    auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, op7b, params);
                    physics->setPostProcessForceFleckZero(true);
                    auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
                    auto manager = MakeManager(tess, physics, popCtrl, boundary);

                    // Seed 32 packets in center cell (v=0) inside g1 near the target run edge.
                    double const eInit = expansion
                        ? (1.05 * op7b->energy_groups_boundary[1])
                        : (0.95 * op7b->energy_groups_boundary[2]);
                    auto& ps = manager.getParticles();
                    ps.clear();
                    for (size_t k = 0; k < 32; ++k) {
                        STORM::Particle<Vector3D> pt;
                        pt.id = k + 1;
                        pt.sourceCellID = centerIdx;
                        pt.cellIndex = centerIdx;
                        pt.cellID = cells[centerIdx].ID;
                        pt.location = tess.GetMeshPoint(centerIdx);
                        pt.velocity = Vector3D(c, 0.0, 0.0);
                        pt.frequency = eInit;
                        pt.weight = 1.0e40;
                        pt.initialWeight = 1.0e40;
                        pt.timeLeft = dtShift;
                        pt.rngKey = 0x77777777ULL ^ (pt.id * 0xBF58476D1CE4E5B9ULL);
                        pt.rngCounter = 0;
                        ps.push_back(pt);
                    }
                    manager.step(cells, dtShift);
                    ddmcStepsOut = physics->getDDMCStepCount();
                    cutoffCountOut = physics->getDDMCCompressionCutoffCount();
                    totalOut = manager.getParticles().size();
                    expectedGroupCountOut = 0;
                    for (auto const& pt : manager.getParticles()) {
                        bool const inExpected = expansion
                            ? (pt.frequency < op7b->energy_groups_boundary[1])
                            : (pt.frequency >= op7b->energy_groups_boundary[2] &&
                               pt.frequency < op7b->energy_groups_boundary[3]);
                        if (inExpected && !pt.radiationState.isDDMC())
                            ++expectedGroupCountOut;
                    }
                };

                size_t expSteps = 0, expCut = 0, expInG0 = 0, expTot = 0;
                size_t cmpSteps = 0, cmpCut = 0, cmpInG2 = 0, cmpTot = 0;
                runShiftCase(true, expSteps, expCut, expInG0, expTot);
                runShiftCase(false, cmpSteps, cmpCut, cmpInG2, cmpTot);
                check(expSteps > 0 && expCut >= 28 && expTot == 32 && expInG0 >= 28,
                      "Fix #1B expansion (div v > 0) exits disjoint run [1,2) lower edge into g0 (" +
                      std::to_string(expInG0) + "/" + std::to_string(expTot) + ", cutoffs=" +
                      std::to_string(expCut) + ")");
                check(cmpSteps > 0 && cmpCut >= 28 && cmpTot == 32 && cmpInG2 >= 28,
                      "Fix #1B compression (div v < 0) exits disjoint run [1,2) upper edge into g2 (" +
                      std::to_string(cmpInG2) + "/" + std::to_string(cmpTot) + ", cutoffs=" +
                      std::to_string(cmpCut) + ")");
            }
        }

        // --- 7c: Partial-overlap neighbor face reciprocity & frequency resampling (serial + MPI!) ---
        // Left half (x < 0): M_L = {1, 2}; Right half (x >= 0): M_R = {2, 3}.
        // Intersection M_L n M_R = {2}; differences M_L \ M_R = {1}, M_R \ M_L = {3}.
        // Verifies symmetric face conductance (reciprocity residual < 1e-12 across local + MPI faces),
        // DDMC-to-DDMC + advectiveHop frequency resampling into M_L n M_R = {2}, and energy conservation!
        {
            double const c = CG::speed_of_light;
            double const aRad = CG::radiation_constant;
            double const tCell = 6.0e4;
            size_t const nSide = 4;
            double const dx = 2.0e11;
            double const halfL = 0.5 * static_cast<double>(nSide) * dx;
            double const dt = 2500.0; // > diffusion time (~267s) and advection time (~667s) across dx
            // Left half: g1, g2 absorption-trapped (tau ~ 40), g0/g3 zero absorption (no upscatter!).
            // Right half: g2, g3 absorption-trapped (tau ~ 40), g0/g1 zero absorption!
            std::array<double, ENERGY_GROUPS_NUM> const absL = {0.0, 3.0e-10, 3.0e-10, 0.0};
            std::array<double, ENERGY_GROUPS_NUM> const absR = {0.0, 0.0, 3.0e-10, 3.0e-10};
            std::array<double, ENERGY_GROUPS_NUM> const scatUniform = {5.0e-14, 5.0e-14, 5.0e-14, 5.0e-14};
            auto op7c = std::make_shared<PerGroupTwoRegionOpacity>(absL, scatUniform, absR, scatUniform, 1.5e-12);
            auto eos = std::static_pointer_cast<EquationOfState>(
                std::make_shared<IdealGas>(kGamma, SpecificHeatF(), 1.0, 0.0));

            Voronoi3D tess(Vector3D(-halfL, -halfL, -halfL), Vector3D(halfL, halfL, halfL));
            std::vector<Vector3D> pts;
            if (rank == 0) {
                for (size_t ix = 0; ix < nSide; ++ix)
                    for (size_t iy = 0; iy < nSide; ++iy)
                        for (size_t iz = 0; iz < nSide; ++iz)
                            pts.emplace_back(
                                -halfL + (static_cast<double>(ix) + 0.5) * dx,
                                -halfL + (static_cast<double>(iy) + 0.5) * dx,
                                -halfL + (static_cast<double>(iz) + 0.5) * dx);
            }
#ifdef RICH_MPI
            tess.BuildParallel(pts);
#else
            tess.Build(pts);
#endif
            size_t const nCells = tess.GetPointNo();
            // Run BOTH static (exact energy conservation + DDMCToDDMC reciprocity & resampling, zero
            // wall-Fermi shift -> forbidden_g0 == 0) AND moving (+0.01c drift -> advectiveHop resampling)!
            for (bool withAdvection : {false, true}) {
                std::vector<ComputationalCell3D> cells(nCells);
                std::vector<Conserved3D> extensives(nCells);
                Vector3D const vDrift = withAdvection ? Vector3D(0.01 * c, 0.0, 0.0) : Vector3D(0.0, 0.0, 0.0);
                for (size_t i = 0; i < nCells; ++i) {
                    Vector3D const p = tess.GetMeshPoint(i);
                    size_t const ix = static_cast<size_t>(std::clamp(std::floor((p.x + halfL) / dx), 0.0, 3.0));
                    size_t const iy = static_cast<size_t>(std::clamp(std::floor((p.y + halfL) / dx), 0.0, 3.0));
                    size_t const iz = static_cast<size_t>(std::clamp(std::floor((p.z + halfL) / dx), 0.0, 3.0));
                    bool const isRight = (p.x >= 0.0);
                    cells[i].ID = (ix * nSide + iy) * nSide + iz;
                    cells[i].density = isRight ? 2.0e-12 : 1.0e-12;
                    cells[i].temperature = tCell;
                    cells[i].internal_energy = SpecificHeatF() * tCell;
                    cells[i].pressure = (kGamma - 1.0) * cells[i].density * cells[i].internal_energy;
                    cells[i].velocity = vDrift;
                    cells[i].Erad = aRad * std::pow(tCell, 4) / cells[i].density;
                    PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
                }

                RadiationIMCParameters params;
                params.newPhotonsPerCell = 1;
                params.withMultigroupOpacity = true;
                params.withDDMC = true;
                params.withMultigroupDDMC = true;
                params.ddmcAdvection = withAdvection;
                params.ddmcMinCellOpticalDepth = 15.0;
                params.withRandomWalk = false;
                params.withCompton = false;
                params.withHydro = false;
                params.noHydroFeedback = true;
                params.withEgTimeAvg = true;
                params.postProcess.enabled = true;
                params.postProcess.sourceDt = dt;
                params.postProcess.transportTime = dt;
                params.postProcess.useCellVelocities = withAdvection;
#ifdef MONTECARLO_POLARIZATION
                params.withPolarization = false;
                params.postProcess.polarization.enabled = false;
#endif
                for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
                    params.energyBoundaries[g] = op7c->energy_groups_boundary[g];
                params.energyBoundariesProvided = true;

                auto boundary = std::make_shared<RigidBoundaryCondition<Vector3D, Tessellation3D>>(tess);
                auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, op7c, params);
                physics->setPostProcessForceFleckZero(true);
                auto popCtrl = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
                auto manager = MakeManager(tess, physics, popCtrl, boundary);

                // Seed packets in left-adjacent layer (x in [-dx, 0)) strictly in g1 (in M_L, NOT in M_R!)
                auto& ps = manager.getParticles();
                ps.clear();
                double localInitE = 0.0;
                size_t localPid = 1;
                for (size_t i = 0; i < nCells; ++i) {
                    Vector3D const p = tess.GetMeshPoint(i);
                    if (p.x >= 0.0 || p.x < -dx)
                        continue;
                    for (size_t k = 0; k < 32; ++k) {
                        STORM::Particle<Vector3D> pt;
                        pt.id = static_cast<size_t>(rank) * 100000ULL + (localPid++);
                        pt.sourceCellID = cells[i].ID;
                        pt.cellIndex = i;
                        pt.cellID = cells[i].ID;
                        pt.location = p;
                        pt.velocity = Vector3D(c, 0.0, 0.0);
                        pt.frequency = std::sqrt(op7c->energy_groups_boundary[1] * op7c->energy_groups_boundary[2]);
                        pt.weight = 1.0e40;
                        pt.initialWeight = 1.0e40;
                        pt.timeLeft = dt;
                        pt.rngKey = 0x5555555555555555ULL ^ (pt.id * 0xBF58476D1CE4E5B9ULL);
                        pt.rngCounter = 0;
                        ps.push_back(pt);
                        localInitE += pt.weight;
                    }
                }

                manager.step(cells, dt);

                auto const& diag = physics->getDDMCDiagnostics();
                auto const& eg7c = physics->getEgTimeAvg();
                unsigned long long localMetrics[5] = {
                    static_cast<unsigned long long>(physics->getDDMCStepCount()),
                    static_cast<unsigned long long>(diag.residentLeakCount),
                    static_cast<unsigned long long>(diag.leakReciprocityCheckCount),
                    0ULL, // forbidden g0 count (in static mode, zero wall-Fermi shift -> strictly 0!)
                    static_cast<unsigned long long>(diag.advectiveLeakCount)
                };
                unsigned long long localCrossedIntoRightBand = 0;
                double localRightEgG2 = 0.0;
                for (size_t i = 0; i < nCells; ++i) {
                    if (cells[i].density >= 1.5e-12)
                        localRightEgG2 += eg7c[i][2];
                }
                double localFinalE = 0.0;
                for (auto const& pt : manager.getParticles()) {
                    localFinalE += pt.weight;
                    if (pt.cellIndex < nCells) {
                        bool const isRight = (cells[pt.cellIndex].density >= 1.5e-12);
                        size_t const g = op7c->findGroup(pt.frequency);
                        if (!withAdvection && g == 0)
                            ++localMetrics[3];
                        if (isRight && (g == 2 || g == 3))
                            ++localCrossedIntoRightBand;
                    }
                }
                double maxRecipRes = diag.leakReciprocityResidualMax;
                unsigned long long globalMetrics[5] = {
                    localMetrics[0], localMetrics[1], localMetrics[2], localMetrics[3], localMetrics[4]
                };
                unsigned long long globalCrossedRight = localCrossedIntoRightBand;
                double globalRightEgG2 = localRightEgG2;
                double globalInitE = localInitE;
                double globalFinalE = localFinalE;
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, globalMetrics, 5, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &globalCrossedRight, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &globalRightEgG2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &maxRecipRes, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &globalInitE, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(MPI_IN_PLACE, &globalFinalE, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
                bool const energyOk = withAdvection
                    ? (std::isfinite(globalFinalE) && globalFinalE > 0.5 * globalInitE && globalFinalE < 2.0 * globalInitE)
                    : (RelDiff(globalFinalE, globalInitE) < 1e-12);
                bool const advOk = !withAdvection || (globalMetrics[4] > 0);
                if (rank == 0) {
                    check(globalMetrics[0] > 0 && globalMetrics[1] > 0 && globalMetrics[2] > 0 &&
                          maxRecipRes < 1e-12 && globalMetrics[3] == 0 &&
                          globalCrossedRight > 0 && globalRightEgG2 > 0.0 && energyOk && advOk,
                          std::string("Fix #1B partial-overlap M_L={1,2}/M_R={2,3} (") +
                          (withAdvection ? "advective+diffusive" : "static diffusive") +
                          ") reciprocity (maxRes=" + std::to_string(maxRecipRes) +
                          ", checks=" + std::to_string(globalMetrics[2]) +
                          "), resampling (crossed_right_band=" + std::to_string(globalCrossedRight) +
                          ", right_Eg_g2=" + std::to_string(globalRightEgG2) +
                          ", adv_leaks=" + std::to_string(globalMetrics[4]) +
                          ", energy_rel=" + std::to_string(RelDiff(globalFinalE, globalInitE)) + ")");
                }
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
