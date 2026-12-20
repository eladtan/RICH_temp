// Component 4 regression test: Exact Detailed-Balance MACE Compton,
// Geometric Group Centers, STA n_e(rho, T) SFINAE Scaling, Coupled-Absorption
// + Compton DDMC M-Matrix & Causal Breakout, Passive-Cell WeightSplit,
// Static & Moving Box Ledger Closure (< 1e-12), and Klein-Nishina Polarization.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/monte/MonteCarloManager3D.hpp"
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/SphericalObserver.hpp"
#include "source/3D/radiation/postprocess/PostProcessCommunication.hpp"
#include "source/3D/radiation/postprocess/PostProcessConfig.hpp"
#include "source/3D/radiation/postprocess/PostProcessIMCHelpers.hpp"
#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/boundary/RigidBoundary.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/monte/radiation/Polarization.hpp"
#include "source/monte/radiation/ddmc/DDMCComptonStep.hpp"
#include "source/monte/radiation/observer/PlanckFrequencySampler.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "CMMC/src/units/units.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

static_assert(ENERGY_GROUPS_NUM >= 4,
              "imc_postprocess_compton_ddmc_polarization requires ENERGY_GROUPS_NUM >= 4");

namespace
{

void Require(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error(msg);
}

using VacuumBoundary3D = STORM::VacuumBoundary<Vector3D, Tessellation3D>;
using RigidBoundary3D = STORM::RigidBoundary<Vector3D, Tessellation3D>;
using NoPopulationControl3D = STORM::NoPopulationControl<Vector3D, Tessellation3D>;

constexpr double kCvPerMass = 1.0e8;

int GetRank()
{
#ifdef RICH_MPI
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
#else
    return 0;
#endif
}

int GetCommSize()
{
#ifdef RICH_MPI
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    return size;
#else
    return 1;
#endif
}

double AllreduceSum(double localVal)
{
#ifdef RICH_MPI
    double globalVal = 0.0;
    MPI_Allreduce(&localVal, &globalVal, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return globalVal;
#else
    return localVal;
#endif
}

double AllreduceMax(double localVal)
{
#ifdef RICH_MPI
    double globalVal = 0.0;
    MPI_Allreduce(&localVal, &globalVal, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return globalVal;
#else
    return localVal;
#endif
}

std::size_t AllreduceSumSize(std::size_t localVal)
{
#ifdef RICH_MPI
    unsigned long long localUll = static_cast<unsigned long long>(localVal);
    unsigned long long globalUll = 0;
    MPI_Allreduce(&localUll, &globalUll, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return static_cast<std::size_t>(globalUll);
#else
    return localVal;
#endif
}

std::array<double, ENERGY_GROUPS_NUM + 1> MakeLogBoundaries(double eMin, double eMax)
{
    std::array<double, ENERGY_GROUPS_NUM + 1> bounds{};
    double const ratio = std::pow(eMax / eMin, 1.0 / static_cast<double>(ENERGY_GROUPS_NUM));
    bounds[0] = eMin;
    for (std::size_t g = 1; g < ENERGY_GROUPS_NUM; ++g)
        bounds[g] = bounds[g - 1] * ratio;
    bounds[ENERGY_GROUPS_NUM] = eMax;
    return bounds;
}

std::size_t FindEnergyGroup(std::array<double, ENERGY_GROUPS_NUM + 1> const& bounds, double energy)
{
    if (energy <= bounds[0])
        return 0;
    for (std::size_t g = 0; g + 1 < ENERGY_GROUPS_NUM; ++g) {
        if (energy < bounds[g + 1])
            return g;
    }
    return ENERGY_GROUPS_NUM - 1;
}

template <typename BoundaryPtr>
MonteCarloManager3D MakeManager(Tessellation3D const& tess,
                                std::shared_ptr<RadiationIMC> const& physics,
                                std::shared_ptr<NoPopulationControl3D> const& popCtrl,
                                BoundaryPtr const& boundary)
{
#ifdef RICH_MPI
    MonteCarloConfig mcCfg;
    auto engine = imc_postprocess_tde::MakeCommunicationEngine(
        tess, mcCfg, imc_postprocess_tde::CommunicationMode::Auto, MPI_COMM_WORLD);
    return MonteCarloManager3D(tess, physics, popCtrl, boundary, mcCfg, std::move(engine));
#else
    return MonteCarloManager3D(tess, physics, popCtrl, boundary);
#endif
}

// Simple analytic opacity supporting geometric group centers, group-dependent
// absorption, and temperature-dependent STA-like free electrons per amu.
class ComptonTestOpacity final : public OpacityCalculator
{
public:
    ComptonTestOpacity(std::array<double, ENERGY_GROUPS_NUM + 1> const& boundaries,
                       std::array<double, ENERGY_GROUPS_NUM> const& absPerRho,
                       bool populateGeometricCenters,
                       bool staIonizationScaling)
        : absPerRho_(absPerRho),
          staIonizationScaling_(staIonizationScaling)
    {
        energy_groups_boundary.assign(boundaries.begin(), boundaries.end());
        if (populateGeometricCenters) {
            energy_groups_center.resize(ENERGY_GROUPS_NUM);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                energy_groups_center[g] = std::sqrt(boundaries[g] * boundaries[g + 1]);
        }
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
    {
        double const kT = units::k_boltz * temperature;
        if (!(kT > 0.0) || !std::isfinite(kT))
            return 0.0;
        std::array<double, ENERGY_GROUPS_NUM + 1> bounds{};
        for (std::size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
            bounds[g] = energy_groups_boundary[g];
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(bounds, kT);
        double weighted = 0.0;
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            weighted += absPerRho_[g] * cell.density * pdf[g];
        return weighted;
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        std::size_t const g = findGroup(energy);
        return absPerRho_[std::min<std::size_t>(g, ENERGY_GROUPS_NUM - 1)] * cell.density;
    }

    double CalcScatteringOpacity(ComputationalCell3D const&) const override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcScatteringOpacity(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double, double) const override { return 0.0; }

    double CalcFreeElectronsPerAmu(ComputationalCell3D const& cell) const override
    {
        return CalcFreeElectronsPerAmuAtTemperature(cell, cell.temperature);
    }

    double CalcFreeElectronsPerAmuAtTemperature(ComputationalCell3D const&, double temperature) const override
    {
        if (!staIonizationScaling_)
            return 1.0;
        // Emulate STA solar-mix H/He recombination: ~1e-4 free e-/amu at 6000 K
        // vs ~0.85 fully ionized at 1e7 K.
        if (temperature <= 6500.0)
            return 1.0e-4;
        if (temperature >= 1.0e5)
            return 0.85;
        double const t = (std::log(temperature) - std::log(6500.0)) /
                         (std::log(1.0e5) - std::log(6500.0));
        return std::exp(std::log(1.0e-4) + t * (std::log(0.85) - std::log(1.0e-4)));
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        double const sig = std::max(CalcPlanckOpacity(cell), 1.0e-30);
        return units::clight / (3.0 * sig);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        double const sig = std::max(CalcAbsorptionOpacity(cell, energy), 1.0e-30);
        return units::clight / (3.0 * sig);
    }

    bool ComptonIncludedInTransport() const override { return true; }

private:
    std::array<double, ENERGY_GROUPS_NUM> absPerRho_;
    bool staIonizationScaling_;
};

Voronoi3D BuildUniformBoxMesh(double L, std::size_t nPerSide)
{
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(L, L, L);
    std::vector<Vector3D> pts;
    pts.reserve(nPerSide * nPerSide * nPerSide);
    double const dx = L / static_cast<double>(nPerSide);
    for (std::size_t ix = 0; ix < nPerSide; ++ix)
        for (std::size_t iy = 0; iy < nPerSide; ++iy)
            for (std::size_t iz = 0; iz < nPerSide; ++iz)
                pts.emplace_back((static_cast<double>(ix) + 0.5) * dx,
                                 (static_cast<double>(iy) + 0.5) * dx,
                                 (static_cast<double>(iz) + 0.5) * dx);
    Voronoi3D tess(ll, ur);
    tess.Build(pts);
    return tess;
}

void InitUniformState(Voronoi3D const& tess,
                      double rho,
                      double temperature,
                      double tRad,
                      Vector3D const& velocity,
                      std::array<double, ENERGY_GROUPS_NUM + 1> const& boundaries,
                      std::vector<ComputationalCell3D>& cells,
                      std::vector<Conserved3D>& extensives)
{
    std::size_t const n = tess.GetPointNo();
    cells.assign(n, ComputationalCell3D{});
    extensives.assign(n, Conserved3D{});
    ComputationalCell3D::energyBoundaries = boundaries;
    double const eRadVol = (tRad > 0.0) ? (units::arad * std::pow(tRad, 4)) : 0.0;
    auto const pdf = (tRad > 0.0)
        ? STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
              boundaries, units::k_boltz * tRad)
        : std::array<double, ENERGY_GROUPS_NUM>{};
    std::size_t const idBase = static_cast<std::size_t>(GetRank()) * 1000000ULL;
    for (std::size_t i = 0; i < n; ++i) {
        double const vol = tess.GetVolume(i);
        cells[i].ID = idBase + i;
        cells[i].density = rho;
        cells[i].temperature = temperature;
        cells[i].internal_energy = kCvPerMass * temperature;
        cells[i].pressure = (2.0 / 3.0) * rho * cells[i].internal_energy;
        cells[i].velocity = velocity;
        cells[i].Erad = (rho > 0.0) ? (eRadVol / rho) : 0.0;
        cells[i].Eg.resize(ENERGY_GROUPS_NUM, 0.0);
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            cells[i].Eg[g] = (rho > 0.0) ? (eRadVol * pdf[g] / rho) : 0.0;

        extensives[i].mass = rho * vol;
        extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
        extensives[i].momentum = velocity * extensives[i].mass;
        extensives[i].energy = extensives[i].internal_energy +
                               0.5 * extensives[i].mass * ScalarProd(velocity, velocity);
        extensives[i].Erad = eRadVol * vol;
        extensives[i].Eg.resize(ENERGY_GROUPS_NUM, 0.0);
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            extensives[i].Eg[g] = eRadVol * pdf[g] * vol;
    }
}

void TestCliAndGeometricCenters()
{
    // 1. CLI unlocks: ValidateConfig accepts --compton with fluxSourceCompare,
    //    adaptiveSourceCells, and adaptiveGroupFrequencySampling.
    imc_postprocess_tde::Config cfg;
    cfg.inputPath = "dummy_snap.h5";
    cfg.opacityDir = "dummy_op/";
    cfg.eosDir = "dummy_eos/";
    cfg.radius = 1.0e14;
    cfg.nObservers = 4;
    cfg.sourceDt = 1.0;
    cfg.photonsPerCell = 8;
    cfg.nGenerations = 1;
    cfg.compton = true;
    cfg.fluxSourceCompare = true;
    cfg.adaptiveSourceCells = true;
    cfg.adaptiveGroupQuality = true;
    cfg.adaptiveGroupSourceCells = true;
    cfg.adaptiveGroupFrequencySampling = true;
    Require(imc_postprocess_tde::ValidateConfig(cfg, GetRank()),
            "ValidateConfig rejected --compton with fluxSourceCompare/adaptiveSourceCells/adaptiveGroupFrequencySampling");

    // 2. PostProcessIMCHelpers allows polarization + Compton (still rejects Compton + RW).
    RadiationIMCPostProcessConfig ppCfg;
    ppCfg.enabled = true;
    ppCfg.sourceDt = 1.0;
    ppCfg.transportTime = 1.0;
#ifdef MONTECARLO_POLARIZATION
    ppCfg.polarization.enabled = true;
#endif
    PostProcessIMC::NormalizeAndValidateConfig(ppCfg, true, true, false, true);

    bool threwRW = false;
    try {
        PostProcessIMC::NormalizeAndValidateConfig(ppCfg, true, true, true, false);
    } catch (UniversalError const&) {
        threwRW = true;
    }
    Require(threwRW, "PostProcessIMCHelpers must still reject Compton + RandomWalk");

    // 3. RICHRadiationOpacityAdapter::getEnergyCenters returns geometric centers when populated.
    auto const bounds = MakeLogBoundaries(1.0 * units::ev, 160.0 * units::kev);
    std::array<double, ENERGY_GROUPS_NUM> zeroAbs{};
    auto opGeom = std::make_shared<ComptonTestOpacity>(bounds, zeroAbs, true, false);
    RICHRadiationOpacityAdapter adapterGeom(opGeom);
    auto const cGeom = adapterGeom.getEnergyCenters(bounds);
    for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const expected = std::sqrt(bounds[g] * bounds[g + 1]);
        Require(std::abs(cGeom[g] - expected) / expected < 1.0e-14,
                "getEnergyCenters did not return populated geometric energy_groups_center");
    }

    auto opEmpty = std::make_shared<ComptonTestOpacity>(bounds, zeroAbs, false, false);
    RICHRadiationOpacityAdapter adapterEmpty(opEmpty);
    auto const cArith = adapterEmpty.getEnergyCenters(bounds);
    for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const expected = 0.5 * (bounds[g] + bounds[g + 1]);
        Require(std::abs(cArith[g] - expected) / expected < 1.0e-14,
                "getEnergyCenters fallback did not return arithmetic centers when unpopulated");
    }
    if (GetRank() == 0)
        std::cout << "[PASS] CLI unlocks & geometric group centers\n";
}

void TestStaFreeElectronsAndEffectiveTemperature()
{
    double const L = 1.0e10;
    auto const bounds = MakeLogBoundaries(1.0 * units::ev, 160.0 * units::kev);
    Voronoi3D tess = BuildUniformBoxMesh(L, 3);
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    InitUniformState(tess, 1.0e-8, 1.0e7, 1.0e6, Vector3D(0.0, 0.0, 0.0), bounds, cells, extensives);
    // Spatial split: x < L/2 neutral 6000 K, x >= L/2 ionized 1e7 K (MPI-safe across np=1..8).
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (tess.GetMeshPoint(i).x < 0.5 * L) {
            cells[i].temperature = 6000.0;
            cells[i].internal_energy = kCvPerMass * 6000.0;
            cells[i].pressure = (2.0 / 3.0) * cells[i].density * cells[i].internal_energy;
            extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
            extensives[i].energy = extensives[i].internal_energy;
        }
    }

    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, kCvPerMass, 1.0, 0.0);
    std::array<double, ENERGY_GROUPS_NUM> tinyAbs{};
    tinyAbs.fill(1.0e-10);
    auto opacity = std::make_shared<ComptonTestOpacity>(bounds, tinyAbs, true, true);
    auto boundary = std::make_shared<VacuumBoundary3D>(tess);

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 2;
    params.withMultigroupOpacity = true;
    params.withCompton = true;
    params.comptonEventMode = STORM::ComptonEventMode::Exact;
    params.comptonTableSource = STORM::ComptonTableSource::CMMC;
    params.comptonMatrixSamples = 500;
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = 1.0;
    params.postProcess.transportTime = 1.0;

    std::uint16_t const allGroupMask =
        static_cast<std::uint16_t>((std::uint32_t{1} << ENERGY_GROUPS_NUM) - 1U);
    RadiationIMC physics(tess, boundary, cells, extensives, eos, opacity, params);
    physics.setPostProcessVolumeEmission(
        std::vector<std::uint8_t>(cells.size(), 1),
        std::vector<std::uint16_t>(cells.size(), allGroupMask),
        1.0, 11);
    (void) physics.preStep(1.0);
    auto const& cdata = physics.getComptonData();
    double localNeutral = 0.0;
    double localIonized = 0.0;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        double const scat = cdata[i].comptonOutRate[1] + cdata[i].comptonInGroupRate[1];
        if (tess.GetMeshPoint(i).x < 0.5 * L)
            localNeutral = std::max(localNeutral, scat);
        else
            localIonized = std::max(localIonized, scat);
    }
    double const neutralScat = AllreduceMax(localNeutral);
    double const ionizedScat = AllreduceMax(localIonized);
    Require(neutralScat > 0.0 && ionizedScat > 0.0, "STA Compton opacities must be positive");
    double const ratio = ionizedScat / neutralScat;
    Require(ratio > 5000.0 && ratio < 12000.0,
            "STA n_e(rho, T) ratio between 1e7 K and 6000 K out of expected ~8500x range");

    // Verify setPostProcessEffectiveElectronTemperatures overrides Compton T_e
    // on un-cooled hot shock cells (1e8 K -> 1e6 K) without changing cell.temperature.
    std::vector<double> effT(cells.size(), 1.0e6);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        cells[i].temperature = 1.0e8;
        cells[i].internal_energy = kCvPerMass * 1.0e8;
        cells[i].pressure = (2.0 / 3.0) * cells[i].density * cells[i].internal_energy;
        extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
        extensives[i].energy = extensives[i].internal_energy;
    }
    physics.setPostProcessEffectiveElectronTemperatures(effT);
    (void) physics.preStep(1.0);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        Require(std::abs(physics.getComptonData()[i].temperature - 1.0e6) < 1.0,
                "effectiveElectronT override did not propagate to ComptonCellData.temperature");
    }
    if (GetRank() == 0)
        std::cout << "[PASS] STA n_e(rho, T) neutral vs ionized scaling (ratio=" << ratio << ") & effectiveElectronT\n";
}

void TestPlanckStationarityOverTau30(double& maxEnergyDriftOut)
{
    // Exact detailed-balance stationarity at T_rad = T_e = 1e6 K over tau_es = 30.
    // Geometric centers spanning 1 eV .. 160 keV (kT ~ 86 eV sits cleanly inside interior groups).
    auto const bounds = MakeLogBoundaries(1.0 * units::ev, 160.0 * units::kev);
    double const L = 1.0e10;
    double const T = 1.0e6;
    double const tauEs = 30.0;
    double const rho = tauEs / (units::Navogadro * units::sigma_thomson * L);
    double const tScatter = 1.0 / (rho * units::Navogadro * units::sigma_thomson * units::clight);
    double const dtRun = tauEs * tScatter;

    Voronoi3D tess = BuildUniformBoxMesh(L, 3);
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    InitUniformState(tess, rho, T, T, Vector3D(0.0, 0.0, 0.0), bounds, cells, extensives);

    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, kCvPerMass, 1.0, 0.0);
    std::array<double, ENERGY_GROUPS_NUM> zeroAbs{};
    auto opacity = std::make_shared<ComptonTestOpacity>(bounds, zeroAbs, true, false);
    auto boundary = std::make_shared<RigidBoundary3D>(tess);

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 1;
    params.withMultigroupOpacity = true;
    params.withCompton = true;
    params.comptonEventMode = STORM::ComptonEventMode::Exact;
    params.comptonTableSource = STORM::ComptonTableSource::MACE;
    params.comptonUseInduced = true;
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = dtRun;
    params.postProcess.transportTime = dtRun;

    auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
    physics->setPostProcessVolumeEmission(
        std::vector<std::uint8_t>(cells.size(), 0),
        std::vector<std::uint16_t>(cells.size(), 0),
        1.0, 77);
    auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
    auto manager = MakeManager(tess, physics, popCtrl, boundary);

    // Seed exact Planck initial packet population on locally owned cells (total 6000 across ranks).
    auto const planckPdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
        bounds, units::k_boltz * T);
    std::size_t const globalCells = AllreduceSumSize(cells.size());
    std::size_t const nLocalPackets = cells.empty()
        ? 0
        : std::max<std::size_t>(1, (6000ULL * cells.size() + globalCells / 2) / std::max<std::size_t>(1, globalCells));
    std::mt19937_64 rng(20261215ULL + 7919ULL * static_cast<std::uint64_t>(GetRank()));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::array<double, ENERGY_GROUPS_NUM> localInitGroupE{};
    double localInitE = 0.0;
    auto& particles = manager.getParticles();
    particles.clear();
    particles.reserve(nLocalPackets);
    std::size_t const idOff = static_cast<std::size_t>(GetRank()) * 1000000ULL;
    for (std::size_t p = 0; p < nLocalPackets; ++p) {
        double const u = u01(rng);
        std::size_t g = 0;
        double acc = 0.0;
        for (std::size_t k = 0; k < ENERGY_GROUPS_NUM; ++k) {
            acc += planckPdf[k];
            if (u <= acc || k + 1 == ENERGY_GROUPS_NUM) {
                g = k;
                break;
            }
        }
        std::size_t const cellIdx = p % cells.size();
        RadiationIMC::Particle pkt;
        pkt.id = idOff + p + 1;
        pkt.cellIndex = cellIdx;
        pkt.cellID = cells[cellIdx].ID;
        pkt.location = tess.GetMeshPoint(cellIdx);
        double const mu = 2.0 * u01(rng) - 1.0;
        double const phi = 2.0 * M_PI * u01(rng);
        double const s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        pkt.velocity = Vector3D(s * std::cos(phi), s * std::sin(phi), mu) * units::clight;
        pkt.frequency = std::sqrt(bounds[g] * bounds[g + 1]);
        pkt.weight = 1.0;
        pkt.initialWeight = 1.0;
        pkt.timeLeft = dtRun;
        pkt.rngKey = STORM::CounterRNG::makeKey(77, static_cast<std::uint64_t>(GetRank()), p + 1);
        pkt.rngCounter = 0;
        localInitGroupE[g] += pkt.weight;
        localInitE += pkt.weight;
        particles.push_back(pkt);
    }

    // Advance all packets to census inside the reflecting box via MonteCarloManager3D (Serial + MPI).
    manager.step(cells, dtRun);

    double localFinalE = 0.0;
    std::array<double, ENERGY_GROUPS_NUM> localFinalGroupE{};
    for (auto const& pkt : manager.getParticles()) {
        localFinalE += pkt.weight;
        std::size_t const gFinal = FindEnergyGroup(bounds, pkt.frequency);
        localFinalGroupE[gFinal] += pkt.weight;
    }

    double const totalInitE = AllreduceSum(localInitE);
    double const totalFinalE = AllreduceSum(localFinalE);
    double const relDrift = std::abs(totalFinalE - totalInitE) / totalInitE;
    maxEnergyDriftOut = relDrift;
    double maxPopulatedGroupDrift = 0.0;
    for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
        double const initG = AllreduceSum(localInitGroupE[g]);
        double const finalG = AllreduceSum(localFinalGroupE[g]);
        if (initG > 0.05 * totalInitE) {
            double const gDrift = std::abs(finalG - initG) / initG;
            maxPopulatedGroupDrift = std::max(maxPopulatedGroupDrift, gDrift);
            Require(gDrift < 0.06,
                    "Exact MACE Planck per-group spectral drift exceeded 6% on a populated group");
        }
    }
    if (GetRank() == 0) {
        std::cout << "[PASS] Geometric-center Exact MACE Planck stationarity over tau_es=30 (relDrift="
                  << relDrift << ", maxGroupDrift=" << maxPopulatedGroupDrift << ")\n";
    }
    Require(relDrift < 0.01, "Exact MACE Planck stationarity drifted by >= 1% over tau_es=30");
}

void TestColdXrayRecoilParityImcVsDdmc(double& imcMeanEOut, double& ddmcMeanEOut)
{
    // Cold electron cloud (T_e = 1e4 K, tau_es = 25 per cell chord, zero absorption, f = 1)
    // testing IMC vs DDMC parity for bounded-group recoil without 2x double-counting
    // AND top-group sub-grid cold recoil!
    auto const bounds = MakeLogBoundaries(10.0 * units::ev, 200.0 * units::kev);
    double const L = 1.0e10;
    double const dx = L / 3.0;
    double const meanChord = (2.0 / 3.0) * dx;
    double const T = 1.0e4;
    double const rho = 25.0 / (units::Navogadro * units::sigma_thomson * meanChord);
    double const tScatter = 1.0 / (rho * units::Navogadro * units::sigma_thomson * units::clight);
    double const dtRun = 20.0 * tScatter;

    Voronoi3D tess = BuildUniformBoxMesh(L, 3);
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    InitUniformState(tess, rho, T, 0.0, Vector3D(0.0, 0.0, 0.0), bounds, cells, extensives);
    std::size_t const globalCells = AllreduceSumSize(cells.size());

    auto runMode = [&](bool withDdmc, double initEnergy, std::size_t& ddmcStepsOut) -> double
    {
        auto eos = std::make_shared<IdealGas>(5.0 / 3.0, kCvPerMass, 1.0, 0.0);
        std::array<double, ENERGY_GROUPS_NUM> zeroAbs{};
        auto opacity = std::make_shared<ComptonTestOpacity>(bounds, zeroAbs, true, false);
        auto boundary = std::make_shared<RigidBoundary3D>(tess);
        RadiationIMCParameters params;
        params.newPhotonsPerCell = 1;
        params.withMultigroupOpacity = true;
        params.withCompton = true;
        params.comptonEventMode = STORM::ComptonEventMode::Exact;
        params.comptonTableSource = STORM::ComptonTableSource::MACE;
        params.comptonUseInduced = false;
        params.withDDMC = withDdmc;
        params.withMultigroupDDMC = withDdmc;
        params.ddmcMinCellOpticalDepth = 10.0;
        params.energyBoundaries = bounds;
        params.energyBoundariesProvided = true;
        params.postProcess.enabled = true;
        params.postProcess.sourceDt = dtRun;
        params.postProcess.transportTime = dtRun;

        auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
        physics->setPostProcessVolumeEmission(
            std::vector<std::uint8_t>(cells.size(), 0),
            std::vector<std::uint16_t>(cells.size(), 0),
            1.0, 5);
        auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
        auto manager = MakeManager(tess, physics, popCtrl, boundary);

        std::size_t const nLocalPackets = cells.empty()
            ? 0
            : std::max<std::size_t>(1, (600ULL * cells.size() + globalCells / 2) / std::max<std::size_t>(1, globalCells));
        std::mt19937_64 rng(123456ULL + 4099ULL * static_cast<std::uint64_t>(GetRank()));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto& particles = manager.getParticles();
        particles.clear();
        particles.reserve(nLocalPackets);
        std::size_t const idOff = static_cast<std::size_t>(GetRank()) * 1000000ULL;
        for (std::size_t p = 0; p < nLocalPackets; ++p) {
            std::size_t const cellIdx = p % cells.size();
            RadiationIMC::Particle pkt;
            pkt.id = idOff + p + 1;
            pkt.cellIndex = cellIdx;
            pkt.cellID = cells[cellIdx].ID;
            pkt.location = tess.GetMeshPoint(cellIdx);
            double const mu = 2.0 * u01(rng) - 1.0;
            double const phi = 2.0 * M_PI * u01(rng);
            double const s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
            pkt.velocity = Vector3D(s * std::cos(phi), s * std::sin(phi), mu) * units::clight;
            pkt.frequency = initEnergy;
            pkt.weight = 1.0;
            pkt.initialWeight = 1.0;
            pkt.timeLeft = dtRun;
            pkt.rngKey = STORM::CounterRNG::makeKey(99, static_cast<std::uint64_t>(GetRank()), p + 1);
            pkt.rngCounter = 0;
            particles.push_back(pkt);
        }

        manager.step(cells, dtRun);

        double localSumWeight = 0.0;
        for (auto const& pkt : manager.getParticles())
            localSumWeight += pkt.weight;
        double const globalSumWeight = AllreduceSum(localSumWeight);
        std::size_t const globalPackets = AllreduceSumSize(nLocalPackets);
        ddmcStepsOut = AllreduceSumSize(physics->getDDMCStepCount());
        return globalSumWeight / static_cast<double>(std::max<std::size_t>(1, globalPackets));
    };

    // 1. Bounded group g = G - 2 (geometric center): IMC vs DDMC parity, no 2x recoil.
    std::size_t const gBounded = ENERGY_GROUPS_NUM - 2;
    double const eBounded = std::sqrt(bounds[gBounded] * bounds[gBounded + 1]);
    std::size_t imcSteps = 0, ddmcSteps = 0;
    double const imcBounded = runMode(false, eBounded, imcSteps);
    double const ddmcBounded = runMode(true, eBounded, ddmcSteps);
    Require(ddmcSteps > 0, "DDMC did not activate in cold X-ray recoil test");
    Require(imcBounded < 0.99 && imcBounded > 0.25, "cold X-ray bounded-group recoil out of physical range");
    Require(std::abs(imcBounded - ddmcBounded) / imcBounded < 0.12,
            "cold X-ray bounded-group recoil IMC vs DDMC parity failed");
    imcMeanEOut = imcBounded;
    ddmcMeanEOut = ddmcBounded;

    // 2. Top group g = G - 1 (E0 = 160 keV): single-scatter exit across E_{G-1}
    //    is kinematically impossible for both 4g (16.8 keV) and 10g (74.3 keV)
    //    since 160 / (1 + 320/511) = 98.4 keV > E_{G-1}, so sub-grid recoil
    //    activates cleanly in both IMC and DDMC!
    double const eTop = 160.0 * units::kev;
    std::size_t imcTopSteps = 0, ddmcTopSteps = 0;
    double const imcTop = runMode(false, eTop, imcTopSteps);
    double const ddmcTop = runMode(true, eTop, ddmcTopSteps);
    if (GetRank() == 0) {
        std::cout << "[INFO] Cold X-ray recoil (G=" << ENERGY_GROUPS_NUM
                  << "): bounded=" << imcBounded << " vs " << ddmcBounded
                  << " (ddmcSteps=" << ddmcSteps << "); top=" << imcTop
                  << " vs " << ddmcTop << " (ddmcTopSteps=" << ddmcTopSteps << ")\n";
    }
    Require(ddmcTopSteps > 0, "DDMC did not activate in top-group cold X-ray recoil test");
    Require(imcTop < 0.85 && imcTop > 0.05, "top-group sub-grid cold recoil did not activate in IMC");
    Require(ddmcTop < 0.85 && ddmcTop > 0.05, "top-group sub-grid cold recoil did not activate in DDMC");
    Require(std::abs(imcTop - ddmcTop) / imcTop < 0.15,
            "top-group sub-grid cold recoil IMC vs DDMC parity failed");
    if (GetRank() == 0) {
        std::cout << "[PASS] Cold X-ray recoil IMC vs DDMC parity (bounded: " << imcBounded
                  << " vs " << ddmcBounded << "; top: " << imcTop << " vs " << ddmcTop << ")\n";
    }
}

void TestThickHotDdmcBreakoutAndLedgers(double& staticRelErrOut, double& movingRelErrOut)
{
    // Thick hot DDMC (tau_es = 50/cell, T_e = 5e6 K, f = 1, strong low-group sigma_{a,0}
    // with omega_{eff,0} >= 0.9, ddmcMaxGroupCutoff = G/2 so X-rays break out causally!)
    // + static & moving box ledger closure (< 1e-12) + KN polarization + passive WeightSplit!
    auto const bounds = MakeLogBoundaries(1.0 * units::ev, 50.0 * units::kev);
    std::size_t const ddmcCutoff = ENERGY_GROUPS_NUM / 2;
    double const L = 1.0e10;
    double const dx = L / 3.0;
    double const meanChord = (2.0 / 3.0) * dx;
    double const rho = 50.0 / (units::Navogadro * units::sigma_thomson * meanChord);
    double const kappaEs = units::Navogadro * units::sigma_thomson;
    // Strong low-group absorption in group 0 (tau_{a,0} = 4, omega_{eff,0} = 50/54 = 0.926 >= 0.9),
    // weak absorption in higher groups so upscattered packets survive and escape.
    std::array<double, ENERGY_GROUPS_NUM> absPerRho{};
    absPerRho[0] = 0.08 * kappaEs;
    for (std::size_t g = 1; g < ddmcCutoff; ++g)
        absPerRho[g] = 0.002 * kappaEs;
    for (std::size_t g = ddmcCutoff; g < ENERGY_GROUPS_NUM; ++g)
        absPerRho[g] = 1.0e-5 * kappaEs;

    // 3x3x3 box so interior cell (1,1,1) does not touch VacuumBoundary (Unsupported for DDMC).
    Voronoi3D tess = BuildUniformBoxMesh(L, 3);
    std::uint16_t const lowBandMask =
        static_cast<std::uint16_t>((std::uint32_t{1} << ddmcCutoff) - 1U);

    for (bool const moving : {false, true}) {
        std::vector<ComputationalCell3D> cells;
        std::vector<Conserved3D> extensives;
        Vector3D const vel = moving ? Vector3D(0.03 * units::clight, 0.0, 0.0) : Vector3D(0.0, 0.0, 0.0);
        // Emit thermally at T_gas = 6e5 K (kT = 51.7 eV, so ~65% of emitted photons are born inside the
        // DDMC band [1 eV, 224 eV]) into hotter electrons via effectiveElectronT = 1e7 K (kT_e = 862 eV),
        // guaranteeing robust DDMC steps, causal Compton breakout, positive comptonWork, and live
        // passive-cell WeightSplit across both 4g & 10g and Pol=ON & Pol=OFF!
        InitUniformState(tess, rho, 6.0e5, 5.0e5, vel, bounds, cells, extensives);

        auto eos = std::make_shared<IdealGas>(5.0 / 3.0, kCvPerMass, 1.0, 0.0);
        auto opacity = std::make_shared<ComptonTestOpacity>(bounds, absPerRho, true, false);
        auto boundary = std::make_shared<VacuumBoundary3D>(tess);

        RadiationIMCParameters params;
        params.newPhotonsPerCell = 64;
        params.withMultigroupOpacity = true;
        params.withCompton = true;
        params.comptonEventMode = STORM::ComptonEventMode::Exact;
        params.comptonTableSource = STORM::ComptonTableSource::MACE;
        params.comptonUseInduced = true;
        params.withDDMC = true;
        params.withMultigroupDDMC = true;
        params.ddmcMinCellOpticalDepth = 15.0;
        params.ddmcMaxGroupCutoff = ddmcCutoff; // low half DDMC; upper half IMC causal breakout
        params.energyBoundaries = bounds;
        params.energyBoundariesProvided = true;
        params.postProcess.enabled = true;
        params.postProcess.sourceDt = 0.05;
        params.postProcess.transportTime = 2.0;
        params.postProcess.useCellVelocities = moving;
#ifdef MONTECARLO_POLARIZATION
        params.withPolarization = true;
        params.postProcess.polarization.enabled = true;
#endif

        auto observer = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 0.45 * L, 4,
            std::vector<double>(bounds.begin(), bounds.end()));
        auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
        physics->setObserver(observer);
        physics->setPostProcessEffectiveElectronTemperatures(std::vector<double>(cells.size(), 1.0e7));
        physics->setPostProcessVolumeEmission(
            std::vector<std::uint8_t>(cells.size(), 1),
            std::vector<std::uint16_t>(cells.size(), lowBandMask),
            1.0, 123);
        // Install passive-cell (importance == 0) WeightSplit to test upscatter splitting live!
        std::vector<double> passiveImp(cells.size(), 0.0);
        physics->setPostProcessWeightSplit(1.0e-50, passiveImp, 4, 256);
        auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
        auto manager = MakeManager(tess, physics, popCtrl, boundary);

        manager.step(cells, 0.05);
        // RICH's RadiationIMC wrapper does not override onBoundaryResult, so credit
        // VacuumBoundary escape energy to the observer (matching ForwardCalculation.cpp).
        observer->addBoxEscapeEnergy(boundary->getEscapedEnergy());

        double const emitted = AllreduceSum(observer->getEmittedEnergy());
        double const escaped = AllreduceSum(observer->getBoxEscapeEnergy());
        double const absorbed = AllreduceSum(observer->getAbsorbedEnergy());
        double const timedOut = AllreduceSum(observer->getTimedOutEnergy());
        double const cutoff = AllreduceSum(observer->getCutoffEnergy());
        double const coreSink = AllreduceSum(observer->getCoreSinkEnergy());
        double const compWork = AllreduceSum(observer->getCompressionWork());
        double const comptonWork = AllreduceSum(observer->getComptonWork());
        double const dopplerWork = AllreduceSum(observer->getDopplerWork());
        std::size_t const ddmcSteps = AllreduceSumSize(physics->getDDMCStepCount());
        std::size_t const ddmcUpscat = AllreduceSumSize(physics->getDDMCUpscatterCount());
        std::size_t const splitEvents = AllreduceSumSize(physics->getPostProcessSplitEvents());
        double const lhs = emitted + compWork + comptonWork + dopplerWork;
        double const rhs = escaped + absorbed + timedOut + cutoff + coreSink;
        double const relErr = std::abs(lhs - rhs) / std::max(1.0, std::abs(emitted));

        if (moving)
            movingRelErrOut = relErr;
        else
            staticRelErrOut = relErr;

        if (GetRank() == 0) {
            std::cout << "[INFO] Hot DDMC+Compton+Pol (moving=" << (moving ? 1 : 0)
                      << ", np=" << GetCommSize() << ", G=" << ENERGY_GROUPS_NUM
                      << "): ddmcSteps=" << ddmcSteps
                      << " upscat=" << ddmcUpscat
                      << " splits=" << splitEvents
                      << " comptonWork=" << comptonWork
                      << " dopplerWork=" << dopplerWork
                      << " relErr=" << relErr << "\n";
        }

        Require(emitted > 0.0, "no energy emitted in thick hot DDMC breakout test");
        Require(ddmcSteps > 0, "DDMC did not activate for tau_es=50");
        Require(ddmcUpscat > 0, "causal Compton breakout did not occur from DDMC");
        Require(splitEvents > 0,
                "passive-cell WeightSplit did not fire live on upscattered packets");
        Require(absorbed > 0.0, "strong low-group sigma_{a,0} coupled absorption deposited zero energy");
        Require(relErr < 1.0e-12, "box energy ledger failed to close to < 1e-12");
        if (moving) {
            Require(std::abs(dopplerWork) > 0.0, "moving box produced zero dopplerWork");
        } else {
            Require(std::abs(dopplerWork) == 0.0, "static box produced non-zero dopplerWork");
        }
    }
    if (GetRank() == 0)
        std::cout << "[PASS] Thick hot DDMC breakout, passive WeightSplit, static & moving ledger (< 1e-12)\n";
}

void TestKleinNishinaPolarization()
{
#ifdef MONTECARLO_POLARIZATION
    std::mt19937_64 rng(314159);
    std::uniform_real_distribution<double> u01Dist(0.0, 1.0);
    auto u01 = [&]() { return u01Dist(rng); };

    // 1. 90-deg Thomson limit: unpolarized -> P = 100%.
    {
        STORM::Particle<Vector3D> p;
        p.velocity = Vector3D(0.0, 0.0, units::clight);
        p.polarizationBasis = Vector3D(1.0, 0.0, 0.0);
        p.stokesQ = 0.0;
        p.stokesU = 0.0;
        p.polarizationInitialized = true;
        STORM::polarization::scatterKleinNishina<Vector3D>(p, 1.0e-6 * units::me_c2, 0.0, u01);
        Require(std::abs(p.stokesQ - 1.0) < 1.0e-10 && std::abs(p.stokesU) < 1.0e-10,
                "90-deg Thomson limit failed P -> 100%");
    }

    // 2. Relativistic recoil depolarization at 90 deg (alpha = 1 -> q' = 2/3, q'^2 + u'^2 <= 1).
    {
        STORM::Particle<Vector3D> p;
        p.velocity = Vector3D(0.0, 0.0, units::clight);
        p.polarizationBasis = Vector3D(1.0, 0.0, 0.0);
        p.stokesQ = 0.0;
        p.stokesU = 0.0;
        p.polarizationInitialized = true;
        STORM::polarization::scatterKleinNishina<Vector3D>(p, 1.0 * units::me_c2, 0.0, u01);
        Require(std::abs(p.stokesQ - (2.0 / 3.0)) < 1.0e-12,
                "relativistic KN 90-deg depolarization failed exact 2/3");
        Require(p.stokesQ * p.stokesQ + p.stokesU * p.stokesU <= 1.0 + 1.0e-14,
                "KN polarization exceeded unity");
    }

    // 3. Zero 0/0 sign flip at forward (mu = +1) and backward (mu = -1).
    for (double const mu : {1.0, -1.0}) {
        STORM::Particle<Vector3D> p;
        p.velocity = Vector3D(0.0, 0.0, units::clight);
        p.polarizationBasis = Vector3D(1.0, 0.0, 0.0);
        p.stokesQ = 0.7;
        p.stokesU = -0.3;
        p.polarizationInitialized = true;
        STORM::polarization::scatterKleinNishina<Vector3D>(p, 0.5 * units::me_c2, mu, u01);
        Require(std::isfinite(p.stokesQ) && std::isfinite(p.stokesU), "degenerate KN produced NaN");
        Require(p.stokesQ * p.stokesQ + p.stokesU * p.stokesU <= 1.0 + 1.0e-14,
                "degenerate KN violated q^2 + u^2 <= 1");
    }
    if (GetRank() == 0)
        std::cout << "[PASS] Klein-Nishina polarization (Thomson 100%, relativistic depol, zero 0/0)\n";
#endif
}

} // namespace

int main(int argc, char** argv)
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#else
    (void) argc;
    (void) argv;
#endif
    int const rank = GetRank();
    int exitCode = 0;
    try {
        double maxPlanckDrift = 0.0;
        double imcRecoil = 0.0;
        double ddmcRecoil = 0.0;
        double staticRelErr = 0.0;
        double movingRelErr = 0.0;

        TestCliAndGeometricCenters();
        TestStaFreeElectronsAndEffectiveTemperature();
        TestPlanckStationarityOverTau30(maxPlanckDrift);
        TestColdXrayRecoilParityImcVsDdmc(imcRecoil, ddmcRecoil);
        TestThickHotDdmcBreakoutAndLedgers(staticRelErr, movingRelErr);
        TestKleinNishinaPolarization();

        if (rank == 0) {
            std::ofstream out("metrics.txt");
            out << std::setprecision(15)
                << "planck_stationarity_rel_drift=" << maxPlanckDrift << "\n"
                << "cold_recoil_imc_mean_weight=" << imcRecoil << "\n"
                << "cold_recoil_ddmc_mean_weight=" << ddmcRecoil << "\n"
                << "static_ledger_rel_err=" << staticRelErr << "\n"
                << "moving_ledger_rel_err=" << movingRelErr << "\n"
                << "status=PASS\n";
            std::cout << "imc_postprocess_compton_ddmc_polarization PASSED\n";
        }
    } catch (std::exception const& e) {
        std::cerr << "imc_postprocess_compton_ddmc_polarization FAILED (rank " << rank << "): " << e.what() << "\n";
        exitCode = 1;
    }
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return exitCode;
}
