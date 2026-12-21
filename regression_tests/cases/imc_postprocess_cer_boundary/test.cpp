// Component 1 regression test:
//   1. Compact-support C1 angular CER surface (continuity, slope continuity,
//      exact log-weighted formula, depth floor, photosphere cap + photosphere<=0
//      guard, open-funnel preservation, and LegacyClipped step preservation).
//   2. Corrugated sawtooth isothermal cavity & uniform gradient:
//      NetReflective & Marshak zero ratchet bias vs LegacyClipped over-injection,
//      Marshak cerScale invariance of 0.25*c*E, frozen per-face spectrumTemperature,
//      HydroMultigroup reflective spectrum preservation, and fleckZeroMask gating.
//   3. WaveTransport / GreyIMCData & host AdvanceDDMC ObserverCoreSinkEnergy,
//      Marshak DDMC birth reciprocity (low-group C scaling + core sink rejection,
//      high-group unattenuated IMC), ledger closure < 1e-12, and fluorescence
//      Eg_time_avg_ weighting vs raw b_g(T_old).
//   4. Moving-blackbody Eulerian CER flux parity (Marshak + useCellVelocities,
//      recovering exact (4/3)*gamma^2*v_n*E_0 and < 1e-12 box ledger closure).
//   5. RICH SphericalObserver HDF5 & statistics round-trip for coreSinkEnergy,
//      comptonWork, dopplerWork, transportSinkResidual, and Schema-2/3 compat.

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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <H5Cpp.h>

#ifdef RICH_MPI
#include <mpi.h>
#endif

#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "CMMC/src/units/units.hpp"
#include "VOLT/Finalize.hpp"
#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/monte/MonteCarloManager3D.hpp"
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/SphericalObserver.hpp"
#include "source/3D/radiation/postprocess/FluxSourceCalculation.hpp"
#include "source/3D/radiation/postprocess/PostProcessCommunication.hpp"
#include "source/3D/radiation/postprocess/PostProcessConfig.hpp"
#include "source/3D/radiation/postprocess/PostProcessRuntime.hpp"
#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/boundary/RigidBoundary.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/monte/radiation/ddmc/AdvanceDDMC.hpp"
#include "source/monte/radiation/ddmc/DDMCWollaegerInterface.hpp"
#include "source/monte/radiation/observer/PlanckFrequencySampler.hpp"
#include "source/monte/wave/GreyIMCData.hpp"
#include "source/monte/particle/Particle.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/utils/hdf5/HDF5Reader.hpp"
#include "source/utils/hdf5/HDF5Writer.hpp"

static_assert(ENERGY_GROUPS_NUM == 4,
              "imc_postprocess_cer_boundary is built with --energy_groups_num=4");

namespace
{

namespace fs = std::filesystem;

constexpr double kPi = 3.14159265358979323846;

void Require(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error("imc_postprocess_cer_boundary FAILED: " + msg);
}

double RelDiff(double a, double b)
{
    double const scale = std::max({std::abs(a), std::abs(b), 1.0e-300});
    return std::abs(a - b) / scale;
}

double ReadH5Double(H5::H5File const& file, std::string const& path)
{
    double value = 0.0;
    file.openDataSet(path).read(&value, H5::PredType::NATIVE_DOUBLE);
    return value;
}

using VacuumBoundary3D = STORM::VacuumBoundary<Vector3D, Tessellation3D>;
using RigidBoundary3D = STORM::RigidBoundary<Vector3D, Tessellation3D>;
using NoPopulationControl3D = STORM::NoPopulationControl<Vector3D, Tessellation3D>;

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

// Piecewise-constant multigroup + grey opacity with portable laws enabled so
// host AdvanceDDMC (WaveDDMCEventEligible) runs directly when !withCompton.
class CerTestOpacity final : public OpacityCalculator
{
public:
    CerTestOpacity(std::array<double, ENERGY_GROUPS_NUM + 1> const& boundaries,
                   std::array<double, ENERGY_GROUPS_NUM> const& kappaAbs,
                   double kappaScat,
                   bool portable = true)
        : kappaAbs_(kappaAbs), kappaScat_(kappaScat), portable_(portable)
    {
        energy_groups_boundary.assign(boundaries.begin(), boundaries.end());
        energy_groups_center.resize(ENERGY_GROUPS_NUM);
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            energy_groups_center[g] = std::sqrt(boundaries[g] * boundaries[g + 1]);
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
    {
        std::array<double, ENERGY_GROUPS_NUM + 1> bounds{};
        for (std::size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
            bounds[g] = energy_groups_boundary[g];
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
            bounds, units::k_boltz * std::max(temperature, 1.0));
        double sum = 0.0;
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            sum += pdf[g] * kappaAbs_[g] * cell.density;
        return sum;
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return kappaAbs_[findGroup(energy)] * cell.density;
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double) const override
    {
        return CalcAbsorptionOpacity(cell, energy);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    {
        return kappaScat_ * cell.density;
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double) const override
    {
        return kappaScat_ * cell.density;
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell, double) const override
    {
        return kappaScat_ * cell.density;
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double, double) const override
    {
        return kappaScat_ * cell.density;
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        double const sig = std::max(CalcPlanckOpacity(cell) + CalcScatteringOpacity(cell), 1.0e-30);
        return CG::speed_of_light / (3.0 * sig);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        double const sig = std::max(CalcAbsorptionOpacity(cell, energy) + kappaScat_ * cell.density, 1.0e-30);
        return CG::speed_of_light / (3.0 * sig);
    }

    STORM::PortableAbsorptionLaw GetPortableAbsorptionLaw() const override
    {
        return portable_ ? STORM::PortableAbsorptionLaw::PiecewiseConstant
                         : STORM::PortableAbsorptionLaw::Unsupported;
    }

    STORM::ThermalFrequencyLaw GetPortableThermalFrequencyLaw() const override
    {
        return portable_ ? STORM::ThermalFrequencyLaw::BoseEinstein0
                         : STORM::ThermalFrequencyLaw::Unsupported;
    }

private:
    std::array<double, ENERGY_GROUPS_NUM> kappaAbs_;
    double kappaScat_;
    bool portable_;
};

std::vector<Vector3D> MakeFibonacciDirections(std::size_t n)
{
    std::vector<Vector3D> dirs;
    dirs.reserve(n);
    double const golden = kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t i = 0; i < n; ++i) {
        double const z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(n);
        double const r = std::sqrt(std::max(0.0, 1.0 - z * z));
        double const phi = golden * static_cast<double>(i);
        dirs.emplace_back(r * std::cos(phi), r * std::sin(phi), z);
    }
    return dirs;
}

std::unique_ptr<imc_postprocess_tde::PostprocessRuntime> MakeRuntime(
    Voronoi3D& tess,
    std::vector<ComputationalCell3D>& cells,
    std::vector<Conserved3D>& extensives,
    std::shared_ptr<EquationOfState> eos,
    std::shared_ptr<OpacityCalculator> opacity,
    std::shared_ptr<SphericalObserver> observer,
    RadiationIMCParameters const& params)
{
    return std::make_unique<imc_postprocess_tde::PostprocessRuntime>(
        0, 1, tess, cells, extensives,
        std::move(eos), opacity, opacity, std::move(observer),
        nullptr, nullptr, nullptr, nullptr, params,
        tess.GetPointNo(), 1.0, 1, ComputationalCell3D{},
        std::vector<double>{}, 0.0,
        [](std::unordered_map<size_t, double>) {});
}

// Independent reference implementation of the compact-support C1 log-radius formula.
double ReferenceSmoothC1Radius(
    std::vector<Vector3D> const& dirs,
    std::vector<double> const& rSmooth,
    std::vector<int> const& resolved,
    std::vector<double> const& rFloor,
    std::vector<double> const& rPhot,
    std::size_t K,
    bool applyFloor,
    bool applyPhotCap,
    Vector3D const& dir)
{
    double const dMag = abs(dir);
    Vector3D const dHat = dir * (1.0 / dMag);
    std::size_t const nRays = dirs.size();

    std::size_t nearest = 0;
    double bestCos = -2.0;
    for (std::size_t r = 0; r < nRays; ++r) {
        double const c = ScalarProd(dHat, dirs[r]);
        if (c > bestCos) {
            bestCos = c;
            nearest = r;
        }
    }
    if (resolved[nearest] == 0)
        return -1.0;

    std::vector<std::pair<double, std::size_t>> resolvedRays;
    for (std::size_t r = 0; r < nRays; ++r) {
        if (resolved[r] != 0 && rSmooth[r] > 0.0) {
            double const c = std::clamp(ScalarProd(dHat, dirs[r]), -1.0, 1.0);
            resolvedRays.emplace_back(std::acos(c), r);
        }
    }
    std::sort(resolvedRays.begin(), resolvedRays.end());
    std::size_t const kUse = std::min(K, resolvedRays.size());
    double const epsTheta = 0.25 * std::sqrt(4.0 * kPi / static_cast<double>(nRays));
    double const thetaCut = (kUse < resolvedRays.size())
        ? resolvedRays[kUse].first
        : (resolvedRays.back().first + epsTheta);
    double const cutInv2 = 1.0 / ((thetaCut + epsTheta) * (thetaCut + epsTheta));

    double wSum = 0.0;
    double logRSum = 0.0;
    double floorSum = 0.0;
    double capW = 0.0;
    double logCapSum = 0.0;
    for (std::size_t j = 0; j < kUse; ++j) {
        double const th = resolvedRays[j].first;
        std::size_t const idx = resolvedRays[j].second;
        double const d = std::max(0.0, 1.0 / ((th + epsTheta) * (th + epsTheta)) - cutInv2);
        double const w = d * d;
        wSum += w;
        logRSum += w * std::log(rSmooth[idx]);
        if (applyFloor && idx < rFloor.size() && rFloor[idx] > 0.0) {
            floorSum += w * rFloor[idx];
        }
        if (applyPhotCap && idx < rPhot.size() && rPhot[idx] > 0.0) {
            capW += w;
            logCapSum += w * std::log(rPhot[idx]);
        }
    }
    double radius = std::exp(logRSum / wSum);
    if (applyFloor && !rFloor.empty())
        radius = std::max(radius, floorSum / wSum);
    if (applyPhotCap && nearest < rPhot.size()) {
        if (rPhot[nearest] <= 0.0) {
            if (rSmooth[nearest] > 0.0 && radius > rSmooth[nearest])
                radius = rSmooth[nearest];
        } else if (capW > 0.0) {
            radius = std::min(radius, std::exp(logCapSum / capW));
        }
    }
    return radius;
}

// ============================================================================
// Test 1: Compact-support C1 angular CER surface + open-funnel preservation
// ============================================================================
void TestSmoothC1Surface()
{
    using namespace imc_postprocess_tde;
    Config cfg;
    cfg.center = Vector3D(0.0, 0.0, 0.0);
    cfg.fluxSourceMappingNeighbours = 6;
    cfg.fluxSourceMappingMaxDepthFactor = 0.0;
    cfg.fluxSourceSmoothingPhotosphereCap = false;
    cfg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;

    std::size_t const nRays = 128;
    std::vector<Vector3D> const dirs = MakeFibonacciDirections(nRays);

    // Find two adjacent resolved rays across x = 0 before building the mesh.
    std::vector<int> resolved(nRays, 1);
    std::vector<double> rSmooth(nRays, 0.0);
    std::vector<double> rFloor(nRays, 0.0);
    std::vector<double> rPhot(nRays, -1.0);
    for (std::size_t r = 0; r < nRays; ++r) {
        Vector3D const& d = dirs[r];
        if (d.z > 0.90) {
            resolved[r] = 0;
        } else {
            double const rad = (d.x > 0.0) ? 3.0e14 : 1.0e14;
            rSmooth[r] = rad;
            // Depth floor at 2.2e14 on x <= 0 southern rays to verify C1 floor interpolation.
            rFloor[r] = (d.x <= 0.0) ? 0.8e14 : 2.2e14;
            if (d.z < -0.2)
                rPhot[r] = 1.5e14;
        }
    }

    std::size_t rayA = nRays;
    std::size_t rayB = nRays;
    double bestPairAngle = 1e9;
    for (std::size_t a = 0; a < nRays; ++a) {
        if (resolved[a] == 0 || dirs[a].x <= 0.0 || std::abs(dirs[a].z) > 0.4)
            continue;
        for (std::size_t b = 0; b < nRays; ++b) {
            if (resolved[b] == 0 || dirs[b].x > 0.0 || std::abs(dirs[b].z) > 0.4)
                continue;
            double const ang = std::acos(std::clamp(ScalarProd(dirs[a], dirs[b]), -1.0, 1.0));
            if (ang < bestPairAngle) {
                bestPairAngle = ang;
                rayA = a;
                rayB = b;
            }
        }
    }
    Require(rayA < nRays && rayB < nRays, "Test 1a failed to locate adjacent cross-step rays");

    Voronoi3D tess(Vector3D(-5.0e14, -5.0e14, -5.0e14), Vector3D(5.0e14, 5.0e14, 5.0e14));
    Vector3D const bisectDir = dirs[rayA] * 0.49 + dirs[rayB] * 0.51;
    std::vector<Vector3D> pts = {
        Vector3D(0.0, 0.0, 1.0e13),            // cell 0: tiny radius inside open polar funnel
        Vector3D(1.0e14, 0.0, 0.0),            // cell 1: x>0, r=1e14 < 3e14 -> inside (0)
        Vector3D(4.0e14, 0.0, 0.0),            // cell 2: x>0, r=4e14 > 3e14 -> outside (1)
        bisectDir * (1.4e14 / abs(bisectDir)), // cell 3: LegacyClipped=1 (R_B=1e14), C1=0 (R_mid~1.73e14)
    };
    tess.Build(pts);
    std::vector<ComputationalCell3D> cells(tess.GetPointNo());
    std::vector<Conserved3D> extensives(tess.GetPointNo());
    RadiationIMCParameters dummyParams;
    auto runtimePtr = MakeRuntime(tess, cells, extensives, nullptr, nullptr, nullptr, dummyParams);
    PostprocessRuntime& runtime = *runtimePtr;
    runtime.fluxSourceEnabled = true;
    runtime.fluxSourceDirections = dirs;
    runtime.fluxSourceSmoothedRadius = rSmooth;
    runtime.fluxSourceRadius = rSmooth;
    runtime.fluxSourceRadiusDirectlyResolved = resolved;
    runtime.fluxSourceMappingFloor = rFloor;
    runtime.fluxSourceSurfacePhotosphere = rPhot;

    // 1a. Sweep across Voronoi bisector: continuous value, C1 slope, exact formula.
    auto evalAt = [&](double t) {
        Vector3D v = dirs[rayA] * (1.0 - t) + dirs[rayB] * t;
        return EvaluateSmoothC1FluxSourceRadius(cfg, runtime, v);
    };

    double const dt = 1.0e-4;
    double const rMinus = evalAt(0.5 - dt);
    double const rMid   = evalAt(0.5);
    double const rPlus  = evalAt(0.5 + dt);
    double const refMid = ReferenceSmoothC1Radius(
        dirs, rSmooth, resolved, rFloor, rPhot,
        cfg.fluxSourceMappingNeighbours, false, false,
        dirs[rayA] * 0.5 + dirs[rayB] * 0.5);

    double const relFormula = RelDiff(rMid, refMid);
    double const jumpRel = std::abs(rPlus - rMinus) / rMid;
    double const slopeL = (rMid - rMinus) / dt;
    double const slopeR = (rPlus - rMid) / dt;
    double const slopeRelDiff = RelDiff(slopeL, slopeR);

    Require(relFormula < 1.0e-12,
            "Test 1a C1 formula mismatch: relErr=" + std::to_string(relFormula));
    Require(jumpRel < 1.0e-3,
            "Test 1a C1 surface discontinuity across Voronoi bisector: jumpRel=" + std::to_string(jumpRel));
    Require(slopeRelDiff < 5.0e-2,
            "Test 1a C1 derivative mismatch across Voronoi bisector: slopeRelDiff=" + std::to_string(slopeRelDiff));

    // 1b. Open-funnel preservation.
    double const funnelRadius = EvaluateSmoothC1FluxSourceRadius(cfg, runtime, Vector3D(0.0, 0.0, 1.0));
    Require(funnelRadius < 0.0, "Test 1b open-funnel direction did not return negative sentinel");

    // 1c. Photosphere cap (with photosphere<=0 guard) and C1 depth floor.
    cfg.fluxSourceSmoothingPhotosphereCap = true;
    cfg.fluxSourceMappingMaxDepthFactor = 2.0;
    Vector3D const noPhotDir(1.0, 0.0, 0.2);
    double const rNoPhot = EvaluateSmoothC1FluxSourceRadius(cfg, runtime, noPhotDir);
    double const refNoPhot = ReferenceSmoothC1Radius(
        dirs, rSmooth, resolved, rFloor, rPhot,
        cfg.fluxSourceMappingNeighbours, true, true, noPhotDir);
    Require(rNoPhot > 2.0e14 && RelDiff(rNoPhot, refNoPhot) < 1.0e-12,
            "Test 1c photosphere<=0 guard failed: rNoPhot=" + std::to_string(rNoPhot));

    // Also verify a low-radius ray with photosphere<=0 next to taller neighbors
    // is NEVER raised above its own radius when smoothingPhotosphereCap is on!
    double const rNoRaise = EvaluateSmoothC1FluxSourceRadius(cfg, runtime, dirs[rayB]);
    Require(rNoRaise <= rSmooth[rayB] * (1.0 + 1.0e-12),
            "Test 1c photosphere<=0 direction was raised above its own radius: rNoRaise=" +
                std::to_string(rNoRaise) + " vs own=" + std::to_string(rSmooth[rayB]));

    Vector3D const southDir(0.5, 0.0, -0.866);
    double const rSouth = EvaluateSmoothC1FluxSourceRadius(cfg, runtime, southDir);
    double const refSouth = ReferenceSmoothC1Radius(
        dirs, rSmooth, resolved, rFloor, rPhot,
        cfg.fluxSourceMappingNeighbours, true, true, southDir);
    Require(RelDiff(rSouth, 1.5e14) < 1.0e-12 && RelDiff(rSouth, refSouth) < 1.0e-12,
            "Test 1c southern photosphere cap failed: rSouth=" + std::to_string(rSouth));

    // Also verify depth floor actually raises a dipped smoothed radius using C1 weights,
    // including mixed rFloor > 0 and rFloor == 0 neighbors without a discontinuous jump!
    runtime.fluxSourceSmoothedRadius = std::vector<double>(nRays, 0.5e14);
    for (std::size_t r = 0; r < nRays; ++r)
        if (resolved[r] == 0)
            runtime.fluxSourceSmoothedRadius[r] = 0.0;
    cfg.fluxSourceSmoothingPhotosphereCap = false;
    double const rFloored = EvaluateSmoothC1FluxSourceRadius(cfg, runtime, Vector3D(1.0, 0.0, 0.0));
    double const refFloored = ReferenceSmoothC1Radius(
        dirs, runtime.fluxSourceSmoothedRadius, resolved, rFloor, rPhot,
        cfg.fluxSourceMappingNeighbours, true, false, Vector3D(1.0, 0.0, 0.0));
    Require(rFloored > 2.0e14 && RelDiff(rFloored, refFloored) < 1.0e-12,
            "Test 1c C1 depth floor failed: rFloored=" + std::to_string(rFloored));

    // Mixed zero/positive floor continuity across the rayA (floor=2.2e14) / rayB (floor=0) bisector:
    std::vector<double> mixedFloor = rFloor;
    for (std::size_t r = 0; r < nRays; ++r)
        if (dirs[r].x <= 0.0)
            mixedFloor[r] = 0.0;
    runtime.fluxSourceMappingFloor = mixedFloor;
    auto evalMixedFloor = [&](double t) {
        Vector3D v = dirs[rayA] * (1.0 - t) + dirs[rayB] * t;
        return EvaluateSmoothC1FluxSourceRadius(cfg, runtime, v);
    };
    double const rfM = evalMixedFloor(0.5 - dt);
    double const rf0 = evalMixedFloor(0.5);
    double const rfP = evalMixedFloor(0.5 + dt);
    double const refMixed0 = ReferenceSmoothC1Radius(
        dirs, runtime.fluxSourceSmoothedRadius, resolved, mixedFloor, rPhot,
        cfg.fluxSourceMappingNeighbours, true, false, dirs[rayA] * 0.5 + dirs[rayB] * 0.5);
    double const mfSlopeL = (rf0 - rfM) / dt;
    double const mfSlopeR = (rfP - rf0) / dt;
    Require(RelDiff(rf0, refMixed0) < 1.0e-12,
            "Test 1c mixed zero/positive floor formula mismatch");
    Require(std::abs(rfP - rfM) / rf0 < 5.0e-3,
            "Test 1c mixed zero/positive floor discontinuous across support boundary: jumpRel=" +
                std::to_string(std::abs(rfP - rfM) / rf0) + " rfM=" + std::to_string(rfM) +
                " rf0=" + std::to_string(rf0) + " rfP=" + std::to_string(rfP));
    Require(RelDiff(mfSlopeL, mfSlopeR) < 5.0e-2,
            "Test 1c mixed zero/positive floor derivative discontinuous: slopeL=" +
                std::to_string(mfSlopeL) + " slopeR=" + std::to_string(mfSlopeR));
    runtime.fluxSourceMappingFloor = rFloor;
    runtime.fluxSourceSmoothedRadius = rSmooth;

    // 1d. BuildOutsideFluxSourceMask: open-funnel cell stays outside==1;
    //     LegacyClipped preserves exact nearest-ray step mapping.
    cfg.fluxSourceSmoothingPhotosphereCap = false;
    cfg.fluxSourceMappingMaxDepthFactor = 0.0;

    cfg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
    auto const maskC1 = BuildOutsideFluxSourceMask(cfg, runtime);
    Require(maskC1.size() >= 4, "Test 1d maskC1 size mismatch");
    Require(maskC1[0] == 1, "Test 1d open-funnel cell was closed under C1 surface");
    Require(maskC1[1] == 0, "Test 1d interior cell marked outside");
    Require(maskC1[2] == 1, "Test 1d exterior cell marked inside");
    Require(maskC1[3] == 0, "Test 1d bisector cell did not follow smooth C1 surface");

    cfg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::LegacyClipped;
    auto const maskLegacy = BuildOutsideFluxSourceMask(cfg, runtime);
    Require(maskLegacy[0] == 1, "Test 1d open-funnel cell was closed under LegacyClipped");
    Require(maskLegacy[3] == 1, "Test 1d LegacyClipped did not preserve exact nearest-ray step mapping");

    std::cout << "PASS: Test 1 (Smooth C1 CER surface, formula err=" << relFormula
              << ", slopeRelDiff=" << slopeRelDiff << ", open funnel + LegacyClipped preserved)\n";
}

// Helper: build a 3D corrugated sawtooth Voronoi mesh separating an interior
// region (ix < 2) from an exterior cavity (ix >= 2).
struct CorrugatedCavitySetup
{
    double halfL = 1.0e14;
    Voronoi3D tess;
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;

    CorrugatedCavitySetup(double L)
        : halfL(L), tess(Vector3D(-L, -L, -L), Vector3D(L, L, L)) {}
};

CorrugatedCavitySetup BuildCorrugatedCavity(
    double rho, double tBase, double gradE, double sawtoothNoiseFrac,
    Vector3D const& velocity,
    std::array<double, ENERGY_GROUPS_NUM + 1> const& bounds,
    double staggerFrac = 0.18)
{
    double const L = 1.0e14;
    CorrugatedCavitySetup out(L);
    std::size_t const nx = 4, ny = 4, nz = 4;
    double const dx = 2.0 * L / static_cast<double>(nx);
    double const dy = 2.0 * L / static_cast<double>(ny);
    double const dz = 2.0 * L / static_cast<double>(nz);

    std::vector<Vector3D> pts;
    for (std::size_t ix = 0; ix < nx; ++ix) {
        for (std::size_t iy = 0; iy < ny; ++iy) {
            for (std::size_t iz = 0; iz < nz; ++iz) {
                double const stagger = ((iy + iz) % 2 == 0) ? (staggerFrac * dx) : (-staggerFrac * dx);
                double const x = -L + (static_cast<double>(ix) + 0.5) * dx + stagger;
                double const y = -L + (static_cast<double>(iy) + 0.5) * dy;
                double const z = -L + (static_cast<double>(iz) + 0.5) * dz;
                pts.emplace_back(x, y, z);
            }
        }
    }

    out.tess.Build(pts);
    std::size_t const n = out.tess.GetPointNo();
    out.cells.assign(n, ComputationalCell3D{});
    out.extensives.assign(n, Conserved3D{});
    ComputationalCell3D::energyBoundaries = bounds;

    double const e0 = CG::radiation_constant * std::pow(tBase, 4);
    auto const basePdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
        bounds, units::k_boltz * tBase);
    double const cv = 1.0e8;

    for (std::size_t i = 0; i < n; ++i) {
        std::size_t const iz = i % nz;
        std::size_t const iy = (i / nz) % ny;
        std::size_t const ix = i / (ny * nz);
        Vector3D const& p = out.tess.GetMeshPoint(i);
        // Zero-mean alternating +/- E_rad perturbation across the checkerboard
        // sawtooth wall (parity +1 vs -1 has equal area and opposite sign!).
        double const parity = ((iy + iz) % 2 == 0) ? 1.0 : -1.0;
        double const sideSign = (ix < 2) ? 1.0 : -1.0;
        double const eNoise = sawtoothNoiseFrac * e0 * parity * sideSign;
        double const eVol = std::max(0.05 * e0, e0 + gradE * (-p.x) + eNoise);
        double const tRad = std::pow(eVol / CG::radiation_constant, 0.25);

        auto& c = out.cells[i];
        c.ID = i;
        c.density = rho;
        c.temperature = tRad;
        c.internal_energy = cv * tRad;
        c.pressure = (2.0 / 3.0) * rho * c.internal_energy;
        c.velocity = velocity;
        c.Erad = eVol / rho;
        c.Eg.fill(0.0);
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            c.Eg[g] = (eVol * basePdf[g]) / rho;

        double const vol = out.tess.GetVolume(i);
        out.extensives[i].mass = rho * vol;
        out.extensives[i].internal_energy = out.extensives[i].mass * c.internal_energy;
        out.extensives[i].momentum = velocity * out.extensives[i].mass;
        out.extensives[i].energy = out.extensives[i].internal_energy +
                                   0.5 * out.extensives[i].mass * ScalarProd(velocity, velocity);
        out.extensives[i].Erad = eVol * vol;
        out.extensives[i].Eg.fill(0.0);
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
            out.extensives[i].Eg[g] = eVol * basePdf[g] * vol;
    }
    return out;
}

std::unique_ptr<imc_postprocess_tde::PostprocessRuntime> MakeSawtoothRuntime(
    CorrugatedCavitySetup& setup,
    std::shared_ptr<EquationOfState> eos,
    std::shared_ptr<OpacityCalculator> opacity,
    RadiationIMCParameters const& params,
    imc_postprocess_tde::Config& cfg)
{
    using namespace imc_postprocess_tde;
    cfg = Config{};
    cfg.center = Vector3D(-100.0 * setup.halfL, 0.0, 0.0);
    cfg.radius = 105.0 * setup.halfL;
    cfg.nObservers = 1;
    cfg.sourceDt = 1.0;
    cfg.fluxSourceCompare = true;
    cfg.fluxSourceRemoveEnclosedOutside = false;
    cfg.fluxSourceFaceFlux = FluxSourceFaceFlux::Hydro;
    cfg.fluxSourceSpectrumTemperature = FluxSourceSpectrumTemperature::Radiation;
    cfg.useCellVelocities = false;

    auto observer = std::make_shared<SphericalObserver>(
        cfg.center, cfg.radius, cfg.nObservers, opacity->energy_groups_boundary);
    auto rt = MakeRuntime(setup.tess, setup.cells, setup.extensives,
                          std::move(eos), std::move(opacity), std::move(observer), params);
    rt->fluxSourceEnabled = true;
    rt->fluxSourceDirections = {Vector3D(1.0, 0.0, 0.0)};
    rt->fluxSourceRadiusDirectlyResolved = {1};
    rt->fluxSourceRadius = {100.0 * setup.halfL};
    rt->fluxSourceSmoothedRadius = {100.0 * setup.halfL};
    rt->fluxSourceSurfacePhotosphere = {-1.0};
    rt->fluxSourceGreyPhotosphere = {-1.0};
    rt->fluxSourceGreyPhotosphereResolved = {0};
    return rt;
}

// ============================================================================
// Test 2: Corrugated sawtooth isothermal cavity & gradient
// ============================================================================
void TestCorrugatedSawtoothCavity()
{
    using namespace imc_postprocess_tde;
    double const eV = 1.602176634e-12;
    std::array<double, ENERGY_GROUPS_NUM + 1> const bounds = {
        0.1 * eV, 2.0 * eV, 8.0 * eV, 30.0 * eV, 1.0e3 * eV
    };
    double const rho = 1.0e-10;
    double const tBase = 4.0e4;
    double const e0 = CG::radiation_constant * std::pow(tBase, 4);
    auto opacity = std::make_shared<CerTestOpacity>(
        bounds, std::array<double, ENERGY_GROUPS_NUM>{1.0, 0.5, 0.2, 0.1}, 0.2, true);
    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, 1.0e8, 1.0, 0.0);

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 8;
    params.withMultigroupOpacity = true;
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = 1.0;
    params.postProcess.transportTime = 1.0e6;

    // 2a. Isothermal sawtooth cavity with zero-mean +/- 20% checkerboard noise
    //     and temperature-independent grey opacity (so D is constant and opposite-
    //     parity faces cancel to machine precision!):
    //     LegacyClipped ratchets positive half-cycles into large spurious luminosity,
    //     while NetReflective cancels to ~0!
    {
        auto greyOp = std::make_shared<CerTestOpacity>(
            bounds, std::array<double, ENERGY_GROUPS_NUM>{1.0, 1.0, 1.0, 1.0}, 0.2, true);
        auto setupLegacy = BuildCorrugatedCavity(rho, tBase, 0.0, 0.20, Vector3D(0, 0, 0), bounds, 0.18);
        auto boundaryLegacy = std::make_shared<RigidBoundary3D>(setupLegacy.tess);
        Config cfgLegacy;
        auto rtLegacy = MakeSawtoothRuntime(setupLegacy, eos, greyOp, params, cfgLegacy);
        cfgLegacy.fluxSourceBoundaryMode = FluxSourceBoundaryMode::LegacyClipped;
        RadiationIMC physLegacy(setupLegacy.tess, boundaryLegacy, setupLegacy.cells, setupLegacy.extensives, eos, greyOp, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgLegacy, *rtLegacy, physLegacy, *greyOp, true);
        Require(rtLegacy->fluxSourceRawLuminosity > 0.0,
                "Test 2a LegacyClipped expected positive raw ratchet luminosity");
        Require(rtLegacy->fluxSourceInjectedLuminosity > 0.0,
                "Test 2a LegacyClipped expected positive injected ratchet luminosity");
        Require(!physLegacy.hasPostProcessExternalSourceAbsorbInward(),
                "Test 2a LegacyClipped should keep reflective boundary");

        auto setupNet = BuildCorrugatedCavity(rho, tBase, 0.0, 0.20, Vector3D(0, 0, 0), bounds, 0.18);
        auto boundaryNet = std::make_shared<RigidBoundary3D>(setupNet.tess);
        Config cfgNet;
        auto rtNet = MakeSawtoothRuntime(setupNet, eos, greyOp, params, cfgNet);
        cfgNet.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
        RadiationIMC physNet(setupNet.tess, boundaryNet, setupNet.cells, setupNet.extensives, eos, greyOp, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgNet, *rtNet, physNet, *greyOp, true);
        Require(rtNet->fluxSourceInjectedLuminosity <= 1.0e-10 * rtLegacy->fluxSourceRawLuminosity,
                "Test 2a NetReflective failed to eliminate isothermal sawtooth ratchet: injected=" +
                    std::to_string(rtNet->fluxSourceInjectedLuminosity) +
                    " vs legacy=" + std::to_string(rtLegacy->fluxSourceRawLuminosity));
        Require(!physNet.hasPostProcessExternalSourceAbsorbInward(),
                "Test 2a NetReflective should keep reflective boundary");
        Require(!rtNet->fluxSourceFaceTable.empty() &&
                    rtNet->fluxSourceFaceTable.faceEnergies.size() == rtNet->fluxSourceFaceTable.keys.size() &&
                    rtNet->fluxSourceFaceTable.faceTradSnap.size() == rtNet->fluxSourceFaceTable.keys.size() &&
                    rtNet->fluxSourceFaceTable.faceVn.size() == rtNet->fluxSourceFaceTable.keys.size(),
                "Test 2a per-face frozen CER table missing required arrays");
    }

    // 2b. Corrugated sawtooth with net positive gradient + +/- 25% alternating noise:
    //     Verify NetReflective exact net luminosity (< LegacyClipped raw), Marshak
    //     cerScale invariance of 0.25*c*E, HydroMultigroup per-group table, and
    //     fleckZeroMask gating.
    {
        auto setup = BuildCorrugatedCavity(rho, tBase, 0.12 * e0 / 1.0e14, 0.25, Vector3D(0, 0, 0), bounds, 0.18);
        auto boundary = std::make_shared<RigidBoundary3D>(setup.tess);

        Config cfgLegacy;
        auto rtLegacy = MakeSawtoothRuntime(setup, eos, opacity, params, cfgLegacy);
        cfgLegacy.fluxSourceBoundaryMode = FluxSourceBoundaryMode::LegacyClipped;
        RadiationIMC physLegacy(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgLegacy, *rtLegacy, physLegacy, *opacity, true);

        Config cfgNet;
        auto rtNet = MakeSawtoothRuntime(setup, eos, opacity, params, cfgNet);
        cfgNet.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
        RadiationIMC physNet(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgNet, *rtNet, physNet, *opacity, true);

        double tableSignedSum = 0.0;
        double tablePosSum = 0.0;
        for (double v : rtNet->fluxSourceFaceTable.values) {
            tableSignedSum += v;
            if (v > 0.0)
                tablePosSum += v;
        }
        Require(tableSignedSum > 0.0 && tablePosSum > 1.2 * tableSignedSum,
                "Test 2b sawtooth noise did not produce significant positive-vs-net gap");
        Require(RelDiff(rtLegacy->fluxSourceRawLuminosity, tablePosSum) < 1.0e-12,
                "Test 2b LegacyClipped raw luminosity mismatch");
        Require(RelDiff(rtNet->fluxSourceRawLuminosity, tableSignedSum) < 1.0e-12 &&
                    RelDiff(rtNet->fluxSourceInjectedLuminosity, tableSignedSum) < 1.0e-12,
                "Test 2b NetReflective did not match exact signed net luminosity: injected=" +
                    std::to_string(rtNet->fluxSourceInjectedLuminosity) +
                    " signed=" + std::to_string(tableSignedSum));
        Require(rtNet->fluxSourceInjectedLuminosity < rtLegacy->fluxSourceInjectedLuminosity,
                "Test 2b NetReflective should inject strictly less than LegacyClipped ratchet");

        // NetReflective grey-pass transition: observer has 1 coarse direction while
        // fluxSourceDirections has 16 finer directions (one per checkerboard column),
        // mirroring constructionRays > observer.count. After observer.reset() (as in
        // RunGreyPostprocess), rebuilding must keep the frozen observer patch grid
        // instead of falling back to the 16 construction-ray directions.
        {
            auto makeFineDirections = [&](Vector3D const& center) {
                std::vector<Vector3D> dirs;
                double const cellWidth = 2.0 * setup.halfL / 4.0;
                for (std::size_t iy = 0; iy < 4; ++iy) {
                    for (std::size_t iz = 0; iz < 4; ++iz) {
                        double const y = -setup.halfL + (static_cast<double>(iy) + 0.5) * cellWidth;
                        double const z = -setup.halfL + (static_cast<double>(iz) + 0.5) * cellWidth;
                        Vector3D d = Vector3D(0.0, y, z) - center;
                        d *= 1.0 / abs(d);
                        dirs.push_back(d);
                    }
                }
                return dirs;
            };
            auto setFineRays = [&](PostprocessRuntime& rt, Config const& cfgFine) {
                auto dirs = makeFineDirections(cfgFine.center);
                std::size_t const nDirs = dirs.size();
                rt.fluxSourceDirections = std::move(dirs);
                rt.fluxSourceRadiusDirectlyResolved.assign(nDirs, 1);
                rt.fluxSourceRadius.assign(nDirs, 100.0 * setup.halfL);
                rt.fluxSourceSmoothedRadius.assign(nDirs, 100.0 * setup.halfL);
                rt.fluxSourceSurfacePhotosphere.assign(nDirs, -1.0);
                rt.fluxSourceGreyPhotosphere.assign(nDirs, -1.0);
                rt.fluxSourceGreyPhotosphereResolved.assign(nDirs, 0);
            };

            // Sanity check that the 16 fine directions genuinely produce a strictly
            // larger NetReflective luminosity than the 1-observer patch grid (so a
            // fallback after observer.reset() would exceed the 1e-8 rebuild guard).
            Config cfgFineOnly;
            auto rtFineOnly = MakeSawtoothRuntime(setup, eos, opacity, params, cfgFineOnly);
            cfgFineOnly.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
            setFineRays(*rtFineOnly, cfgFineOnly);
            rtFineOnly->observer.reset();
            RadiationIMC physFineOnly(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
            ConfigureFluxSourceForCurrentDecomposition(cfgFineOnly, *rtFineOnly, physFineOnly, *opacity, true);
            Require(rtFineOnly->fluxSourceRawLuminosity > 1.05 * tableSignedSum,
                    "Test 2b fine-ray NetReflective baseline did not diverge from coarse observer patch grid");

            Config cfgGreyReset;
            auto rtGreyReset = MakeSawtoothRuntime(setup, eos, opacity, params, cfgGreyReset);
            cfgGreyReset.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
            setFineRays(*rtGreyReset, cfgGreyReset);
            RadiationIMC physMgReset(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
            ConfigureFluxSourceForCurrentDecomposition(cfgGreyReset, *rtGreyReset, physMgReset, *opacity, true);
            Require(rtGreyReset->fluxSourcePatchDirections.size() == 1,
                    "Test 2b NetReflective did not freeze observer patch directions on first setup");
            Require(RelDiff(rtGreyReset->fluxSourceRawLuminosity, tableSignedSum) < 1.0e-12,
                    "Test 2b NetReflective coarse-observer setup luminosity mismatch");

            // Simulate RunGreyPostprocess releasing the MG observer before rebuilding CER sources.
            rtGreyReset->observer.reset();
            RadiationIMC physGreyReset(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
            ConfigureFluxSourceForCurrentDecomposition(cfgGreyReset, *rtGreyReset, physGreyReset, *opacity, false);
            Require(rtGreyReset->fluxSourcePatchDirections.size() == 1,
                    "Test 2b NetReflective patch directions changed after observer.reset()");
            Require(RelDiff(rtGreyReset->fluxSourceRawLuminosity, tableSignedSum) < 1.0e-12 &&
                        RelDiff(rtGreyReset->fluxSourceInjectedLuminosity, tableSignedSum) < 1.0e-12,
                    "Test 2b NetReflective grey rebuild after observer.reset() altered luminosity");
        }

        // Marshak mode: dedicated runtime, first setup at scale=1.0, then rebuild at scale=2.0.
        // Verifies BOTH cerScale scaling ONLY 0.5*L_n AND rebuild rawLuminosity invariance!
        Config cfgMarshak;
        auto rtMarshak = MakeSawtoothRuntime(setup, eos, opacity, params, cfgMarshak);
        cfgMarshak.fluxSourceBoundaryMode = FluxSourceBoundaryMode::Marshak;
        rtMarshak->fluxSourceLuminosityScale = 1.0;
        RadiationIMC physM1(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgMarshak, *rtMarshak, physM1, *opacity, true);
        Require(physM1.hasPostProcessExternalSourceAbsorbInward(),
                "Test 2b Marshak did not enable absorbInward");
        double const lMarshak1 = rtMarshak->fluxSourceInjectedLuminosity;
        double const lMarshakRaw = rtMarshak->fluxSourceRawLuminosity;

        rtMarshak->fluxSourceLuminosityScale = 2.0;
        RadiationIMC physM2(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgMarshak, *rtMarshak, physM2, *opacity, true);
        double const lMarshak2 = rtMarshak->fluxSourceInjectedLuminosity;
        Require(RelDiff(rtMarshak->fluxSourceRawLuminosity, lMarshakRaw) < 1.0e-12,
                "Test 2b Marshak rebuild altered unscaled fluxSourceRawLuminosity");

        double const diffObserved = lMarshak2 - lMarshak1;
        double const diffExpected = 0.5 * tableSignedSum;
        Require(RelDiff(diffObserved, diffExpected) < 1.0e-9,
                "Test 2b Marshak cerScale scaled 0.25*c*E instead of ONLY 0.5*F_n: obs=" +
                    std::to_string(diffObserved) + " exp=" + std::to_string(diffExpected));
        Require(lMarshak2 < 1.5 * lMarshak1,
                "Test 2b Marshak cerScale=2 erroneously doubled isotropic blackbody half-range term");

        // HydroMultigroup under NetReflective:
        Config cfgMg;
        auto rtMg = MakeSawtoothRuntime(setup, eos, opacity, params, cfgMg);
        cfgMg.fluxSourceFaceFlux = FluxSourceFaceFlux::HydroMultigroup;
        cfgMg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
        RadiationIMC physMg(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgMg, *rtMg, physMg, *opacity, true);
        double mgSigned = 0.0;
        for (double v : rtMg->fluxSourceFaceTable.values)
            mgSigned += v;
        Require(rtMg->fluxSourceFaceTable.channels == ENERGY_GROUPS_NUM,
                "Test 2b HydroMultigroup face table did not store ENERGY_GROUPS_NUM channels");
        Require(RelDiff(rtMg->fluxSourceInjectedLuminosity, mgSigned) < 1.0e-12,
                "Test 2b HydroMultigroup NetReflective net luminosity mismatch");

        // fleckZeroMask gating on volume emission:
        Config cfgVol;
        auto rtVol = MakeSawtoothRuntime(setup, eos, opacity, params, cfgVol);
        cfgVol.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
        cfgVol.volumeEmissionEnabled = true;
        cfgVol.volumeEmissionCutoffFraction = 0.0;
        std::vector<std::uint8_t> fleckZeroMask(setup.tess.GetPointNo(), 1);
        RadiationIMC physVol(setup.tess, boundary, setup.cells, setup.extensives, eos, opacity, params);
        ConfigureFluxSourceForCurrentDecomposition(cfgVol, *rtVol, physVol, *opacity, true, &fleckZeroMask);
        auto volObserver = std::make_shared<SphericalObserver>(
            cfgVol.center, cfgVol.radius, 4, std::vector<double>(bounds.begin(), bounds.end()));
        physVol.setObserver(volObserver);
        (void)physVol.preStep(1.0);
        Require(physVol.getLastVolumeEmissionCells() == 0 && physVol.getLastVolumeEmissionEnergy() == 0.0,
                "Test 2b fleckZeroMask did not suppress volume emission on kLteEligible cells");
    }

    // 2c. Live isothermal Marshak cavity transport test (rigid outer cavity):
    //     Every packet emitted from the Marshak CER face reflects off the rigid cavity
    //     walls and returns straight into the CER face -> 100% absorbed into coreSinkEnergy
    //     (zero net CER bias) and ledger residual < 1e-12!
    {
        double const L = 1.0e13;
        Voronoi3D tess(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L));
        std::vector<Vector3D> pts;
        for (int ix = 0; ix < 2; ++ix)
            for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 2; ++iz)
                    pts.emplace_back((ix + 0.5) * 0.5 * L, (iy + 0.5) * 0.5 * L, (iz + 0.5) * 0.5 * L);
        tess.Build(pts);

        std::size_t const n = tess.GetPointNo();
        std::vector<ComputationalCell3D> cells(n);
        std::vector<Conserved3D> extensives(n);
        ComputationalCell3D::energyBoundaries = bounds;
        double const tIso = 3.0e4;
        double const rhoThin = 1.0e-18;
        for (std::size_t i = 0; i < n; ++i) {
            cells[i].ID = i;
            cells[i].density = rhoThin;
            cells[i].temperature = tIso;
            cells[i].internal_energy = 1.0e8 * tIso;
            cells[i].pressure = (2.0 / 3.0) * rhoThin * cells[i].internal_energy;
            cells[i].Erad = CG::radiation_constant * std::pow(tIso, 4) / rhoThin;
            cells[i].Eg.fill(cells[i].Erad / ENERGY_GROUPS_NUM);
            double const vol = tess.GetVolume(i);
            extensives[i].mass = rhoThin * vol;
            extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
            extensives[i].energy = extensives[i].internal_energy;
            extensives[i].Erad = cells[i].Erad * extensives[i].mass;
            extensives[i].Eg.fill(extensives[i].Erad / ENERGY_GROUPS_NUM);
        }

        auto thinOp = std::make_shared<CerTestOpacity>(
            bounds, std::array<double, ENERGY_GROUPS_NUM>{0.0, 0.0, 0.0, 0.0}, 0.0, true);
        auto boundary = std::make_shared<RigidBoundary3D>(tess);
        RadiationIMCParameters pIso;
        pIso.newPhotonsPerCell = 32;
        pIso.withMultigroupOpacity = true;
        pIso.withDDMC = false;
        pIso.withRandomWalk = false;
        pIso.energyBoundaries = bounds;
        pIso.energyBoundariesProvided = true;
        pIso.postProcess.enabled = true;
        pIso.postProcess.sourceDt = 1.0;
        pIso.postProcess.transportTime = 1.0e6;

        auto observer = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 2.0 * L, 4,
            std::vector<double>(bounds.begin(), bounds.end()));
        auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, thinOp, pIso);
        physics->setObserver(observer);

        std::vector<RadiationIMC::PostProcessExternalSource> sources;
        double const fluxIso = 0.25 * CG::speed_of_light * CG::radiation_constant * std::pow(tIso, 4);
        for (std::size_t face = 0; face < tess.GetTotalFacesNumber(); ++face) {
            auto const nb = tess.GetFaceNeighbors(face);
            if (nb.first >= n || nb.second >= n)
                continue;
            bool const firstOut = tess.GetMeshPoint(nb.first).x > 0.5 * L;
            bool const secondOut = tess.GetMeshPoint(nb.second).x > 0.5 * L;
            if (firstOut == secondOut)
                continue;
            std::size_t const outCell = firstOut ? nb.first : nb.second;
            std::size_t const inCell = firstOut ? nb.second : nb.first;
            Vector3D nrm = tess.GetMeshPoint(outCell) - tess.GetMeshPoint(inCell);
            nrm = nrm * (1.0 / abs(nrm));
            RadiationIMC::PostProcessExternalSource src;
            src.cellID = cells[outCell].ID;
            src.interiorCellID = cells[inCell].ID;
            src.faceIndex = face;
            src.location = tess.FaceCM(face);
            src.outwardNormal = nrm;
            src.luminosity = fluxIso * tess.GetArea(face);
            src.spectrumTemperature = tIso;
            sources.push_back(src);
        }
        Require(!sources.empty(), "Test 2c failed to build isothermal Marshak faces");
        physics->setPostProcessExternalSources(sources);
        physics->setPostProcessExternalSourceAbsorbInward(true);

        auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
        auto manager = MakeManager(tess, physics, popCtrl, boundary);
        manager.step(cells, 1.0);

        double const emitted = observer->getEmittedEnergy();
        double const coreSink = observer->getCoreSinkEnergy();
        double const residual = std::abs(
            emitted + observer->getCompressionWork() + observer->getComptonWork() + observer->getDopplerWork() -
            observer->getAbsorbedEnergy() - coreSink - observer->getBoxEscapeEnergy() -
            observer->getTimedOutEnergy() - observer->getCutoffEnergy());
        Require(emitted > 0.0, "Test 2c isothermal Marshak cavity emitted zero energy");
        Require(RelDiff(coreSink, emitted) < 1.0e-12,
                "Test 2c isothermal Marshak cavity had nonzero net CER bias: emitted=" +
                    std::to_string(emitted) + " coreSink=" + std::to_string(coreSink));
        Require(residual / emitted < 1.0e-12,
                "Test 2c isothermal Marshak ledger residual=" + std::to_string(residual / emitted));
    }

    std::cout << "PASS: Test 2 (Corrugated sawtooth isothermal cavity & gradient: "
              << "NetReflective & Marshak zero ratchet bias, cerScale invariance, "
              << "HydroMultigroup, fleckZeroMask)\n";
}

// ============================================================================
// Test 3: WaveTransport / GreyIMCData & Host DDMC ObserverCoreSinkEnergy,
//         Marshak DDMC Birth Reciprocity, & Fluorescence Eg_time_avg_
// ============================================================================
void TestDDMCCoreSinkAndFluorescence()
{
    double const eV = 1.602176634e-12;
    std::array<double, ENERGY_GROUPS_NUM + 1> const bounds = {
        0.1 * eV, 2.0 * eV, 8.0 * eV, 30.0 * eV, 1.0e3 * eV
    };

    // 3a. Host AdvanceDDMC (WaveDDMCEventEligible) + Marshak DDMC birth reciprocity:
    //     4x4x4 box with optically thick low groups (g=0,1 => tau_cell=50 -> DDMC)
    //     and optically thin high groups (g=2,3 => tau_cell=0.05 -> IMC), so g_cut = 2!
    {
        double const L = 4.0e12;
        double const dx = L / 4.0;
        Voronoi3D tess(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L));
        std::vector<Vector3D> pts;
        for (int ix = 0; ix < 4; ++ix)
            for (int iy = 0; iy < 4; ++iy)
                for (int iz = 0; iz < 4; ++iz)
                    pts.emplace_back((ix + 0.5) * dx, (iy + 0.5) * dx, (iz + 0.5) * dx);
        tess.Build(pts);

        std::size_t const n = tess.GetPointNo();
        double const rho = 1.0e-10;
        auto opacity = std::make_shared<CerTestOpacity>(
            bounds, std::array<double, ENERGY_GROUPS_NUM>{0.5, 0.5, 5.0e-4, 5.0e-4}, 0.0, true);
        auto eos = std::make_shared<IdealGas>(5.0 / 3.0, 1.0e8, 1.0, 0.0);
        auto boundary = std::make_shared<VacuumBoundary3D>(tess);

        std::vector<ComputationalCell3D> cells(n);
        std::vector<Conserved3D> extensives(n);
        ComputationalCell3D::energyBoundaries = bounds;
        double const t0 = 4.0e4;
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
            bounds, units::k_boltz * t0);
        double const eVol = CG::radiation_constant * std::pow(t0, 4);
        for (std::size_t i = 0; i < n; ++i) {
            cells[i].ID = i;
            cells[i].density = rho;
            cells[i].temperature = t0;
            cells[i].internal_energy = 1.0e8 * t0;
            cells[i].pressure = (2.0 / 3.0) * rho * cells[i].internal_energy;
            cells[i].Erad = eVol / rho;
            cells[i].Eg.fill(0.0);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                cells[i].Eg[g] = eVol * pdf[g] / rho;
            double const vol = tess.GetVolume(i);
            extensives[i].mass = rho * vol;
            extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
            extensives[i].energy = extensives[i].internal_energy;
            extensives[i].Erad = eVol * vol;
            extensives[i].Eg.fill(0.0);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                extensives[i].Eg[g] = eVol * pdf[g] * vol;
        }

        RadiationIMCParameters params;
        params.newPhotonsPerCell = 64;
        params.withMultigroupOpacity = true;
        params.withDDMC = true;
        params.withMultigroupDDMC = true;
        params.ddmcMinCellOpticalDepth = 10.0;
        params.ddmcExternalSourceMinFaceOpticalDepth = 5.0;
        params.withCompton = false;
        params.withRandomWalk = false;
        params.withEgTimeAvg = true;
#ifdef MONTECARLO_POLARIZATION
        params.withPolarization = false;
        params.postProcess.polarization.enabled = false;
#endif
        params.energyBoundaries = bounds;
        params.energyBoundariesProvided = true;
        params.postProcess.enabled = true;
        params.postProcess.sourceDt = 1.0;
        params.postProcess.transportTime = 500.0;
        params.postProcess.useCellVelocities = false;

        auto observer = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 0.45 * L, 4,
            std::vector<double>(bounds.begin(), bounds.end()));
        auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
        physics->setObserver(observer);

        std::vector<RadiationIMC::PostProcessExternalSource> sources;
        double const flux0 = 0.25 * CG::speed_of_light * eVol;
        for (std::size_t face = 0; face < tess.GetTotalFacesNumber(); ++face) {
            auto const nb = tess.GetFaceNeighbors(face);
            if (nb.first >= n || nb.second >= n)
                continue;
            double const x1 = tess.GetMeshPoint(nb.first).x;
            double const x2 = tess.GetMeshPoint(nb.second).x;
            bool const out1 = x1 > 0.5 * L;
            bool const out2 = x2 > 0.5 * L;
            if (out1 == out2)
                continue;
            std::size_t const outCell = out1 ? nb.first : nb.second;
            std::size_t const inCell = out1 ? nb.second : nb.first;
            Vector3D const& pOut = tess.GetMeshPoint(outCell);
            if (pOut.y < dx || pOut.y > 3.0 * dx || pOut.z < dx || pOut.z > 3.0 * dx)
                continue;
            Vector3D nrm = pOut - tess.GetMeshPoint(inCell);
            nrm = nrm * (1.0 / abs(nrm));
            RadiationIMC::PostProcessExternalSource src;
            src.cellID = cells[outCell].ID;
            src.interiorCellID = cells[inCell].ID;
            src.faceIndex = face;
            src.location = tess.FaceCM(face);
            src.outwardNormal = nrm;
            src.luminosity = flux0 * tess.GetArea(face);
            src.spectrumTemperature = t0;
            sources.push_back(src);
        }
        Require(sources.size() == 4, "Test 3a expected 4 interior DDMC CER faces, got " + std::to_string(sources.size()));
        physics->setPostProcessExternalSources(sources);
        physics->setPostProcessExternalSourceAbsorbInward(true);

        // Probe preStep directly to verify DDMC-band C scaling + rejection vs IMC-band unattenuated birth.
        {
            auto probeObs = std::make_shared<SphericalObserver>(
                Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 0.45 * L, 4,
                std::vector<double>(bounds.begin(), bounds.end()));
            auto probePhys = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, params);
            probePhys->setObserver(probeObs);
            probePhys->setPostProcessExternalSources(sources);
            probePhys->setPostProcessExternalSourceAbsorbInward(true);
            auto born = probePhys->preStep(1.0);
            std::size_t nDDMCBirth = 0;
            std::size_t nIMCBirth = 0;
            for (auto const& ptcl : born) {
                if (ptcl.radiationState.isDDMC()) {
                    ++nDDMCBirth;
                    Require(ptcl.frequency < bounds[2],
                            "Test 3a high-frequency packet erroneously entered DDMC at birth");
                } else {
                    ++nIMCBirth;
                    Require(ptcl.frequency >= bounds[2],
                            "Test 3a DDMC-band packet failed to enter DDMC at birth");
                }
            }
            Require(nDDMCBirth > 0 && nIMCBirth > 0,
                    "Test 3a expected both DDMC-band and IMC-band packets at birth: ddmc=" +
                        std::to_string(nDDMCBirth) + " imc=" + std::to_string(nIMCBirth));
            Require(probeObs->getCoreSinkEnergy() > 0.0,
                    "Test 3a Marshak DDMC birth did not record (1-C)*w0 rejected energy to coreSinkEnergy");
        }

        auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
        auto manager = MakeManager(tess, physics, popCtrl, boundary);
        manager.step(cells, 1.0);
        observer->addBoxEscapeEnergy(boundary->getEscapedEnergy());

        double const emitted = observer->getEmittedEnergy();
        double const coreSink = observer->getCoreSinkEnergy();
        double const absorbed = observer->getAbsorbedEnergy();
        double const escaped = observer->getBoxEscapeEnergy();
        double const timedOut = observer->getTimedOutEnergy();
        double const cutoff = observer->getCutoffEnergy();
        double const lhs = emitted + observer->getCompressionWork() +
                           observer->getComptonWork() + observer->getDopplerWork();
        double const rhs = absorbed + coreSink + escaped + timedOut + cutoff;
        double const relErr = std::abs(lhs - rhs) / std::max(1.0, std::abs(emitted));

        Require(emitted > 0.0, "Test 3a emitted zero energy");
        Require(physics->getDDMCStepCount() > 0, "Test 3a DDMC did not step");
        Require(coreSink > 0.0, "Test 3a Marshak DDMC recorded zero coreSinkEnergy");
        Require(relErr < 1.0e-12,
                "Test 3a Marshak DDMC ledger residual exceeded 1e-12: relErr=" + std::to_string(relErr));
    }

    // 3b. Direct WaveTransport / GreyIMCData ObserverCoreSinkEnergy & AdvanceDDMC
    //     Eg_time_avg_ fluorescence weighting test using flat STORM::Particle.
    {
        using Vec3 = Vector3D;
        STORM::wave::GreyIMCData<Vec3> waveData;
        std::vector<std::size_t> cellFaceOffsets = {0, 6};
        std::vector<Vec3> cellCenters = {Vec3(0.5, 0.5, 0.5)};
        std::vector<STORM::cell_id_t> cellIDs = {0};
        std::vector<Vec3> normals = {
            Vec3(-1, 0, 0), Vec3(1, 0, 0), Vec3(0, -1, 0), Vec3(0, 1, 0), Vec3(0, 0, -1), Vec3(0, 0, 1)
        };
        std::vector<double> facePlaneOffsets = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0};
        std::vector<STORM::cell_index_t> nextCellIndices = {0, 0, 0, 0, 0, 0};
        std::vector<std::uint8_t> boundaryCrossings = {1, 1, 1, 1, 1, 1};
        std::vector<std::uint8_t> boundaryBehaviors(
            6, static_cast<std::uint8_t>(STORM::DeviceBoundaryFaceBehavior::ReflectingRigid));
        std::vector<std::uint8_t> escapeBins(6, 0);
        waveData.UploadGrid(cellFaceOffsets, cellCenters, cellIDs, normals, facePlaneOffsets,
                            nextCellIndices, boundaryCrossings, boundaryBehaviors, escapeBins);

        double const tCell = 3.0e4;
        double const kT = units::k_boltz * tCell;
        auto const bPdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(bounds, kT);
        std::vector<double> bVec(bounds.begin(), bounds.end());

        auto runSingleStep = [&](std::array<double, ENERGY_GROUPS_NUM> const& sigA,
                                 double leakRate, double dtLeft, double weight0,
                                 std::size_t startGroup, bool absorbInward,
                                 STORM::ddmc::AdvanceResult<Vec3>& outRes,
                                 double& outCoreSink,
                                 std::array<double, ENERGY_GROUPS_NUM>& outGroupRad,
                                 bool uploadGroupAbs = true,
                                 double spectralScale = 0.0,
                                 std::vector<double> const* customCdf = nullptr) {
            std::vector<double> cdf(ENERGY_GROUPS_NUM + 1, 0.0);
            std::vector<double> grpAbs;
            double sigP = 0.0;
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                sigP += sigA[g] * bPdf[g];
                cdf[g + 1] = sigP;
            }
            if (uploadGroupAbs) {
                grpAbs.assign(sigA.begin(), sigA.end());
            }
            if (customCdf != nullptr) {
                cdf = *customCdf;
            }
            waveData.UploadTables({sigP}, {100.0}, {0.0}); // fleck = 0
            waveData.UploadSpectral(bVec, {spectralScale}, cdf, grpAbs, {kT}, STORM::ThermalFrequencyLaw::BoseEinstein0);

            STORM::ddmc::HostSnapshot<Vec3> snap;
            snap.cellEligible = {1};
            snap.sigmaEnergyAbs = {sigP};
            snap.totalLeakRate = {leakRate};
            snap.gamma = {1.0};
            snap.velocityDivergence = {0.0};
            snap.compressionClockRate = {0.0};
            snap.cellTemperature = {tCell};
            snap.externalSourceTemperature = {tCell};
            snap.groupCutoff = {2};
            snap.cellIDs = {0};
            snap.leakOffsets = {0, 1};
            snap.leakRates = {leakRate};
            snap.ddmcLeakRates = {leakRate};
            snap.advectiveLeakRates = {0.0};
            snap.nextCellIndices = {0};
            snap.faceKinds = {static_cast<std::uint8_t>(STORM::ddmc::FaceKind::ThermalizingBoundary)};
            snap.targetDDMCEligible = {1};
            snap.targetGroupCutoff = {2};
            snap.outwardNormals = {Vec3(1.0, 0.0, 0.0)};
            snap.faceCenters = {Vec3(0.0, 0.5, 0.5)};
            snap.enabled = true;
            snap.pgrwEnabled = true;
            snap.externalSourceAbsorbInward = absorbInward;
            waveData.UploadDDMC(snap);

            auto views = waveData.Views(units::clight, false, false, false, true, true, true);
            STORM::Particle<Vec3> ptcl;
            ptcl.location = Vec3(0.5, 0.5, 0.5);
            ptcl.velocity = Vec3(units::clight, 0.0, 0.0);
            ptcl.frequency = std::sqrt(bounds[startGroup] * bounds[startGroup + 1]);
            ptcl.weight = weight0;
            ptcl.initialWeight = weight0;
            ptcl.timeLeft = dtLeft;
            ptcl.cellIndex = 0;
            ptcl.cellID = 0;
            ptcl.sourceCellID = 0;
            ptcl.rngKey = 123456789ULL;
            ptcl.rngCounter = 1;
            ptcl.radiationState.flags = static_cast<std::uint8_t>(
                STORM::RadiationTransportState<Vec3>::DDMCMode |
                STORM::RadiationTransportState<Vec3>::DDMCCellResident |
                STORM::RadiationTransportState<Vec3>::DDMCComovingFrame);

            outRes = STORM::ddmc::AdvanceDDMC(ptcl, views);

            double absE = 0.0, toE = 0.0, cutE = 0.0, compW = 0.0;
            outCoreSink = 0.0;
            waveData.AddObserverDDMCEnergies(absE, toE, cutE, compW, &outCoreSink);

            std::vector<double> mat(1, 0.0), rad(1, 0.0), grpRad(ENERGY_GROUPS_NUM, 0.0);
            std::vector<Vec3> mom, flux;
            std::size_t rw = 0;
            waveData.AddTallies(mat, rad, grpRad, mom, flux, rw);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                outGroupRad[g] = grpRad[g];
        };

        // Case 1: High leak rate into ThermalizingBoundary with externalSourceAbsorbInward=1
        //         and zero absorption -> hits CoreSink REMOVE and keeps 100% of Eg_time_avg_ in g0=1.
        STORM::ddmc::AdvanceResult<Vec3> res1;
        double coreSink1 = 0.0;
        std::array<double, ENERGY_GROUPS_NUM> grpRad1{};
        runSingleStep({0.0, 0.0, 0.0, 0.0}, 1.0e6, 1.0, 42.5, 1, true, res1, coreSink1, grpRad1);
        Require(res1.taken != 0 && res1.event == STORM::ddmc::AdvanceEvent::CoreSink &&
                    res1.step.change == STORM::ParticleStatus::REMOVE,
                "Test 3b Wave/AdvanceDDMC did not trigger CoreSink REMOVE on ThermalizingBoundary");
        Require(RelDiff(res1.coreSinkEnergy, 42.5) < 1.0e-14 && RelDiff(coreSink1, 42.5) < 1.0e-14,
                "Test 3b GreyIMCData ObserverCoreSinkEnergy mismatch: res=" +
                    std::to_string(res1.coreSinkEnergy) + " wave=" + std::to_string(coreSink1));
        Require(grpRad1[1] > 0.0 && grpRad1[0] == 0.0 && grpRad1[2] == 0.0 && grpRad1[3] == 0.0,
                "Test 3b pure-scattering DDMC smeared Eg_time_avg_ out of g0=1");

        // Case 2: Non-grey fluorescence test: start in g0=1, census, sigA={100, 1, 0, 0}.
        STORM::ddmc::AdvanceResult<Vec3> res2;
        double coreSink2 = 0.0;
        std::array<double, ENERGY_GROUPS_NUM> grpRad2{};
        double const dt2 = 1.0e-6;
        double const w2 = 10.0;
        std::array<double, ENERGY_GROUPS_NUM> const sigA2 = {100.0, 1.0, 0.0, 0.0};
        runSingleStep(sigA2, 1.0e-30, dt2, w2, 1, true, res2, coreSink2, grpRad2);
        Require(res2.event == STORM::ddmc::AdvanceEvent::Census,
                "Test 3b Case 2 expected Census event");
        double const eta2 = units::clight * sigA2[1] * dt2;
        double const wTh2 = 1.0 + std::expm1(-eta2) / eta2;
        double const f0 = sigA2[0] * bPdf[0];
        double const f1 = sigA2[1] * bPdf[1];
        double const expG0 = (w2 * dt2) * wTh2 * (f0 / (f0 + f1));
        double const expG1 = (w2 * dt2) * ((1.0 - wTh2) + wTh2 * (f1 / (f0 + f1)));
        Require(RelDiff(grpRad2[0], expG0) < 1.0e-11 && RelDiff(grpRad2[1], expG1) < 1.0e-11,
                "Test 3b AdvanceDDMC Eg_time_avg_ fluorescence mismatch: g0=" +
                    std::to_string(grpRad2[0]) + " exp=" + std::to_string(expG0) +
                    " g1=" + std::to_string(grpRad2[1]) + " exp=" + std::to_string(expG1));
        double const rawPlanckG0Frac = bPdf[0] / (bPdf[0] + bPdf[1]);
        double const actualG0Frac = grpRad2[0] / (grpRad2[0] + grpRad2[1]);
        Require(actualG0Frac > rawPlanckG0Frac + 0.1,
                "Test 3b fluorescence did not weight by sigma_{a,g}*b_g(T) over raw b_g(T)");

        // Case 3: InverseCube / BoseEinstein0 with groupAbsorptionOpacities == nullptr
        //         and dimensionless BoseEinstein0 CDF (values ~ 1) vs physical
        //         spectralAbsorptionScale: verifies AdvanceDDMC uses scale / E^3 in cm^-1
        //         rather than the dimensionless cellCdf / bG0 ratio!
        {
            double const eStart = std::sqrt(bounds[1] * bounds[2]);
            double const physicalSigAG1 = 1.0e-5; // cm^-1 => eta = c * 1e-5 * 1e-6 ~ 0.3 (partial w_th!)
            double const scale = physicalSigAG1 * eStart * eStart * eStart;
            std::vector<double> const dimlessCdf = {0.0, 0.8, 1.0, 1.0, 1.0};
            STORM::ddmc::AdvanceResult<Vec3> res3;
            double coreSink3 = 0.0;
            std::array<double, ENERGY_GROUPS_NUM> grpRad3{};
            runSingleStep({1.0e-3, physicalSigAG1, 0.0, 0.0}, 1.0e-30, dt2, w2, 1, true,
                          res3, coreSink3, grpRad3, false, scale, &dimlessCdf);
            Require(res3.event == STORM::ddmc::AdvanceEvent::Census,
                    "Test 3b Case 3 expected Census event");
            double const eta3 = units::clight * physicalSigAG1 * dt2;
            double const wTh3 = 1.0 + std::expm1(-eta3) / eta3;
            double const exp3G0 = (w2 * dt2) * wTh3 * 0.8;
            double const exp3G1 = (w2 * dt2) * ((1.0 - wTh3) + wTh3 * 0.2);
            Require(RelDiff(grpRad3[0], exp3G0) < 1.0e-11 && RelDiff(grpRad3[1], exp3G1) < 1.0e-11,
                    "Test 3b Case 3 InverseCube/BoseEinstein0 fluorescence used wrong units for sigma_a: g0=" +
                        std::to_string(grpRad3[0]) + " exp=" + std::to_string(exp3G0));
        }
    }

    std::cout << "PASS: Test 3 (Marshak DDMC birth reciprocity, Wave/GreyIMCData ObserverCoreSinkEnergy, "
              << "ledger < 1e-12, fluorescence Eg_time_avg_)\n";
}

// ============================================================================
// Test 4: Moving-blackbody Eulerian CER flux parity (Marshak + useCellVelocities)
// ============================================================================
void TestMovingBlackbodyMarshakParity()
{
    using namespace imc_postprocess_tde;
    double const eV = 1.602176634e-12;
    std::array<double, ENERGY_GROUPS_NUM + 1> const bounds = {
        0.1 * eV, 2.0 * eV, 8.0 * eV, 30.0 * eV, 1.0e3 * eV
    };
    double const rho = 1.0e-10;
    double const t0 = 5.0e4;
    double const e0 = CG::radiation_constant * std::pow(t0, 4);
    double const beta = 0.20;
    double const vx = beta * CG::speed_of_light;
    double const gamma2 = 1.0 / (1.0 - beta * beta);
    double const expectedNetFlux = (4.0 / 3.0) * gamma2 * vx * e0;

    auto opacity = std::make_shared<CerTestOpacity>(
        bounds, std::array<double, ENERGY_GROUPS_NUM>{1.0, 1.0, 1.0, 1.0}, 0.0, true);
    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, 1.0e8, 1.0, 0.0);

    // 4a. Direct FluxSourceCalculation Marshak moving-blackbody formula parity:
    //     L^+(+vx) - L^+(-vx) = A_wall * (4/3) * gamma^2 * vx * E_0 EXACTLY!
    auto setupPos = BuildCorrugatedCavity(rho, t0, 0.0, 0.0, Vector3D(+vx, 0.0, 0.0), bounds, 0.0);
    auto setupNeg = BuildCorrugatedCavity(rho, t0, 0.0, 0.0, Vector3D(-vx, 0.0, 0.0), bounds, 0.0);
    double const wallArea = (2.0 * setupPos.halfL) * (2.0 * setupPos.halfL);

    auto boundaryPos = std::make_shared<RigidBoundary3D>(setupPos.tess);
    auto boundaryNeg = std::make_shared<RigidBoundary3D>(setupNeg.tess);

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 16;
    params.withMultigroupOpacity = true;
    params.withDDMC = false;
    params.withRandomWalk = false;
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = 1.0;
    params.postProcess.transportTime = 1.0e6;
    params.postProcess.useCellVelocities = true;

    Config cfgPos, cfgNeg;
    auto rtPos = MakeSawtoothRuntime(setupPos, eos, opacity, params, cfgPos);
    auto rtNeg = MakeSawtoothRuntime(setupNeg, eos, opacity, params, cfgNeg);
    cfgPos.useCellVelocities = true;
    cfgNeg.useCellVelocities = true;
    cfgPos.fluxSourceBoundaryMode = FluxSourceBoundaryMode::Marshak;
    cfgNeg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::Marshak;

    RadiationIMC physPos(setupPos.tess, boundaryPos, setupPos.cells, setupPos.extensives, eos, opacity, params);
    RadiationIMC physNeg(setupNeg.tess, boundaryNeg, setupNeg.cells, setupNeg.extensives, eos, opacity, params);
    ConfigureFluxSourceForCurrentDecomposition(cfgPos, *rtPos, physPos, *opacity, true);
    ConfigureFluxSourceForCurrentDecomposition(cfgNeg, *rtNeg, physNeg, *opacity, true);

    double const lPlus = rtPos->fluxSourceInjectedLuminosity;
    double const lMinus = rtNeg->fluxSourceInjectedLuminosity;
    double const netFluxObserved = (lPlus - lMinus) / wallArea;
    double const relNetErr = RelDiff(netFluxObserved, expectedNetFlux);
    Require(relNetErr < 1.0e-12,
            "Test 4a moving-blackbody Marshak Eulerian net flux mismatch: obs=" +
                std::to_string(netFluxObserved) + " exp=" + std::to_string(expectedNetFlux) +
                " relErr=" + std::to_string(relNetErr));

    // Exact closed-form half-range moving blackbody flux for normal beta:
    // F^+_BB = (c*E_0 / (2*gamma^4)) * int_0^1 mu / (1 - beta*mu)^4 dmu
    //        = (c*E_0 / (2*gamma^4)) * (3 - beta) / (6 * (1 - beta)^3).
    double const invGamma4 = (1.0 - beta * beta) * (1.0 - beta * beta);
    double const lPlusAnalytic = wallArea * 0.5 * CG::speed_of_light * e0 * invGamma4 *
                                 ((3.0 - beta) / (6.0 * std::pow(1.0 - beta, 3)));
    double const relHalfErr = RelDiff(lPlus, lPlusAnalytic);
    Require(relHalfErr < 1.0e-10,
            "Test 4a moving-blackbody half-range flux F^+ mismatch: obs=" +
                std::to_string(lPlus) + " analytic=" + std::to_string(lPlusAnalytic) +
                " relErr=" + std::to_string(relHalfErr));

    // 4b. Live IMC transport of moving-blackbody Marshak emission + optically thick
    //     moving gas at (T0, +vx) with Fleck=1 thermal volume emission -> verify BOTH
    //     net CER flux (cerEmitted - coreSink) / (A * dt) ~ (4/3)*gamma^2*vx*E_0 AND
    //     box ledger closes to < 1e-12!
    {
        double const L = 2.0e12;
        double const dx = L / 2.0;
        Voronoi3D tess(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L));
        std::vector<Vector3D> pts;
        for (int ix = 0; ix < 2; ++ix)
            for (int iy = 0; iy < 2; ++iy)
                for (int iz = 0; iz < 2; ++iz)
                    pts.emplace_back((ix + 0.5) * dx, (iy + 0.5) * dx, (iz + 0.5) * dx);
        tess.Build(pts);

        std::size_t const n = tess.GetPointNo();
        double const rhoThick = 1.0e-11; // kappa=1 => tau_dx = 10 >> 1 (e^-10 ~ 4.5e-5)
        std::vector<ComputationalCell3D> cells(n);
        std::vector<Conserved3D> extensives(n);
        ComputationalCell3D::energyBoundaries = bounds;
        auto const pdf = STORM::planck_sampling::computeGroupPlanckPdf<ENERGY_GROUPS_NUM>(
            bounds, units::k_boltz * t0);
        for (std::size_t i = 0; i < n; ++i) {
            cells[i].ID = i;
            cells[i].density = rhoThick;
            cells[i].temperature = t0;
            cells[i].internal_energy = 1.0e8 * t0;
            cells[i].pressure = (2.0 / 3.0) * rhoThick * cells[i].internal_energy;
            cells[i].velocity = Vector3D(vx, 0.0, 0.0);
            cells[i].Erad = e0 / rhoThick;
            cells[i].Eg.fill(0.0);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                cells[i].Eg[g] = e0 * pdf[g] / rhoThick;
            double const vol = tess.GetVolume(i);
            extensives[i].mass = rhoThick * vol;
            extensives[i].internal_energy = extensives[i].mass * cells[i].internal_energy;
            extensives[i].momentum = cells[i].velocity * extensives[i].mass;
            extensives[i].energy = extensives[i].internal_energy +
                                   0.5 * extensives[i].mass * vx * vx;
            extensives[i].Erad = e0 * vol;
            extensives[i].Eg.fill(0.0);
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                extensives[i].Eg[g] = e0 * pdf[g] * vol;
        }

        auto boundary = std::make_shared<RigidBoundary3D>(tess);
        RadiationIMCParameters pMov = params;
        pMov.newPhotonsPerCell = 256;
        pMov.postProcess.sourceDt = 1.0;
        pMov.postProcess.transportTime = 1.0e5;

        auto observer = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 2.0 * L, 4,
            std::vector<double>(bounds.begin(), bounds.end()));
        auto physics = std::make_shared<RadiationIMC>(tess, boundary, cells, extensives, eos, opacity, pMov);
        physics->setObserver(observer);

        double const fPlusBB = 0.5 * CG::speed_of_light * e0 * invGamma4 *
                               ((3.0 - beta) / (6.0 * std::pow(1.0 - beta, 3)));
        std::vector<RadiationIMC::PostProcessExternalSource> sources;
        std::vector<std::uint8_t> volMask(n, 0);
        double cerArea = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (tess.GetMeshPoint(i).x > dx)
                volMask[i] = 1;
        }
        for (std::size_t face = 0; face < tess.GetTotalFacesNumber(); ++face) {
            auto const nb = tess.GetFaceNeighbors(face);
            if (nb.first >= n || nb.second >= n)
                continue;
            bool const out1 = tess.GetMeshPoint(nb.first).x > dx;
            bool const out2 = tess.GetMeshPoint(nb.second).x > dx;
            if (out1 == out2)
                continue;
            std::size_t const outCell = out1 ? nb.first : nb.second;
            std::size_t const inCell = out1 ? nb.second : nb.first;
            Vector3D nrm = tess.GetMeshPoint(outCell) - tess.GetMeshPoint(inCell);
            nrm = nrm * (1.0 / abs(nrm));
            RadiationIMC::PostProcessExternalSource src;
            src.cellID = cells[outCell].ID;
            src.interiorCellID = cells[inCell].ID;
            src.faceIndex = face;
            src.location = tess.FaceCM(face);
            src.outwardNormal = nrm;
            src.luminosity = fPlusBB * tess.GetArea(face);
            src.spectrumTemperature = t0;
            cerArea += tess.GetArea(face);
            sources.push_back(src);
        }
        physics->setPostProcessExternalSources(sources);
        physics->setPostProcessExternalSourceAbsorbInward(true);
        physics->setPostProcessVolumeEmission(
            volMask, std::vector<std::uint16_t>(n, static_cast<std::uint16_t>((1u << ENERGY_GROUPS_NUM) - 1u)),
            1.0, 777);
        physics->setPostProcessStratifiedBudget(0.10, 40000);

        auto popCtrl = std::make_shared<NoPopulationControl3D>(tess);
        auto manager = MakeManager(tess, physics, popCtrl, boundary);
        manager.step(cells, 1.0);

        double const emittedTotal = observer->getEmittedEnergy();
        double const cerEmitted = fPlusBB * cerArea * 1.0;
        double const coreSink = observer->getCoreSinkEnergy();
        double const netCerFluxMC = (cerEmitted - coreSink) / (cerArea * 1.0);
        double const lhs = emittedTotal + observer->getCompressionWork() +
                           observer->getComptonWork() + observer->getDopplerWork();
        double const rhs = observer->getAbsorbedEnergy() + coreSink +
                           observer->getBoxEscapeEnergy() + observer->getTimedOutEnergy() +
                           observer->getCutoffEnergy();
        double const relLedger = std::abs(lhs - rhs) / std::max(1.0, std::abs(emittedTotal));
        double const relMcNet = RelDiff(netCerFluxMC, expectedNetFlux);

        Require(relLedger < 1.0e-12,
                "Test 4b moving-blackbody IMC ledger residual=" + std::to_string(relLedger));
        Require(coreSink > 0.0, "Test 4b moving-blackbody recorded zero coreSinkEnergy");
        Require(relMcNet < 0.04,
                "Test 4b moving-blackbody IMC net CER flux missed (4/3)*gamma^2*v_n*E_0: obs=" +
                    std::to_string(netCerFluxMC) + " exp=" + std::to_string(expectedNetFlux) +
                    " relErr=" + std::to_string(relMcNet));
        std::cout << "PASS: Test 4 (Moving-blackbody Eulerian Marshak parity: analytic err="
                  << relNetErr << ", half-range err=" << relHalfErr
                  << ", IMC MC err=" << relMcNet << ", ledger=" << relLedger << ")\n";
    }
}

// ============================================================================
// Test 5: RICH SphericalObserver HDF5 & Statistics Round-Trip + Schema-2/3 Compat
// ============================================================================
void TestObserverLedgerAndHdf5()
{
    double const eV = 1.602176634e-12;
    std::vector<double> const bounds = {0.1 * eV, 2.0 * eV, 8.0 * eV, 30.0 * eV, 1.0e3 * eV};
    fs::path const tmpDir = fs::path("imc_postprocess_cer_boundary_tmp");
    fs::create_directories(tmpDir);
    std::string const outH5 = (tmpDir / "observer_out.h5").string();
    std::string const statH5 = (tmpDir / "observer_stats.h5").string();
    std::string const legacyH5 = (tmpDir / "observer_stats_schema2.h5").string();

    SphericalObserver obs(Vector3D(0.0, 0.0, 0.0), 1.0e14, 4, bounds);

    struct GenVals { double emit, absE, box, to, cut, comp, sink, cmpW, dopW; };
    std::array<GenVals, 2> const gens = {{
        {100.0, 30.0, 40.0, 5.0, 1.0, -2.0, 20.0,  3.5, -1.5}, // lhs=100, rhs=96 -> res=4
        {200.0, 60.0, 80.0, 10.0, 2.0, -4.0, 40.0, 7.5, -3.5}, // lhs=200, rhs=192 -> res=8
    }};
    for (auto const& g : gens) {
        obs.resetTallies();
        obs.addEmittedEnergy(g.emit);
        obs.addAbsorbedEnergy(g.absE);
        obs.addBoxEscapeEnergy(g.box);
        obs.addTimedOutEnergy(g.to);
        obs.addCutoffEnergy(g.cut);
        obs.addCompressionWork(g.comp);
        obs.addCoreSinkEnergy(g.sink);
        obs.addComptonWork(g.cmpW);
        obs.addDopplerWork(g.dopW);
        obs.accumulateCurrentTalliesForStatistics(1.0);
    }

    {
        HDF5Writer writer(statH5);
        obs.writeStatisticsState(writer, "/stats");
    }
    SphericalObserver obsReload(Vector3D(0.0, 0.0, 0.0), 1.0e14, 4, bounds);
    {
        HDF5Reader reader(statH5);
        obsReload.readStatisticsState(reader, "/stats");
    }
    obsReload.loadStatisticalMeanTallies();
    Require(obsReload.getStatisticsSamples() == 2, "Test 5 statistics sample count mismatch");
    Require(RelDiff(obsReload.getCoreSinkEnergy(), 30.0) < 1.0e-14,
            "Test 5 coreSinkEnergy statistics mean mismatch");
    Require(RelDiff(obsReload.getComptonWork(), 5.5) < 1.0e-14,
            "Test 5 comptonWork statistics mean mismatch");
    Require(RelDiff(obsReload.getDopplerWork(), -2.5) < 1.0e-14,
            "Test 5 dopplerWork statistics mean mismatch");

    SphericalObserver::Diagnostics diag;
    diag.sourceDt = 1.0;
    diag.transportTime = 10.0;
    diag.emittedEnergy = obsReload.getEmittedEnergy();
    diag.absorbedEnergy = obsReload.getAbsorbedEnergy();
    diag.boxEscapeEnergy = obsReload.getBoxEscapeEnergy();
    diag.timedOutEnergy = obsReload.getTimedOutEnergy();
    diag.cutoffEnergy = obsReload.getCutoffEnergy();
    diag.compressionWork = obsReload.getCompressionWork();
    diag.coreSinkEnergy = obsReload.getCoreSinkEnergy();
    diag.comptonWork = obsReload.getComptonWork();
    diag.dopplerWork = obsReload.getDopplerWork();
    obsReload.writeHDF5(outH5, diag);
    {
        H5::H5File f(outH5, H5F_ACC_RDONLY);
        double const hSink = ReadH5Double(f, "/diagnostics/core_sink_energy");
        double const hCmpW = ReadH5Double(f, "/diagnostics/compton_work");
        double const hDopW = ReadH5Double(f, "/diagnostics/doppler_work");
        double const hRes  = ReadH5Double(f, "/diagnostics/transport_sink_residual");
        Require(RelDiff(hSink, 30.0) < 1.0e-14, "Test 5 HDF5 core_sink_energy mismatch");
        Require(RelDiff(hCmpW, 5.5) < 1.0e-14, "Test 5 HDF5 compton_work mismatch");
        Require(RelDiff(hDopW, -2.5) < 1.0e-14, "Test 5 HDF5 doppler_work mismatch");
        Require(RelDiff(hRes, 6.0) < 1.0e-14,
                "Test 5 HDF5 transport_sink_residual mismatch: got=" + std::to_string(hRes));
    }

    // Schema-2/3 backwards-compat check (#4 Trap #10).
    fs::copy_file(statH5, legacyH5, fs::copy_options::overwrite_existing);
    {
        H5::H5File f(legacyH5, H5F_ACC_RDWR);
        f.unlink("/stats/core_sink_energy");
        f.unlink("/stats/compton_work");
        f.unlink("/stats/doppler_work");
    }
    SphericalObserver obsLegacy(Vector3D(0.0, 0.0, 0.0), 1.0e14, 4, bounds);
    obsLegacy.addCoreSinkEnergy(999.0);
    obsLegacy.addComptonWork(888.0);
    obsLegacy.addDopplerWork(777.0);
    {
        HDF5Reader reader(legacyH5);
        obsLegacy.readStatisticsState(reader, "/stats");
    }
    obsLegacy.loadStatisticalMeanTallies();
    Require(obsLegacy.getStatisticsSamples() == 2, "Test 5 Schema-2/3 sample count mismatch");
    Require(obsLegacy.getCoreSinkEnergy() == 0.0 &&
                obsLegacy.getComptonWork() == 0.0 &&
                obsLegacy.getDopplerWork() == 0.0,
            "Test 5 Schema-2/3 readStatisticsState did not zero missing v3 accumulators");
    Require(RelDiff(obsLegacy.getEmittedEnergy(), 150.0) < 1.0e-14,
            "Test 5 Schema-2/3 readStatisticsState corrupted emitted_energy");

    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    std::cout << "PASS: Test 5 (SphericalObserver HDF5 & statistics round-trip + Schema-2/3 compat)\n";
}

// ============================================================================
// Test 6 (Tier-3 Fix #2): STAMGopacityMC flat (abs, scat) cache bit-for-bit
//                         parity across Doppler shifts, rosselandScale_, and T
//                         updates + continuous-opacity opt-in guard
// ============================================================================
class UncachedSTAMGWrapper final : public OpacityCalculator
{
public:
    explicit UncachedSTAMGWrapper(std::shared_ptr<imc_postprocess_tde::STAMGopacityMC> inner)
        : inner_(std::move(inner))
    {
        energy_groups_boundary = inner_->energy_groups_boundary;
        energy_groups_center = inner_->energy_groups_center;
    }

    bool hasPiecewiseConstantGroupOpacities() const override { return false; }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    { return inner_->CalcPlanckOpacity(cell); }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double T) const override
    { return inner_->CalcPlanckOpacityAtTemperature(cell, T); }
    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    { return inner_->CalcAbsorptionOpacity(cell, energy); }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double T) const override
    { return inner_->CalcAbsorptionOpacityAtTemperature(cell, energy, T); }
    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    { return inner_->CalcScatteringOpacity(cell); }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double T) const override
    { return inner_->CalcScatteringOpacityAtTemperature(cell, T); }
    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
    { return inner_->CalcScatteringOpacity(cell, energy); }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double energy, double T) const override
    { return inner_->CalcScatteringOpacityAtTemperature(cell, energy, T); }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    { return static_cast<OpacityCalculator const*>(inner_.get())->CalcDiffusionCoefficient(cell); }
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    { return inner_->CalcDiffusionCoefficient(cell, energy); }
    bool ComptonIncludedInTransport() const override
    { return inner_->ComptonIncludedInTransport(); }
    double CalcFreeElectronsPerAmu(ComputationalCell3D const& cell) const override
    { return inner_->CalcFreeElectronsPerAmu(cell); }
    double CalcFreeElectronsPerAmuAtTemperature(ComputationalCell3D const& cell, double T) const override
    { return inner_->CalcFreeElectronsPerAmuAtTemperature(cell, T); }

private:
    std::shared_ptr<imc_postprocess_tde::STAMGopacityMC> inner_;
};

void TestSTAMGOpacityCacheParity()
{
    using namespace imc_postprocess_tde;
    fs::path const tmpDir = fs::path("imc_postprocess_cer_boundary_sta_cache_tmp");
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir);
    std::string const staDir = tmpDir.string() + "/";

    auto writeVec = [&](std::string const& name, std::vector<double> const& vals) {
        std::ofstream f(staDir + name);
        f << std::setprecision(17);
        for (double v : vals)
            f << v << "\n";
    };
    writeVec("frequency_edges.txt", {0.01, 2.0, 8.0, 30.0, 1000.0});
    writeVec("T.txt", {1.0e4 / 11604.5, 4.0e4 / 11604.5, 2.0e5 / 11604.5});
    writeVec("rho.txt", {1.0e-14, 1.0e-11, 1.0e-8});

    // 3 densities x 3 temperatures with distinct per-group mass opacities (cm^2/g;
    // STAMGopacityMC multiplies by rho ~ 2e-12 g/cm^3 -> on dx=1e12 cm, tau_cell ~ 0.1..160).
    std::array<std::vector<double>, 4> const absGrids = {{
        {0.50, 0.80, 1.20,  1.00, 1.50, 2.50,  2.00, 3.50, 6.00},
        {4.00, 2.50, 1.50,  8.00, 5.00, 3.00,  16.0, 10.0, 6.00},
        {25.0, 18.0, 9.00,  40.0, 28.0, 14.0,  80.0, 55.0, 26.0},
        {1.50, 3.00, 5.00,  3.00, 6.00, 10.0,  6.00, 12.0, 20.0},
    }};
    std::array<std::vector<double>, 4> const scatGrids = {{
        {0.20, 0.30, 0.34,  0.22, 0.32, 0.35,  0.25, 0.34, 0.36},
        {0.40, 0.55, 0.60,  0.45, 0.60, 0.65,  0.50, 0.65, 0.70},
        {0.80, 1.10, 1.20,  0.90, 1.20, 1.30,  1.00, 1.30, 1.40},
        {0.31, 0.36, 0.38,  0.33, 0.37, 0.39,  0.34, 0.38, 0.40},
    }};
    for (std::size_t g = 0; g < 4; ++g) {
        std::vector<double> ross(9, 0.0);
        for (std::size_t k = 0; k < 9; ++k)
            ross[k] = absGrids[g][k] + scatGrids[g][k];
        std::string const gs = std::to_string(g + 1);
        writeVec("sigma_absorption_rossland_" + gs + ".txt", absGrids[g]);
        writeVec("sigma_scattering_planck_" + gs + ".txt", scatGrids[g]);
        writeVec("sigma_rossland_" + gs + ".txt", ross);
    }

    auto staOp = std::make_shared<STAMGopacityMC>(staDir);
    auto uncachedOp = std::make_shared<UncachedSTAMGWrapper>(staOp);
    Require(staOp->hasPiecewiseConstantGroupOpacities(),
            "Test 6 STAMGopacityMC::hasPiecewiseConstantGroupOpacities() must be true");
    Require(!uncachedOp->hasPiecewiseConstantGroupOpacities(),
            "Test 6 UncachedSTAMGWrapper::hasPiecewiseConstantGroupOpacities() must be false");

    // Continuous / non-STA OpacityCalculator subclasses keep opt-in flag == false by default.
    std::array<double, ENERGY_GROUPS_NUM + 1> bounds{};
    for (std::size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g)
        bounds[g] = staOp->energy_groups_boundary[g];
    CerTestOpacity continuousOp(bounds, {0.5, 1.0, 2.0, 0.2}, 0.3, false);
    Require(!continuousOp.hasPiecewiseConstantGroupOpacities(),
            "Test 6 non-STA / continuous OpacityCalculator must default hasPiecewiseConstantGroupOpacities() == false");

    // Build a 3x3x3 moving-fluid mesh (strong Doppler shifts, beta ~ 0.05) and
    // compare cached STAMGopacityMC vs UncachedSTAMGWrapper bit-for-bit across:
    //  - Pass 1: unscaled, Fleck=1 & Fleck=0, with moving velocities + DDMC
    //  - Pass 2: after SetRosselandScaleFactors + cell.temperature mutation on the SAME RadiationIMC
    double const L = 3.0e12;
    double const dx = L / 3.0;
    Voronoi3D tess(Vector3D(0.0, 0.0, 0.0), Vector3D(L, L, L));
    std::vector<Vector3D> pts;
    for (int ix = 0; ix < 3; ++ix)
        for (int iy = 0; iy < 3; ++iy)
            for (int iz = 0; iz < 3; ++iz)
                pts.emplace_back((ix + 0.5) * dx, (iy + 0.5) * dx, (iz + 0.5) * dx);
    tess.Build(pts);
    std::size_t const n = tess.GetPointNo();

    auto makeCells = [&]() {
        std::vector<ComputationalCell3D> c(n);
        std::vector<Conserved3D> e(n);
        for (std::size_t i = 0; i < n; ++i) {
            Vector3D const p = tess.GetMeshPoint(i);
            double const rho = 2.0e-12 * (1.0 + 0.4 * static_cast<double>(i % 5));
            double const T = 2.5e4 * (1.0 + 0.25 * static_cast<double>(i % 4));
            c[i].ID = i;
            c[i].density = rho;
            c[i].temperature = T;
            c[i].internal_energy = 1.0e8 * T;
            c[i].pressure = (2.0 / 3.0) * rho * c[i].internal_energy;
            // Non-uniform 3D velocity field (~0.04c-0.06c) to exercise Doppler shifts.
            c[i].velocity = Vector3D(
                0.04 * CG::speed_of_light * (p.x / L - 0.5) * 2.0,
                -0.03 * CG::speed_of_light * (p.y / L - 0.5) * 2.0,
                0.02 * CG::speed_of_light * (p.z / L - 0.5) * 2.0);
            c[i].Erad = CG::radiation_constant * std::pow(T, 4) / rho;
            PrimitiveToConserved(c[i], tess.GetVolume(i), e[i]);
        }
        return std::make_pair(std::move(c), std::move(e));
    };

    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, 1.0e8, 1.0, 0.0);
    auto bndCached = std::make_shared<RigidBoundary3D>(tess);
    auto bndUncached = std::make_shared<RigidBoundary3D>(tess);

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 1;
    params.withMultigroupOpacity = true;
    params.withDDMC = true;
    params.withMultigroupDDMC = true;
    params.ddmcMinCellOpticalDepth = 5.0;
    params.withCompton = false;
    params.withRandomWalk = false;
    params.withHydro = false;
    params.noHydroFeedback = true;
    params.withEgTimeAvg = true;
#ifdef MONTECARLO_POLARIZATION
    params.withPolarization = false;
    params.postProcess.polarization.enabled = false;
#endif
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = 15.0;
    params.postProcess.transportTime = 15.0;
    params.postProcess.useCellVelocities = true;

    auto seedParticles = [&](double dtStep, std::uint64_t seed) {
        std::vector<STORM::Particle<Vector3D>> out;
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u01(1e-6, 1.0 - 1e-6);
        std::uniform_real_distribution<double> uOff(-0.4 * dx, 0.4 * dx);
        std::size_t pid = 1;
        for (std::size_t i = 0; i < n; ++i) {
            Vector3D const ctr = tess.GetMeshPoint(i);
            for (std::size_t p = 0; p < 12; ++p) {
                std::size_t const g = p % ENERGY_GROUPS_NUM;
                double const freq = bounds[g] * std::pow(bounds[g + 1] / bounds[g], u01(rng));
                double const mu = 2.0 * u01(rng) - 1.0;
                double const sinT = std::sqrt(std::max(0.0, 1.0 - mu * mu));
                double const phi = 2.0 * kPi * u01(rng);
                STORM::Particle<Vector3D> pt;
                pt.id = pid++;
                pt.sourceCellID = i;
                pt.cellIndex = i;
                pt.cellID = i;
                pt.location = ctr + Vector3D(uOff(rng), uOff(rng), uOff(rng));
                pt.velocity = Vector3D(sinT * std::cos(phi), sinT * std::sin(phi), mu) * CG::speed_of_light;
                pt.frequency = freq;
                pt.weight = 1.0e40;
                pt.initialWeight = 1.0e40;
                pt.timeLeft = dtStep;
                pt.rngKey = 0x517cc1b727220a95ULL ^ (pt.id * 0x9e3779b97f4a7c15ULL);
                pt.rngCounter = 0;
                out.push_back(pt);
            }
        }
        return out;
    };

    for (bool withDdmc : {false, true}) {
    for (bool fleckZero : {false, true}) {
        RadiationIMCParameters runParams = params;
        runParams.withDDMC = withDdmc;
        runParams.withMultigroupDDMC = withDdmc;
        staOp->SetRosselandScaleFactors({});
        auto [cellsA, extA] = makeCells();
        auto [cellsB, extB] = makeCells();
        auto obsA = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 2.0 * L, 4, staOp->energy_groups_boundary);
        auto obsB = std::make_shared<SphericalObserver>(
            Vector3D(0.5 * L, 0.5 * L, 0.5 * L), 2.0 * L, 4, staOp->energy_groups_boundary);

        auto physA = std::make_shared<RadiationIMC>(tess, bndCached, cellsA, extA, eos, staOp, runParams);
        auto physB = std::make_shared<RadiationIMC>(tess, bndUncached, cellsB, extB, eos, uncachedOp, runParams);
        physA->setObserver(obsA);
        physB->setObserver(obsB);
        physA->setPostProcessForceFleckZero(fleckZero);
        physB->setPostProcessForceFleckZero(fleckZero);

        auto popA = std::make_shared<NoPopulationControl3D>(tess);
        auto popB = std::make_shared<NoPopulationControl3D>(tess);
        auto mgrA = MakeManager(tess, physA, popA, bndCached);
        auto mgrB = MakeManager(tess, physB, popB, bndUncached);

        auto verifyExactParity = [&](std::string const& tag) {
            auto const& egA = physA->getEgTimeAvg();
            auto const& egB = physB->getEgTimeAvg();
            auto const& erA = physA->getEradTimeAvg();
            auto const& erB = physB->getEradTimeAvg();
            Require(egA.size() == n && egB.size() == n, "Test 6 " + tag + " Eg size mismatch");
            double sumEg = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                Require(erA[i] == erB[i],
                        "Test 6 " + tag + " Erad_time_avg bit mismatch at cell " + std::to_string(i));
                for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
                    Require(egA[i][g] == egB[i][g],
                            "Test 6 " + tag + " Eg_time_avg bit mismatch at cell " + std::to_string(i) +
                            " g=" + std::to_string(g));
                    sumEg += egA[i][g];
                }
            }
            Require(sumEg > 0.0, "Test 6 " + tag + " zero Eg_time_avg");
            Require(physA->getDDMCStepCount() == physB->getDDMCStepCount() &&
                    obsA->getAbsorbedEnergy() == obsB->getAbsorbedEnergy() &&
                    obsA->getDopplerWork() == obsB->getDopplerWork() &&
                    obsA->getTimedOutEnergy() == obsB->getTimedOutEnergy(),
                    "Test 6 " + tag + " observer/DDMC tally bit mismatch");
            auto const& pA = mgrA.getParticles();
            auto const& pB = mgrB.getParticles();
            Require(pA.size() == pB.size(), "Test 6 " + tag + " surviving particle count mismatch");
            for (std::size_t k = 0; k < pA.size(); ++k) {
                // Note: DDMC census position reconstruction uses thread_local RandomInCell RNG,
                // so check full location parity when !withDdmc and exact (id, cell, freq, weight) always.
                bool const locOk = withDdmc ||
                    (pA[k].location.x == pB[k].location.x &&
                     pA[k].location.y == pB[k].location.y &&
                     pA[k].location.z == pB[k].location.z);
                Require(pA[k].id == pB[k].id &&
                        pA[k].cellIndex == pB[k].cellIndex &&
                        pA[k].frequency == pB[k].frequency &&
                        pA[k].weight == pB[k].weight &&
                        locOk,
                        "Test 6 " + tag + " surviving particle bit mismatch at k=" + std::to_string(k));
            }
            return std::vector<std::array<double, ENERGY_GROUPS_NUM>>(egA.begin(), egA.end());
        };

        // Step 1: unscaled (reseed thread_local RandomInCell RNG identically before each step
        // so preStep thermal births and DDMC census positions are bit-for-bit deterministic!)
        std::string const modeTag = std::string(withDdmc ? "DDMC_" : "IMC_") + (fleckZero ? "Fleck0" : "Fleck1");
        auto const init1 = seedParticles(15.0, fleckZero ? 20262001ULL : 20262002ULL);
        mgrA.getParticles() = init1;
        mgrB.getParticles() = init1;
        random_in_cell_detail::GetRNG().seed(999111ULL);
        mgrA.step(cellsA, 15.0);
        random_in_cell_detail::GetRNG().seed(999111ULL);
        mgrB.step(cellsB, 15.0);
        auto const egStep1 = verifyExactParity(modeTag + "_step1");

        // Step 2: update rosselandScale_ AND cell.temperature on the SAME RadiationIMC instances
        std::unordered_map<size_t, double> scales;
        for (std::size_t i = 0; i < n; ++i) {
            scales[cellsA[i].ID] = 0.4 + 2.6 * (static_cast<double>(i % 7) / 6.0);
            cellsA[i].temperature *= 1.35;
            cellsB[i].temperature *= 1.35;
        }
        staOp->SetRosselandScaleFactors(std::move(scales));
        auto const init2 = seedParticles(15.0, fleckZero ? 20262001ULL : 20262002ULL);
        mgrA.getParticles() = init2;
        mgrB.getParticles() = init2;
        random_in_cell_detail::GetRNG().seed(999222ULL);
        mgrA.step(cellsA, 15.0);
        random_in_cell_detail::GetRNG().seed(999222ULL);
        mgrB.step(cellsB, 15.0);
        auto const egStep2 = verifyExactParity(modeTag + "_step2_scaled");
        double maxPerCellGroupDiff = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                maxPerCellGroupDiff = std::max(maxPerCellGroupDiff, RelDiff(egStep2[i][g], egStep1[i][g]));
        Require(maxPerCellGroupDiff > 1.0e-3,
                "Test 6 " + modeTag + " rosselandScale_ + T update did not refresh cached opacities: maxDiff=" +
                    std::to_string(maxPerCellGroupDiff));
    }
    }

    fs::remove_all(tmpDir, ec);
    std::cout << "PASS: Test 6 (STAMGopacityMC flat (abs,scat) cache bit-for-bit parity across "
              << "Doppler shifts, rosselandScale_ & T updates + continuous opacity guard)\n";
}

// ============================================================================
// Test 7 (Tier-3 Fix #3): Direct PruneInteriorCellsAfterPhotosphere (E u B_in u C)
//                         exact Voronoi geometry & CER face invariance
// ============================================================================
void TestPruneInteriorCellsAfterPhotosphere()
{
    using namespace imc_postprocess_tde;
    double const eV = 1.602176634e-12;
    std::array<double, ENERGY_GROUPS_NUM + 1> const bounds = {
        0.1 * eV, 2.0 * eV, 8.0 * eV, 30.0 * eV, 1.0e3 * eV
    };
    double const L = 1.0e14;
    double const rCer = 0.58 * L; // large enough to enclose ~250+ deep interior cells on 12^3 grid
    std::size_t const nSide = 12;
    double const spacing = 2.0 * L / static_cast<double>(nSide);
    std::mt19937_64 rng(20263001ULL);
    std::uniform_real_distribution<double> jitter(-0.18, 0.18);

    std::vector<Vector3D> pts;
    pts.reserve(nSide * nSide * nSide);
    for (std::size_t ix = 0; ix < nSide; ++ix)
        for (std::size_t iy = 0; iy < nSide; ++iy)
            for (std::size_t iz = 0; iz < nSide; ++iz)
                pts.emplace_back(
                    -L + (static_cast<double>(ix) + 0.5 + jitter(rng)) * spacing,
                    -L + (static_cast<double>(iy) + 0.5 + jitter(rng)) * spacing,
                    -L + (static_cast<double>(iz) + 0.5 + jitter(rng)) * spacing);

    Voronoi3D tess(Vector3D(-L, -L, -L), Vector3D(L, L, L));
    tess.Build(pts);
    std::size_t const nBefore = tess.GetPointNo();

    std::vector<ComputationalCell3D> cells(nBefore);
    std::vector<Conserved3D> extensives(nBefore);
    ComputationalCell3D::energyBoundaries = bounds;
    for (std::size_t i = 0; i < nBefore; ++i) {
        double const r = abs(tess.GetMeshPoint(i));
        bool const inside = (r < rCer);
        double const rho = inside ? 1.0e-9 : 1.0e-12 * std::pow(rCer / std::max(r, 1.0e12), 2.0);
        double const T = inside ? 1.2e5 : 4.0e4 * std::pow(rCer / std::max(r, 1.0e12), 0.4);
        cells[i].ID = i;
        cells[i].density = rho;
        cells[i].temperature = T;
        cells[i].internal_energy = 1.0e8 * T;
        cells[i].pressure = (2.0 / 3.0) * rho * cells[i].internal_energy;
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].Erad = CG::radiation_constant * std::pow(T, 4) / rho;
        cells[i].Eg.fill(cells[i].Erad / ENERGY_GROUPS_NUM);
        PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
    }

    auto opacity = std::make_shared<CerTestOpacity>(
        bounds, std::array<double, ENERGY_GROUPS_NUM>{1.0, 0.5, 0.3, 0.2}, 0.2, false);
    auto eos = std::make_shared<IdealGas>(5.0 / 3.0, 1.0e8, 1.0, 0.0);
    auto observer = std::make_shared<SphericalObserver>(
        Vector3D(0.0, 0.0, 0.0), 0.9 * L, 16, std::vector<double>(bounds.begin(), bounds.end()));

    RadiationIMCParameters params;
    params.newPhotonsPerCell = 8;
    params.withMultigroupOpacity = true;
    params.energyBoundaries = bounds;
    params.energyBoundariesProvided = true;
    params.postProcess.enabled = true;
    params.postProcess.sourceDt = 1.0;
    params.postProcess.transportTime = 1.0e5;

    auto rt = MakeRuntime(tess, cells, extensives, eos, opacity, observer, params);
    rt->boundary = std::make_shared<VacuumBoundary3D>(tess);
    rt->physics = std::make_shared<RadiationIMC>(tess, rt->boundary, cells, extensives, eos, opacity, params);
    rt->physics->setObserver(observer);

    Config cfg;
    cfg.center = Vector3D(0.0, 0.0, 0.0);
    cfg.radius = 0.9 * L;
    cfg.nObservers = 16;
    cfg.sourceDt = 1.0;
    cfg.fluxSourceCompare = true;
    cfg.fluxSourceRemoveEnclosedOutside = true;
    cfg.fluxSourceFaceFlux = FluxSourceFaceFlux::Hydro;
    cfg.fluxSourceSpectrumTemperature = FluxSourceSpectrumTemperature::Radiation;
    cfg.fluxSourceBoundaryMode = FluxSourceBoundaryMode::NetReflective;
    cfg.fluxSourcePruneInterior = true;
    cfg.fluxSourcePruneInteriorCoarseTarget = 15;
    cfg.opacityScaleMode = OpacityScaleMode::None;

    std::vector<Vector3D> const dirs = MakeFibonacciDirections(64);
    rt->fluxSourceEnabled = true;
    rt->fluxSourceDirections = dirs;
    rt->fluxSourceRadiusDirectlyResolved.assign(dirs.size(), 1);
    rt->fluxSourceRadius.assign(dirs.size(), rCer);
    rt->fluxSourceSmoothedRadius.assign(dirs.size(), rCer);
    rt->fluxSourceSurfacePhotosphere.assign(dirs.size(), -1.0);
    rt->fluxSourceGreyPhotosphere.assign(dirs.size(), -1.0);
    rt->fluxSourceGreyPhotosphereResolved.assign(dirs.size(), 0);

    // First setup on full unpruned mesh: builds frozen CER face table.
    ConfigureFluxSourceForCurrentDecomposition(cfg, *rt, *rt->physics, *opacity, true);
    double const rawBefore = rt->fluxSourceRawLuminosity;
    double const injBefore = rt->fluxSourceInjectedLuminosity;
    Require(rawBefore > 0.0 && injBefore > 0.0 && !rt->fluxSourceFaceTable.empty(),
            "Test 7 unpruned CER setup produced zero flux/faces");

    // Snapshot exterior cells (mesh point + Voronoi volume) and CER face areas before pruning.
    auto const outsideBefore = BuildOutsideFluxSourceMask(cfg, *rt);
    std::unordered_map<size_t, std::pair<Vector3D, double>> extGeomBefore;
    for (std::size_t i = 0; i < nBefore; ++i) {
        if (outsideBefore[i] != 0 && rt->fluxSourceEnclosedCellIDs.count(cells[i].ID) == 0)
            extGeomBefore.emplace(cells[i].ID, std::make_pair(tess.GetMeshPoint(i), tess.GetVolume(i)));
    }
    Require(extGeomBefore.size() > 100 && extGeomBefore.size() < nBefore - 100,
            "Test 7 unexpected exterior cell split: ext=" + std::to_string(extGeomBefore.size()) +
            " total=" + std::to_string(nBefore));

    auto collectCerFaceAreas = [&]() {
        auto const outside = BuildOutsideFluxSourceMask(cfg, *rt);
        std::unordered_map<std::uint64_t, double> faceAreas;
        std::size_t const nCur = tess.GetPointNo();
        for (std::size_t f = 0; f < tess.GetTotalFacesNumber(); ++f) {
            auto const nb = tess.GetFaceNeighbors(f);
            if (nb.first >= nCur || nb.second >= nCur)
                continue;
            bool const out1 = (outside[nb.first] != 0 && rt->fluxSourceEnclosedCellIDs.count(cells[nb.first].ID) == 0);
            bool const out2 = (outside[nb.second] != 0 && rt->fluxSourceEnclosedCellIDs.count(cells[nb.second].ID) == 0);
            if (out1 == out2)
                continue;
            size_t const outID = out1 ? cells[nb.first].ID : cells[nb.second].ID;
            size_t const inID = out1 ? cells[nb.second].ID : cells[nb.first].ID;
            std::uint64_t const key = (static_cast<std::uint64_t>(outID) << 32) | static_cast<std::uint64_t>(inID);
            faceAreas[key] = tess.GetArea(f);
        }
        return faceAreas;
    };
    auto const cerFacesBefore = collectCerFaceAreas();
    Require(!cerFacesBefore.empty(), "Test 7 collected zero CER faces before pruning");

    // Verify pruneInterior=false is a strict no-op.
    cfg.fluxSourcePruneInterior = false;
    PruneInteriorCellsAfterPhotosphere(cfg, *rt);
    Require(tess.GetPointNo() == nBefore, "Test 7 pruneInterior=false altered cell count");

    // Prune interior cells with E u B_in u C (coarse target = 15).
    cfg.fluxSourcePruneInterior = true;
    PruneInteriorCellsAfterPhotosphere(cfg, *rt);
    std::size_t const nAfter = tess.GetPointNo();
    Require(nAfter < nBefore && nAfter >= extGeomBefore.size(),
            "Test 7 PruneInteriorCellsAfterPhotosphere did not drop deep interior cells: before=" +
                std::to_string(nBefore) + " after=" + std::to_string(nAfter));

    // Re-run ConfigureFluxSourceForCurrentDecomposition: its built-in <1e-8
    // CER topology & luminosity invariance guard MUST pass without throwing!
    ConfigureFluxSourceForCurrentDecomposition(cfg, *rt, *rt->physics, *opacity, true);
    Require(RelDiff(rt->fluxSourceRawLuminosity, rawBefore) < 1.0e-12 &&
                RelDiff(rt->fluxSourceInjectedLuminosity, injBefore) < 1.0e-12,
            "Test 7 CER luminosity changed after interior pruning");

    // Check EVERY exterior cell's mesh point and Voronoi volume are unchanged (< 1e-12).
    std::unordered_map<size_t, std::size_t> idToIdxAfter;
    for (std::size_t i = 0; i < nAfter; ++i)
        idToIdxAfter[cells[i].ID] = i;
    double maxVolRel = 0.0;
    for (auto const& kv : extGeomBefore) {
        auto const it = idToIdxAfter.find(kv.first);
        Require(it != idToIdxAfter.end(),
                "Test 7 exterior cell ID " + std::to_string(kv.first) + " missing after pruning");
        Vector3D const pAfter = tess.GetMeshPoint(it->second);
        Require(abs(pAfter - kv.second.first) == 0.0,
                "Test 7 exterior cell generating site moved after pruning");
        double const volRel = RelDiff(tess.GetVolume(it->second), kv.second.second);
        maxVolRel = std::max(maxVolRel, volRel);
    }
    Require(maxVolRel < 1.0e-12,
            "Test 7 exterior cell Voronoi volume changed after pruning: maxVolRel=" + std::to_string(maxVolRel));

    // Check EVERY CER face (outID, inID) and area is preserved identically (< 1e-12).
    auto const cerFacesAfter = collectCerFaceAreas();
    Require(cerFacesAfter.size() == cerFacesBefore.size(),
            "Test 7 CER face count changed after pruning: before=" + std::to_string(cerFacesBefore.size()) +
                " after=" + std::to_string(cerFacesAfter.size()));
    double maxAreaRel = 0.0;
    for (auto const& kv : cerFacesBefore) {
        auto const it = cerFacesAfter.find(kv.first);
        Require(it != cerFacesAfter.end(), "Test 7 CER face missing after pruning");
        maxAreaRel = std::max(maxAreaRel, RelDiff(it->second, kv.second));
    }
    Require(maxAreaRel < 1.0e-12,
            "Test 7 CER face area changed after pruning: maxAreaRel=" + std::to_string(maxAreaRel));

    std::cout << "PASS: Test 7 (PruneInteriorCellsAfterPhotosphere: " << nBefore << " -> " << nAfter
              << " cells, dropped=" << (nBefore - nAfter)
              << ", maxExtVolRel=" << maxVolRel << ", maxCerAreaRel=" << maxAreaRel << ")\n";
}

} // namespace

int main(int argc, char** argv)
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size > 1) {
        if (rank == 0)
            std::cerr << "imc_postprocess_cer_boundary is a serial regression test (run with 1 rank)\n";
        VOLT::Finalize();
        MPI_Finalize();
        return 1;
    }
#else
    (void)argc;
    (void)argv;
    int const rank = 0;
#endif
    int exitCode = 0;
    try {
        if (rank == 0) {
            TestSmoothC1Surface();
            TestCorrugatedSawtoothCavity();
            TestDDMCCoreSinkAndFluorescence();
            TestMovingBlackbodyMarshakParity();
            TestObserverLedgerAndHdf5();
            TestSTAMGOpacityCacheParity();
            TestPruneInteriorCellsAfterPhotosphere();
            std::cout << "\nALL imc_postprocess_cer_boundary CHECKS PASSED!\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << std::endl;
        exitCode = 1;
    } catch (...) {
        std::cerr << "imc_postprocess_cer_boundary FAILED: unknown exception" << std::endl;
        exitCode = 1;
    }
    VOLT::Finalize();
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return exitCode;
}
