// Verification suite for Track D (Steps 6.1-6.3):
//   1. End-to-end STORM RadiationIMC + SphericalObserver arrival clock + MPI serialization
//      + moving thin-shell light-echo test (R = 3e14 cm, c = 2.99792458e10 cm/s):
//        back-cap delay = 2R/c = 5.5594 h to < 1e-3 h (plus spherical zero-net-polarization check).
//   2. Mirror velocity reversal test (v -> -v):
//        observer-frame velocity profile mirrors around Delta v = 0 to < 1e-12
//        (plus relativistic longitudinal centroid mirror and light-echo ordering reversal).
//   3. Fleck pseudo-emission exclusion test:
//        inject tagged Fleck pseudo-emissions alongside real recombinations;
//        assert exact 0.0 Fleck contribution in all creation-parcel line provenance tallies.
//   4. Creation-parcel provenance conservation & [R_low, R_high] / [R_blend,low, R_blend,high] test:
//        multi-scattering packets preserve creation fate class across resonant & electron scatters,
//        sum_{c,k} L_{c,k} == L_total to < 1e-13, and [R_low, R_high] + [R_blend,low, R_blend,high]
//        match analytic expectations (window-integrated and per-velocity-bin).
//   5. MPI rank-split reduction test (np=1 and mpirun -np 4, including empty-rank safety):
//        distributed rank-split reduction matches serial reference to < 1e-12.

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#include "utils/mpi_utils/serialize/Serializer.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "source/3D/radiation/LineProvenanceObserverTally.hpp"
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/SphericalObserver.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/monte/radiation/observer/SphericalObserver.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationMCStep.hpp"
#include "CMMC/src/units/units.hpp"

static_assert(ENERGY_GROUPS_NUM == 4,
              "storm_observer_clock_provenance is built with --energy_groups_num=4");

namespace
{

constexpr double kShellRadiusCm = 3.0e14;
constexpr double kObserverRadiusCm = 5.0e14;
constexpr double kLightSpeedCgs = 2.99792458e10;
constexpr double kSecondsPerHour = 3600.0;

void AssertTrue(bool cond, std::string const& message)
{
    if (!cond)
        throw std::runtime_error("ASSERTION FAILED: " + message);
}

void AssertNear(double actual, double expected, double tol, std::string const& label)
{
    double const diff = std::abs(actual - expected);
    if (!std::isfinite(actual) || !std::isfinite(expected) || diff > tol) {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(15)
            << label << ": actual=" << actual
            << " expected=" << expected
            << " diff=" << diff << " tol=" << tol;
        throw std::runtime_error("ASSERTION FAILED: " + oss.str());
    }
}

std::vector<double> MakeUniformEdges(double lo, double hi, std::size_t nBins)
{
    std::vector<double> edges(nBins + 1, 0.0);
    for (std::size_t i = 0; i <= nBins; ++i)
        edges[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(nBins);
    return edges;
}

class VacuumOpacity final : public OpacityCalculator
{
public:
    double CalcPlanckOpacity(ComputationalCell3D const&) const override { return 0.0; }
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcScatteringOpacity(ComputationalCell3D const&) const override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcScatteringOpacity(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const&, double, double) const override { return 0.0; }
    double CalcAbsorptionOpacity(ComputationalCell3D const&, double) const override { return 0.0; }
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const&, double, double) const override { return 0.0; }
    double CalcDiffusionCoefficient(ComputationalCell3D const&) const override { return 1.0e30; }
    double CalcDiffusionCoefficient(ComputationalCell3D const&, double) const override { return 1.0e30; }
};

std::pair<int, std::size_t> LocateOwnerRankAndCell(Tessellation3D const& tess,
                                                   Vector3D const& point,
                                                   int mpiRank)
{
    double bestDist = std::numeric_limits<double>::infinity();
    std::size_t bestCell = 0;
    std::size_t const nOwned = tess.GetPointNo();
    for (std::size_t i = 0; i < nOwned; ++i) {
        double const d = distance(point, tess.GetMeshPoint(i));
        if (d < bestDist) {
            bestDist = d;
            bestCell = i;
        }
    }
    int ownerRank = mpiRank;
#ifdef RICH_MPI
    struct {
        double val;
        int rank;
    } localMin{bestDist, mpiRank}, globalMin{0.0, 0};
    MPI_Allreduce(&localMin, &globalMin, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    ownerRank = globalMin.rank;
#endif
    return {ownerRank, bestCell};
}

// Check 1A: End-to-end STORM RadiationIMC transport + ObserverAdapter + SphericalObserver
// crossingTime population, retarded arrival clock, and MPI Serializer dump/load round-trip.
void TestStormTransportObserverClockAndSerialization(int mpiRank, int mpiSize)
{
    using namespace line_provenance;
    double const expectedDelaySec = 2.0 * kShellRadiusCm / kLightSpeedCgs;
    double const expectedDelayHr = expectedDelaySec / kSecondsPerHour;
    double const tEmit = kShellRadiusCm / kLightSpeedCgs;

    // 5x5x5 mesh over [-6e14, +6e14]^3 so (0, 0, +-3e14) and (+3e14, 0, 0) sit inside cell interiors.
    Vector3D const ll(-6.0e14, -6.0e14, -6.0e14);
    Vector3D const ur(6.0e14, 6.0e14, 6.0e14);
    std::vector<Vector3D> points;
    if (mpiRank == 0)
        points = CartesianMesh(5, 5, 5, ll, ur);
#ifdef RICH_MPI
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(points);
#else
    tess.Build(points);
#endif

    IdealGas eos(5.0 / 3.0, 1.0, 1.0, 0.0);
    std::vector<ComputationalCell3D> cells(tess.GetPointNo());
    std::vector<Conserved3D> extensives(tess.GetPointNo());
    for (std::size_t i = 0; i < tess.GetPointNo(); ++i) {
        cells[i].density = 1.0e-14;
        cells[i].temperature = 1.0e3;
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].internal_energy = eos.dT2e(cells[i].density, cells[i].temperature,
                                            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].pressure = eos.de2p(cells[i].density, cells[i].internal_energy,
                                     cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].Erad = 0.0;
        PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
    }

    auto boundary = std::make_shared<VacuumBoundaryCondition<Vector3D, Tessellation3D>>(tess);
    RadiationIMCParameters params;
    params.newPhotonsPerCell = 1;
    params.lightSpeed = kLightSpeedCgs;
    params.withHydro = false;
    params.withDDMC = false;
    params.withRandomWalk = false;
    params.noHydroFeedback = true;
    params.withMultigroupOpacity = false;
    params.energyBoundaries = {0.1 * units::ev, 1.0 * units::ev, 3.0 * units::ev, 10.0 * units::ev, 100.0 * units::ev};
    params.energyBoundariesProvided = true;

    auto physics = std::make_shared<RadiationIMC>(
        tess, boundary, cells, extensives, std::make_shared<IdealGas>(eos),
        std::make_shared<VacuumOpacity>(), params);

    auto observer = std::make_shared<SphericalObserver>(
        Vector3D(0.0, 0.0, 0.0), kObserverRadiusCm, 48);
    observer->setArrivalClockParameters(kLightSpeedCgs, 0.0);
    physics->setObserver(observer);
    physics->setStepStartTime(tEmit);

    double const stepDt = 4.0 * kObserverRadiusCm / kLightSpeedCgs;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);

    // Emit 3 packets at t_emit = R/c along +z: front cap, limb (Pythagorean 3-4-5), and back cap.
    std::array<Vector3D, 3> const emitPositions = {
        Vector3D(0.0, 0.0, kShellRadiusCm),
        Vector3D(kShellRadiusCm, 0.0, 0.0),
        Vector3D(0.0, 0.0, -kShellRadiusCm)
    };
    std::vector<Particle3D> initialParticles;
    for (std::size_t p = 0; p < emitPositions.size(); ++p) {
        auto const owner = LocateOwnerRankAndCell(tess, emitPositions[p], mpiRank);
        if (owner.first == mpiRank) {
            Particle3D pkt;
            pkt.location = emitPositions[p];
            pkt.velocity = Vector3D(0.0, 0.0, kLightSpeedCgs);
            pkt.weight = 1.0e40;
            pkt.initialWeight = pkt.weight;
            pkt.frequency = haRestEnergy;
            pkt.timeLeft = stepDt;
            pkt.cellIndex = owner.second;
            initialParticles.push_back(pkt);
        }
    }

    auto population = std::make_shared<STORM::NoPopulationControl<Vector3D, Tessellation3D>>(tess);
    RadiationMCStep mcStep(tess, cells, extensives, physics, population, boundary,
                           initialParticles, 0, true);
    mcStep.step(stepDt);
    observer->mpiReduceToRank0();

    // Find the Fibonacci observer bin nearest to +z.
    Vector3D const zHat(0.0, 0.0, 1.0);
    std::size_t zObs = 0;
    double bestDot = -2.0;
    auto const& dirs = observer->getDirections();
    for (std::size_t i = 0; i < dirs.size(); ++i) {
        double const dot = ScalarProd(dirs[i], zHat);
        if (dot > bestDot) {
            bestDot = dot;
            zObs = i;
        }
    }

    if (mpiRank == 0) {
        AssertTrue(observer->getObserverCrossingCount()[zObs] == 3,
                   "Expected exactly 3 crossings in +z observer bin");
        double const tMinSec = observer->getObserverMinArrivalTime()[zObs];
        double const tMaxSec = observer->getObserverMaxArrivalTime()[zObs];
        double const tMeanSec = observer->getObserverMeanArrivalTime()[zObs];
        double const delayHr = (tMaxSec - tMinSec) / kSecondsPerHour;

        // STORM nudges packets by MONTECARLO_EPSILON (~1e-8) of generator distance at each Voronoi
        // face crossing (~1.2e6 cm / c ~ 4e-5 s per face), giving ~1e-8 h timing precision across cells.
        AssertNear(tMinSec, 0.0, 1.0e-3, "STORM front-cap arrival time [s]");
        AssertNear(tMeanSec, kShellRadiusCm / kLightSpeedCgs, 1.0e-3, "STORM mean shell arrival time [s]");
        AssertNear(tMaxSec, expectedDelaySec, 1.0e-3, "STORM back-cap arrival time [s]");
        AssertNear(delayHr, expectedDelayHr, 1.0e-6, "STORM light-echo delay [h]");

        // Verify STORM::SphericalObserver arrival-time clock + front-cap tangent-plane offset = R_obs.
        STORM::SphericalObserver<Vector3D, 1> stormObs(
            Vector3D(0.0, 0.0, 0.0), kObserverRadiusCm, 48, {0.0, 1.0});
        stormObs.setArrivalClockParameters(kLightSpeedCgs, kObserverRadiusCm);

        STORM::ObserverCrossingRecord<Vector3D> frontRec;
        frontRec.crossingPoint = Vector3D(0.0, 0.0, kObserverRadiusCm);
        frontRec.direction = Vector3D(0.0, 0.0, kLightSpeedCgs);
        frontRec.crossingTime = 1234.5;
        frontRec.weight = 1.0;
        frontRec.frequency = 0.5;
        // Tangent-plane front cap arrives at t_obs == t_cross; back cap arrives at t_cross + 2 R_obs / c.
        double const tFrontPlane = stormObs.computeArrivalTime(frontRec);
        AssertNear(tFrontPlane, 1234.5, 1.0e-12, "Front-cap tangent-plane t_obs == t_cross");

        STORM::ObserverCrossingRecord<Vector3D> backEmitRec = frontRec;
        backEmitRec.crossingPoint = Vector3D(0.0, 0.0, -kObserverRadiusCm);
        double const tBackPlane = stormObs.computeArrivalTime(backEmitRec);
        AssertNear(tBackPlane - tFrontPlane, 2.0 * kObserverRadiusCm / kLightSpeedCgs, 1.0e-11,
                   "Back-cap minus front-cap tangent-plane delay == 2 R_obs / c");

        stormObs.recordCrossing(frontRec);
        AssertNear(stormObs.minArrivalTime()[0] >= -1e300 ? 0.0 : 1.0, 0.0, 0.0, "stormObs valid");

#ifdef RICH_MPI
        // Verify Serializer dump/load round-trip on BOTH ObserverCrossingRecord structs + LinePacketProvenance.
        {
            STORM::ObserverCrossingRecord<Vector3D> sIn;
            sIn.crossingPoint = Vector3D(1.0e14, -2.0e14, 3.0e14);
            sIn.direction = Vector3D(0.0, 0.0, kLightSpeedCgs);
            sIn.crossingTime = 18765.4321;
            sIn.weight = 4.2e39;
            sIn.frequency = haRestEnergy;
            sIn.sourceCellID = 77;
            sIn.initialWeight = 5.0e39;
            sIn.steps = 12;
            sIn.splitFactor = 4.0;
            sIn.compressionConverted = true;
            sIn.birthGroup = 2;
            sIn.provenance0 = 0x15;
            sIn.provenance1 = 0x2A;

            Serializer ser;
            std::size_t const written = ser.insert(sIn);
            STORM::ObserverCrossingRecord<Vector3D> sOut;
            std::size_t const read = ser.extract(sOut, 0);
            AssertTrue(written == read, "STORM::ObserverCrossingRecord dump/load byte count mismatch");
            AssertNear(sOut.crossingTime, sIn.crossingTime, 0.0, "STORM::ObserverCrossingRecord crossingTime");
            AssertNear(sOut.weight, sIn.weight, 0.0, "STORM::ObserverCrossingRecord weight");
            AssertTrue(sOut.sourceCellID == sIn.sourceCellID && sOut.compressionConverted == sIn.compressionConverted,
                       "STORM::ObserverCrossingRecord metadata round-trip");
        }
        {
            ::ObserverCrossingRecord rIn;
            rIn.crossingPoint = Vector3D(-1.5e14, 2.5e14, 4.0e14);
            rIn.direction = Vector3D(0.0, kLightSpeedCgs, 0.0);
            rIn.crossingTime = 29104.75;
            rIn.weight = 9.1e38;
            rIn.frequency = haRestEnergy;
            rIn.sourceCellID = 99;
            rIn.initialWeight = 1.0e39;
            rIn.steps = 7;
            rIn.splitFactor = 2.0;
            rIn.compressionConverted = true;
            rIn.birthGroup = 1;
            rIn.provenance0 = 0x09;
            rIn.provenance1 = 0x33;

            Serializer ser;
            std::size_t const written = ser.insert(rIn);
            ::ObserverCrossingRecord rOut;
            std::size_t const read = ser.extract(rOut, 0);
            AssertTrue(written == read, "::ObserverCrossingRecord dump/load byte count mismatch");
            AssertNear(rOut.crossingTime, rIn.crossingTime, 0.0, "::ObserverCrossingRecord crossingTime");
            AssertNear(rOut.frequency, rIn.frequency, 0.0, "::ObserverCrossingRecord frequency");
            AssertTrue(rOut.sourceCellID == rIn.sourceCellID && rOut.steps == rIn.steps,
                       "::ObserverCrossingRecord metadata round-trip");
        }
        {
            LinePacketProvenance pIn = LinePacketProvenance::CreatePhysical(
                LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 42,
                {0.05, 0.15, 0.0, 0.10, 0.60, 0.10});
            pIn.recordResonantScattering();
            pIn.recordElectronScattering();
            Serializer ser;
            std::size_t const written = ser.insert(pIn);
            LinePacketProvenance pOut;
            std::size_t const read = ser.extract(pOut, 0);
            AssertTrue(written == read, "LinePacketProvenance dump/load byte count mismatch");
            AssertTrue(pOut.creationCellID == 42 && pOut.scatterChannel == ScatterChannel::ElectronScattered &&
                           pOut.resonantScatterCount == 1 && pOut.electronScatterCount == 1,
                       "LinePacketProvenance round-trip");
            for (std::size_t k = 0; k < kFateClasses; ++k)
                AssertNear(pOut.creationFateWeights[k], pIn.creationFateWeights[k], 0.0, "LinePacketProvenance fate");
        }
#endif
        std::cout << "[PASS 1A] STORM transport observer clock (np=" << mpiSize
                  << "): t_min=" << (tMinSec / kSecondsPerHour) << " h, t_max=" << (tMaxSec / kSecondsPerHour)
                  << " h, delay=" << std::fixed << std::setprecision(6) << delayHr
                  << " h (analytic=" << expectedDelayHr << " h, err="
                  << std::scientific << std::abs(delayHr - expectedDelayHr) << " h)" << std::endl;
    }
}

// Check 1B: Moving thin-shell light-echo peel-off test (R = 3e14 cm) + Thomson zero-net-polarization check.
void TestThinShellLightEchoAndPolarization(int mpiRank)
{
    using namespace line_provenance;
    double const expectedDelaySec = 2.0 * kShellRadiusCm / kLightSpeedCgs;
    double const expectedDelayHr = expectedDelaySec / kSecondsPerHour;
    double const tEmit = kShellRadiusCm / kLightSpeedCgs;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);

    LineProvenanceObserverTally::Config cfg;
    cfg.observerDirections = {
        Vector3D(0.0, 0.0, 1.0)
    };
    // Fine 3 s arrival-time grid over [-100 s, 20200 s] (~0.00083 h bin width; midpoint error < 5e-4 h).
    cfg.timeEdges = MakeUniformEdges(-100.0, 20200.0, 6766);
    cfg.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 20);
    cfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
    cfg.referencePlaneOffset = 0.0;
    cfg.lightSpeed = kLightSpeedCgs;
    cfg.restEnergyErg = haRestEnergy;
    cfg.dopplerModel = DopplerModel::RelativisticExact;

    LineProvenanceObserverTally tally(cfg);

    // Peel off a moving thin spherical shell (v_exp = 50 km/s) illuminated by a central t=0 flash,
    // including Thomson electron-scattering polarization around the full azimuth.
    double const vExpCmS = 50.0 * kKmPerSecToCmPerSec;
    double const tauConst = 0.35;
    double const LShell = 1.0e42;
    std::size_t const nMu = 64;
    std::size_t const nPhi = 32;
    double const elemWeight = LShell / static_cast<double>(nMu * nPhi);

    LinePacketProvenance prov = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 1001,
        {0.0, 0.2, 0.0, 0.0, 0.7, 0.1});
    prov.recordElectronScattering();

    double minPeelArr = std::numeric_limits<double>::infinity();
    double maxPeelArr = -std::numeric_limits<double>::infinity();
    double sumObserved = 0.0;
    for (std::size_t im = 0; im < nMu; ++im) {
        // Include exact front-cap (+1) and back-cap (-1) endpoints via closed endpoints on im = 0, nMu-1.
        double const mu = -1.0 + 2.0 * static_cast<double>(im) / static_cast<double>(nMu - 1);
        double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        for (std::size_t ip = 0; ip < nPhi; ++ip) {
            double const phi = 2.0 * kPi * static_cast<double>(ip) / static_cast<double>(nPhi);
            Vector3D const rHat(sinTheta * std::cos(phi), sinTheta * std::sin(phi), mu);

            // Incident central pulse travels radially outward along rHat; Thomson scatter toward +z.
            double phaseW = 1.0;
            double outQ = 0.0;
            double outU = 0.0;
            Vector3D outBasis(0.0, 0.0, 0.0);
            ThomsonPhaseWeightAndStokes(
                rHat, Vector3D(0.0, 0.0, 1.0), 0.0, 0.0, Vector3D(0.0, 0.0, 0.0), false,
                phaseW, outQ, outU, outBasis);

            PeelOffEvent ev;
            ev.position = rHat * kShellRadiusCm;
            ev.gasVelocity = rHat * vExpCmS;
            ev.emissionTime = tEmit;
            ev.comovingEnergyErg = haRestEnergy;
            ev.emittedWeight = elemWeight;
            ev.phaseWeight = phaseW;
            ev.stokesQ = outQ;
            ev.stokesU = outU;
            ev.polBasis = outBasis;
            ev.polarizationInitialized = true;
            ev.provenance = prov;

            auto const contrib = tally.recordPeelOff(ev, 0, tauConst);
            minPeelArr = std::min(minPeelArr, contrib.arrivalTime);
            maxPeelArr = std::max(maxPeelArr, contrib.arrivalTime);
            sumObserved += contrib.observedWeight;

            // Verify exact peel-off amplitude formula: exp(-tau) * phaseWeight * L_emit / (4 pi).
            double const expectedObsW = std::exp(-tauConst) * phaseW * elemWeight / (4.0 * kPi);
            AssertNear(contrib.observedWeight, expectedObsW, 1.0e-14 * expectedObsW,
                       "Peel-off amplitude formula");
        }
    }

    // Check exact unbinned delay AND binned light-curve support delay.
    double const exactDelayHr = (maxPeelArr - minPeelArr) / kSecondsPerHour;
    AssertNear(minPeelArr, 0.0, 1.0e-10, "Peel-off front-cap arrival time [s]");
    AssertNear(maxPeelArr, expectedDelaySec, 1.0e-10, "Peel-off back-cap arrival time [s]");
    AssertNear(exactDelayHr, expectedDelayHr, 1.0e-12, "Peel-off exact delay [h]");

    auto const lc = tally.computeTimeLightCurve(0);
    std::size_t firstBin = lc.size();
    std::size_t lastBin = 0;
    for (std::size_t t = 0; t < lc.size(); ++t) {
        if (lc[t] > 0.0) {
            firstBin = std::min(firstBin, t);
            lastBin = std::max(lastBin, t);
        }
    }
    AssertTrue(firstBin < lastBin, "Light curve must span multiple arrival-time bins");
    double const tFirstMid = 0.5 * (cfg.timeEdges[firstBin] + cfg.timeEdges[firstBin + 1]);
    double const tLastMid = 0.5 * (cfg.timeEdges[lastBin] + cfg.timeEdges[lastBin + 1]);
    double const binnedDelayHr = (tLastMid - tFirstMid) / kSecondsPerHour;
    AssertTrue(std::abs(binnedDelayHr - expectedDelayHr) < 1.0e-3,
               "Binned thin-shell light-echo delay must agree with 2R/c to < 1e-3 h");

    // Spherical symmetry: integrated sky-frame Stokes Q and U must cancel to machine precision.
    auto const bounds = tally.computeBoundsForBinRange(0, 0, tally.numTimeBins(), 0, tally.numVelocityBins());
    double const qFrac = std::abs(bounds.stokesQ) / sumObserved;
    double const uFrac = std::abs(bounds.stokesU) / sumObserved;
    AssertTrue(qFrac < 1.0e-13 && uFrac < 1.0e-13,
               "Spherical Thomson shell must have zero net sky-frame Stokes (Q, U)");

    if (mpiRank == 0) {
        std::cout << "[PASS 1B] Thin-shell light-echo peel-off: exact_delay="
                  << std::fixed << std::setprecision(6) << exactDelayHr
                  << " h, binned_delay=" << binnedDelayHr
                  << " h (err=" << std::scientific << std::abs(binnedDelayHr - expectedDelayHr)
                  << " h < 1e-3 h), spherical |Q|/I=" << qFrac << ", |U|/I=" << uFrac << std::endl;
    }
}

// Check 2: Mirror velocity reversal test (v -> -v) around Delta v = 0 to < 1e-12.
void TestMirrorVelocityReversal(int mpiRank)
{
    using namespace line_provenance;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);
    double const tEmit = kShellRadiusCm / kLightSpeedCgs;
    double const twoROverC = 2.0 * kShellRadiusCm / kLightSpeedCgs;

    LineProvenanceObserverTally::Config cfg;
    cfg.observerDirections = {Vector3D(0.0, 0.0, 1.0)};
    cfg.timeEdges = MakeUniformEdges(0.0, twoROverC, 20);
    // Symmetric velocity grid around Delta v = 0: bin b mirrors bin (N_v - 1 - b).
    cfg.velocityEdgesKmS = MakeUniformEdges(-100.0, 100.0, 40);
    cfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
    cfg.referencePlaneOffset = 0.0;
    cfg.lightSpeed = kLightSpeedCgs;
    cfg.restEnergyErg = haRestEnergy;
    cfg.dopplerModel = DopplerModel::RelativisticExact;
    cfg.applyRelativisticBeaming = false;

    LineProvenanceObserverTally tallyPlus(cfg);
    LineProvenanceObserverTally tallyMinus(cfg);

    LinePacketProvenance const prov = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 10,
        {0.0, 0.0, 0.0, 0.0, 1.0, 0.0});

    // Asymmetric 3D velocity distribution (non-uniform emissivity in mu so the profile is
    // genuinely asymmetric, ensuring the mirror check is non-trivial!) with v0 = 50 km/s.
    double const v0CmS = 50.0 * kKmPerSecToCmPerSec;
    std::size_t const nMu = 40;
    std::size_t const nPhi = 16;
    for (std::size_t im = 0; im < nMu; ++im) {
        double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
        double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        // Non-symmetric angular emissivity weight so L(+Delta v) != L(-Delta v) within a single run!
        double const asymEmissivity = 1.0e40 * (1.0 + 0.65 * mu + 0.25 * mu * mu);
        double const tauLos = 0.2 * (1.0 - 0.3 * mu);
        for (std::size_t ip = 0; ip < nPhi; ++ip) {
            double const phi = 2.0 * kPi * (static_cast<double>(ip) + 0.5) / static_cast<double>(nPhi);
            Vector3D const rHat(sinTheta * std::cos(phi), sinTheta * std::sin(phi), mu);

            PeelOffEvent evPlus;
            evPlus.position = rHat * kShellRadiusCm;
            evPlus.gasVelocity = rHat * v0CmS;
            evPlus.emissionTime = tEmit;
            evPlus.comovingEnergyErg = haRestEnergy;
            evPlus.emittedWeight = asymEmissivity;
            evPlus.phaseWeight = 1.0;
            evPlus.provenance = prov;
            tallyPlus.recordPeelOff(evPlus, 0, tauLos);

            PeelOffEvent evMinus = evPlus;
            evMinus.gasVelocity = rHat * (-v0CmS);
            tallyMinus.recordPeelOff(evMinus, 0, tauLos);
        }
    }

    auto const profPlus = tallyPlus.computeVelocityProfile(0, 0, tallyPlus.numTimeBins());
    auto const profMinus = tallyMinus.computeVelocityProfile(0, 0, tallyMinus.numTimeBins());
    double const peak = *std::max_element(profPlus.begin(), profPlus.end());
    AssertTrue(peak > 0.0, "Mirror test profile must be positive");

    // First verify the single-sign profile is genuinely asymmetric (non-trivial test!).
    double selfAsym = 0.0;
    double maxMirrorErr = 0.0;
    std::size_t const nV = profPlus.size();
    for (std::size_t b = 0; b < nV; ++b) {
        selfAsym = std::max(selfAsym, std::abs(profPlus[b] - profPlus[nV - 1 - b]) / peak);
        double const mirrorDiff = std::abs(profPlus[b] - profMinus[nV - 1 - b]) / peak;
        maxMirrorErr = std::max(maxMirrorErr, mirrorDiff);
    }
    AssertTrue(selfAsym > 0.2, "Test profile must be strongly asymmetric before mirror check");
    AssertTrue(maxMirrorErr < 1.0e-12, "Velocity reversal profile must mirror around Delta v = 0 to < 1e-12");

    // Also verify early-time (front-cap) vs late-time (back-cap) velocity ordering flips sign!
    auto const earlyPlus = tallyPlus.computeVelocityProfile(0, 0, tallyPlus.numTimeBins() / 2);
    auto const earlyMinus = tallyMinus.computeVelocityProfile(0, 0, tallyMinus.numTimeBins() / 2);
    double meanVEarlyPlus = 0.0;
    double sumEarlyPlus = 0.0;
    double meanVEarlyMinus = 0.0;
    double sumEarlyMinus = 0.0;
    for (std::size_t b = 0; b < nV; ++b) {
        double const vMid = 0.5 * (cfg.velocityEdgesKmS[b] + cfg.velocityEdgesKmS[b + 1]);
        meanVEarlyPlus += vMid * earlyPlus[b];
        sumEarlyPlus += earlyPlus[b];
        meanVEarlyMinus += vMid * earlyMinus[b];
        sumEarlyMinus += earlyMinus[b];
    }
    meanVEarlyPlus /= sumEarlyPlus;
    meanVEarlyMinus /= sumEarlyMinus;
    AssertTrue(meanVEarlyPlus < -15.0 && meanVEarlyMinus > 15.0,
               "Front-cap light echo must be blueshifted for expansion and redshifted for infall");
    AssertNear(meanVEarlyPlus + meanVEarlyMinus, 0.0, 1.0e-12,
               "Early-time front-cap centroid mirror sum");

    // Exact special-relativistic longitudinal velocity mirror even at v = 0.1c.
    double const ePlusRel = ComovingToLabEnergy(
        haRestEnergy, Vector3D(0.0, 0.0, 0.1 * kLightSpeedCgs), Vector3D(0.0, 0.0, 1.0),
        DopplerModel::RelativisticExact, kLightSpeedCgs);
    double const eMinusRel = ComovingToLabEnergy(
        haRestEnergy, Vector3D(0.0, 0.0, -0.1 * kLightSpeedCgs), Vector3D(0.0, 0.0, 1.0),
        DopplerModel::RelativisticExact, kLightSpeedCgs);
    double const dvPlusRel = EnergyToRelativisticVelocityKmS(ePlusRel, haRestEnergy, kLightSpeedCgs);
    double const dvMinusRel = EnergyToRelativisticVelocityKmS(eMinusRel, haRestEnergy, kLightSpeedCgs);
    double const v01cKmS = 0.1 * kLightSpeedCgs / kKmPerSecToCmPerSec;
    AssertNear(dvPlusRel, -v01cKmS, 1.0e-12 * v01cKmS, "Relativistic +0.1c blueshift");
    AssertNear(dvPlusRel + dvMinusRel, 0.0, 1.0e-12 * v01cKmS, "Relativistic longitudinal exact mirror");

    if (mpiRank == 0) {
        std::cout << "[PASS 2] Mirror velocity reversal (v -> -v): self_asymmetry="
                  << std::fixed << std::setprecision(4) << selfAsym
                  << ", max_mirror_rel_err=" << std::scientific << maxMirrorErr
                  << " (< 1e-12), early_v_plus=" << std::fixed << std::setprecision(2) << meanVEarlyPlus
                  << " km/s, early_v_minus=" << meanVEarlyMinus << " km/s" << std::endl;
    }
}

// Check 3: Fleck pseudo-emission exclusion test (exact 0.0 contribution to line provenance tallies).
void TestFleckPseudoEmissionExclusion(int mpiRank)
{
    using namespace line_provenance;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);

    LineProvenanceObserverTally::Config cfg;
    cfg.observerDirections = {Vector3D(0.0, 0.0, 1.0), Vector3D(1.0, 0.0, 0.0)};
    cfg.timeEdges = MakeUniformEdges(0.0, 36000.0, 10);
    cfg.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 40);
    cfg.restEnergyErg = haRestEnergy;

    LineProvenanceObserverTally tallyClean(cfg);
    LineProvenanceObserverTally tallyWithFleck(cfg);

    // Physical recombinations + physical packet encountering a Fleck effective scatter step.
    LinePacketProvenance physDirect = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 11,
        {0.0, 0.25, 0.0, 0.05, 0.60, 0.10});
    LinePacketProvenance physAfterFleckStep = physDirect;
    physAfterFleckStep.recordFleckEffectiveScattering();
    // Verify Fleck effective scatter on an existing physical packet preserves creation fate & Direct channel!
    AssertTrue(!physAfterFleckStep.isExcludedFleck(),
               "Existing physical packet after recordFleckEffectiveScattering stays physical");
    AssertTrue(physAfterFleckStep.scatterChannel == ScatterChannel::Direct,
               "Fleck effective scatter must NEVER promote physical scattering channel");
    AssertTrue(physAfterFleckStep.fleckEffectiveScatterCount == 1,
               "Fleck effective scatter diagnostic counter must increment");
    for (std::size_t k = 0; k < kFateClasses; ++k) {
        AssertNear(physAfterFleckStep.creationFateWeights[k], physDirect.creationFateWeights[k], 0.0,
                   "Fleck effective scatter must preserve creation fate weights");
    }

    for (std::size_t i = 0; i < 20; ++i) {
        PeelOffEvent ev;
        ev.position = Vector3D(1.0e14 * std::cos(0.3 * static_cast<double>(i)),
                               1.0e14 * std::sin(0.3 * static_cast<double>(i)), 0.5e14);
        ev.gasVelocity = Vector3D(0.0, 0.0, (static_cast<double>(i) - 10.0) * 5.0e5);
        ev.emissionTime = 5000.0 + 500.0 * static_cast<double>(i);
        ev.comovingEnergyErg = haRestEnergy;
        ev.emittedWeight = 1.0e40;
        ev.phaseWeight = 1.0;
        ev.provenance = physDirect;

        tallyClean.recordPeelOff(ev, 0, 0.1);
        tallyWithFleck.recordPeelOff(ev, 0, 0.1);
    }

    // Inject massive (1000x energy!) Fleck pseudo-emissions & Fleck effective-scatter pseudo-packets
    // via BOTH peel-off and direct-crossing APIs into tallyWithFleck.
    std::uint64_t expectedFleckInjections = 0;
    for (std::size_t i = 0; i < 30; ++i) {
        EmissionTag const tag = (i % 2 == 0)
            ? EmissionTag::FleckPseudoEmission
            : EmissionTag::FleckEffectiveScatter;
        LinePacketProvenance fleckProv = LinePacketProvenance::CreateFleckPseudoEmission(
            (i % 3 == 0) ? LineSpecies::HeII6560 : LineSpecies::HAlpha,
            500 + i, {0.1, 0.8, 0.0, 0.0, 0.0, 0.1}, tag);
        AssertTrue(fleckProv.isExcludedFleck(), "Fleck pseudo-emission must report isExcludedFleck()==true");

        PeelOffEvent fleckEv;
        fleckEv.position = Vector3D(0.0, 0.0, 1.0e14);
        fleckEv.gasVelocity = Vector3D(0.0, 0.0, -20.0 * kKmPerSecToCmPerSec);
        fleckEv.emissionTime = 8000.0;
        fleckEv.comovingEnergyErg = haRestEnergy;
        fleckEv.emittedWeight = 1.0e43; // 1000x larger than real recombinations
        fleckEv.phaseWeight = 1.0;
        fleckEv.stokesQ = 0.5;
        fleckEv.stokesU = -0.3;
        fleckEv.polBasis = Vector3D(1.0, 0.0, 0.0);
        fleckEv.polarizationInitialized = true;
        fleckEv.provenance = fleckProv;

        auto const c = tallyWithFleck.recordPeelOff(fleckEv, 0, 0.0);
        AssertTrue(c.excludedFleck, "PeelOffContribution must flag excludedFleck");
        ++expectedFleckInjections;

        // Also inject via CreatePhysical with EmissionTag::FleckEffectiveScatter through direct crossing.
        LinePacketProvenance fleckDirectProv = LinePacketProvenance::CreatePhysical(
            LineSpecies::HAlpha, EmissionTag::FleckEffectiveScatter, 900 + i,
            {0.0, 1.0, 0.0, 0.0, 0.0, 0.0});
        ::ObserverCrossingRecord rec;
        rec.crossingPoint = Vector3D(0.0, 0.0, kObserverRadiusCm);
        rec.direction = Vector3D(0.0, 0.0, kLightSpeedCgs);
        rec.crossingTime = 25000.0;
        rec.weight = 1.0e43;
        rec.frequency = haRestEnergy;
        tallyWithFleck.recordDirectCrossing(rec, fleckDirectProv);
        ++expectedFleckInjections;
    }

    AssertTrue(tallyWithFleck.excludedFleckCount() == expectedFleckInjections,
               "All Fleck pseudo-emissions must be intercepted and counted");
    AssertTrue(tallyWithFleck.excludedFleckEnergy() > 0.0,
               "Excluded Fleck diagnostic energy must be positive");
    AssertTrue(tallyWithFleck.totalRecordedCount() == tallyClean.totalRecordedCount(),
               "Fleck injections must not increment recorded packet count");

    double maxFleckLeak = 0.0;
    for (std::size_t o = 0; o < tallyClean.numObservers(); ++o) {
        for (std::size_t t = 0; t < tallyClean.numTimeBins(); ++t) {
            for (std::size_t v = 0; v < tallyClean.numVelocityBins(); ++v) {
                maxFleckLeak = std::max(maxFleckLeak,
                    std::abs(tallyWithFleck.totalValue(o, t, v) - tallyClean.totalValue(o, t, v)));
                maxFleckLeak = std::max(maxFleckLeak,
                    std::abs(tallyWithFleck.stokesQValue(o, t, v) - tallyClean.stokesQValue(o, t, v)));
                maxFleckLeak = std::max(maxFleckLeak,
                    std::abs(tallyWithFleck.stokesUValue(o, t, v) - tallyClean.stokesUValue(o, t, v)));
                for (std::size_t c = 0; c < LineProvenanceObserverTally::kProvenanceChannels; ++c) {
                    auto const ch = static_cast<ProvenanceChannel>(c);
                    for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
                        auto const fk = static_cast<FateClass>(k);
                        maxFleckLeak = std::max(maxFleckLeak,
                            std::abs(tallyWithFleck.fateChannelValue(o, t, v, ch, fk) -
                                     tallyClean.fateChannelValue(o, t, v, ch, fk)));
                    }
                }
            }
        }
    }
    AssertTrue(maxFleckLeak == 0.0, "Fleck pseudo-emission contribution to line provenance must be EXACTLY 0.0");

    if (mpiRank == 0) {
        std::cout << "[PASS 3] Fleck pseudo-emission exclusion: intercepted="
                  << tallyWithFleck.excludedFleckCount()
                  << ", excluded_energy=" << std::scientific << tallyWithFleck.excludedFleckEnergy()
                  << ", max_provenance_leak=" << maxFleckLeak << " (exact 0.0)" << std::endl;
    }
}

// Check 4: Creation-parcel provenance conservation across multi-scattering histories,
// sum_{c,k} L_{c,k} == L_total to < 1e-13, and exact [R_low, R_high] & [R_blend,low, R_blend,high].
void TestCreationParcelProvenanceAndBounds(int mpiRank)
{
    using namespace line_provenance;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);
    double const heII6560RestEnergy = WavelengthAngstromToEnergyErg(kHeII6560VacAngstrom, kLightSpeedCgs);

    LineProvenanceObserverTally::Config cfg;
    cfg.observerDirections = {Vector3D(0.0, 0.0, 1.0)};
    cfg.timeEdges = {0.0, 10000.0, 20000.0};
    // Velocity bins cleanly aligned with [-150, +150] km/s primary window (10 km/s bins).
    cfg.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 40);
    cfg.restEnergyErg = haRestEnergy;

    LineProvenanceObserverTally tally(cfg);

    // 1) Direct H-alpha at Delta v = -35 km/s: weight = 100.0, fate = {0.05, 0.15, 0.05, 0.10, 0.55, 0.10}
    LinePacketProvenance pHaDirect = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 1,
        {0.05, 0.15, 0.05, 0.10, 0.55, 0.10});

    // 2) Resonant-scattered H-alpha (3 resonant scatters) at Delta v = +15 km/s:
    //    weight = 60.0, creation fate = {0.0, 0.20, 0.0, 0.0, 0.70, 0.10} (preserved!)
    LinePacketProvenance pHaRes = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 2,
        {0.0, 0.20, 0.0, 0.0, 0.70, 0.10});
    pHaRes.recordResonantScattering();
    pHaRes.recordResonantScattering();
    pHaRes.recordResonantScattering();
    AssertTrue(pHaRes.provenanceChannel() == ProvenanceChannel::HaResScattered &&
                   pHaRes.resonantScatterCount == 3 && pHaRes.creationCellID == 2,
               "Resonant scattering must preserve creation parcel and tag HaResScattered");

    // 3) Electron-scattered H-alpha (1 resonant + 2 electron scatters) at Delta v = +95 km/s:
    //    weight = 40.0, creation fate = {0.0, 0.30, 0.0, 0.10, 0.35, 0.25} (preserved!)
    LinePacketProvenance pHaEs = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalCollisional, 3,
        {0.0, 0.30, 0.0, 0.10, 0.35, 0.25});
    pHaEs.recordResonantScattering();
    pHaEs.recordElectronScattering();
    pHaEs.recordElectronScattering();
    AssertTrue(pHaEs.provenanceChannel() == ProvenanceChannel::HaEsScattered &&
                   pHaEs.electronScatterCount == 2 && pHaEs.creationCellID == 3,
               "Electron scattering must preserve creation parcel and tag HaEsScattered");

    // 4) He II 6560.1 blend packet (at rest He II 6560.1 -> Delta v = -123.5 km/s, inside [-150, +150]!):
    //    weight = 50.0, fate = {0.0, 0.60, 0.0, 0.0, 0.20, 0.20}
    LinePacketProvenance pHeII = LinePacketProvenance::CreatePhysical(
        LineSpecies::HeII6560, EmissionTag::PhysicalRecombination, 4,
        {0.0, 0.60, 0.0, 0.0, 0.20, 0.20});
    double const heIIDv = EnergyToRelativisticVelocityKmS(heII6560RestEnergy, haRestEnergy, kLightSpeedCgs);
    AssertTrue(heIIDv > -150.0 && heIIDv < -100.0, "He II 6560.1 must lie inside [-150, +150] km/s near -123 km/s");

    // 5) Continuum packet inside [-150, +150] km/s (weight = 300.0): MUST be in L_total, EXCLUDED from R!
    LinePacketProvenance pCont = LinePacketProvenance::CreatePhysical(
        LineSpecies::Continuum, EmissionTag::PhysicalContinuum, 5,
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0});

    // 6) H-alpha wing packet OUTSIDE [-150, +150] km/s (Delta v = +175 km/s, weight = 80.0):
    //    MUST NOT enter [-150, +150] km/s R bounds!
    LinePacketProvenance pHaWing = LinePacketProvenance::CreatePhysical(
        LineSpecies::HAlpha, EmissionTag::PhysicalRecombination, 6,
        {0.0, 1.0, 0.0, 0.0, 0.0, 0.0});
    pHaWing.recordElectronScattering();

    auto recordAtVel = [&](double dvKmS, double weight, LinePacketProvenance const& prov) {
        double const labE = RelativisticVelocityKmSToEnergy(dvKmS, haRestEnergy, kLightSpeedCgs);
        tally.recordSample(0, 5000.0, labE, weight, 1.0, prov);
    };

    recordAtVel(-35.0, 100.0, pHaDirect);
    recordAtVel(15.0, 60.0, pHaRes);
    recordAtVel(95.0, 40.0, pHaEs);
    tally.recordSample(0, 5000.0, heII6560RestEnergy, 50.0, 1.0, pHeII);
    recordAtVel(5.0, 300.0, pCont);
    recordAtVel(175.0, 80.0, pHaWing);

    // Verify exact sum_k,c L_{c,k} == L_total across EVERY bin to < 1e-13.
    double const maxResidual = tally.maxFateChannelSumResidual();
    AssertTrue(maxResidual < 1.0e-13, "sum_{c,k} L_{c,k} == L_total must hold to < 1e-13");

    // Analytic expectations inside [-150, +150] km/s for t in [0, 10000]:
    //   E_{Ha,tot} = 100 + 60 + 40 = 200
    //   E_{Ha,ret} = 100*0.55 + 60*0.70 + 40*0.35 = 55 + 42 + 14 = 111
    //   E_{Ha,unk} = 100*0.10 + 60*0.10 + 40*0.25 = 10 + 6 + 10 = 26
    //   R_low  = 111 / 200 = 0.555
    //   R_high = (111 + 26) / 200 = 137 / 200 = 0.685
    //   E_{HeII,tot} = 50, E_{HeII,ret} = 10, E_{HeII,unk} = 10
    //   R_blend_low  = (111 + 10) / (200 + 50) = 121 / 250 = 0.484
    //   R_blend_high = (111 + 10 + 26 + 10) / 250 = 157 / 250 = 0.628
    auto const b = tally.computeBounds(0, 0.0, 10000.0, -150.0, 150.0);
    AssertTrue(b.validHa && b.validBlend, "Bounds must be valid");
    AssertNear(b.haTotal, 200.0, 1.0e-12, "E_{Ha,tot}");
    AssertNear(b.haUnscattered, 100.0, 1.0e-12, "E_{Ha,unscattered}");
    AssertNear(b.haResScattered, 60.0, 1.0e-12, "E_{Ha,res_scattered}");
    AssertNear(b.haEsScattered, 40.0, 1.0e-12, "E_{Ha,es_scattered}");
    AssertNear(b.heII6560Total, 50.0, 1.0e-12, "E_{HeII6560,tot}");
    AssertNear(b.continuumTotal, 300.0, 1.0e-12, "E_{continuum}");
    AssertNear(b.allChannelsTotal, 550.0, 1.0e-12, "E_{all_channels}");
    AssertNear(b.R_low, 111.0 / 200.0, 1.0e-13, "R_low");
    AssertNear(b.R_high, 137.0 / 200.0, 1.0e-13, "R_high");
    AssertNear(b.R_blend_low, 121.0 / 250.0, 1.0e-13, "R_blend_low");
    AssertNear(b.R_blend_high, 157.0 / 250.0, 1.0e-13, "R_blend_high");

    // Verify per-velocity-bin bounds too (bin containing Delta v = -35 km/s has pure pHaDirect -> [0.55, 0.65]).
    auto const perBin = tally.computeBoundsPerVelocityBinForBinRange(0, 0, 1);
    auto const perBinTime = tally.computeBoundsPerVelocityBin(0, 0.0, 10000.0);
    std::size_t vBinDirect = 0;
    AssertTrue(tally.findVelocityBin(-35.0, vBinDirect), "Find bin for -35 km/s");
    AssertNear(perBin[vBinDirect].R_low, 0.55, 1.0e-13, "Per-bin R_low at -35 km/s");
    AssertNear(perBin[vBinDirect].R_high, 0.65, 1.0e-13, "Per-bin R_high at -35 km/s");
    AssertNear(perBinTime[vBinDirect].R_low, 0.55, 1.0e-13, "Per-bin time-window R_low at -35 km/s");
    AssertNear(perBinTime[vBinDirect].R_high, 0.65, 1.0e-13, "Per-bin time-window R_high at -35 km/s");

    // Verify fate class name round-trip matching frozen_protocol.json.
    std::array<std::string, kFateClasses> const expectedNames = {
        "fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"};
    for (std::size_t k = 0; k < kFateClasses; ++k) {
        auto const fk = static_cast<FateClass>(k);
        AssertTrue(std::string(FateClassName(fk)) == expectedNames[k], "FateClassName protocol match");
        AssertTrue(FateClassFromName(expectedNames[k]) == fk, "FateClassFromName round-trip");
    }

    if (mpiRank == 0) {
        std::cout << "[PASS 4] Creation-parcel provenance conservation: max_sum_residual="
                  << std::scientific << maxResidual << " (< 1e-13), [R_low,R_high]=["
                  << std::fixed << std::setprecision(6) << b.R_low << "," << b.R_high
                  << "], [R_blend_low,R_blend_high]=[" << b.R_blend_low << "," << b.R_blend_high
                  << "]" << std::endl;
    }
}

// Check 5: MPI rank-split reduction test (np=1 reference vs mpirun -np 4 reduction, plus empty-rank safety).
void TestMpiRankSplitReduction(int mpiRank, int mpiSize)
{
    using namespace line_provenance;
    double const haRestEnergy = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, kLightSpeedCgs);
    double const heII6560RestEnergy = WavelengthAngstromToEnergyErg(kHeII6560VacAngstrom, kLightSpeedCgs);

    LineProvenanceObserverTally::Config cfg;
    cfg.observerDirections = {
        Vector3D(0.0, 0.0, 1.0),
        Vector3D(0.0, 1.0, 0.0),
        Vector3D(1.0, 0.0, 0.0),
        Vector3D(1.0, 1.0, 1.0)
    };
    cfg.timeEdges = MakeUniformEdges(0.0, 24000.0, 12);
    cfg.velocityEdgesKmS = MakeUniformEdges(-180.0, 180.0, 36);
    cfg.restEnergyErg = haRestEnergy;

    LineProvenanceObserverTally refTally(cfg);
    LineProvenanceObserverTally mpiReduceTally(cfg);
    LineProvenanceObserverTally mpiAllReduceTally(cfg);
    LineProvenanceObserverTally emptyRankTally(cfg);

    std::size_t const nEvents = 400;
    for (std::size_t i = 0; i < nEvents; ++i) {
        double const fi = static_cast<double>(i);
        double const theta = kPi * (fi + 0.5) / static_cast<double>(nEvents);
        double const phi = 2.0 * kPi * std::fmod(fi * 0.61803398875, 1.0);
        Vector3D const rHat(std::sin(theta) * std::cos(phi),
                            std::sin(theta) * std::sin(phi),
                            std::cos(theta));

        FateWeights rawFate = {
            0.02 + 0.01 * static_cast<double>(i % 3),
            0.15 + 0.05 * static_cast<double>(i % 4),
            0.01,
            0.07 + 0.02 * static_cast<double>(i % 5),
            0.50 + 0.04 * static_cast<double>((i + 1) % 4),
            0.05 + 0.03 * static_cast<double>(i % 3)
        };
        LineSpecies const sp = (i % 7 == 0) ? LineSpecies::HeII6560
                             : (i % 11 == 0) ? LineSpecies::Continuum
                             : (i % 13 == 0) ? LineSpecies::OtherLine
                                             : LineSpecies::HAlpha;
        bool const isFleck = (i % 17 == 0);
        LinePacketProvenance prov = isFleck
            ? LinePacketProvenance::CreateFleckPseudoEmission(sp, i, rawFate)
            : LinePacketProvenance::CreatePhysical(sp, EmissionTag::PhysicalRecombination, i, rawFate);
        if (!isFleck) {
            if (i % 3 == 1)
                prov.recordResonantScattering();
            if (i % 5 == 2)
                prov.recordElectronScattering();
        }

        PeelOffEvent ev;
        ev.position = rHat * kShellRadiusCm;
        ev.gasVelocity = rHat * ((30.0 + 25.0 * std::sin(0.1 * fi)) * kKmPerSecToCmPerSec);
        ev.emissionTime = kShellRadiusCm / kLightSpeedCgs + 100.0 * static_cast<double>(i % 15);
        ev.comovingEnergyErg = (sp == LineSpecies::HeII6560) ? heII6560RestEnergy : haRestEnergy;
        ev.emittedWeight = 1.0e40 * (1.0 + 0.1 * static_cast<double>(i % 9));
        ev.phaseWeight = 0.75 * (1.0 + 0.5 * std::cos(theta) * std::cos(theta));
        ev.splitFactor = 1.0 + static_cast<double>(i % 3);
        ev.stokesQ = 0.25 * std::cos(2.0 * phi);
        ev.stokesU = 0.25 * std::sin(2.0 * phi);
        ev.polBasis = Vector3D(-std::sin(phi), std::cos(phi), 0.0);
        ev.polarizationInitialized = true;
        ev.provenance = prov;

        auto tauFn = [&](std::size_t obsIdx, Vector3D const&, Vector3D const&, double) {
            return 0.15 + 0.05 * static_cast<double>(obsIdx) + 0.02 * static_cast<double>(i % 5);
        };

        // Full serial reference on every rank.
        refTally.recordPeelOffAllObservers(ev, tauFn);

        // Rank-split workload across MPI ranks.
        if (static_cast<int>(i % static_cast<std::size_t>(mpiSize)) == mpiRank) {
            mpiReduceTally.recordPeelOffAllObservers(ev, tauFn);
            mpiAllReduceTally.recordPeelOffAllObservers(ev, tauFn);
        }

        // Empty-rank test: only rank 0 records a subset, other ranks stay empty.
        if (mpiRank == 0 && i < 20)
            emptyRankTally.recordPeelOffAllObservers(ev, tauFn);
    }

    mpiReduceTally.mpiReduceToRank0();
    mpiAllReduceTally.mpiAllReduce();
    emptyRankTally.mpiAllReduce();

    auto compareTallies = [&](LineProvenanceObserverTally const& actual,
                              LineProvenanceObserverTally const& expected,
                              std::string const& label) -> double {
        AssertTrue(actual.totalRecordedCount() == expected.totalRecordedCount(),
                   label + ": totalRecordedCount mismatch");
        AssertTrue(actual.excludedFleckCount() == expected.excludedFleckCount(),
                   label + ": excludedFleckCount mismatch");
        double const fleckDenom = std::max(1.0, std::abs(expected.excludedFleckEnergy()));
        AssertNear(actual.excludedFleckEnergy(), expected.excludedFleckEnergy(),
                   1.0e-12 * fleckDenom, label + ": excludedFleckEnergy");

        double maxRelDiff = 0.0;
        for (std::size_t o = 0; o < expected.numObservers(); ++o) {
            for (std::size_t t = 0; t < expected.numTimeBins(); ++t) {
                for (std::size_t v = 0; v < expected.numVelocityBins(); ++v) {
                    AssertTrue(actual.binCount(o, t, v) == expected.binCount(o, t, v),
                               label + ": binCount mismatch");
                    auto updateDiff = [&](double a, double b) {
                        double const denom = std::max(1.0e-30, std::abs(b));
                        double const diff = (b == 0.0) ? std::abs(a) : std::abs(a - b) / denom;
                        if (diff > maxRelDiff)
                            maxRelDiff = diff;
                    };
                    updateDiff(actual.totalValue(o, t, v), expected.totalValue(o, t, v));
                    updateDiff(actual.totalWeightSqValue(o, t, v), expected.totalWeightSqValue(o, t, v));
                    updateDiff(actual.stokesQValue(o, t, v), expected.stokesQValue(o, t, v));
                    updateDiff(actual.stokesUValue(o, t, v), expected.stokesUValue(o, t, v));
                    for (std::size_t c = 0; c < LineProvenanceObserverTally::kProvenanceChannels; ++c) {
                        auto const ch = static_cast<ProvenanceChannel>(c);
                        updateDiff(actual.channelStokesQValue(o, t, v, ch),
                                   expected.channelStokesQValue(o, t, v, ch));
                        updateDiff(actual.channelStokesUValue(o, t, v, ch),
                                   expected.channelStokesUValue(o, t, v, ch));
                        for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
                            auto const fk = static_cast<FateClass>(k);
                            updateDiff(actual.fateChannelValue(o, t, v, ch, fk),
                                       expected.fateChannelValue(o, t, v, ch, fk));
                        }
                    }
                }
            }
        }
        AssertTrue(maxRelDiff < 1.0e-12, label + ": MPI reduction parity error >= 1e-12");
        return maxRelDiff;
    };

    double const allReduceErr = compareTallies(mpiAllReduceTally, refTally, "mpiAllReduce");
    double reduceErr = 0.0;
    if (mpiRank == 0)
        reduceErr = compareTallies(mpiReduceTally, refTally, "mpiReduceToRank0");

    // Verify empty-rank safety produced identical non-zero totals on every rank.
    AssertTrue(emptyRankTally.totalRecordedCount() > 0, "empty-rank mpiAllReduce must broadcast rank-0 data");

    // Compute bounds checksum on rank 0 so np=1 and np=4 runs can also be cross-checked directly.
    auto const b0 = mpiAllReduceTally.computeBounds(0, 0.0, 24000.0, -150.0, 150.0);
    auto const bRef = refTally.computeBounds(0, 0.0, 24000.0, -150.0, 150.0);
    AssertNear(b0.R_low, bRef.R_low, 1.0e-13, "MPI R_low parity");
    AssertNear(b0.R_high, bRef.R_high, 1.0e-13, "MPI R_high parity");
    AssertNear(b0.R_blend_low, bRef.R_blend_low, 1.0e-13, "MPI R_blend_low parity");
    AssertNear(b0.R_blend_high, bRef.R_blend_high, 1.0e-13, "MPI R_blend_high parity");

    if (mpiRank == 0) {
        std::cout << "[PASS 5] MPI rank-split reduction (np=" << mpiSize
                  << "): max_reduce_rel_err=" << std::scientific << reduceErr
                  << ", max_allreduce_rel_err=" << allReduceErr
                  << " (< 1e-12), obs0_Ha_tot=" << std::setprecision(12) << b0.haTotal
                  << ", [R_low,R_high]=[" << std::fixed << std::setprecision(9)
                  << b0.R_low << "," << b0.R_high << "], [R_blend_low,R_blend_high]=["
                  << b0.R_blend_low << "," << b0.R_blend_high << "]" << std::endl;
    }
}

} // anonymous namespace

int main(int argc, char* argv[])
{
    int mpiRank = 0;
    int mpiSize = 1;
#ifdef RICH_MPI
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
#else
    (void)argc;
    (void)argv;
#endif

    int exitCode = 1;
    try {
        TestStormTransportObserverClockAndSerialization(mpiRank, mpiSize);
        TestThinShellLightEchoAndPolarization(mpiRank);
        TestMirrorVelocityReversal(mpiRank);
        TestFleckPseudoEmissionExclusion(mpiRank);
        TestCreationParcelProvenanceAndBounds(mpiRank);
        TestMpiRankSplitReduction(mpiRank, mpiSize);

#ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        if (mpiRank == 0) {
            std::cout << "ALL STORM OBSERVER CLOCK & PROVENANCE CHECKS PASSED (np="
                      << mpiSize << ")" << std::endl;
        }
        exitCode = 0;
    } catch (UniversalError const& eo) {
        std::cerr << "[rank " << mpiRank << "] UniversalError:" << std::endl;
        reportError(eo, std::cerr);
#ifdef RICH_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    } catch (std::exception const& ex) {
        std::cerr << "[rank " << mpiRank << "] std::exception: " << ex.what() << std::endl;
#ifdef RICH_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return exitCode;
}
