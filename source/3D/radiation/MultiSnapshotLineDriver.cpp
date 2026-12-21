#include "MultiSnapshotLineDriver.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

#include "misc/universal_error.hpp"

namespace multi_snapshot_line
{

CaseBRecombinationRates ComputeCaseBRecombinationRates(double temperatureK)
{
    if (!std::isfinite(temperatureK) || !(temperatureK > 0.0))
        return CaseBRecombinationRates{};
    double const t4 = std::clamp(temperatureK * 1.0e-4, 0.4, 25.0);
    CaseBRecombinationRates rates;
    rates.alphaHaEff = 1.17e-13 * std::pow(t4, -0.94);
    rates.alphaHeII4686Eff = 3.55e-13 * std::pow(t4, -0.92);
    rates.alphaHeII6560Eff = 0.136 * rates.alphaHeII4686Eff;
    return rates;
}

namespace
{

double PlanckEuvEnergyDensity54eV(double radiationTemperatureK)
{
    constexpr double kRadiationConstantA = 7.565733250033928e-15; // [erg cm^-3 K^-4]
    constexpr double kChiHeIIOverKbK = 6.31491908e5;              // 54.41776 eV / k_B [K]
    constexpr double kFifteenOverPi4 = 0.15398973382026503;       // 15 / pi^4

    if (!std::isfinite(radiationTemperatureK) || !(radiationTemperatureK > 0.0))
        return 0.0;
    double const x0 = kChiHeIIOverKbK / radiationTemperatureK;
    if (x0 > 500.0)
        return 0.0;

    // Exact Bose-Einstein tail series: int_{x0}^{inf} x^3/(e^x - 1) dx
    // = sum_{m=1}^{inf} exp(-m*x0) / m^4 * ((m*x0)^3 + 3*(m*x0)^2 + 6*(m*x0) + 6).
    double integral = 0.0;
    for (int m = 1; m <= 12; ++m) {
        double const dm = static_cast<double>(m);
        double const mx = dm * x0;
        if (mx > 700.0)
            break;
        double const invM4 = 1.0 / (dm * dm * dm * dm);
        integral += std::exp(-mx) * invM4 * (mx * mx * mx + 3.0 * mx * mx + 6.0 * mx + 6.0);
    }
    double const t2 = radiationTemperatureK * radiationTemperatureK;
    double const frac = std::clamp(kFifteenOverPi4 * integral, 0.0, 1.0);
    return (kRadiationConstantA * t2 * t2) * frac;
}

} // anonymous namespace

double ComputePhotoionizedHeIIIFraction(SnapshotCellState const& cell,
                                        double nElectron,
                                        double xElectron)
{
    // Physical CGS constants for He II <-> He III photoionization & Saha equilibrium:
    constexpr double kEvToErg = 1.602176634e-12;
    constexpr double kBoltzmannEvPerK = 8.617333262e-5;
    constexpr double kChiHeIIEv = 54.41776;
    constexpr double kChiHeIIOverKbK = kChiHeIIEv / kBoltzmannEvPerK; // 6.314919e5 K
    constexpr double kSigmaHeIIThresholdCm2 = 1.576e-18;              // sigma_0(H) / Z^2 (Z=2)
    constexpr double kSahaPrefactorCm3K32 = 2.414683e15;              // (2*pi*m_e*k_B / h^2)^(3/2)

    double const xeClamped = std::clamp(std::isfinite(xElectron) ? xElectron : 0.0, 0.0, 1.0);
    if (!std::isfinite(nElectron) || !(nElectron > 0.0) || !(xeClamped > 0.0))
        return 0.0;

    bool const hasTrad = (cell.radiationTemperature > 0.0 && std::isfinite(cell.radiationTemperature));
    bool const hasEuv = (cell.euvEnergyDensity54eV >= 0.0 && std::isfinite(cell.euvEnergyDensity54eV));

    // 100% backward compatibility with legacy Stage 6D/7A snapshots lacking T_rad and u_EUV:
    if (!hasTrad && !hasEuv) {
        double const arg = std::clamp((cell.temperature - 3.5e4) / 5.0e3, -60.0, 60.0);
        double const logistic = 1.0 / (1.0 + std::exp(-arg));
        return xeClamped * logistic;
    }

    double const tGas = (std::isfinite(cell.temperature) && cell.temperature > 0.0) ? cell.temperature : 1.0e4;
    double const tIon = hasTrad ? std::max(tGas, cell.radiationTemperature) : tGas;

    // 1. Photoionization equilibrium R_pi / (R_pi + R_rec) from EUV photons (h*nu >= 54.42 eV):
    double const uEuv = hasEuv
        ? std::max(0.0, cell.euvEnergyDensity54eV)
        : PlanckEuvEnergyDensity54eV(cell.radiationTemperature);

    double xPi = 0.0;
    if (uEuv > 0.0) {
        double const tColor = std::max(tIon, 5.0e4);
        double const eBarEv = std::clamp(kChiHeIIEv + kBoltzmannEvPerK * tColor, 65.0, 250.0);
        double const eBarErg = eBarEv * kEvToErg;
        double const thresholdRatio = kChiHeIIEv / eBarEv;
        double const sigmaEff = kSigmaHeIIThresholdCm2 * thresholdRatio * thresholdRatio * thresholdRatio;
        double const nPhotonEuv = uEuv / eBarErg;
        double const rPi = line_provenance::kSpeedOfLight * sigmaEff * nPhotonEuv;

        // Case-B total He III -> He II recombination coefficient (Osterbrock & Ferland 2006):
        double const t4 = std::clamp(tGas * 1.0e-4, 0.4, 25.0);
        double const alphaBHeIII = 1.53e-12 * std::pow(t4, -0.76);
        double const rRec = alphaBHeIII * nElectron;
        double const denom = rPi + rRec;
        if (denom > 0.0)
            xPi = std::clamp(rPi / denom, 0.0, 1.0);
    }

    // 2. Thermal Saha equilibrium floor at T_ion = max(T_gas, T_rad) (2*g_HeIII/g_HeII = 1):
    double xSaha = 0.0;
    double const exponent = kChiHeIIOverKbK / tIon;
    if (exponent < 700.0) {
        double const sHeII = kSahaPrefactorCm3K32 * std::pow(tIon, 1.5) * std::exp(-exponent);
        double const denom = sHeII + nElectron;
        if (denom > 0.0)
            xSaha = std::clamp(sHeII / denom, 0.0, 1.0);
    }

    return std::clamp(std::max(xPi, xSaha), 0.0, 1.0);
}

CellRadiationProperties ComputeCellRadiationProperties(SnapshotCellState const& cell)
{
    CellRadiationProperties props;
    if (!std::isfinite(cell.density) || !(cell.density > 0.0) ||
        !std::isfinite(cell.temperature) || !(cell.temperature > 0.0) ||
        !std::isfinite(cell.volume) || !(cell.volume > 0.0))
        return props;

    double const xH = std::clamp(std::isfinite(cell.hydrogenMassFraction) ? cell.hydrogenMassFraction : 0.70, 0.0, 1.0);
    double const yHe = std::clamp(std::isfinite(cell.heliumMassFraction) ? cell.heliumMassFraction : 0.28, 0.0, 1.0 - xH);
    double const xe = std::clamp(std::isfinite(cell.electronFraction) ? cell.electronFraction : 0.0, 0.0, 1.5);

    double const nH = (xH * cell.density) / kProtonMassG;
    double const nHe = (0.25 * yHe * cell.density) / kProtonMassG;
    double const nElecFull = nH + 2.0 * nHe;

    props.nElectron = xe * nElecFull;
    props.sigmaThomson = props.nElectron * kThomsonCrossSection;

    double const xHIIEff = (cell.xHII >= 0.0 && std::isfinite(cell.xHII))
        ? std::clamp(cell.xHII, 0.0, 1.0)
        : std::clamp(xe, 0.0, 1.0);

    double xHeIIIEff = 0.0;
    if (cell.xHeIII >= 0.0 && std::isfinite(cell.xHeIII)) {
        xHeIIIEff = std::clamp(cell.xHeIII, 0.0, 1.0);
    } else {
        xHeIIIEff = ComputePhotoionizedHeIIIFraction(cell, props.nElectron, xe);
    }

    props.nHII = xHIIEff * nH;
    props.nHeIII = xHeIIIEff * nHe;

    CaseBRecombinationRates const rates = ComputeCaseBRecombinationRates(cell.temperature);
    double const eHa = line_provenance::WavelengthAngstromToEnergyErg(line_provenance::kHAlphaVacAngstrom);
    double const eHeII6560 = line_provenance::WavelengthAngstromToEnergyErg(line_provenance::kHeII6560VacAngstrom);
    double const eHeII4686 = line_provenance::WavelengthAngstromToEnergyErg(line_provenance::kHeII4686VacAngstrom);

    props.emissivityHa = props.nElectron * props.nHII * rates.alphaHaEff * eHa;
    props.emissivityHeII6560 = props.nElectron * props.nHeIII * rates.alphaHeII6560Eff * eHeII6560;
    props.emissivityHeII4686 = props.nElectron * props.nHeIII * rates.alphaHeII4686Eff * eHeII4686;
    props.emissivityContinuum = (std::isfinite(cell.continuumEmissivity) && cell.continuumEmissivity > 0.0)
        ? cell.continuumEmissivity
        : 0.0;

    // Free-free continuum true-absorption coefficient at H-alpha (Rybicki & Lightman eq. 5.18b, g_ff = 1.2):
    //   alpha_ff = 3.7e8 * T^(-1/2) * n_e * Z^2 n_i * nu^(-3) * (1 - exp(-h*nu/(k_B*T))) * g_ff.
    if (props.nElectron > 0.0) {
        constexpr double kFreeFreeConstCgs = 3.7e8;
        constexpr double kGauntFreeFree = 1.2;
        constexpr double kBoltzmannErgPerK = 1.380649e-16;
        double const nuHa = line_provenance::kSpeedOfLight /
            (line_provenance::kHAlphaVacAngstrom * line_provenance::kAngstromToCm);
        double const tEffFf = std::max(cell.temperature, 100.0);
        double const hnuOverKt = std::min(eHa / (kBoltzmannErgPerK * tEffFf), 500.0);
        double const stimFactor = -std::expm1(-hnuOverKt);
        double const nIonZ2 = std::clamp(xe, 0.0, 1.0) * (nH + 4.0 * nHe);
        props.alphaFreeFreeHa = kFreeFreeConstCgs * std::pow(tEffFf, -0.5) *
            props.nElectron * nIonZ2 * std::pow(nuHa, -3.0) * stimFactor * kGauntFreeFree;
    }
    return props;
}

} // namespace multi_snapshot_line

namespace
{

double ComputeLineCentroidKmS(std::vector<double> const& velEdges, std::vector<double> const& profile)
{
    double weightedSum = 0.0;
    double total = 0.0;
    for (std::size_t v = 0; v < profile.size(); ++v) {
        double const vMid = 0.5 * (velEdges[v] + velEdges[v + 1]);
        weightedSum += vMid * profile[v];
        total += profile[v];
    }
    return (total > 0.0) ? (weightedSum / total) : 0.0;
}

void WriteJsonDouble(std::ostringstream& os, double val)
{
    if (!std::isfinite(val)) {
        os << "0.0";
        return;
    }
    if (val == 0.0) {
        os << "0.0";
        return;
    }
    os << std::setprecision(15) << val;
}

void WriteJsonDoubleArray(std::ostringstream& os, std::vector<double> const& arr)
{
    os << "[";
    for (std::size_t i = 0; i < arr.size(); ++i) {
        if (i > 0)
            os << ", ";
        WriteJsonDouble(os, arr[i]);
    }
    os << "]";
}

void WriteJsonFateMatrix(std::ostringstream& os,
                         LineProvenanceObserverTally const& tally,
                         std::size_t obs,
                         std::size_t tBegin,
                         std::size_t tEnd,
                         std::vector<line_provenance::ProvenanceChannel> const& channels)
{
    std::size_t const nV = tally.numVelocityBins();
    os << "[";
    for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
        if (k > 0)
            os << ", ";
        auto const fate = static_cast<line_provenance::FateClass>(k);
        std::vector<double> row(nV, 0.0);
        for (auto const ch : channels) {
            for (std::size_t t = tBegin; t < tEnd; ++t) {
                for (std::size_t v = 0; v < nV; ++v)
                    row[v] += tally.fateChannelValue(obs, t, v, ch, fate);
            }
        }
        WriteJsonDoubleArray(os, row);
    }
    os << "]";
}

} // anonymous namespace

LineProvenanceObserverTally::Config MultiSnapshotLineDriver::makeHAlphaTallyConfig(Config const& cfg)
{
    LineProvenanceObserverTally::Config tcfg;
    tcfg.observerDirections = cfg.observerDirections;
    tcfg.timeEdges = cfg.timeEdges;
    tcfg.velocityEdgesKmS = cfg.velocityEdgesKmS;
    tcfg.referenceOrigin = cfg.referenceOrigin;
    tcfg.referencePlaneOffset = cfg.referencePlaneOffset;
    tcfg.lightSpeed = cfg.lightSpeed;
    tcfg.restEnergyErg = line_provenance::WavelengthAngstromToEnergyErg(
        line_provenance::kHAlphaVacAngstrom, cfg.lightSpeed);
    tcfg.dopplerModel = cfg.dopplerModel;
    tcfg.applyRelativisticBeaming = cfg.applyRelativisticBeaming;
    tcfg.skyReferenceAxis = cfg.skyReferenceAxis;
    tcfg.skyFallbackAxis = cfg.skyFallbackAxis;
    return tcfg;
}

LineProvenanceObserverTally::Config MultiSnapshotLineDriver::makeHeII4686TallyConfig(Config const& cfg)
{
    LineProvenanceObserverTally::Config tcfg = makeHAlphaTallyConfig(cfg);
    if (!cfg.heII4686VelocityEdgesKmS.empty())
        tcfg.velocityEdgesKmS = cfg.heII4686VelocityEdgesKmS;
    tcfg.restEnergyErg = line_provenance::WavelengthAngstromToEnergyErg(
        line_provenance::kHeII4686VacAngstrom, cfg.lightSpeed);
    return tcfg;
}

MultiSnapshotLineDriver::MultiSnapshotLineDriver(Config config)
    : config_(std::move(config)),
      haTally_(makeHAlphaTallyConfig(config_)),
      heII4686Tally_(makeHeII4686TallyConfig(config_))
{
    if (config_.timeSubSamplesPerFrame == 0)
        throw UniversalError("MultiSnapshotLineDriver: timeSubSamplesPerFrame must be >= 1");
    if (config_.losRadialBins == 0)
        throw UniversalError("MultiSnapshotLineDriver: losRadialBins must be >= 1");
    if (!std::isfinite(config_.losMaxOpticalDepth) || !(config_.losMaxOpticalDepth > 0.0))
        throw UniversalError("MultiSnapshotLineDriver: losMaxOpticalDepth must be finite and positive");
    if (!std::isfinite(config_.haEscapeProbability) || !(config_.haEscapeProbability > 0.0) ||
        config_.haEscapeProbability > 1.0)
        throw UniversalError("MultiSnapshotLineDriver: haEscapeProbability must be finite in (0, 1]");
    if (!std::isfinite(config_.dynamicPhotosphereTauEs) || !(config_.dynamicPhotosphereTauEs > 0.0))
        throw UniversalError("MultiSnapshotLineDriver: dynamicPhotosphereTauEs must be finite and positive");
    config_.observerDirections = haTally_.observerDirections();
}

void MultiSnapshotLineDriver::reset()
{
    haTally_.clear();
    heII4686Tally_.clear();
    processedFrames_ = 0;
    framePhotosphereRadiiCm_.clear();
    maxDirectContinuumArrivalSec_.clear();
}

std::vector<double> MultiSnapshotLineDriver::resolveFrameDurations(std::vector<SnapshotFrame> const& frames)
{
    std::size_t const n = frames.size();
    std::vector<double> durations(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(frames[i].time))
            throw UniversalError("MultiSnapshotLineDriver: non-finite frame time");
        if (i > 0 && !(frames[i].time > frames[i - 1].time))
            throw UniversalError("MultiSnapshotLineDriver: snapshot frame times must be strictly increasing");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (frames[i].dt > 0.0 && std::isfinite(frames[i].dt)) {
            durations[i] = frames[i].dt;
        } else if (n == 1) {
            durations[i] = 1.0;
        } else if (i == 0) {
            durations[i] = frames[1].time - frames[0].time;
        } else if (i + 1 == n) {
            durations[i] = frames[n - 1].time - frames[n - 2].time;
        } else {
            durations[i] = 0.5 * (frames[i + 1].time - frames[i - 1].time);
        }
    }
    return durations;
}

bool MultiSnapshotLineDriver::FrameLosModel::isOccludedBySphere(Vector3D const& origin,
                                                                 Vector3D const& unitDir,
                                                                 double sphereRadius) const
{
    if (!(sphereRadius > 0.0))
        return false;
    Vector3D const rel = origin - center;
    double const rSq = ScalarProd(rel, rel);
    double const rSphSq = sphereRadius * sphereRadius;
    if (rSq < rSphSq * (1.0 - 1.0e-12))
        return true;
    double const b = ScalarProd(rel, unitDir);
    if (b >= 0.0)
        return false;
    double const impactSq = rSq - b * b;
    return impactSq < rSphSq;
}

bool MultiSnapshotLineDriver::FrameLosModel::isOccludedByPhotosphere(Vector3D const& origin,
                                                                     Vector3D const& unitDir) const
{
    return isOccludedBySphere(origin, unitDir, photosphereRadius);
}

MultiSnapshotLineDriver::LosOpticalDepths
MultiSnapshotLineDriver::FrameLosModel::computeOpticalDepths(Vector3D const& origin,
                                                             Vector3D const& unitDir,
                                                             double maxTau) const
{
    if (isOccludedByPhotosphere(origin, unitDir)) {
        double const inf = std::numeric_limits<double>::infinity();
        return LosOpticalDepths{inf, inf};
    }

    double tauEs = 0.0;
    double tauFf = 0.0;
    auto canEarlyExit = [&]() -> bool {
        if (tauEs < maxTau)
            return false;
        double const tauStar = (tauFf > 0.0) ? std::sqrt(3.0 * tauFf * (tauFf + tauEs)) : 0.0;
        return (tauStar >= maxTau);
    };

    if (use3DCells) {
        for (RayCellOccluder const& cell : cells3D) {
            if ((!(cell.sigmaThomson > 0.0) && !(cell.alphaFreeFreeHa > 0.0)) || !(cell.effRadius > 0.0))
                continue;
            double const dx = cell.x - origin.x;
            double const dy = cell.y - origin.y;
            double const dz = cell.z - origin.z;
            double const proj = dx * unitDir.x + dy * unitDir.y + dz * unitDir.z;
            double const dSq = dx * dx + dy * dy + dz * dz;
            double const rSq = cell.effRadius * cell.effRadius;
            double const impactSq = dSq - proj * proj;
            if (impactSq >= rSq)
                continue;
            double const halfChord = std::sqrt(std::max(0.0, rSq - impactSq));
            double const s1 = proj - halfChord;
            double const s2 = proj + halfChord;
            if (s2 <= 0.0)
                continue;
            double const ds = s2 - std::max(0.0, s1);
            if (ds > 0.0) {
                tauEs += cell.sigmaThomson * ds;
                tauFf += cell.alphaFreeFreeHa * ds;
                if (canEarlyExit())
                    return LosOpticalDepths{tauEs, tauFf};
            }
        }
        return LosOpticalDepths{tauEs, tauFf};
    }

    // Concentric radial-shell analytical ray integration for large meshes.
    if (radialEdges.size() < 2 || radialSigmaThomson.empty())
        return LosOpticalDepths{0.0, 0.0};
    Vector3D const rel = origin - center;
    double const rSq = ScalarProd(rel, rel);
    double const bPar = ScalarProd(rel, unitDir);
    double const bPerpSq = std::max(0.0, rSq - bPar * bPar);

    auto positiveIntervalLength = [](double a, double b) -> double {
        double const lo = std::max(0.0, a);
        double const hi = std::max(0.0, b);
        return (hi > lo) ? (hi - lo) : 0.0;
    };

    for (std::size_t sh = 0; sh < radialSigmaThomson.size(); ++sh) {
        double const sig = radialSigmaThomson[sh];
        double const aff = (sh < radialAlphaFreeFreeHa.size()) ? radialAlphaFreeFreeHa[sh] : 0.0;
        if (!(sig > 0.0) && !(aff > 0.0))
            continue;
        double const rIn = radialEdges[sh];
        double const rOut = radialEdges[sh + 1];
        double const rOutSq = rOut * rOut;
        if (bPerpSq >= rOutSq)
            continue;
        double const halfOut = std::sqrt(std::max(0.0, rOutSq - bPerpSq));
        double const sOutLo = -bPar - halfOut;
        double const sOutHi = -bPar + halfOut;
        double ds = positiveIntervalLength(sOutLo, sOutHi);
        double const rInSq = rIn * rIn;
        if (bPerpSq < rInSq) {
            double const halfIn = std::sqrt(std::max(0.0, rInSq - bPerpSq));
            double const sInLo = -bPar - halfIn;
            double const sInHi = -bPar + halfIn;
            ds -= positiveIntervalLength(sInLo, sInHi);
        }
        if (ds > 0.0) {
            tauEs += sig * ds;
            tauFf += aff * ds;
            if (canEarlyExit())
                return LosOpticalDepths{tauEs, tauFf};
        }
    }
    return LosOpticalDepths{tauEs, tauFf};
}

double MultiSnapshotLineDriver::FrameLosModel::computeOpticalDepth(Vector3D const& origin,
                                                                   Vector3D const& unitDir,
                                                                   double maxTau) const
{
    LosOpticalDepths const d = computeOpticalDepths(origin, unitDir, maxTau);
    if (!std::isfinite(d.tauEs))
        return std::numeric_limits<double>::infinity();
    return std::min(d.tauEs, maxTau);
}

double MultiSnapshotLineDriver::FrameLosModel::computeContinuumOpticalDepth(Vector3D const& origin,
                                                                            Vector3D const& unitDir,
                                                                            double maxTau) const
{
    if (isOccludedBySphere(origin, unitDir, continuumPhotosphereRadius))
        return std::numeric_limits<double>::infinity();
    return computeOpticalDepth(origin, unitDir, maxTau);
}

double MultiSnapshotLineDriver::FrameLosModel::computeRadialInwardOpticalDepth(Vector3D const& targetPoint,
                                                                               double maxTau) const
{
    return computeRadialInwardOpticalDepthFrom(targetPoint, photosphereRadius, maxTau);
}

double MultiSnapshotLineDriver::FrameLosModel::computeRadialInwardOpticalDepthFrom(Vector3D const& targetPoint,
                                                                                   double innerRadius,
                                                                                   double maxTau) const
{
    Vector3D const rel = targetPoint - center;
    double const dist = abs(rel);
    double const rInner = std::max(0.0, innerRadius);
    if (!(dist > rInner) || !std::isfinite(dist))
        return 0.0;
    Vector3D const rHat = rel * (1.0 / dist);

    double tau = 0.0;
    if (use3DCells) {
        for (RayCellOccluder const& cell : cells3D) {
            if (!(cell.sigmaThomson > 0.0) || !(cell.effRadius > 0.0))
                continue;
            double const dx = cell.x - center.x;
            double const dy = cell.y - center.y;
            double const dz = cell.z - center.z;
            double const proj = dx * rHat.x + dy * rHat.y + dz * rHat.z;
            double const dSq = dx * dx + dy * dy + dz * dz;
            double const rSq = cell.effRadius * cell.effRadius;
            double const impactSq = dSq - proj * proj;
            if (impactSq >= rSq)
                continue;
            double const halfChord = std::sqrt(std::max(0.0, rSq - impactSq));
            double const s1 = std::max(rInner, proj - halfChord);
            double const s2 = std::min(dist, proj + halfChord);
            if (s2 > s1) {
                tau += cell.sigmaThomson * (s2 - s1);
                if (tau >= maxTau)
                    return maxTau;
            }
        }
        return std::min(tau, maxTau);
    }

    for (std::size_t sh = 0; sh < radialSigmaThomson.size(); ++sh) {
        double const lo = std::max(rInner, radialEdges[sh]);
        double const hi = std::min(dist, radialEdges[sh + 1]);
        if (hi > lo) {
            tau += radialSigmaThomson[sh] * (hi - lo);
            if (tau >= maxTau)
                return maxTau;
        }
    }
    return std::min(tau, maxTau);
}

namespace
{

// RC-1F helper: find the outermost radius r_phot >= minRadius where the outward radial
// Thomson optical depth tau_es(r -> r_max) crosses tauThreshold (default 2/3).
// Uses solid-angle-safe effective shell sigma = sum(sigma_i V_i) / max(sum(V_i), V_shell)
// so sparse synthetic shells and dense 3D Voronoi meshes both yield exact optical depths.
double FindDynamicPhotosphereRadius(std::vector<double> const& radialEdges,
                                    std::vector<double> const& shellSigmaEs,
                                    double minRadius,
                                    double tauThreshold)
{
    std::size_t const nBins = shellSigmaEs.size();
    if (nBins == 0 || radialEdges.size() != nBins + 1 || !(tauThreshold > 0.0))
        return minRadius;

    double tauOut = 0.0;
    for (std::size_t rev = 0; rev < nBins; ++rev) {
        std::size_t const b = nBins - 1 - rev;
        double const rIn = radialEdges[b];
        double const rOut = radialEdges[b + 1];
        double const dr = rOut - rIn;
        double const dTau = std::max(0.0, shellSigmaEs[b]) * dr;
        double const tauInner = tauOut + dTau;
        if (tauInner >= tauThreshold && dTau > 0.0) {
            double const fracFromOuter = std::clamp((tauThreshold - tauOut) / dTau, 0.0, 1.0);
            double const rCross = rOut - fracFromOuter * dr;
            double const rMaxClamp = 0.99 * radialEdges.back();
            return std::clamp(std::max(minRadius, rCross), minRadius, std::max(minRadius, rMaxClamp));
        }
        tauOut = tauInner;
    }
    return minRadius;
}

} // anonymous namespace

#ifdef RICH_MPI
MultiSnapshotLineDriver::FrameLosModel
MultiSnapshotLineDriver::buildFrameLosModel(SnapshotFrame const& frame, MPI_Comm comm) const
#else
MultiSnapshotLineDriver::FrameLosModel
MultiSnapshotLineDriver::buildFrameLosModel(SnapshotFrame const& frame) const
#endif
{
    FrameLosModel model;
    model.center = frame.center;
    model.photosphereRadius = std::max(0.0, frame.photosphereRadius);
    model.continuumPhotosphereRadius = model.photosphereRadius;

    std::vector<RayCellOccluder> localCells;
    localCells.reserve(frame.cells.size());
    double localMaxR = model.photosphereRadius;

    for (SnapshotCellState const& cell : frame.cells) {
        if (cell.isFleckPseudoEmission)
            continue;
        auto const props = multi_snapshot_line::ComputeCellRadiationProperties(cell);
        double const effR = (cell.volume > 0.0 && std::isfinite(cell.volume))
            ? std::cbrt(0.75 * cell.volume / line_provenance::kPi)
            : 0.0;
        double const rDist = abs(cell.position - frame.center) + effR;
        if (std::isfinite(rDist) && rDist > localMaxR)
            localMaxR = rDist;
        if ((props.sigmaThomson > 0.0 || props.alphaFreeFreeHa > 0.0) && effR > 0.0) {
            RayCellOccluder occ;
            occ.cellID = cell.cellID;
            occ.x = cell.position.x;
            occ.y = cell.position.y;
            occ.z = cell.position.z;
            occ.effRadius = effR;
            occ.sigmaThomson = props.sigmaThomson;
            occ.alphaFreeFreeHa = props.alphaFreeFreeHa;
            localCells.push_back(occ);
        }
    }

    std::uint64_t localCount = static_cast<std::uint64_t>(localCells.size());
    std::uint64_t globalCount = localCount;
    double globalMaxR = localMaxR;
#ifdef RICH_MPI
    MPI_Allreduce(&localCount, &globalCount, 1, MPI_UINT64_T, MPI_SUM, comm);
    MPI_Allreduce(&localMaxR, &globalMaxR, 1, MPI_DOUBLE, MPI_MAX, comm);
#endif
    model.maxRadius = globalMaxR;

    if (config_.use3DLOSCellIntegration && globalCount <= config_.max3DLOSCells) {
        model.use3DCells = true;
#ifdef RICH_MPI
        int mpiSize = 1;
        MPI_Comm_size(comm, &mpiSize);
        std::vector<int> recvCounts(static_cast<std::size_t>(mpiSize), 0);
        int const localInt = static_cast<int>(localCells.size());
        MPI_Allgather(&localInt, 1, MPI_INT, recvCounts.data(), 1, MPI_INT, comm);

        std::vector<int> displs(static_cast<std::size_t>(mpiSize), 0);
        int totalInt = 0;
        for (int r = 0; r < mpiSize; ++r) {
            displs[static_cast<std::size_t>(r)] = totalInt;
            totalInt += recvCounts[static_cast<std::size_t>(r)];
        }

        // Pack into flat doubles + uint64_t IDs for portable alignment-safe MPI_Allgatherv.
        constexpr std::size_t kPackStride = 6;
        std::vector<std::uint64_t> localIds(localCells.size(), 0);
        std::vector<double> localPack(localCells.size() * kPackStride, 0.0);
        for (std::size_t i = 0; i < localCells.size(); ++i) {
            localIds[i] = static_cast<std::uint64_t>(localCells[i].cellID);
            localPack[kPackStride * i + 0] = localCells[i].x;
            localPack[kPackStride * i + 1] = localCells[i].y;
            localPack[kPackStride * i + 2] = localCells[i].z;
            localPack[kPackStride * i + 3] = localCells[i].effRadius;
            localPack[kPackStride * i + 4] = localCells[i].sigmaThomson;
            localPack[kPackStride * i + 5] = localCells[i].alphaFreeFreeHa;
        }

        std::vector<std::uint64_t> globalIds(static_cast<std::size_t>(totalInt), 0);
        MPI_Allgatherv(localIds.empty() ? nullptr : localIds.data(), localInt, MPI_UINT64_T,
                       globalIds.empty() ? nullptr : globalIds.data(), recvCounts.data(),
                       displs.data(), MPI_UINT64_T, comm);

        std::vector<int> packCounts(static_cast<std::size_t>(mpiSize), 0);
        std::vector<int> packDispls(static_cast<std::size_t>(mpiSize), 0);
        for (int r = 0; r < mpiSize; ++r) {
            packCounts[static_cast<std::size_t>(r)] = recvCounts[static_cast<std::size_t>(r)] * static_cast<int>(kPackStride);
            packDispls[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r)] * static_cast<int>(kPackStride);
        }
        std::vector<double> globalPack(static_cast<std::size_t>(totalInt) * kPackStride, 0.0);
        MPI_Allgatherv(localPack.empty() ? nullptr : localPack.data(), localInt * static_cast<int>(kPackStride), MPI_DOUBLE,
                       globalPack.empty() ? nullptr : globalPack.data(), packCounts.data(),
                       packDispls.data(), MPI_DOUBLE, comm);

        model.cells3D.resize(static_cast<std::size_t>(totalInt));
        for (std::size_t i = 0; i < model.cells3D.size(); ++i) {
            model.cells3D[i].cellID = static_cast<std::size_t>(globalIds[i]);
            model.cells3D[i].x = globalPack[kPackStride * i + 0];
            model.cells3D[i].y = globalPack[kPackStride * i + 1];
            model.cells3D[i].z = globalPack[kPackStride * i + 2];
            model.cells3D[i].effRadius = globalPack[kPackStride * i + 3];
            model.cells3D[i].sigmaThomson = globalPack[kPackStride * i + 4];
            model.cells3D[i].alphaFreeFreeHa = globalPack[kPackStride * i + 5];
        }
#else
        model.cells3D = std::move(localCells);
#endif
        // Canonical sort by cellID guarantees identical floating-point summation order across ranks.
        std::sort(model.cells3D.begin(), model.cells3D.end(),
                  [](RayCellOccluder const& a, RayCellOccluder const& b) {
                      return a.cellID < b.cellID;
                  });
        if (config_.useDynamicPhotosphere && globalMaxR > 0.0 && !model.cells3D.empty()) {
            std::size_t const nBins = config_.losRadialBins;
            double const rMax = std::max(globalMaxR, 1.0);
            std::vector<double> rEdges(nBins + 1, 0.0);
            for (std::size_t b = 0; b <= nBins; ++b)
                rEdges[b] = rMax * static_cast<double>(b) / static_cast<double>(nBins);
            std::vector<double> sigVol(nBins, 0.0);
            std::vector<double> volSum(nBins, 0.0);
            for (RayCellOccluder const& occ : model.cells3D) {
                double const dx = occ.x - model.center.x;
                double const dy = occ.y - model.center.y;
                double const dz = occ.z - model.center.z;
                double const r = std::sqrt(dx * dx + dy * dy + dz * dz);
                double const vCell = (4.0 / 3.0) * line_provenance::kPi *
                    occ.effRadius * occ.effRadius * occ.effRadius;
                std::size_t bin = static_cast<std::size_t>(
                    std::floor((r / rMax) * static_cast<double>(nBins)));
                bin = std::min(bin, nBins - 1);
                sigVol[bin] += occ.sigmaThomson * vCell;
                volSum[bin] += vCell;
            }
            std::vector<double> effSigma(nBins, 0.0);
            for (std::size_t b = 0; b < nBins; ++b) {
                double const rIn = rEdges[b];
                double const rOut = rEdges[b + 1];
                double const shellVol = (4.0 / 3.0) * line_provenance::kPi *
                    (rOut * rOut * rOut - rIn * rIn * rIn);
                double const denom = std::max(volSum[b], shellVol);
                if (denom > 0.0)
                    effSigma[b] = sigVol[b] / denom;
            }
            model.continuumPhotosphereRadius = FindDynamicPhotosphereRadius(
                rEdges, effSigma, model.photosphereRadius, config_.dynamicPhotosphereTauEs);
        }
        return model;
    }

    // Fallback: MPI-invariant concentric radial shell opacity profile.
    model.use3DCells = false;
    std::size_t const nBins = config_.losRadialBins;
    double const rMax = std::max(globalMaxR, 1.0);
    model.radialEdges.resize(nBins + 1, 0.0);
    for (std::size_t b = 0; b <= nBins; ++b)
        model.radialEdges[b] = rMax * static_cast<double>(b) / static_cast<double>(nBins);

    std::vector<double> sigVol(nBins, 0.0);
    std::vector<double> affVol(nBins, 0.0);
    std::vector<double> volSum(nBins, 0.0);
    for (SnapshotCellState const& cell : frame.cells) {
        if (cell.isFleckPseudoEmission || !(cell.volume > 0.0))
            continue;
        auto const props = multi_snapshot_line::ComputeCellRadiationProperties(cell);
        double const r = abs(cell.position - frame.center);
        std::size_t bin = static_cast<std::size_t>(
            std::floor((r / rMax) * static_cast<double>(nBins)));
        bin = std::min(bin, nBins - 1);
        sigVol[bin] += props.sigmaThomson * cell.volume;
        affVol[bin] += props.alphaFreeFreeHa * cell.volume;
        volSum[bin] += cell.volume;
    }
#ifdef RICH_MPI
    std::vector<double> sigVolGlobal(nBins, 0.0);
    std::vector<double> affVolGlobal(nBins, 0.0);
    std::vector<double> volSumGlobal(nBins, 0.0);
    MPI_Allreduce(sigVol.data(), sigVolGlobal.data(), static_cast<int>(nBins), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(affVol.data(), affVolGlobal.data(), static_cast<int>(nBins), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(volSum.data(), volSumGlobal.data(), static_cast<int>(nBins), MPI_DOUBLE, MPI_SUM, comm);
    sigVol.swap(sigVolGlobal);
    affVol.swap(affVolGlobal);
    volSum.swap(volSumGlobal);
#endif
    model.radialSigmaThomson.assign(nBins, 0.0);
    model.radialAlphaFreeFreeHa.assign(nBins, 0.0);
    std::vector<double> shellEffSigmaEs(nBins, 0.0);
    for (std::size_t b = 0; b < nBins; ++b) {
        if (volSum[b] > 0.0) {
            model.radialSigmaThomson[b] = sigVol[b] / volSum[b];
            model.radialAlphaFreeFreeHa[b] = affVol[b] / volSum[b];
        }
        double const rIn = model.radialEdges[b];
        double const rOut = model.radialEdges[b + 1];
        double const shellVol = (4.0 / 3.0) * line_provenance::kPi *
            (rOut * rOut * rOut - rIn * rIn * rIn);
        double const denom = std::max(volSum[b], shellVol);
        if (denom > 0.0)
            shellEffSigmaEs[b] = sigVol[b] / denom;
    }
    if (config_.useDynamicPhotosphere) {
        model.continuumPhotosphereRadius = FindDynamicPhotosphereRadius(
            model.radialEdges, shellEffSigmaEs, model.photosphereRadius, config_.dynamicPhotosphereTauEs);
    }
    return model;
}

void MultiSnapshotLineDriver::accumulateFrame(SnapshotFrame const& frame,
                                              double frameDt,
                                              FrameLosModel const& losModel,
                                              bool isRootRank)
{
    using namespace line_provenance;
    std::size_t const nSub = config_.timeSubSamplesPerFrame;
    double const subDt = frameDt / static_cast<double>(nSub);
    double const eHa = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, config_.lightSpeed);
    double const eHeII6560 = WavelengthAngstromToEnergyErg(kHeII6560VacAngstrom, config_.lightSpeed);
    double const eHeII4686 = WavelengthAngstromToEnergyErg(kHeII4686VacAngstrom, config_.lightSpeed);
    std::size_t const nObs = haTally_.numObservers();

    // Direct unpolarized central continuum emitted from frame.center (added once on root rank for MPI parity).
    // RC-1F: launch direct continuum rays from dynamic moving photosphere r_phot(t).
    if (isRootRank && config_.includeCentralDirectContinuum &&
        frame.centralContinuumLuminosity > 0.0 && std::isfinite(frame.centralContinuumLuminosity)) {
        LinePacketProvenance const contProv = LinePacketProvenance::CreatePhysical(
            LineSpecies::Continuum, EmissionTag::PhysicalContinuum,
            std::numeric_limits<std::size_t>::max(),
            {0.0, 0.0, 0.0, 1.0, 0.0, 0.0});
        for (std::size_t o = 0; o < nObs; ++o) {
            Vector3D const& nhat = config_.observerDirections[o];
            // Start ray just outside moving continuum photosphere along nhat so it is not self-occulted.
            Vector3D const launchPos = frame.center + nhat * (losModel.continuumPhotosphereRadius * (1.0 + 1.0e-9));
            double const tauDirect = losModel.computeContinuumOpticalDepth(launchPos, nhat, config_.losMaxOpticalDepth);
            if (!std::isfinite(tauDirect))
                continue;
            for (std::size_t s = 0; s < nSub; ++s) {
                double const tEmit = frame.time + frameDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nSub) - 0.5);
                PeelOffEvent ev;
                ev.position = frame.center;
                ev.gasVelocity = Vector3D(0.0, 0.0, 0.0);
                ev.emissionTime = tEmit;
                ev.comovingEnergyErg = eHa;
                ev.emittedWeight = frame.centralContinuumLuminosity * subDt;
                ev.phaseWeight = 1.0;
                ev.provenance = contProv;
                haTally_.recordPeelOff(ev, o, tauDirect);
            }
        }
    }

    // Per-cell physical line creation + Thomson-scattered continuum peel-off across all observers.
    for (SnapshotCellState const& cell : frame.cells) {
        if (!(cell.volume > 0.0) || !std::isfinite(cell.volume))
            continue;

        // Strictly reject any Fleck pseudo-emission tagged cell through LineProvenanceObserverTally.
        if (cell.isFleckPseudoEmission) {
            LinePacketProvenance const fleckProv = LinePacketProvenance::CreateFleckPseudoEmission(
                LineSpecies::HAlpha, cell.cellID, cell.fateFractions, EmissionTag::FleckPseudoEmission);
            PeelOffEvent fleckEv;
            fleckEv.position = cell.position;
            fleckEv.gasVelocity = cell.velocity;
            fleckEv.emissionTime = frame.time;
            fleckEv.comovingEnergyErg = eHa;
            fleckEv.emittedWeight = 1.0;
            fleckEv.phaseWeight = 1.0;
            fleckEv.provenance = fleckProv;
            for (std::size_t o = 0; o < nObs; ++o)
                haTally_.recordPeelOff(fleckEv, o, 0.0);
            continue;
        }

        auto const props = multi_snapshot_line::ComputeCellRadiationProperties(cell);
        double const lHa = props.emissivityHa * cell.volume * config_.haEscapeProbability;
        double const lHeII6560 = props.emissivityHeII6560 * cell.volume;
        double const lHeII4686 = props.emissivityHeII4686 * cell.volume;
        double const lContVol = props.emissivityContinuum * cell.volume;

        Vector3D const relCenter = cell.position - frame.center;
        double const rCell = abs(relCenter);
        double lContScat = 0.0;
        if (config_.includeThomsonContinuumScattering &&
            frame.centralContinuumLuminosity > 0.0 &&
            props.sigmaThomson > 0.0 &&
            rCell > std::max(losModel.continuumPhotosphereRadius, 1.0)) {
            double const tauIn = losModel.computeRadialInwardOpticalDepthFrom(
                cell.position, losModel.continuumPhotosphereRadius, config_.losMaxOpticalDepth);
            if (std::isfinite(tauIn)) {
                double const geomFactor = (props.sigmaThomson * cell.volume) / (4.0 * kPi * rCell * rCell);
                lContScat = frame.centralContinuumLuminosity * geomFactor * std::exp(-tauIn);
            }
        }

        if (!(lHa > 0.0) && !(lHeII6560 > 0.0) && !(lHeII4686 > 0.0) && !(lContVol > 0.0) && !(lContScat > 0.0))
            continue;

        double const resFrac = std::clamp(
            std::isfinite(cell.resonantScatterFraction) ? cell.resonantScatterFraction : 0.0, 0.0, 1.0);

        // RC-1B geometric non-occultation escape factor for isotropically electron-scattered
        // (pure-scattering omega = 1) line photons emitted outside an opaque central photosphere R_phot:
        //   f_occ = 0.5 * (1 - sqrt(max(0, 1 - (R_phot / r)^2))),   f_esc_geom = 1 - f_occ.
        double esGeomEscape = 1.0;
        if (losModel.photosphereRadius > 0.0) {
            if (rCell > losModel.photosphereRadius) {
                double const ratio = losModel.photosphereRadius / rCell;
                double const occFrac = 0.5 * (1.0 - std::sqrt(std::max(0.0, 1.0 - ratio * ratio)));
                esGeomEscape = std::clamp(1.0 - occFrac, 0.0, 1.0);
            } else {
                esGeomEscape = 0.0;
            }
        }

        for (std::size_t o = 0; o < nObs; ++o) {
            Vector3D const& nhat = config_.observerDirections[o];
            LosOpticalDepths const losDepths = losModel.computeOpticalDepths(
                cell.position, nhat, config_.losMaxOpticalDepth);
            if (!std::isfinite(losDepths.tauEs))
                continue;

            double const tauLos = std::min(losDepths.tauEs, config_.losMaxOpticalDepth);
            double const tauFf = config_.includeFreeFreeThermalization
                ? std::max(0.0, losDepths.tauFf)
                : 0.0;

            // RC-1B channel fraction partition preserving exact creation-parcel fate weights and
            // pure-scattering photon conservation (direct + res + es_wing + photosphere_occult == intrinsic
            // in the tau_ff -> 0 limit):
            //   - Unscattered core (direct + resonant) attenuated by exp(-(tau_es + tau_ff)) EXACTLY ONCE.
            //   - ES-wing photons (1 - exp(-tau_es)) weighted by geometric non-occultation escape
            //     esGeomEscape and Rybicki-Lightman free-free thermalization survival exp(-tau_*),
            //     where tau_* = sqrt(3 * tau_ff * (tau_ff + tau_es)) (never a second exp(-tau_es)!).
            double const expNegTauCore = std::exp(-(tauLos + std::min(tauFf, config_.losMaxOpticalDepth)));
            double const tauStar = (tauFf > 0.0)
                ? std::sqrt(3.0 * tauFf * (tauFf + losDepths.tauEs))
                : 0.0;
            double const esThermalSurv = (tauStar > 0.0)
                ? std::exp(-std::min(tauStar, 700.0))
                : 1.0;

            bool const explicitEsOverride =
                (cell.electronScatterFraction >= 0.0 && std::isfinite(cell.electronScatterFraction));
            double const esFrac = explicitEsOverride
                ? std::clamp(cell.electronScatterFraction, 0.0, 1.0)
                : std::clamp(-std::expm1(-tauLos), 0.0, 1.0);
            double const unscatteredCoreFrac = explicitEsOverride
                ? (std::max(0.0, 1.0 - esFrac) * expNegTauCore)
                : expNegTauCore;
            double const resShare = unscatteredCoreFrac * resFrac;
            double const directShare = std::max(0.0, unscatteredCoreFrac - resShare);
            double const esWingShare = esFrac * esThermalSurv * esGeomEscape;

            auto peelLineSpecies = [&](LineProvenanceObserverTally& targetTally,
                                       LineSpecies species,
                                       double restEnergyErg,
                                       double luminosity) {
                if (!(luminosity > 0.0))
                    return;
                LinePacketProvenance const baseProv = LinePacketProvenance::CreatePhysical(
                    species, EmissionTag::PhysicalRecombination, cell.cellID, cell.fateFractions);

                for (std::size_t s = 0; s < nSub; ++s) {
                    double const tEmit = frame.time + frameDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nSub) - 0.5);
                    double const eSub = luminosity * subDt;

                    PeelOffEvent ev;
                    ev.position = cell.position;
                    ev.gasVelocity = cell.velocity;
                    ev.emissionTime = tEmit;
                    ev.comovingEnergyErg = restEnergyErg;
                    ev.phaseWeight = 1.0;

                    // All line-channel shares already incorporate exact single-pass attenuation / escape;
                    // pass tauLOS = 0.0 to recordPeelOff so exp(-tauLos) is NEVER applied twice.
                    if (directShare > 0.0) {
                        ev.emittedWeight = eSub * directShare;
                        ev.provenance = baseProv;
                        targetTally.recordPeelOff(ev, o, 0.0);
                    }
                    if (resShare > 0.0) {
                        LinePacketProvenance resProv = baseProv;
                        resProv.recordResonantScattering();
                        ev.emittedWeight = eSub * resShare;
                        ev.provenance = resProv;
                        targetTally.recordPeelOff(ev, o, 0.0);
                    }
                    if (esWingShare > 0.0) {
                        LinePacketProvenance esProv = baseProv;
                        esProv.recordElectronScattering();
                        ev.emittedWeight = eSub * esWingShare;
                        ev.provenance = esProv;
                        targetTally.recordPeelOff(ev, o, 0.0);
                    }
                }
            };

            peelLineSpecies(haTally_, LineSpecies::HAlpha, eHa, lHa);
            peelLineSpecies(haTally_, LineSpecies::HeII6560, eHeII6560, lHeII6560);
            peelLineSpecies(heII4686Tally_, LineSpecies::OtherLine, eHeII4686, lHeII4686);

            // Unpolarized thermal continuum volume emission (if specified).
            if (lContVol > 0.0) {
                LinePacketProvenance const contProv = LinePacketProvenance::CreatePhysical(
                    LineSpecies::Continuum, EmissionTag::PhysicalContinuum, cell.cellID, cell.fateFractions);
                for (std::size_t s = 0; s < nSub; ++s) {
                    double const tEmit = frame.time + frameDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nSub) - 0.5);
                    PeelOffEvent ev;
                    ev.position = cell.position;
                    ev.gasVelocity = cell.velocity;
                    ev.emissionTime = tEmit;
                    ev.comovingEnergyErg = eHa;
                    ev.emittedWeight = lContVol * subDt;
                    ev.phaseWeight = 1.0;
                    ev.provenance = contProv;
                    haTally_.recordPeelOff(ev, o, tauLos);
                }
            }

            // Thomson single-scattered central continuum carrying exact Chandrasekhar linear Stokes (Q, U).
            // RC-1F: cells behind the moving continuum photosphere r_phot(t) are geometrically occulted.
            if (lContScat > 0.0 &&
                !losModel.isOccludedBySphere(cell.position, nhat, losModel.continuumPhotosphereRadius)) {
                Vector3D const kIn = relCenter * (1.0 / rCell);
                double phaseW = 1.0;
                double outQ = 0.0;
                double outU = 0.0;
                Vector3D outBasis(0.0, 0.0, 0.0);
                ThomsonPhaseWeightAndStokes(
                    kIn, nhat, 0.0, 0.0, Vector3D(0.0, 0.0, 0.0), false,
                    phaseW, outQ, outU, outBasis);

                LinePacketProvenance contScatProv = LinePacketProvenance::CreatePhysical(
                    LineSpecies::Continuum, EmissionTag::PhysicalContinuum, cell.cellID, cell.fateFractions);
                contScatProv.recordElectronScattering();

                // Account for central-source-to-scatterer light-travel delay r_cell / c.
                double const centralDelay = rCell / config_.lightSpeed;
                for (std::size_t s = 0; s < nSub; ++s) {
                    double const tEmit = frame.time + centralDelay +
                        frameDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nSub) - 0.5);
                    PeelOffEvent ev;
                    ev.position = cell.position;
                    ev.gasVelocity = cell.velocity;
                    ev.emissionTime = tEmit;
                    ev.comovingEnergyErg = eHa;
                    ev.emittedWeight = lContScat * subDt;
                    ev.phaseWeight = phaseW;
                    ev.stokesQ = outQ;
                    ev.stokesU = outU;
                    ev.polBasis = outBasis;
                    ev.polarizationInitialized = true;
                    ev.provenance = contScatProv;
                    haTally_.recordPeelOff(ev, o, tauLos);
                }
            }
        }
    }
}

#ifdef RICH_MPI
void MultiSnapshotLineDriver::processSnapshots(std::vector<SnapshotFrame> const& frames,
                                               MPI_Comm comm,
                                               bool reduceAcrossRanks)
#else
void MultiSnapshotLineDriver::processSnapshots(std::vector<SnapshotFrame> const& frames,
                                               bool reduceAcrossRanks)
#endif
{
    if (frames.empty())
        return;

    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(comm, &rank);
#else
    (void)reduceAcrossRanks;
#endif
    bool const isRootRank = (rank == 0);

    auto sumContinuumByObserver = [&]() -> std::vector<double> {
        std::size_t const nObs = haTally_.numObservers();
        std::size_t const nT = haTally_.numTimeBins();
        std::size_t const nV = haTally_.numVelocityBins();
        std::vector<double> totals(nObs, 0.0);
        for (std::size_t o = 0; o < nObs; ++o) {
            double s = 0.0;
            for (std::size_t t = 0; t < nT; ++t) {
                for (std::size_t v = 0; v < nV; ++v) {
                    for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
                        s += haTally_.fateChannelValue(
                            o, t, v, line_provenance::ProvenanceChannel::ContinuumTransmitted,
                            static_cast<line_provenance::FateClass>(k));
                    }
                }
            }
            totals[o] = s;
        }
        return totals;
    };

    std::vector<double> const durations = resolveFrameDurations(frames);
    for (std::size_t f = 0; f < frames.size(); ++f) {
#ifdef RICH_MPI
        FrameLosModel const losModel = buildFrameLosModel(frames[f], comm);
#else
        FrameLosModel const losModel = buildFrameLosModel(frames[f]);
#endif
        framePhotosphereRadiiCm_.push_back(losModel.continuumPhotosphereRadius);
        bool const conserveCentralContinuum =
            config_.includeCentralDirectContinuum &&
            frames[f].centralContinuumLuminosity > 0.0 &&
            std::isfinite(frames[f].centralContinuumLuminosity);

        std::vector<double> contBefore;
        if (conserveCentralContinuum)
            contBefore = sumContinuumByObserver();

        accumulateFrame(frames[f], durations[f], losModel, isRootRank);

        // RC-1E: Pure-scattering (omega = 1) central-continuum energy conservation.
        // Direct central continuum deposits I_dir = (L_cont / 4pi) * exp(-tau_dir) and
        // single-scattered Thomson peel-off deposits (Delta I_1, Q_1, U_1). Return the
        // unpolarized multiply-scattered central continuum share:
        //   I_multi = max(0, (L_cont / 4pi) * (1 - exp(-tau_dir)) - Delta I_1)
        //           = max(0, (L_cont / 4pi) - (I_dir + Delta I_1))
        // into unpolarized ContinuumTransmitted (Q = U = 0), preserving exact Brown-McLean
        // optically thin polarization while preventing continuum_I collapse & p_cont spikes
        // at high breakout optical depths (tau_es = 10-40) with zero impact on line channels.
        if (conserveCentralContinuum) {
            std::size_t const nObs = haTally_.numObservers();
            if (maxDirectContinuumArrivalSec_.size() != nObs) {
                maxDirectContinuumArrivalSec_.assign(
                    nObs, -std::numeric_limits<double>::infinity());
            }
            double const frameDtAll = durations[f];
            double spanDtAll = frameDtAll;
            if (frames.size() > 1) {
                if (f == 0)
                    spanDtAll = std::max(frameDtAll, frames[1].time - frames[0].time);
                else if (f + 1 == frames.size())
                    spanDtAll = std::max(frameDtAll, frames[f].time - frames[f - 1].time);
                else
                    spanDtAll = std::max(frameDtAll, 0.5 * (frames[f + 1].time - frames[f - 1].time));
            }
            double const tEmitEnd = frames[f].time + 0.5 * spanDtAll;
            for (std::size_t o = 0; o < nObs; ++o) {
                double const tArrEnd = haTally_.computeArrivalTime(
                    tEmitEnd, frames[f].center, config_.observerDirections[o]);
                if (tArrEnd > maxDirectContinuumArrivalSec_[o])
                    maxDirectContinuumArrivalSec_[o] = tArrEnd;
            }
            std::vector<double> const contAfter = sumContinuumByObserver();
            std::vector<double> localContAdded(nObs, 0.0);
            for (std::size_t o = 0; o < nObs; ++o)
                localContAdded[o] = std::max(0.0, contAfter[o] - contBefore[o]);

            std::vector<double> globalContAdded = localContAdded;
#ifdef RICH_MPI
            MPI_Allreduce(localContAdded.data(), globalContAdded.data(),
                          static_cast<int>(nObs), MPI_DOUBLE, MPI_SUM, comm);
#endif
            if (isRootRank) {
                using namespace line_provenance;
                double const frameDt = durations[f];
                // Spread unpolarized multiply-scattered continuum across the full inter-snapshot
                // cadence span (preserving total frame energy multiScatEnergy identically!) so
                // fine observer time bins narrower than snapshot spacing never fall into empty
                // gaps between short hydro CFL dt pulses while single-scattered echoes fill them.
                double cadenceSpanDt = frameDt;
                if (frames.size() > 1) {
                    if (f == 0)
                        cadenceSpanDt = std::max(frameDt, frames[1].time - frames[0].time);
                    else if (f + 1 == frames.size())
                        cadenceSpanDt = std::max(frameDt, frames[f].time - frames[f - 1].time);
                    else
                        cadenceSpanDt = std::max(frameDt, 0.5 * (frames[f + 1].time - frames[f - 1].time));
                }
                std::size_t const nSub = config_.timeSubSamplesPerFrame;
                std::size_t const nMultiSub = (frames.size() > 1) ? std::max<std::size_t>(nSub, 16) : nSub;
                double const eHa = WavelengthAngstromToEnergyErg(kHAlphaVacAngstrom, config_.lightSpeed);
                LinePacketProvenance contMultiProv = LinePacketProvenance::CreatePhysical(
                    LineSpecies::Continuum, EmissionTag::PhysicalContinuum,
                    std::numeric_limits<std::size_t>::max(),
                    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0});
                contMultiProv.recordElectronScattering();

                for (std::size_t o = 0; o < nObs; ++o) {
                    Vector3D const& nhat = config_.observerDirections[o];
                    std::size_t nDirInRange = 0;
                    for (std::size_t s = 0; s < nSub; ++s) {
                        double const tEmit = frames[f].time +
                            frameDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nSub) - 0.5);
                        double const tObs = haTally_.computeArrivalTime(tEmit, frames[f].center, nhat);
                        std::size_t binTmp = 0;
                        if (haTally_.findTimeBin(tObs, binTmp))
                            ++nDirInRange;
                    }
                    if (nDirInRange == 0)
                        continue;

                    double const inRangeFrac = static_cast<double>(nDirInRange) / static_cast<double>(nSub);
                    double const targetContEnergy =
                        (frames[f].centralContinuumLuminosity / (4.0 * kPi)) * frameDt * inRangeFrac;
                    double const multiScatEnergy = std::max(0.0, targetContEnergy - globalContAdded[o]);
                    if (!(multiScatEnergy > 0.0))
                        continue;

                    std::size_t nMultiInRange = 0;
                    for (std::size_t s = 0; s < nMultiSub; ++s) {
                        double const tEmit = frames[f].time +
                            cadenceSpanDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nMultiSub) - 0.5);
                        double const tObs = haTally_.computeArrivalTime(tEmit, frames[f].center, nhat);
                        std::size_t binTmp = 0;
                        if (haTally_.findTimeBin(tObs, binTmp))
                            ++nMultiInRange;
                    }
                    if (nMultiInRange == 0)
                        continue;

                    double const perSubWeight = (4.0 * kPi * multiScatEnergy) / static_cast<double>(nMultiInRange);
                    for (std::size_t s = 0; s < nMultiSub; ++s) {
                        double const tEmit = frames[f].time +
                            cadenceSpanDt * ((static_cast<double>(s) + 0.5) / static_cast<double>(nMultiSub) - 0.5);
                        double const tObs = haTally_.computeArrivalTime(tEmit, frames[f].center, nhat);
                        std::size_t binTmp = 0;
                        if (!haTally_.findTimeBin(tObs, binTmp))
                            continue;
                        PeelOffEvent ev;
                        ev.position = frames[f].center;
                        ev.gasVelocity = Vector3D(0.0, 0.0, 0.0);
                        ev.emissionTime = tEmit;
                        ev.comovingEnergyErg = eHa;
                        ev.emittedWeight = perSubWeight;
                        ev.phaseWeight = 1.0;
                        ev.provenance = contMultiProv;
                        haTally_.recordPeelOff(ev, o, 0.0);
                    }
                }
            }
        }
        ++processedFrames_;
    }

#ifdef RICH_MPI
    if (reduceAcrossRanks) {
        haTally_.mpiAllReduce(comm);
        heII4686Tally_.mpiAllReduce(comm);
    }
#endif
}

std::vector<MultiSnapshotLineDriver::EpochProvenanceSummary>
MultiSnapshotLineDriver::summarizeEpochs() const
{
    using namespace line_provenance;
    std::vector<EpochProvenanceSummary> summaries;
    std::size_t const nObs = haTally_.numObservers();
    std::size_t const nT = haTally_.numTimeBins();
    std::size_t const nVHa = haTally_.numVelocityBins();
    summaries.reserve(nObs * nT);

    auto const& tEdges = haTally_.timeEdges();
    auto const& vEdgesHa = haTally_.velocityEdgesKmS();
    auto const& vEdgesHe = heII4686Tally_.velocityEdgesKmS();

    for (std::size_t o = 0; o < nObs; ++o) {
        std::size_t const obsStart = summaries.size();
        double maxObsContI = 0.0;
        for (std::size_t t = 0; t < nT; ++t) {
            EpochProvenanceSummary s;
            s.observerIndex = o;
            s.timeBinIndex = t;
            s.tStartSec = tEdges[t];
            s.tEndSec = tEdges[t + 1];

            // Compute H-alpha core centroid (H-alpha channels only).
            std::vector<double> haProf(nVHa, 0.0);
            for (auto const ch : {ProvenanceChannel::HaUnscattered,
                                  ProvenanceChannel::HaResScattered,
                                  ProvenanceChannel::HaEsScattered}) {
                auto const p = haTally_.computeChannelVelocityProfile(o, ch, t, t + 1);
                for (std::size_t v = 0; v < nVHa; ++v)
                    haProf[v] += p[v];
            }
            s.haCentroidKmS = ComputeLineCentroidKmS(vEdgesHa, haProf);

            auto const heProf = heII4686Tally_.computeChannelVelocityProfile(
                o, ProvenanceChannel::OtherLines, t, t + 1);
            s.heII4686CentroidKmS = ComputeLineCentroidKmS(vEdgesHe, heProf);

            // Continuum (I, Q, U) and total (I, Q, U) across full velocity grid for this epoch.
            for (std::size_t v = 0; v < nVHa; ++v) {
                s.totalI += haTally_.totalValue(o, t, v);
                s.totalQ += haTally_.stokesQValue(o, t, v);
                s.totalU += haTally_.stokesUValue(o, t, v);
                s.continuumQ += haTally_.channelStokesQValue(o, t, v, ProvenanceChannel::ContinuumTransmitted);
                s.continuumU += haTally_.channelStokesUValue(o, t, v, ProvenanceChannel::ContinuumTransmitted);
                for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
                    s.continuumI += haTally_.fateChannelValue(
                        o, t, v, ProvenanceChannel::ContinuumTransmitted, static_cast<FateClass>(k));
                }
            }
            if (s.continuumI > maxObsContI)
                maxObsContI = s.continuumI;

            // Windowed [R_low, R_high] and [R_blend,low, R_blend,high] over [coreWindowVMinKmS, coreWindowVMaxKmS].
            s.bounds = haTally_.computeBounds(
                o, s.tStartSec, s.tEndSec, config_.coreWindowVMinKmS, config_.coreWindowVMaxKmS);
            summaries.push_back(s);
        }

        // RC-1F post-simulation echo-tail guard: suppress spurious echo-tail polarization in bins
        // starting strictly after the final active central-continuum arrival (where simulation ended
        // and only undiluted back-hemisphere echoes remain) or where continuumI <= 1e-10 * maxObsContI.
        double const contFloor = 1.0e-10 * maxObsContI;
        bool const hasMaxArr = (o < maxDirectContinuumArrivalSec_.size() &&
                                std::isfinite(maxDirectContinuumArrivalSec_[o]));
        for (std::size_t idx = obsStart; idx < summaries.size(); ++idx) {
            EpochProvenanceSummary& s = summaries[idx];
            bool const pastSimEnd = (hasMaxArr && s.tStartSec >= maxDirectContinuumArrivalSec_[o]);
            if (maxObsContI > 0.0) {
                if (!pastSimEnd && s.continuumI > contFloor) {
                    s.qFrac = s.continuumQ / s.continuumI;
                    s.uFrac = s.continuumU / s.continuumI;
                } else {
                    s.qFrac = 0.0;
                    s.uFrac = 0.0;
                }
            } else if (s.totalI > 0.0) {
                s.qFrac = s.totalQ / s.totalI;
                s.uFrac = s.totalU / s.totalI;
            }
        }
    }
    return summaries;
}

std::string MultiSnapshotLineDriver::buildProvenanceJson() const
{
    using namespace line_provenance;
    std::ostringstream os;
    std::size_t const nObs = haTally_.numObservers();
    std::size_t const nT = haTally_.numTimeBins();
    std::size_t const nV = haTally_.numVelocityBins();
    auto const& tEdges = haTally_.timeEdges();
    auto const& vEdges = haTally_.velocityEdgesKmS();

    std::vector<double> tEdgesH(tEdges.size(), 0.0);
    for (std::size_t i = 0; i < tEdges.size(); ++i)
        tEdgesH[i] = tEdges[i] / 3600.0;
    std::vector<double> vMid(nV, 0.0);
    for (std::size_t v = 0; v < nV; ++v)
        vMid[v] = 0.5 * (vEdges[v] + vEdges[v + 1]);

    // Top-level observer-0 time-integrated view makes this JSON directly consumable by
    // inference/forward_model.py::load_storm_line_provenance_json() in addition to full multi-epoch data.
    std::vector<double> haTotalObs0(nV, 0.0);
    for (auto const ch : {ProvenanceChannel::HaUnscattered,
                          ProvenanceChannel::HaResScattered,
                          ProvenanceChannel::HaEsScattered}) {
        auto const p = haTally_.computeChannelVelocityProfile(0, ch, 0, nT);
        for (std::size_t v = 0; v < nV; ++v)
            haTotalObs0[v] += p[v];
    }

    os << "{\n";
    os << "  \"schema_version\": \"1.0-STORM-MULTISNAP\",\n";
    os << "  \"processed_frames\": " << processedFrames_ << ",\n";
    os << "  \"ha_escape_prob\": ";
    WriteJsonDouble(os, config_.haEscapeProbability);
    os << ",\n";
    if (std::isfinite(config_.breakoutTimeSec) && config_.breakoutTimeSec >= 0.0) {
        os << "  \"t_breakout_s\": ";
        WriteJsonDouble(os, config_.breakoutTimeSec);
        os << ",\n";
        os << "  \"t_breakout_h\": ";
        WriteJsonDouble(os, config_.breakoutTimeSec / 3600.0);
        os << ",\n";
    } else {
        os << "  \"t_breakout_s\": null,\n";
        os << "  \"t_breakout_h\": null,\n";
    }
    os << "  \"dynamic_photosphere\": " << (config_.useDynamicPhotosphere ? "true" : "false") << ",\n";
    os << "  \"frame_r_phot_cm\": ";
    WriteJsonDoubleArray(os, framePhotosphereRadiiCm_);
    os << ",\n";
    os << "  \"fleck_pseudo_emission_excluded\": true,\n";
    os << "  \"fleck_provenance_contribution\": 0.0,\n";
    os << "  \"excluded_fleck_count\": " << haTally_.excludedFleckCount() << ",\n";
    os << "  \"max_fate_channel_sum_residual\": ";
    WriteJsonDouble(os, haTally_.maxFateChannelSumResidual());
    os << ",\n";

    os << "  \"fate_classes\": [";
    for (std::size_t k = 0; k < kFateClasses; ++k) {
        if (k > 0)
            os << ", ";
        os << "\"" << FateClassName(static_cast<FateClass>(k)) << "\"";
    }
    os << "],\n";

    os << "  \"observer_directions\": [";
    for (std::size_t o = 0; o < nObs; ++o) {
        if (o > 0)
            os << ", ";
        Vector3D const& d = config_.observerDirections[o];
        os << "[";
        WriteJsonDouble(os, d.x);
        os << ", ";
        WriteJsonDouble(os, d.y);
        os << ", ";
        WriteJsonDouble(os, d.z);
        os << "]";
    }
    os << "],\n";

    os << "  \"time_edges_s\": ";
    WriteJsonDoubleArray(os, tEdges);
    os << ",\n";
    os << "  \"time_edges_h\": ";
    WriteJsonDoubleArray(os, tEdgesH);
    os << ",\n";
    os << "  \"velocity_edges_kms\": ";
    WriteJsonDoubleArray(os, vEdges);
    os << ",\n";
    os << "  \"v_grid_kms\": ";
    WriteJsonDoubleArray(os, vMid);
    os << ",\n";

    os << "  \"observer_id\": 0,\n";
    os << "  \"t_obs_window_h\": [";
    WriteJsonDouble(os, tEdgesH.front());
    os << ", ";
    WriteJsonDouble(os, tEdgesH.back());
    os << "],\n";
    os << "  \"L_ha_total\": ";
    WriteJsonDoubleArray(os, haTotalObs0);
    os << ",\n";

    os << "  \"channels_by_fate\": {\n";
    os << "    \"ha_unscattered\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::HaUnscattered});
    os << ",\n";
    os << "    \"ha_res_scattered\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::HaResScattered});
    os << ",\n";
    os << "    \"ha_es_scattered\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::HaEsScattered});
    os << ",\n";
    os << "    \"heii6560_all\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::HeII6560Unscattered,
                                                 ProvenanceChannel::HeII6560ResScattered,
                                                 ProvenanceChannel::HeII6560EsScattered});
    os << ",\n";
    os << "    \"continuum_transmitted\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::ContinuumTransmitted});
    os << ",\n";
    os << "    \"other_lines\": ";
    WriteJsonFateMatrix(os, haTally_, 0, 0, nT, {ProvenanceChannel::OtherLines});
    os << "\n  },\n";

    auto const& heVEdges = heII4686Tally_.velocityEdgesKmS();
    std::vector<double> heVMid(heII4686Tally_.numVelocityBins(), 0.0);
    for (std::size_t v = 0; v < heVMid.size(); ++v)
        heVMid[v] = 0.5 * (heVEdges[v] + heVEdges[v + 1]);
    os << "  \"heii4686_v_grid_kms\": ";
    WriteJsonDoubleArray(os, heVMid);
    os << ",\n";
    os << "  \"heii4686_by_fate\": ";
    WriteJsonFateMatrix(os, heII4686Tally_, 0, 0, nT, {ProvenanceChannel::OtherLines});
    os << ",\n";

    auto const summaries = summarizeEpochs();
    os << "  \"epochs\": [\n";
    for (std::size_t idx = 0; idx < summaries.size(); ++idx) {
        EpochProvenanceSummary const& ep = summaries[idx];
        std::size_t const o = ep.observerIndex;
        std::size_t const t = ep.timeBinIndex;
        std::vector<double> epHaTotal(nV, 0.0);
        for (auto const ch : {ProvenanceChannel::HaUnscattered,
                              ProvenanceChannel::HaResScattered,
                              ProvenanceChannel::HaEsScattered}) {
            auto const p = haTally_.computeChannelVelocityProfile(o, ch, t, t + 1);
            for (std::size_t v = 0; v < nV; ++v)
                epHaTotal[v] += p[v];
        }
        auto const epHeII4686 = heII4686Tally_.computeChannelVelocityProfile(
            o, ProvenanceChannel::OtherLines, t, t + 1);

        os << "    {\n";
        os << "      \"observer_id\": " << o << ",\n";
        os << "      \"time_bin\": " << t << ",\n";
        os << "      \"t_obs_window_s\": [";
        WriteJsonDouble(os, ep.tStartSec);
        os << ", ";
        WriteJsonDouble(os, ep.tEndSec);
        os << "],\n";
        os << "      \"t_obs_window_h\": [";
        WriteJsonDouble(os, ep.tStartSec / 3600.0);
        os << ", ";
        WriteJsonDouble(os, ep.tEndSec / 3600.0);
        os << "],\n";
        os << "      \"ha_centroid_kms\": ";
        WriteJsonDouble(os, ep.haCentroidKmS);
        os << ",\n";
        os << "      \"heii4686_centroid_kms\": ";
        WriteJsonDouble(os, ep.heII4686CentroidKmS);
        os << ",\n";
        os << "      \"continuum_I\": ";
        WriteJsonDouble(os, ep.continuumI);
        os << ",\n";
        os << "      \"continuum_Q\": ";
        WriteJsonDouble(os, ep.continuumQ);
        os << ",\n";
        os << "      \"continuum_U\": ";
        WriteJsonDouble(os, ep.continuumU);
        os << ",\n";
        os << "      \"total_I\": ";
        WriteJsonDouble(os, ep.totalI);
        os << ",\n";
        os << "      \"total_Q\": ";
        WriteJsonDouble(os, ep.totalQ);
        os << ",\n";
        os << "      \"total_U\": ";
        WriteJsonDouble(os, ep.totalU);
        os << ",\n";
        os << "      \"q_frac\": ";
        WriteJsonDouble(os, ep.qFrac);
        os << ",\n";
        os << "      \"u_frac\": ";
        WriteJsonDouble(os, ep.uFrac);
        os << ",\n";
        os << "      \"R_low\": ";
        WriteJsonDouble(os, ep.bounds.R_low);
        os << ",\n";
        os << "      \"R_high\": ";
        WriteJsonDouble(os, ep.bounds.R_high);
        os << ",\n";
        os << "      \"R_blend_low\": ";
        WriteJsonDouble(os, ep.bounds.R_blend_low);
        os << ",\n";
        os << "      \"R_blend_high\": ";
        WriteJsonDouble(os, ep.bounds.R_blend_high);
        os << ",\n";
        os << "      \"valid_ha\": " << (ep.bounds.validHa ? "true" : "false") << ",\n";
        os << "      \"valid_blend\": " << (ep.bounds.validBlend ? "true" : "false") << ",\n";
        os << "      \"L_ha_total\": ";
        WriteJsonDoubleArray(os, epHaTotal);
        os << ",\n";
        os << "      \"L_heii4686_total\": ";
        WriteJsonDoubleArray(os, epHeII4686);
        os << ",\n";
        os << "      \"channels_by_fate\": {\n";
        os << "        \"ha_unscattered\": ";
        WriteJsonFateMatrix(os, haTally_, o, t, t + 1, {ProvenanceChannel::HaUnscattered});
        os << ",\n";
        os << "        \"ha_res_scattered\": ";
        WriteJsonFateMatrix(os, haTally_, o, t, t + 1, {ProvenanceChannel::HaResScattered});
        os << ",\n";
        os << "        \"ha_es_scattered\": ";
        WriteJsonFateMatrix(os, haTally_, o, t, t + 1, {ProvenanceChannel::HaEsScattered});
        os << ",\n";
        os << "        \"heii6560_all\": ";
        WriteJsonFateMatrix(os, haTally_, o, t, t + 1, {ProvenanceChannel::HeII6560Unscattered,
                                                        ProvenanceChannel::HeII6560ResScattered,
                                                        ProvenanceChannel::HeII6560EsScattered});
        os << ",\n";
        os << "        \"continuum_transmitted\": ";
        WriteJsonFateMatrix(os, haTally_, o, t, t + 1, {ProvenanceChannel::ContinuumTransmitted});
        os << "\n      }\n";
        os << "    }" << (idx + 1 < summaries.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return os.str();
}

void MultiSnapshotLineDriver::writeProvenanceJson(std::string const& filename) const
{
    std::ofstream out(filename);
    if (!out.is_open()) {
        UniversalError eo("MultiSnapshotLineDriver::writeProvenanceJson: failed to open file");
        eo.addEntry("filename", filename);
        throw eo;
    }
    out << buildProvenanceJson();
    if (!out.good()) {
        UniversalError eo("MultiSnapshotLineDriver::writeProvenanceJson: write failure");
        eo.addEntry("filename", filename);
        throw eo;
    }
}
