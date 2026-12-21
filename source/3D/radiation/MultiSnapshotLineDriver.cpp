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
        // Smooth thermal-ionization proxy for He III (negligible below ~1.5e4 K, ~xe above 4.5e4 K).
        double const arg = std::clamp((cell.temperature - 3.5e4) / 5.0e3, -60.0, 60.0);
        double const logistic = 1.0 / (1.0 + std::exp(-arg));
        xHeIIIEff = std::clamp(xe, 0.0, 1.0) * logistic;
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
    config_.observerDirections = haTally_.observerDirections();
}

void MultiSnapshotLineDriver::reset()
{
    haTally_.clear();
    heII4686Tally_.clear();
    processedFrames_ = 0;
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

bool MultiSnapshotLineDriver::FrameLosModel::isOccludedByPhotosphere(Vector3D const& origin,
                                                                     Vector3D const& unitDir) const
{
    if (!(photosphereRadius > 0.0))
        return false;
    Vector3D const rel = origin - center;
    double const rSq = ScalarProd(rel, rel);
    double const rPhotSq = photosphereRadius * photosphereRadius;
    if (rSq < rPhotSq * (1.0 - 1.0e-12))
        return true;
    double const b = ScalarProd(rel, unitDir);
    if (b >= 0.0)
        return false;
    double const impactSq = rSq - b * b;
    return impactSq < rPhotSq;
}

double MultiSnapshotLineDriver::FrameLosModel::computeOpticalDepth(Vector3D const& origin,
                                                                   Vector3D const& unitDir,
                                                                   double maxTau) const
{
    if (isOccludedByPhotosphere(origin, unitDir))
        return std::numeric_limits<double>::infinity();

    double tau = 0.0;
    if (use3DCells) {
        for (RayCellOccluder const& cell : cells3D) {
            if (!(cell.sigmaThomson > 0.0) || !(cell.effRadius > 0.0))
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
                tau += cell.sigmaThomson * ds;
                if (tau >= maxTau)
                    return maxTau;
            }
        }
        return std::min(tau, maxTau);
    }

    // Concentric radial-shell analytical ray integration for large meshes.
    if (radialEdges.size() < 2 || radialSigmaThomson.empty())
        return 0.0;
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
        if (!(sig > 0.0))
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
            tau += sig * ds;
            if (tau >= maxTau)
                return maxTau;
        }
    }
    return std::min(tau, maxTau);
}

double MultiSnapshotLineDriver::FrameLosModel::computeRadialInwardOpticalDepth(Vector3D const& targetPoint,
                                                                               double maxTau) const
{
    Vector3D const rel = targetPoint - center;
    double const dist = abs(rel);
    if (!(dist > 0.0) || !std::isfinite(dist))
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
            double const s1 = std::max(photosphereRadius, proj - halfChord);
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
        double const lo = std::max(photosphereRadius, radialEdges[sh]);
        double const hi = std::min(dist, radialEdges[sh + 1]);
        if (hi > lo) {
            tau += radialSigmaThomson[sh] * (hi - lo);
            if (tau >= maxTau)
                return maxTau;
        }
    }
    return std::min(tau, maxTau);
}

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
        if (props.sigmaThomson > 0.0 && effR > 0.0) {
            RayCellOccluder occ;
            occ.cellID = cell.cellID;
            occ.x = cell.position.x;
            occ.y = cell.position.y;
            occ.z = cell.position.z;
            occ.effRadius = effR;
            occ.sigmaThomson = props.sigmaThomson;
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
        std::vector<std::uint64_t> localIds(localCells.size(), 0);
        std::vector<double> localPack(localCells.size() * 5, 0.0);
        for (std::size_t i = 0; i < localCells.size(); ++i) {
            localIds[i] = static_cast<std::uint64_t>(localCells[i].cellID);
            localPack[5 * i + 0] = localCells[i].x;
            localPack[5 * i + 1] = localCells[i].y;
            localPack[5 * i + 2] = localCells[i].z;
            localPack[5 * i + 3] = localCells[i].effRadius;
            localPack[5 * i + 4] = localCells[i].sigmaThomson;
        }

        std::vector<std::uint64_t> globalIds(static_cast<std::size_t>(totalInt), 0);
        MPI_Allgatherv(localIds.empty() ? nullptr : localIds.data(), localInt, MPI_UINT64_T,
                       globalIds.empty() ? nullptr : globalIds.data(), recvCounts.data(),
                       displs.data(), MPI_UINT64_T, comm);

        std::vector<int> packCounts(static_cast<std::size_t>(mpiSize), 0);
        std::vector<int> packDispls(static_cast<std::size_t>(mpiSize), 0);
        for (int r = 0; r < mpiSize; ++r) {
            packCounts[static_cast<std::size_t>(r)] = recvCounts[static_cast<std::size_t>(r)] * 5;
            packDispls[static_cast<std::size_t>(r)] = displs[static_cast<std::size_t>(r)] * 5;
        }
        std::vector<double> globalPack(static_cast<std::size_t>(totalInt) * 5, 0.0);
        MPI_Allgatherv(localPack.empty() ? nullptr : localPack.data(), localInt * 5, MPI_DOUBLE,
                       globalPack.empty() ? nullptr : globalPack.data(), packCounts.data(),
                       packDispls.data(), MPI_DOUBLE, comm);

        model.cells3D.resize(static_cast<std::size_t>(totalInt));
        for (std::size_t i = 0; i < model.cells3D.size(); ++i) {
            model.cells3D[i].cellID = static_cast<std::size_t>(globalIds[i]);
            model.cells3D[i].x = globalPack[5 * i + 0];
            model.cells3D[i].y = globalPack[5 * i + 1];
            model.cells3D[i].z = globalPack[5 * i + 2];
            model.cells3D[i].effRadius = globalPack[5 * i + 3];
            model.cells3D[i].sigmaThomson = globalPack[5 * i + 4];
        }
#else
        model.cells3D = std::move(localCells);
#endif
        // Canonical sort by cellID guarantees identical floating-point summation order across ranks.
        std::sort(model.cells3D.begin(), model.cells3D.end(),
                  [](RayCellOccluder const& a, RayCellOccluder const& b) {
                      return a.cellID < b.cellID;
                  });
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
        volSum[bin] += cell.volume;
    }
#ifdef RICH_MPI
    std::vector<double> sigVolGlobal(nBins, 0.0);
    std::vector<double> volSumGlobal(nBins, 0.0);
    MPI_Allreduce(sigVol.data(), sigVolGlobal.data(), static_cast<int>(nBins), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(volSum.data(), volSumGlobal.data(), static_cast<int>(nBins), MPI_DOUBLE, MPI_SUM, comm);
    sigVol.swap(sigVolGlobal);
    volSum.swap(volSumGlobal);
#endif
    model.radialSigmaThomson.assign(nBins, 0.0);
    for (std::size_t b = 0; b < nBins; ++b) {
        if (volSum[b] > 0.0)
            model.radialSigmaThomson[b] = sigVol[b] / volSum[b];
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
    if (isRootRank && config_.includeCentralDirectContinuum &&
        frame.centralContinuumLuminosity > 0.0 && std::isfinite(frame.centralContinuumLuminosity)) {
        LinePacketProvenance const contProv = LinePacketProvenance::CreatePhysical(
            LineSpecies::Continuum, EmissionTag::PhysicalContinuum,
            std::numeric_limits<std::size_t>::max(),
            {0.0, 0.0, 0.0, 1.0, 0.0, 0.0});
        for (std::size_t o = 0; o < nObs; ++o) {
            Vector3D const& nhat = config_.observerDirections[o];
            // Start ray just outside photosphere along nhat so central continuum is not self-occulted.
            Vector3D const launchPos = frame.center + nhat * (losModel.photosphereRadius * (1.0 + 1.0e-9));
            double const tauDirect = losModel.computeOpticalDepth(launchPos, nhat, config_.losMaxOpticalDepth);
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
        double const lHa = props.emissivityHa * cell.volume;
        double const lHeII6560 = props.emissivityHeII6560 * cell.volume;
        double const lHeII4686 = props.emissivityHeII4686 * cell.volume;
        double const lContVol = props.emissivityContinuum * cell.volume;

        Vector3D const relCenter = cell.position - frame.center;
        double const rCell = abs(relCenter);
        double lContScat = 0.0;
        if (config_.includeThomsonContinuumScattering &&
            frame.centralContinuumLuminosity > 0.0 &&
            props.sigmaThomson > 0.0 &&
            rCell > std::max(losModel.photosphereRadius, 1.0)) {
            double const tauIn = losModel.computeRadialInwardOpticalDepth(cell.position, config_.losMaxOpticalDepth);
            if (std::isfinite(tauIn)) {
                double const geomFactor = (props.sigmaThomson * cell.volume) / (4.0 * kPi * rCell * rCell);
                lContScat = frame.centralContinuumLuminosity * geomFactor * std::exp(-tauIn);
            }
        }

        if (!(lHa > 0.0) && !(lHeII6560 > 0.0) && !(lHeII4686 > 0.0) && !(lContVol > 0.0) && !(lContScat > 0.0))
            continue;

        double const resFrac = std::clamp(
            std::isfinite(cell.resonantScatterFraction) ? cell.resonantScatterFraction : 0.0, 0.0, 1.0);

        for (std::size_t o = 0; o < nObs; ++o) {
            Vector3D const& nhat = config_.observerDirections[o];
            double const tauLos = losModel.computeOpticalDepth(cell.position, nhat, config_.losMaxOpticalDepth);
            if (!std::isfinite(tauLos))
                continue;

            // Channel fraction partition preserving exact creation-parcel fate weights.
            double const esFrac = (cell.electronScatterFraction >= 0.0 && std::isfinite(cell.electronScatterFraction))
                ? std::clamp(cell.electronScatterFraction, 0.0, 1.0)
                : std::clamp(-std::expm1(-tauLos), 0.0, 1.0);
            double const nonEsFrac = std::max(0.0, 1.0 - esFrac);
            double const resShare = nonEsFrac * resFrac;
            double const directShare = std::max(0.0, nonEsFrac - resShare);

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

                    if (directShare > 0.0) {
                        ev.emittedWeight = eSub * directShare;
                        ev.provenance = baseProv;
                        targetTally.recordPeelOff(ev, o, tauLos);
                    }
                    if (resShare > 0.0) {
                        LinePacketProvenance resProv = baseProv;
                        resProv.recordResonantScattering();
                        ev.emittedWeight = eSub * resShare;
                        ev.provenance = resProv;
                        targetTally.recordPeelOff(ev, o, tauLos);
                    }
                    if (esFrac > 0.0) {
                        LinePacketProvenance esProv = baseProv;
                        esProv.recordElectronScattering();
                        ev.emittedWeight = eSub * esFrac;
                        ev.provenance = esProv;
                        targetTally.recordPeelOff(ev, o, tauLos);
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
            if (lContScat > 0.0) {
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

    std::vector<double> const durations = resolveFrameDurations(frames);
    for (std::size_t f = 0; f < frames.size(); ++f) {
#ifdef RICH_MPI
        FrameLosModel const losModel = buildFrameLosModel(frames[f], comm);
#else
        FrameLosModel const losModel = buildFrameLosModel(frames[f]);
#endif
        accumulateFrame(frames[f], durations[f], losModel, isRootRank);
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
            if (s.continuumI > 0.0) {
                s.qFrac = s.continuumQ / s.continuumI;
                s.uFrac = s.continuumU / s.continuumI;
            } else if (s.totalI > 0.0) {
                s.qFrac = s.totalQ / s.totalI;
                s.uFrac = s.totalU / s.totalI;
            }

            // Windowed [R_low, R_high] and [R_blend,low, R_blend,high] over [coreWindowVMinKmS, coreWindowVMaxKmS].
            s.bounds = haTally_.computeBounds(
                o, s.tStartSec, s.tEndSec, config_.coreWindowVMinKmS, config_.coreWindowVMaxKmS);
            summaries.push_back(s);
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
