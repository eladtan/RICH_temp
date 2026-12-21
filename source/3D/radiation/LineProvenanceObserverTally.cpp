#include "LineProvenanceObserverTally.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "misc/universal_error.hpp"

namespace line_provenance
{

namespace
{

void CheckPositiveFinite(double value, char const* label)
{
    if (!std::isfinite(value) || !(value > 0.0)) {
        UniversalError eo(std::string("LineProvenance: ") + label + " must be finite and positive");
        eo.addEntry("value", value);
        throw eo;
    }
}

Vector3D NormalizeUnitVector(Vector3D const& vec, char const* label)
{
    double const norm = abs(vec);
    if (!std::isfinite(norm) || !(norm > 0.0)) {
        UniversalError eo(std::string("LineProvenance: ") + label + " must have positive finite norm");
        throw eo;
    }
    return vec * (1.0 / norm);
}

void FinalizeBounds(ProvenanceBounds& out)
{
    if (out.haTotal > 0.0) {
        double const haRet = out.haByFate[static_cast<std::size_t>(FateClass::Ret)];
        double const haUnk = out.haByFate[static_cast<std::size_t>(FateClass::Unk)];
        out.R_low = std::clamp(haRet / out.haTotal, 0.0, 1.0);
        out.R_high = std::clamp((haRet + haUnk) / out.haTotal, 0.0, 1.0);
        out.validHa = true;
    } else {
        out.R_low = 0.0;
        out.R_high = 0.0;
        out.validHa = false;
    }

    double const blendTotal = out.haTotal + out.heII6560Total;
    if (blendTotal > 0.0) {
        double const blendRet =
            out.haByFate[static_cast<std::size_t>(FateClass::Ret)] +
            out.heII6560ByFate[static_cast<std::size_t>(FateClass::Ret)];
        double const blendUnk =
            out.haByFate[static_cast<std::size_t>(FateClass::Unk)] +
            out.heII6560ByFate[static_cast<std::size_t>(FateClass::Unk)];
        out.R_blend_low = std::clamp(blendRet / blendTotal, 0.0, 1.0);
        out.R_blend_high = std::clamp((blendRet + blendUnk) / blendTotal, 0.0, 1.0);
        out.validBlend = true;
    } else {
        out.R_blend_low = 0.0;
        out.R_blend_high = 0.0;
        out.validBlend = false;
    }
}

double IntervalOverlapFraction(double binLo, double binHi, double winLo, double winHi)
{
    if (winHi <= binLo || winLo >= binHi)
        return 0.0;
    double const width = binHi - binLo;
    if (!(width > 0.0))
        return 0.0;
    double const lo = std::max(binLo, winLo);
    double const hi = std::min(binHi, winHi);
    if (hi <= lo)
        return 0.0;
    return std::clamp((hi - lo) / width, 0.0, 1.0);
}

#ifdef RICH_MPI
void ChunkedMpiReduceDouble(std::vector<double>& buffer, bool allReduce, MPI_Comm comm)
{
    if (buffer.empty())
        return;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    std::size_t const maxChunk = static_cast<std::size_t>(std::numeric_limits<int>::max() / 2);
    std::size_t offset = 0;
    while (offset < buffer.size()) {
        std::size_t const chunk = std::min(maxChunk, buffer.size() - offset);
        int const count = static_cast<int>(chunk);
        if (allReduce) {
            std::vector<double> recv(chunk, 0.0);
            MPI_Allreduce(buffer.data() + offset, recv.data(), count, MPI_DOUBLE, MPI_SUM, comm);
            std::copy(recv.begin(), recv.end(), buffer.begin() + static_cast<std::ptrdiff_t>(offset));
        } else {
            std::vector<double> recv(rank == 0 ? chunk : 0, 0.0);
            MPI_Reduce(buffer.data() + offset, rank == 0 ? recv.data() : nullptr,
                       count, MPI_DOUBLE, MPI_SUM, 0, comm);
            if (rank == 0)
                std::copy(recv.begin(), recv.end(), buffer.begin() + static_cast<std::ptrdiff_t>(offset));
        }
        offset += chunk;
    }
}

void ChunkedMpiReduceUInt64(std::vector<std::uint64_t>& buffer, bool allReduce, MPI_Comm comm)
{
    if (buffer.empty())
        return;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    std::size_t const maxChunk = static_cast<std::size_t>(std::numeric_limits<int>::max() / 2);
    std::size_t offset = 0;
    while (offset < buffer.size()) {
        std::size_t const chunk = std::min(maxChunk, buffer.size() - offset);
        int const count = static_cast<int>(chunk);
        if (allReduce) {
            std::vector<std::uint64_t> recv(chunk, 0);
            MPI_Allreduce(buffer.data() + offset, recv.data(), count, MPI_UINT64_T, MPI_SUM, comm);
            std::copy(recv.begin(), recv.end(), buffer.begin() + static_cast<std::ptrdiff_t>(offset));
        } else {
            std::vector<std::uint64_t> recv(rank == 0 ? chunk : 0, 0);
            MPI_Reduce(buffer.data() + offset, rank == 0 ? recv.data() : nullptr,
                       count, MPI_UINT64_T, MPI_SUM, 0, comm);
            if (rank == 0)
                std::copy(recv.begin(), recv.end(), buffer.begin() + static_cast<std::ptrdiff_t>(offset));
        }
        offset += chunk;
    }
}
#endif

} // anonymous namespace

char const* FateClassName(FateClass cls)
{
    switch (cls) {
        case FateClass::Cap: return "fate_cap";
        case FateClass::Esc: return "fate_esc";
        case FateClass::Inj: return "fate_inj";
        case FateClass::Int: return "fate_int";
        case FateClass::Ret: return "fate_ret";
        case FateClass::Unk: return "fate_unk";
    }
    throw UniversalError("FateClassName: invalid FateClass enum value");
}

FateClass FateClassFromName(std::string const& name)
{
    if (name == "fate_cap") return FateClass::Cap;
    if (name == "fate_esc") return FateClass::Esc;
    if (name == "fate_inj") return FateClass::Inj;
    if (name == "fate_int") return FateClass::Int;
    if (name == "fate_ret") return FateClass::Ret;
    if (name == "fate_unk") return FateClass::Unk;
    UniversalError eo("FateClassFromName: unknown fate class name");
    eo.addEntry("name", name);
    throw eo;
}

FateWeights ValidateAndNormalizeFateWeights(FateWeights const& weights)
{
    double sum = 0.0;
    for (std::size_t k = 0; k < kFateClasses; ++k) {
        double const w = weights[k];
        if (!std::isfinite(w) || w < 0.0) {
            UniversalError eo("ValidateAndNormalizeFateWeights: weight must be finite and non-negative");
            eo.addEntry("class_index", static_cast<double>(k));
            eo.addEntry("weight", w);
            throw eo;
        }
        sum += w;
    }
    if (!(sum > 0.0) || !std::isfinite(sum))
        throw UniversalError("ValidateAndNormalizeFateWeights: fate weight simplex sum must be positive");
    if (sum == 1.0)
        return weights;
    FateWeights normalized{};
    double const invSum = 1.0 / sum;
    for (std::size_t k = 0; k < kFateClasses; ++k)
        normalized[k] = weights[k] * invSum;
    return normalized;
}

char const* ProvenanceChannelName(ProvenanceChannel channel)
{
    switch (channel) {
        case ProvenanceChannel::HaUnscattered: return "ha_unscattered";
        case ProvenanceChannel::HaResScattered: return "ha_res_scattered";
        case ProvenanceChannel::HaEsScattered: return "ha_es_scattered";
        case ProvenanceChannel::HeII6560Unscattered: return "heii6560_unscattered";
        case ProvenanceChannel::HeII6560ResScattered: return "heii6560_res_scattered";
        case ProvenanceChannel::HeII6560EsScattered: return "heii6560_es_scattered";
        case ProvenanceChannel::ContinuumTransmitted: return "continuum_transmitted";
        case ProvenanceChannel::OtherLines: return "other_lines";
    }
    throw UniversalError("ProvenanceChannelName: invalid ProvenanceChannel enum value");
}

ProvenanceChannel MakeProvenanceChannel(LineSpecies species, ScatterChannel scatter)
{
    switch (species) {
        case LineSpecies::HAlpha:
            switch (scatter) {
                case ScatterChannel::Direct: return ProvenanceChannel::HaUnscattered;
                case ScatterChannel::Resonant: return ProvenanceChannel::HaResScattered;
                case ScatterChannel::ElectronScattered: return ProvenanceChannel::HaEsScattered;
            }
            break;
        case LineSpecies::HeII6560:
            switch (scatter) {
                case ScatterChannel::Direct: return ProvenanceChannel::HeII6560Unscattered;
                case ScatterChannel::Resonant: return ProvenanceChannel::HeII6560ResScattered;
                case ScatterChannel::ElectronScattered: return ProvenanceChannel::HeII6560EsScattered;
            }
            break;
        case LineSpecies::Continuum:
            return ProvenanceChannel::ContinuumTransmitted;
        case LineSpecies::OtherLine:
            return ProvenanceChannel::OtherLines;
    }
    return ProvenanceChannel::OtherLines;
}

double WavelengthAngstromToEnergyErg(double lambdaAngstrom, double lightSpeed)
{
    CheckPositiveFinite(lambdaAngstrom, "lambdaAngstrom");
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    return (kPlanckConstant * lightSpeed) / (lambdaAngstrom * kAngstromToCm);
}

double EnergyErgToWavelengthAngstrom(double energyErg, double lightSpeed)
{
    CheckPositiveFinite(energyErg, "energyErg");
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    return (kPlanckConstant * lightSpeed) / (energyErg * kAngstromToCm);
}

double RelativisticDopplerFactor(Vector3D const& gasVelocity,
                                 Vector3D const& observerDir,
                                 double lightSpeed)
{
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    Vector3D const nhat = NormalizeUnitVector(observerDir, "observerDir");
    double const invC = 1.0 / lightSpeed;
    Vector3D const beta = gasVelocity * invC;
    double const betaSq = ScalarProd(beta, beta);
    if (!std::isfinite(betaSq) || !(betaSq < 1.0)) {
        UniversalError eo("RelativisticDopplerFactor: |v|/c must be strictly less than 1");
        eo.addEntry("beta_squared", betaSq);
        throw eo;
    }
    double const gamma = 1.0 / std::sqrt(1.0 - betaSq);
    double const betaDotN = ScalarProd(beta, nhat);
    double const denom = gamma * (1.0 - betaDotN);
    if (!std::isfinite(denom) || !(denom > 0.0))
        throw UniversalError("RelativisticDopplerFactor: non-positive Doppler denominator");
    return 1.0 / denom;
}

double ComovingToLabEnergy(double comovingEnergyErg,
                           Vector3D const& gasVelocity,
                           Vector3D const& observerDir,
                           DopplerModel model,
                           double lightSpeed)
{
    CheckPositiveFinite(comovingEnergyErg, "comovingEnergyErg");
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    if (model == DopplerModel::RelativisticExact)
        return comovingEnergyErg * RelativisticDopplerFactor(gasVelocity, observerDir, lightSpeed);

    Vector3D const nhat = NormalizeUnitVector(observerDir, "observerDir");
    double const betaPar = ScalarProd(gasVelocity, nhat) / lightSpeed;
    if (!std::isfinite(betaPar) || !(std::abs(betaPar) < 1.0)) {
        UniversalError eo("ComovingToLabEnergy: |v_par|/c must be strictly less than 1");
        eo.addEntry("beta_par", betaPar);
        throw eo;
    }
    return comovingEnergyErg * std::sqrt((1.0 + betaPar) / (1.0 - betaPar));
}

double EnergyToRelativisticVelocityKmS(double labEnergyErg,
                                       double restEnergyErg,
                                       double lightSpeed)
{
    CheckPositiveFinite(labEnergyErg, "labEnergyErg");
    CheckPositiveFinite(restEnergyErg, "restEnergyErg");
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    // lambda / lambda_0 = E_0 / E_lab.
    double const ratio = restEnergyErg / labEnergyErg;
    double const ratioSq = ratio * ratio;
    double const betaVel = (ratioSq - 1.0) / (ratioSq + 1.0);
    return betaVel * (lightSpeed / kKmPerSecToCmPerSec);
}

double RelativisticVelocityKmSToEnergy(double velocityKmS,
                                       double restEnergyErg,
                                       double lightSpeed)
{
    CheckPositiveFinite(restEnergyErg, "restEnergyErg");
    CheckPositiveFinite(lightSpeed, "lightSpeed");
    double const betaVel = (velocityKmS * kKmPerSecToCmPerSec) / lightSpeed;
    if (!std::isfinite(betaVel) || !(std::abs(betaVel) < 1.0)) {
        UniversalError eo("RelativisticVelocityKmSToEnergy: |Delta v|/c must be < 1");
        eo.addEntry("velocity_kms", velocityKmS);
        throw eo;
    }
    return restEnergyErg * std::sqrt((1.0 - betaVel) / (1.0 + betaVel));
}

Vector3D ComputeSkyBasis(Vector3D const& observerDir,
                         Vector3D const& referenceAxis,
                         Vector3D const& fallbackAxis)
{
    Vector3D const n = NormalizeUnitVector(observerDir, "observerDir");
    Vector3D ref = NormalizeUnitVector(referenceAxis, "referenceAxis");
    Vector3D fb = NormalizeUnitVector(fallbackAxis, "fallbackAxis");
    if (std::abs(ScalarProd(ref, n)) > 0.999999)
        ref = fb;
    Vector3D e1 = ref - ScalarProd(ref, n) * n;
    double const norm1 = abs(e1);
    if (norm1 > 1.0e-12 && std::isfinite(norm1))
        return e1 * (1.0 / norm1);
    Vector3D crossFb = CrossProduct(n, fb);
    double const crossNorm = abs(crossFb);
    if (crossNorm > 1.0e-12 && std::isfinite(crossNorm))
        return crossFb * (1.0 / crossNorm);
    Vector3D helper = (std::abs(n.z) < 0.9) ? Vector3D(0.0, 0.0, 1.0) : Vector3D(0.0, 1.0, 0.0);
    return NormalizeUnitVector(CrossProduct(n, helper), "skyFallback");
}

bool ProjectStokesToSkyFrame(double qIn,
                             double uIn,
                             Vector3D const& polBasis,
                             Vector3D const& propagationDir,
                             Vector3D const& skyE1,
                             double& qSkyOut,
                             double& uSkyOut)
{
    qSkyOut = 0.0;
    uSkyOut = 0.0;
    if (!std::isfinite(qIn) || !std::isfinite(uIn))
        return false;
    double const dirNorm = abs(propagationDir);
    if (!(dirNorm > 1.0e-14) || !std::isfinite(dirNorm))
        return false;
    Vector3D const khat = propagationDir * (1.0 / dirNorm);

    Vector3D polE1 = polBasis - ScalarProd(polBasis, khat) * khat;
    double const polNorm = abs(polE1);
    if (!(polNorm > 1.0e-14) || !std::isfinite(polNorm))
        return false;
    polE1 = polE1 * (1.0 / polNorm);

    Vector3D targetE1 = skyE1 - ScalarProd(skyE1, khat) * khat;
    double const targetNorm = abs(targetE1);
    if (!(targetNorm > 1.0e-14) || !std::isfinite(targetNorm))
        targetE1 = ComputeSkyBasis(khat);
    else
        targetE1 = targetE1 * (1.0 / targetNorm);

    double const cosPsi = std::clamp(ScalarProd(polE1, targetE1), -1.0, 1.0);
    double const sinPsi = ScalarProd(khat, CrossProduct(polE1, targetE1));
    double const cos2Psi = cosPsi * cosPsi - sinPsi * sinPsi;
    double const sin2Psi = 2.0 * cosPsi * sinPsi;

    double qClamped = qIn;
    double uClamped = uIn;
    double const p2 = qClamped * qClamped + uClamped * uClamped;
    if (p2 > 1.0) {
        double const invP = 1.0 / std::sqrt(p2);
        qClamped *= invP;
        uClamped *= invP;
    }

    qSkyOut = qClamped * cos2Psi + uClamped * sin2Psi;
    uSkyOut = -qClamped * sin2Psi + uClamped * cos2Psi;
    return true;
}

void ThomsonPhaseWeightAndStokes(Vector3D const& incomingDir,
                                 Vector3D const& observerDir,
                                 double inQ,
                                 double inU,
                                 Vector3D const& inBasis,
                                 bool inPolInitialized,
                                 double& outPhaseWeight,
                                 double& outQ,
                                 double& outU,
                                 Vector3D& outBasis)
{
    Vector3D const kIn = NormalizeUnitVector(incomingDir, "incomingDir");
    Vector3D const kOut = NormalizeUnitVector(observerDir, "observerDir");
    double const mu = std::clamp(ScalarProd(kIn, kOut), -1.0, 1.0);
    double const mu2 = mu * mu;

    Vector3D normal = CrossProduct(kIn, kOut);
    double const normalNorm = abs(normal);
    if (normalNorm > 1.0e-12 && std::isfinite(normalNorm)) {
        outBasis = normal * (1.0 / normalNorm);
    } else {
        outBasis = ComputeSkyBasis(kOut);
    }

    double qn = 0.0;
    double un = 0.0;
    if (inPolInitialized)
        ProjectStokesToSkyFrame(inQ, inU, inBasis, kIn, outBasis, qn, un);

    double const iPrime = (1.0 + mu2) + (1.0 - mu2) * qn;
    double const qPrime = (1.0 - mu2) + (1.0 + mu2) * qn;
    double const uPrime = 2.0 * mu * un;

    outPhaseWeight = std::max(0.0, 0.75 * iPrime);
    if (iPrime > 1.0e-15) {
        outQ = qPrime / iPrime;
        outU = uPrime / iPrime;
        double const p2 = outQ * outQ + outU * outU;
        if (p2 > 1.0) {
            double const invP = 1.0 / std::sqrt(p2);
            outQ *= invP;
            outU *= invP;
        }
    } else {
        outQ = 0.0;
        outU = 0.0;
    }
}

LinePacketProvenance LinePacketProvenance::CreatePhysical(LineSpecies speciesIn,
                                                          EmissionTag tagIn,
                                                          std::size_t creationCellIDIn,
                                                          FateWeights const& fateWeightsIn)
{
    LinePacketProvenance prov;
    prov.species = speciesIn;
    prov.scatterChannel = ScatterChannel::Direct;
    prov.emissionTag = tagIn;
    prov.creationCellID = creationCellIDIn;
    prov.creationFateWeights = ValidateAndNormalizeFateWeights(fateWeightsIn);
    prov.isFleckPseudoEmission = IsFleckPseudoEmission(tagIn);
    if (prov.isFleckPseudoEmission)
        prov.fleckEffectiveScatterCount = 1;
    return prov;
}

LinePacketProvenance LinePacketProvenance::CreateFleckPseudoEmission(LineSpecies speciesIn,
                                                                     std::size_t creationCellIDIn,
                                                                     FateWeights const& fateWeightsIn,
                                                                     EmissionTag fleckTag)
{
    LinePacketProvenance prov;
    prov.species = speciesIn;
    prov.scatterChannel = ScatterChannel::Direct;
    prov.emissionTag = IsFleckPseudoEmission(fleckTag) ? fleckTag : EmissionTag::FleckPseudoEmission;
    prov.creationCellID = creationCellIDIn;
    prov.creationFateWeights = ValidateAndNormalizeFateWeights(fateWeightsIn);
    prov.fleckEffectiveScatterCount = 1;
    prov.isFleckPseudoEmission = true;
    return prov;
}

void LinePacketProvenance::recordResonantScattering() noexcept
{
    ++resonantScatterCount;
    if (scatterChannel == ScatterChannel::Direct)
        scatterChannel = ScatterChannel::Resonant;
}

void LinePacketProvenance::recordElectronScattering() noexcept
{
    ++electronScatterCount;
    scatterChannel = ScatterChannel::ElectronScattered;
}

void LinePacketProvenance::recordFleckEffectiveScattering() noexcept
{
    ++fleckEffectiveScatterCount;
    // Deliberately does NOT modify creationFateWeights, creationCellID, or scatterChannel.
}

#ifdef RICH_MPI
std::size_t LinePacketProvenance::dump(Serializer* serializer) const
{
    std::size_t bytes = 0;
    std::uint8_t const speciesByte = static_cast<std::uint8_t>(species);
    std::uint8_t const scatterByte = static_cast<std::uint8_t>(scatterChannel);
    std::uint8_t const tagByte = static_cast<std::uint8_t>(emissionTag);
    std::uint8_t const fleckByte = isFleckPseudoEmission ? 1u : 0u;
    bytes += serializer->insert(speciesByte);
    bytes += serializer->insert(scatterByte);
    bytes += serializer->insert(tagByte);
    bytes += serializer->insert(creationCellID);
    bytes += serializer->insert(creationFateWeights);
    bytes += serializer->insert(resonantScatterCount);
    bytes += serializer->insert(electronScatterCount);
    bytes += serializer->insert(fleckEffectiveScatterCount);
    bytes += serializer->insert(fleckByte);
    return bytes;
}

std::size_t LinePacketProvenance::load(const Serializer* serializer, std::size_t byteOffset)
{
    std::size_t bytes = 0;
    std::uint8_t speciesByte = 0;
    std::uint8_t scatterByte = 0;
    std::uint8_t tagByte = 0;
    std::uint8_t fleckByte = 0;
    bytes += serializer->extract(speciesByte, byteOffset + bytes);
    bytes += serializer->extract(scatterByte, byteOffset + bytes);
    bytes += serializer->extract(tagByte, byteOffset + bytes);
    bytes += serializer->extract(creationCellID, byteOffset + bytes);
    bytes += serializer->extract(creationFateWeights, byteOffset + bytes);
    bytes += serializer->extract(resonantScatterCount, byteOffset + bytes);
    bytes += serializer->extract(electronScatterCount, byteOffset + bytes);
    bytes += serializer->extract(fleckEffectiveScatterCount, byteOffset + bytes);
    bytes += serializer->extract(fleckByte, byteOffset + bytes);
    species = static_cast<LineSpecies>(speciesByte);
    scatterChannel = static_cast<ScatterChannel>(scatterByte);
    emissionTag = static_cast<EmissionTag>(tagByte);
    isFleckPseudoEmission = (fleckByte != 0u);
    return bytes;
}
#endif

} // namespace line_provenance

LineProvenanceObserverTally::LineProvenanceObserverTally(Config config)
    : config_(std::move(config))
{
    if (config_.observerDirections.empty())
        throw UniversalError("LineProvenanceObserverTally: at least one observer direction is required");
    if (config_.timeEdges.size() < 2)
        throw UniversalError("LineProvenanceObserverTally: timeEdges must have at least 2 entries");
    if (config_.velocityEdgesKmS.size() < 2)
        throw UniversalError("LineProvenanceObserverTally: velocityEdgesKmS must have at least 2 entries");
    if (!std::isfinite(config_.lightSpeed) || !(config_.lightSpeed > 0.0))
        throw UniversalError("LineProvenanceObserverTally: lightSpeed must be finite and positive");
    if (!std::isfinite(config_.restEnergyErg) || !(config_.restEnergyErg > 0.0))
        throw UniversalError("LineProvenanceObserverTally: restEnergyErg must be finite and positive");
    if (!std::isfinite(config_.referencePlaneOffset))
        throw UniversalError("LineProvenanceObserverTally: referencePlaneOffset must be finite");

    for (std::size_t i = 0; i < config_.timeEdges.size(); ++i) {
        if (!std::isfinite(config_.timeEdges[i]))
            throw UniversalError("LineProvenanceObserverTally: non-finite time edge");
        if (i > 0 && !(config_.timeEdges[i] > config_.timeEdges[i - 1]))
            throw UniversalError("LineProvenanceObserverTally: timeEdges must be strictly increasing");
    }
    for (std::size_t i = 0; i < config_.velocityEdgesKmS.size(); ++i) {
        if (!std::isfinite(config_.velocityEdgesKmS[i]))
            throw UniversalError("LineProvenanceObserverTally: non-finite velocity edge");
        if (i > 0 && !(config_.velocityEdgesKmS[i] > config_.velocityEdgesKmS[i - 1]))
            throw UniversalError("LineProvenanceObserverTally: velocityEdgesKmS must be strictly increasing");
    }

    numObservers_ = config_.observerDirections.size();
    numTimeBins_ = config_.timeEdges.size() - 1;
    numVelocityBins_ = config_.velocityEdgesKmS.size() - 1;

    skyE1_.resize(numObservers_);
    for (std::size_t o = 0; o < numObservers_; ++o) {
        double const norm = abs(config_.observerDirections[o]);
        if (!std::isfinite(norm) || !(norm > 0.0))
            throw UniversalError("LineProvenanceObserverTally: observer direction has invalid norm");
        config_.observerDirections[o] = config_.observerDirections[o] * (1.0 / norm);
        skyE1_[o] = line_provenance::ComputeSkyBasis(
            config_.observerDirections[o], config_.skyReferenceAxis, config_.skyFallbackAxis);
    }

    std::size_t const spectrumSize = numObservers_ * numTimeBins_ * numVelocityBins_;
    fateChannelData_.assign(spectrumSize * kProvenanceChannels * kFateClasses, 0.0);
    totalSpectrum_.assign(spectrumSize, 0.0);
    totalWeightSq_.assign(spectrumSize, 0.0);
    stokesQ_.assign(spectrumSize, 0.0);
    stokesU_.assign(spectrumSize, 0.0);
    channelStokesQ_.assign(spectrumSize * kProvenanceChannels, 0.0);
    channelStokesU_.assign(spectrumSize * kProvenanceChannels, 0.0);
    binCounts_.assign(spectrumSize, 0);
}

std::size_t LineProvenanceObserverTally::spectrumFlatIndex(std::size_t obs,
                                                           std::size_t tBin,
                                                           std::size_t vBin) const noexcept
{
    return (obs * numTimeBins_ + tBin) * numVelocityBins_ + vBin;
}

std::size_t LineProvenanceObserverTally::channelFlatIndex(std::size_t obs,
                                                          std::size_t tBin,
                                                          std::size_t vBin,
                                                          std::size_t channel) const noexcept
{
    return spectrumFlatIndex(obs, tBin, vBin) * kProvenanceChannels + channel;
}

std::size_t LineProvenanceObserverTally::fateChannelFlatIndex(std::size_t obs,
                                                              std::size_t tBin,
                                                              std::size_t vBin,
                                                              std::size_t channel,
                                                              std::size_t fate) const noexcept
{
    return channelFlatIndex(obs, tBin, vBin, channel) * kFateClasses + fate;
}

std::size_t LineProvenanceObserverTally::findNearestObserver(Vector3D const& direction) const
{
    double const norm = abs(direction);
    if (!std::isfinite(norm) || !(norm > 0.0))
        throw UniversalError("LineProvenanceObserverTally::findNearestObserver: invalid direction");
    Vector3D const u = direction * (1.0 / norm);
    std::size_t best = 0;
    double bestDot = ScalarProd(u, config_.observerDirections[0]);
    for (std::size_t o = 1; o < numObservers_; ++o) {
        double const dot = ScalarProd(u, config_.observerDirections[o]);
        if (dot > bestDot) {
            bestDot = dot;
            best = o;
        }
    }
    return best;
}

bool LineProvenanceObserverTally::findTimeBin(double arrivalTime, std::size_t& binOut) const
{
    if (!std::isfinite(arrivalTime))
        return false;
    if (arrivalTime < config_.timeEdges.front() || arrivalTime > config_.timeEdges.back())
        return false;
    if (arrivalTime == config_.timeEdges.back()) {
        binOut = numTimeBins_ - 1;
        return true;
    }
    auto const it = std::upper_bound(config_.timeEdges.begin(), config_.timeEdges.end(), arrivalTime);
    std::size_t const idx = static_cast<std::size_t>(std::distance(config_.timeEdges.begin(), it)) - 1;
    binOut = std::min(idx, numTimeBins_ - 1);
    return true;
}

bool LineProvenanceObserverTally::findVelocityBin(double velocityKmS, std::size_t& binOut) const
{
    if (!std::isfinite(velocityKmS))
        return false;
    if (velocityKmS < config_.velocityEdgesKmS.front() ||
        velocityKmS > config_.velocityEdgesKmS.back())
        return false;
    if (velocityKmS == config_.velocityEdgesKmS.back()) {
        binOut = numVelocityBins_ - 1;
        return true;
    }
    auto const it = std::upper_bound(
        config_.velocityEdgesKmS.begin(), config_.velocityEdgesKmS.end(), velocityKmS);
    std::size_t const idx =
        static_cast<std::size_t>(std::distance(config_.velocityEdgesKmS.begin(), it)) - 1;
    binOut = std::min(idx, numVelocityBins_ - 1);
    return true;
}

double LineProvenanceObserverTally::computeArrivalTime(double eventTime,
                                                       Vector3D const& eventPosition,
                                                       Vector3D const& propagationDirection) const
{
    return SphericalObserver::computeRetardedArrivalTime(
        eventTime,
        eventPosition,
        propagationDirection,
        config_.referenceOrigin,
        config_.lightSpeed,
        config_.referencePlaneOffset);
}

LineProvenanceObserverTally::PeelOffContribution
LineProvenanceObserverTally::evaluatePeelOff(PeelOffEvent const& event,
                                             std::size_t observerIndex,
                                             double tauLOS,
                                             double phaseWeightOverride) const
{
    if (observerIndex >= numObservers_)
        throw UniversalError("LineProvenanceObserverTally::evaluatePeelOff: observerIndex out of range");
    if (!std::isfinite(tauLOS) || tauLOS < 0.0)
        throw UniversalError("LineProvenanceObserverTally::evaluatePeelOff: tauLOS must be finite and >= 0");
    if (!std::isfinite(event.emittedWeight))
        throw UniversalError("LineProvenanceObserverTally::evaluatePeelOff: emittedWeight must be finite");

    double const phaseWeight = (phaseWeightOverride >= 0.0) ? phaseWeightOverride : event.phaseWeight;
    if (!std::isfinite(phaseWeight) || phaseWeight < 0.0)
        throw UniversalError("LineProvenanceObserverTally::evaluatePeelOff: phaseWeight must be finite and >= 0");

    Vector3D const& nhat = config_.observerDirections[observerIndex];
    PeelOffContribution out;
    out.observerIndex = observerIndex;
    out.opticalDepth = tauLOS;
    out.excludedFleck = event.provenance.isExcludedFleck();
    out.arrivalTime = computeArrivalTime(event.emissionTime, event.position, nhat);
    out.dopplerFactor = line_provenance::RelativisticDopplerFactor(
        event.gasVelocity, nhat, config_.lightSpeed);
    out.labEnergyErg = line_provenance::ComovingToLabEnergy(
        event.comovingEnergyErg, event.gasVelocity, nhat, config_.dopplerModel, config_.lightSpeed);
    out.velocityKmS = line_provenance::EnergyToRelativisticVelocityKmS(
        out.labEnergyErg, config_.restEnergyErg, config_.lightSpeed);

    double const attenuation = std::exp(-tauLOS);
    double const beaming = config_.applyRelativisticBeaming
        ? (out.dopplerFactor * out.dopplerFactor * out.dopplerFactor)
        : 1.0;
    double const invFourPi = 1.0 / (4.0 * line_provenance::kPi);
    out.observedWeight = attenuation * phaseWeight * event.emittedWeight * invFourPi * beaming;

    if (event.polarizationInitialized && out.observedWeight != 0.0) {
        double qSky = 0.0;
        double uSky = 0.0;
        if (line_provenance::ProjectStokesToSkyFrame(
                event.stokesQ, event.stokesU, event.polBasis, nhat, skyE1_[observerIndex], qSky, uSky)) {
            out.skyStokesQ = out.observedWeight * qSky;
            out.skyStokesU = out.observedWeight * uSky;
        }
    }
    return out;
}

LineProvenanceObserverTally::PeelOffContribution
LineProvenanceObserverTally::recordPeelOff(PeelOffEvent const& event,
                                           std::size_t observerIndex,
                                           double tauLOS,
                                           double phaseWeightOverride)
{
    PeelOffContribution const contrib =
        evaluatePeelOff(event, observerIndex, tauLOS, phaseWeightOverride);
    recordSample(observerIndex,
                 contrib.arrivalTime,
                 contrib.labEnergyErg,
                 contrib.observedWeight,
                 event.splitFactor,
                 event.provenance,
                 contrib.skyStokesQ,
                 contrib.skyStokesU);
    return contrib;
}

void LineProvenanceObserverTally::recordPeelOffAllObservers(PeelOffEvent const& event,
                                                            TauLosCallback const& tauLosCallback)
{
    if (!tauLosCallback)
        throw UniversalError("LineProvenanceObserverTally::recordPeelOffAllObservers: callback is null");
    for (std::size_t o = 0; o < numObservers_; ++o) {
        Vector3D const& nhat = config_.observerDirections[o];
        double const labEnergyErg = line_provenance::ComovingToLabEnergy(
            event.comovingEnergyErg, event.gasVelocity, nhat, config_.dopplerModel, config_.lightSpeed);
        double const tauLOS = tauLosCallback(o, event.position, nhat, labEnergyErg);
        recordPeelOff(event, o, tauLOS);
    }
}

void LineProvenanceObserverTally::recordDirectCrossing(::ObserverCrossingRecord const& rec,
                                                       LinePacketProvenance const& provenance)
{
    std::size_t const obs = findNearestObserver(rec.direction);
    double const arrivalTime = computeArrivalTime(rec.crossingTime, rec.crossingPoint, rec.direction);
    double skyQ = 0.0;
    double skyU = 0.0;
#ifdef MONTECARLO_POLARIZATION
    if (rec.polarizationInitialized && rec.weight != 0.0) {
        double qRot = 0.0;
        double uRot = 0.0;
        if (line_provenance::ProjectStokesToSkyFrame(
                rec.stokesQ, rec.stokesU, rec.polBasis, rec.direction, skyE1_[obs], qRot, uRot)) {
            skyQ = rec.weight * qRot;
            skyU = rec.weight * uRot;
        }
    }
#endif
    recordSample(obs, arrivalTime, rec.frequency, rec.weight, rec.splitFactor, provenance, skyQ, skyU);
}

void LineProvenanceObserverTally::recordDirectCrossing(STORM::ObserverCrossingRecord<Vector3D> const& rec,
                                                       LinePacketProvenance const& provenance)
{
    std::size_t const obs = findNearestObserver(rec.direction);
    double const arrivalTime = computeArrivalTime(rec.crossingTime, rec.crossingPoint, rec.direction);
    double skyQ = 0.0;
    double skyU = 0.0;
#ifdef MONTECARLO_POLARIZATION
    if (rec.polarizationInitialized && rec.weight != 0.0) {
        double qRot = 0.0;
        double uRot = 0.0;
        if (line_provenance::ProjectStokesToSkyFrame(
                rec.stokesQ, rec.stokesU, rec.polarizationBasis, rec.direction, skyE1_[obs], qRot, uRot)) {
            skyQ = rec.weight * qRot;
            skyU = rec.weight * uRot;
        }
    }
#endif
    recordSample(obs, arrivalTime, rec.frequency, rec.weight, rec.splitFactor, provenance, skyQ, skyU);
}

void LineProvenanceObserverTally::recordSample(std::size_t observerIndex,
                                               double arrivalTime,
                                               double labEnergyErg,
                                               double weight,
                                               double splitFactor,
                                               LinePacketProvenance const& provenance,
                                               double skyStokesQ,
                                               double skyStokesU)
{
    if (observerIndex >= numObservers_)
        throw UniversalError("LineProvenanceObserverTally::recordSample: observerIndex out of range");
    if (!std::isfinite(weight) || weight == 0.0)
        return;

    // Strict Fleck pseudo-emission / effective-scattering exclusion:
    // NEVER increments creation-parcel line provenance, total spectrum, or Stokes bins.
    if (provenance.isExcludedFleck()) {
        ++excludedFleckCount_;
        excludedFleckEnergy_ += std::abs(weight);
        return;
    }

    std::size_t tBin = 0;
    if (!findTimeBin(arrivalTime, tBin)) {
        ++outOfTimeRangeCount_;
        outOfTimeRangeEnergy_ += std::abs(weight);
        return;
    }

    double const velocityKmS = line_provenance::EnergyToRelativisticVelocityKmS(
        labEnergyErg, config_.restEnergyErg, config_.lightSpeed);
    std::size_t vBin = 0;
    if (!findVelocityBin(velocityKmS, vBin)) {
        ++outOfVelocityRangeCount_;
        outOfVelocityRangeEnergy_ += std::abs(weight);
        return;
    }

    FateWeights const fateWeights =
        line_provenance::ValidateAndNormalizeFateWeights(provenance.creationFateWeights);
    std::size_t const channelIdx = static_cast<std::size_t>(provenance.provenanceChannel());
    std::size_t const specIdx = spectrumFlatIndex(observerIndex, tBin, vBin);
    std::size_t const chanIdx = channelFlatIndex(observerIndex, tBin, vBin, channelIdx);
    std::size_t const baseFateIdx = chanIdx * kFateClasses;

    for (std::size_t k = 0; k < kFateClasses; ++k)
        fateChannelData_[baseFateIdx + k] += weight * fateWeights[k];

    double const safeSplit = (std::isfinite(splitFactor) && splitFactor > 1.0) ? splitFactor : 1.0;
    totalSpectrum_[specIdx] += weight;
    totalWeightSq_[specIdx] += safeSplit * weight * weight;
    binCounts_[specIdx] += 1;
    ++totalRecordedCount_;

    if (std::isfinite(skyStokesQ) && std::isfinite(skyStokesU)) {
        stokesQ_[specIdx] += skyStokesQ;
        stokesU_[specIdx] += skyStokesU;
        channelStokesQ_[chanIdx] += skyStokesQ;
        channelStokesU_[chanIdx] += skyStokesU;
    }
}

double LineProvenanceObserverTally::fateChannelValue(std::size_t obs,
                                                     std::size_t tBin,
                                                     std::size_t vBin,
                                                     ProvenanceChannel channel,
                                                     FateClass fate) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::fateChannelValue: index out of range");
    return fateChannelData_[fateChannelFlatIndex(
        obs, tBin, vBin, static_cast<std::size_t>(channel), static_cast<std::size_t>(fate))];
}

double LineProvenanceObserverTally::totalValue(std::size_t obs,
                                               std::size_t tBin,
                                               std::size_t vBin) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::totalValue: index out of range");
    return totalSpectrum_[spectrumFlatIndex(obs, tBin, vBin)];
}

double LineProvenanceObserverTally::totalWeightSqValue(std::size_t obs,
                                                       std::size_t tBin,
                                                       std::size_t vBin) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::totalWeightSqValue: index out of range");
    return totalWeightSq_[spectrumFlatIndex(obs, tBin, vBin)];
}

double LineProvenanceObserverTally::stokesQValue(std::size_t obs,
                                                 std::size_t tBin,
                                                 std::size_t vBin) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::stokesQValue: index out of range");
    return stokesQ_[spectrumFlatIndex(obs, tBin, vBin)];
}

double LineProvenanceObserverTally::stokesUValue(std::size_t obs,
                                                 std::size_t tBin,
                                                 std::size_t vBin) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::stokesUValue: index out of range");
    return stokesU_[spectrumFlatIndex(obs, tBin, vBin)];
}

double LineProvenanceObserverTally::channelStokesQValue(std::size_t obs,
                                                        std::size_t tBin,
                                                        std::size_t vBin,
                                                        ProvenanceChannel channel) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::channelStokesQValue: index out of range");
    return channelStokesQ_[channelFlatIndex(obs, tBin, vBin, static_cast<std::size_t>(channel))];
}

double LineProvenanceObserverTally::channelStokesUValue(std::size_t obs,
                                                        std::size_t tBin,
                                                        std::size_t vBin,
                                                        ProvenanceChannel channel) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::channelStokesUValue: index out of range");
    return channelStokesU_[channelFlatIndex(obs, tBin, vBin, static_cast<std::size_t>(channel))];
}

std::uint64_t LineProvenanceObserverTally::binCount(std::size_t obs,
                                                    std::size_t tBin,
                                                    std::size_t vBin) const
{
    if (obs >= numObservers_ || tBin >= numTimeBins_ || vBin >= numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::binCount: index out of range");
    return binCounts_[spectrumFlatIndex(obs, tBin, vBin)];
}

LineProvenanceObserverTally::ProvenanceBounds
LineProvenanceObserverTally::computeBoundsForBinRange(std::size_t observerIndex,
                                                      std::size_t tBinBegin,
                                                      std::size_t tBinEnd,
                                                      std::size_t vBinBegin,
                                                      std::size_t vBinEnd) const
{
    if (observerIndex >= numObservers_)
        throw UniversalError("LineProvenanceObserverTally::computeBoundsForBinRange: invalid observerIndex");
    if (tBinBegin > tBinEnd || tBinEnd > numTimeBins_ ||
        vBinBegin > vBinEnd || vBinEnd > numVelocityBins_)
        throw UniversalError("LineProvenanceObserverTally::computeBoundsForBinRange: invalid bin range");

    ProvenanceBounds out{};
    for (std::size_t t = tBinBegin; t < tBinEnd; ++t) {
        for (std::size_t v = vBinBegin; v < vBinEnd; ++v) {
            std::size_t const specIdx = spectrumFlatIndex(observerIndex, t, v);
            out.allChannelsTotal += totalSpectrum_[specIdx];
            out.stokesQ += stokesQ_[specIdx];
            out.stokesU += stokesU_[specIdx];

            for (std::size_t c = 0; c < kProvenanceChannels; ++c) {
                ProvenanceChannel const ch = static_cast<ProvenanceChannel>(c);
                std::size_t const base = fateChannelFlatIndex(observerIndex, t, v, c, 0);
                double channelSum = 0.0;
                for (std::size_t k = 0; k < kFateClasses; ++k) {
                    double const val = fateChannelData_[base + k];
                    channelSum += val;
                    if (line_provenance::IsHAlphaChannel(ch))
                        out.haByFate[k] += val;
                    else if (line_provenance::IsHeII6560Channel(ch))
                        out.heII6560ByFate[k] += val;
                }
                switch (ch) {
                    case ProvenanceChannel::HaUnscattered:
                        out.haUnscattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HaResScattered:
                        out.haResScattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HaEsScattered:
                        out.haEsScattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560Unscattered:
                        out.heII6560Unscattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560ResScattered:
                        out.heII6560ResScattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560EsScattered:
                        out.heII6560EsScattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::ContinuumTransmitted:
                        out.continuumTotal += channelSum;
                        break;
                    case ProvenanceChannel::OtherLines:
                        out.otherLinesTotal += channelSum;
                        break;
                }
            }
        }
    }
    line_provenance::FinalizeBounds(out);
    return out;
}

LineProvenanceObserverTally::ProvenanceBounds
LineProvenanceObserverTally::computeBounds(std::size_t observerIndex,
                                           double tMin,
                                           double tMax,
                                           double vMinKmS,
                                           double vMaxKmS) const
{
    if (observerIndex >= numObservers_)
        throw UniversalError("LineProvenanceObserverTally::computeBounds: invalid observerIndex");
    if (!std::isfinite(tMin) || !std::isfinite(tMax) || tMax < tMin ||
        !std::isfinite(vMinKmS) || !std::isfinite(vMaxKmS) || vMaxKmS < vMinKmS)
        throw UniversalError("LineProvenanceObserverTally::computeBounds: invalid window");

    ProvenanceBounds out{};
    for (std::size_t t = 0; t < numTimeBins_; ++t) {
        double const tFrac = line_provenance::IntervalOverlapFraction(
            config_.timeEdges[t], config_.timeEdges[t + 1], tMin, tMax);
        if (!(tFrac > 0.0))
            continue;
        for (std::size_t v = 0; v < numVelocityBins_; ++v) {
            double const vFrac = line_provenance::IntervalOverlapFraction(
                config_.velocityEdgesKmS[v], config_.velocityEdgesKmS[v + 1], vMinKmS, vMaxKmS);
            if (!(vFrac > 0.0))
                continue;
            double const weightFrac = tFrac * vFrac;
            std::size_t const specIdx = spectrumFlatIndex(observerIndex, t, v);
            out.allChannelsTotal += weightFrac * totalSpectrum_[specIdx];
            out.stokesQ += weightFrac * stokesQ_[specIdx];
            out.stokesU += weightFrac * stokesU_[specIdx];

            for (std::size_t c = 0; c < kProvenanceChannels; ++c) {
                ProvenanceChannel const ch = static_cast<ProvenanceChannel>(c);
                std::size_t const base = fateChannelFlatIndex(observerIndex, t, v, c, 0);
                double channelSum = 0.0;
                for (std::size_t k = 0; k < kFateClasses; ++k) {
                    double const val = weightFrac * fateChannelData_[base + k];
                    channelSum += val;
                    if (line_provenance::IsHAlphaChannel(ch))
                        out.haByFate[k] += val;
                    else if (line_provenance::IsHeII6560Channel(ch))
                        out.heII6560ByFate[k] += val;
                }
                switch (ch) {
                    case ProvenanceChannel::HaUnscattered:
                        out.haUnscattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HaResScattered:
                        out.haResScattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HaEsScattered:
                        out.haEsScattered += channelSum;
                        out.haTotal += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560Unscattered:
                        out.heII6560Unscattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560ResScattered:
                        out.heII6560ResScattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::HeII6560EsScattered:
                        out.heII6560EsScattered += channelSum;
                        out.heII6560Total += channelSum;
                        break;
                    case ProvenanceChannel::ContinuumTransmitted:
                        out.continuumTotal += channelSum;
                        break;
                    case ProvenanceChannel::OtherLines:
                        out.otherLinesTotal += channelSum;
                        break;
                }
            }
        }
    }
    line_provenance::FinalizeBounds(out);
    return out;
}

std::vector<LineProvenanceObserverTally::ProvenanceBounds>
LineProvenanceObserverTally::computeBoundsPerVelocityBinForBinRange(std::size_t observerIndex,
                                                                    std::size_t tBinBegin,
                                                                    std::size_t tBinEnd) const
{
    std::vector<ProvenanceBounds> perBin(numVelocityBins_);
    for (std::size_t v = 0; v < numVelocityBins_; ++v)
        perBin[v] = computeBoundsForBinRange(observerIndex, tBinBegin, tBinEnd, v, v + 1);
    return perBin;
}

std::vector<LineProvenanceObserverTally::ProvenanceBounds>
LineProvenanceObserverTally::computeBoundsPerVelocityBin(std::size_t observerIndex,
                                                         double tMin,
                                                         double tMax) const
{
    std::vector<ProvenanceBounds> perBin(numVelocityBins_);
    for (std::size_t v = 0; v < numVelocityBins_; ++v) {
        perBin[v] = computeBounds(
            observerIndex, tMin, tMax, config_.velocityEdgesKmS[v], config_.velocityEdgesKmS[v + 1]);
    }
    return perBin;
}

std::vector<double> LineProvenanceObserverTally::computeVelocityProfile(std::size_t observerIndex,
                                                                        std::size_t tBinBegin,
                                                                        std::size_t tBinEnd) const
{
    if (observerIndex >= numObservers_ || tBinBegin > tBinEnd || tBinEnd > numTimeBins_)
        throw UniversalError("LineProvenanceObserverTally::computeVelocityProfile: invalid arguments");
    std::vector<double> profile(numVelocityBins_, 0.0);
    for (std::size_t t = tBinBegin; t < tBinEnd; ++t) {
        for (std::size_t v = 0; v < numVelocityBins_; ++v)
            profile[v] += totalSpectrum_[spectrumFlatIndex(observerIndex, t, v)];
    }
    return profile;
}

std::vector<double> LineProvenanceObserverTally::computeChannelVelocityProfile(std::size_t observerIndex,
                                                                               ProvenanceChannel channel,
                                                                               std::size_t tBinBegin,
                                                                               std::size_t tBinEnd) const
{
    if (observerIndex >= numObservers_ || tBinBegin > tBinEnd || tBinEnd > numTimeBins_)
        throw UniversalError("LineProvenanceObserverTally::computeChannelVelocityProfile: invalid arguments");
    std::size_t const c = static_cast<std::size_t>(channel);
    std::vector<double> profile(numVelocityBins_, 0.0);
    for (std::size_t t = tBinBegin; t < tBinEnd; ++t) {
        for (std::size_t v = 0; v < numVelocityBins_; ++v) {
            std::size_t const base = fateChannelFlatIndex(observerIndex, t, v, c, 0);
            for (std::size_t k = 0; k < kFateClasses; ++k)
                profile[v] += fateChannelData_[base + k];
        }
    }
    return profile;
}

std::vector<double> LineProvenanceObserverTally::computeFateVelocityProfile(std::size_t observerIndex,
                                                                            FateClass fate,
                                                                            std::size_t tBinBegin,
                                                                            std::size_t tBinEnd) const
{
    if (observerIndex >= numObservers_ || tBinBegin > tBinEnd || tBinEnd > numTimeBins_)
        throw UniversalError("LineProvenanceObserverTally::computeFateVelocityProfile: invalid arguments");
    std::size_t const k = static_cast<std::size_t>(fate);
    std::vector<double> profile(numVelocityBins_, 0.0);
    for (std::size_t t = tBinBegin; t < tBinEnd; ++t) {
        for (std::size_t v = 0; v < numVelocityBins_; ++v) {
            for (std::size_t c = 0; c < kProvenanceChannels; ++c)
                profile[v] += fateChannelData_[fateChannelFlatIndex(observerIndex, t, v, c, k)];
        }
    }
    return profile;
}

std::vector<double> LineProvenanceObserverTally::computeTimeLightCurve(std::size_t observerIndex) const
{
    if (observerIndex >= numObservers_)
        throw UniversalError("LineProvenanceObserverTally::computeTimeLightCurve: invalid observerIndex");
    std::vector<double> curve(numTimeBins_, 0.0);
    for (std::size_t t = 0; t < numTimeBins_; ++t) {
        for (std::size_t v = 0; v < numVelocityBins_; ++v)
            curve[t] += totalSpectrum_[spectrumFlatIndex(observerIndex, t, v)];
    }
    return curve;
}

double LineProvenanceObserverTally::maxFateChannelSumResidual() const
{
    double maxResidual = 0.0;
    std::size_t const spectrumSize = numObservers_ * numTimeBins_ * numVelocityBins_;
    for (std::size_t s = 0; s < spectrumSize; ++s) {
        std::size_t const base = s * kProvenanceChannels * kFateClasses;
        double sum = 0.0;
        for (std::size_t i = 0; i < kProvenanceChannels * kFateClasses; ++i)
            sum += fateChannelData_[base + i];
        double const absTotal = std::abs(totalSpectrum_[s]);
        double const rel = (absTotal > 0.0)
            ? std::abs(sum - totalSpectrum_[s]) / absTotal
            : std::abs(sum - totalSpectrum_[s]);
        if (rel > maxResidual)
            maxResidual = rel;
    }
    return maxResidual;
}

void LineProvenanceObserverTally::clear()
{
    std::fill(fateChannelData_.begin(), fateChannelData_.end(), 0.0);
    std::fill(totalSpectrum_.begin(), totalSpectrum_.end(), 0.0);
    std::fill(totalWeightSq_.begin(), totalWeightSq_.end(), 0.0);
    std::fill(stokesQ_.begin(), stokesQ_.end(), 0.0);
    std::fill(stokesU_.begin(), stokesU_.end(), 0.0);
    std::fill(channelStokesQ_.begin(), channelStokesQ_.end(), 0.0);
    std::fill(channelStokesU_.begin(), channelStokesU_.end(), 0.0);
    std::fill(binCounts_.begin(), binCounts_.end(), 0);
    totalRecordedCount_ = 0;
    excludedFleckCount_ = 0;
    excludedFleckEnergy_ = 0.0;
    outOfTimeRangeCount_ = 0;
    outOfTimeRangeEnergy_ = 0.0;
    outOfVelocityRangeCount_ = 0;
    outOfVelocityRangeEnergy_ = 0.0;
}

void LineProvenanceObserverTally::checkCompatible(LineProvenanceObserverTally const& other) const
{
    if (numObservers_ != other.numObservers_ ||
        numTimeBins_ != other.numTimeBins_ ||
        numVelocityBins_ != other.numVelocityBins_ ||
        fateChannelData_.size() != other.fateChannelData_.size())
        throw UniversalError("LineProvenanceObserverTally: incompatible tally shapes");
}

void LineProvenanceObserverTally::add(LineProvenanceObserverTally const& other)
{
    checkCompatible(other);
    for (std::size_t i = 0; i < fateChannelData_.size(); ++i)
        fateChannelData_[i] += other.fateChannelData_[i];
    for (std::size_t i = 0; i < totalSpectrum_.size(); ++i) {
        totalSpectrum_[i] += other.totalSpectrum_[i];
        totalWeightSq_[i] += other.totalWeightSq_[i];
        stokesQ_[i] += other.stokesQ_[i];
        stokesU_[i] += other.stokesU_[i];
        binCounts_[i] += other.binCounts_[i];
    }
    for (std::size_t i = 0; i < channelStokesQ_.size(); ++i) {
        channelStokesQ_[i] += other.channelStokesQ_[i];
        channelStokesU_[i] += other.channelStokesU_[i];
    }
    totalRecordedCount_ += other.totalRecordedCount_;
    excludedFleckCount_ += other.excludedFleckCount_;
    excludedFleckEnergy_ += other.excludedFleckEnergy_;
    outOfTimeRangeCount_ += other.outOfTimeRangeCount_;
    outOfTimeRangeEnergy_ += other.outOfTimeRangeEnergy_;
    outOfVelocityRangeCount_ += other.outOfVelocityRangeCount_;
    outOfVelocityRangeEnergy_ += other.outOfVelocityRangeEnergy_;
}

#ifdef RICH_MPI
void LineProvenanceObserverTally::mpiReduceToRank0(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    line_provenance::ChunkedMpiReduceDouble(fateChannelData_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(totalSpectrum_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(totalWeightSq_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(stokesQ_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(stokesU_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(channelStokesQ_, false, comm);
    line_provenance::ChunkedMpiReduceDouble(channelStokesU_, false, comm);
    line_provenance::ChunkedMpiReduceUInt64(binCounts_, false, comm);

    std::array<std::uint64_t, 4> countsSend = {
        totalRecordedCount_, excludedFleckCount_, outOfTimeRangeCount_, outOfVelocityRangeCount_};
    std::array<std::uint64_t, 4> countsRecv = {0, 0, 0, 0};
    MPI_Reduce(countsSend.data(), rank == 0 ? countsRecv.data() : nullptr,
               static_cast<int>(countsSend.size()), MPI_UINT64_T, MPI_SUM, 0, comm);
    if (rank == 0) {
        totalRecordedCount_ = countsRecv[0];
        excludedFleckCount_ = countsRecv[1];
        outOfTimeRangeCount_ = countsRecv[2];
        outOfVelocityRangeCount_ = countsRecv[3];
    }

    std::array<double, 3> scalarsSend = {
        excludedFleckEnergy_, outOfTimeRangeEnergy_, outOfVelocityRangeEnergy_};
    std::array<double, 3> scalarsRecv = {0.0, 0.0, 0.0};
    MPI_Reduce(scalarsSend.data(), rank == 0 ? scalarsRecv.data() : nullptr,
               static_cast<int>(scalarsSend.size()), MPI_DOUBLE, MPI_SUM, 0, comm);
    if (rank == 0) {
        excludedFleckEnergy_ = scalarsRecv[0];
        outOfTimeRangeEnergy_ = scalarsRecv[1];
        outOfVelocityRangeEnergy_ = scalarsRecv[2];
    }
}

void LineProvenanceObserverTally::mpiAllReduce(MPI_Comm comm)
{
    line_provenance::ChunkedMpiReduceDouble(fateChannelData_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(totalSpectrum_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(totalWeightSq_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(stokesQ_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(stokesU_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(channelStokesQ_, true, comm);
    line_provenance::ChunkedMpiReduceDouble(channelStokesU_, true, comm);
    line_provenance::ChunkedMpiReduceUInt64(binCounts_, true, comm);

    std::array<std::uint64_t, 4> countsSend = {
        totalRecordedCount_, excludedFleckCount_, outOfTimeRangeCount_, outOfVelocityRangeCount_};
    std::array<std::uint64_t, 4> countsRecv = {0, 0, 0, 0};
    MPI_Allreduce(countsSend.data(), countsRecv.data(),
                  static_cast<int>(countsSend.size()), MPI_UINT64_T, MPI_SUM, comm);
    totalRecordedCount_ = countsRecv[0];
    excludedFleckCount_ = countsRecv[1];
    outOfTimeRangeCount_ = countsRecv[2];
    outOfVelocityRangeCount_ = countsRecv[3];

    std::array<double, 3> scalarsSend = {
        excludedFleckEnergy_, outOfTimeRangeEnergy_, outOfVelocityRangeEnergy_};
    std::array<double, 3> scalarsRecv = {0.0, 0.0, 0.0};
    MPI_Allreduce(scalarsSend.data(), scalarsRecv.data(),
                  static_cast<int>(scalarsSend.size()), MPI_DOUBLE, MPI_SUM, comm);
    excludedFleckEnergy_ = scalarsRecv[0];
    outOfTimeRangeEnergy_ = scalarsRecv[1];
    outOfVelocityRangeEnergy_ = scalarsRecv[2];
}
#endif
