#ifndef RICH_LINE_PROVENANCE_OBSERVER_TALLY_HPP
#define RICH_LINE_PROVENANCE_OBSERVER_TALLY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "3D/elementary/Vector3D.hpp"
#include "SphericalObserver.hpp"
#include "monte/radiation/observer/Observer.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace line_provenance
{

// Exact CGS physical constants matching STORM (units.hpp) and frozen_protocol.json.
static constexpr double kSpeedOfLight = 2.99792458000e10;       // [cm/s]
static constexpr double kPlanckConstant = 6.62607015e-27;       // [erg*s]
static constexpr double kAngstromToCm = 1.0e-8;                 // [cm/Angstrom]
static constexpr double kKmPerSecToCmPerSec = 1.0e5;            // [cm/s per km/s]
static constexpr double kPi = 3.1415926535897932384626433832795;

// Locked vacuum and air rest wavelengths [Angstrom] (frozen_protocol.json).
static constexpr double kHAlphaVacAngstrom = 6564.614;
static constexpr double kHAlphaAirAngstrom = 6562.801;
static constexpr double kHeII6560VacAngstrom = 6561.91;
static constexpr double kHeII6560AirAngstrom = 6560.10;
static constexpr double kHeII4686VacAngstrom = 4687.02;
static constexpr double kHeII4686AirAngstrom = 4685.70;

// Mutually exclusive, collectively exhaustive gas fate classes matching
// frozen_protocol.json (sorted alphabetically to mirror PassiveFateTracers).
enum class FateClass : std::size_t
{
    Cap = 0, // fate_cap: companion capture
    Esc = 1, // fate_esc: escaping CSM
    Inj = 2, // fate_inj: post-fork boundary inflow
    Int = 3, // fate_int: initial stellar interior / ejecta
    Ret = 4, // fate_ret: returning CSM
    Unk = 5  // fate_unk: unresolved / disputed / numerical floor
};

static constexpr std::size_t kFateClasses = 6;
using FateWeights = std::array<double, kFateClasses>;

char const* FateClassName(FateClass cls);
FateClass FateClassFromName(std::string const& name);
FateWeights ValidateAndNormalizeFateWeights(FateWeights const& weights);

// Physical emission species/line family carried by a photon packet.
enum class LineSpecies : std::uint8_t
{
    HAlpha = 0,
    HeII6560 = 1,
    Continuum = 2,
    OtherLine = 3
};

// Radiative-transfer scattering channel since net physical creation.
enum class ScatterChannel : std::uint8_t
{
    Direct = 0,            // unscattered since creation
    Resonant = 1,          // >= 1 resonant line scatter, 0 electron scatters
    ElectronScattered = 2  // >= 1 thermal electron scatter (regardless of resonant scatters)
};

// Creation/re-emission physical mechanism tag (used for strict Fleck exclusion).
enum class EmissionTag : std::uint8_t
{
    PhysicalRecombination = 0,
    PhysicalCollisional = 1,
    PhysicalThermalLine = 2,
    PhysicalContinuum = 3,
    FleckEffectiveScatter = 4, // IMC numerical (1-f) effective scattering artifact
    FleckPseudoEmission = 5    // IMC numerical pseudo-emission artifact
};

inline constexpr bool IsFleckPseudoEmission(EmissionTag tag) noexcept
{
    return tag == EmissionTag::FleckEffectiveScatter ||
           tag == EmissionTag::FleckPseudoEmission;
}

// Disjoint spectral channels recorded in LineProvenanceObserverTally
// (R_SPECIFICATION_AND_DECISION_RULES.md §2.2).
enum class ProvenanceChannel : std::size_t
{
    HaUnscattered = 0,        // ha_unscattered
    HaResScattered = 1,       // ha_res_scattered
    HaEsScattered = 2,        // ha_es_scattered
    HeII6560Unscattered = 3,  // heii6560_unscattered
    HeII6560ResScattered = 4, // heii6560_res_scattered
    HeII6560EsScattered = 5,  // heii6560_es_scattered
    ContinuumTransmitted = 6, // continuum_transmitted
    OtherLines = 7            // other_lines
};

static constexpr std::size_t kProvenanceChannels = 8;

char const* ProvenanceChannelName(ProvenanceChannel channel);
ProvenanceChannel MakeProvenanceChannel(LineSpecies species, ScatterChannel scatter);

inline constexpr bool IsHAlphaChannel(ProvenanceChannel channel) noexcept
{
    return channel == ProvenanceChannel::HaUnscattered ||
           channel == ProvenanceChannel::HaResScattered ||
           channel == ProvenanceChannel::HaEsScattered;
}

inline constexpr bool IsHeII6560Channel(ProvenanceChannel channel) noexcept
{
    return channel == ProvenanceChannel::HeII6560Unscattered ||
           channel == ProvenanceChannel::HeII6560ResScattered ||
           channel == ProvenanceChannel::HeII6560EsScattered;
}

// Doppler-shift kinematic convention for directional peel-off.
enum class DopplerModel : std::uint8_t
{
    // Exact special-relativistic boost: nu_lab = nu_co / (gamma * (1 - beta . n_hat)).
    RelativisticExact = 0,
    // Pure longitudinal relativistic shift (no transverse gamma redshift):
    // nu_lab = nu_co * sqrt((1 + beta_par) / (1 - beta_par)), giving exact
    // Delta v = -v . n_hat for arbitrary 3D velocity vectors.
    LongitudinalExact = 1
};

double WavelengthAngstromToEnergyErg(double lambdaAngstrom,
                                     double lightSpeed = kSpeedOfLight);
double EnergyErgToWavelengthAngstrom(double energyErg,
                                     double lightSpeed = kSpeedOfLight);

// Exact special-relativistic Doppler factor delta = 1 / (gamma * (1 - beta . n_hat))
// for a parcel moving at gasVelocity observed along unit direction observerDir.
double RelativisticDopplerFactor(Vector3D const& gasVelocity,
                                 Vector3D const& observerDir,
                                 double lightSpeed = kSpeedOfLight);

// Boost comoving photon energy h*nu_co [erg] into the lab frame along observerDir.
double ComovingToLabEnergy(double comovingEnergyErg,
                           Vector3D const& gasVelocity,
                           Vector3D const& observerDir,
                           DopplerModel model = DopplerModel::RelativisticExact,
                           double lightSpeed = kSpeedOfLight);

// Relativistic Doppler velocity [km/s] (R_SPECIFICATION_AND_DECISION_RULES.md §4.2):
//   Delta v / c = ((lambda/lambda_0)^2 - 1) / ((lambda/lambda_0)^2 + 1)
//               = ((E_0/E_lab)^2 - 1) / ((E_0/E_lab)^2 + 1).
// Negative Delta v is blueshift (gas approaching observer).
double EnergyToRelativisticVelocityKmS(double labEnergyErg,
                                       double restEnergyErg,
                                       double lightSpeed = kSpeedOfLight);

double RelativisticVelocityKmSToEnergy(double velocityKmS,
                                       double restEnergyErg,
                                       double lightSpeed = kSpeedOfLight);

// Sky-frame reference unit vector e1 perpendicular to observerDir (IAU/STORM convention).
Vector3D ComputeSkyBasis(Vector3D const& observerDir,
                         Vector3D const& referenceAxis = Vector3D(0.0, 0.0, 1.0),
                         Vector3D const& fallbackAxis = Vector3D(1.0, 0.0, 0.0));

// Rotate fractional linear Stokes (qIn, uIn) from packet basis polBasis into sky basis skyE1.
bool ProjectStokesToSkyFrame(double qIn,
                             double uIn,
                             Vector3D const& polBasis,
                             Vector3D const& propagationDir,
                             Vector3D const& skyE1,
                             double& qSkyOut,
                             double& uSkyOut);

// Chandrasekhar Rayleigh/Thomson phase weight (normalized so integral dOmega/(4*pi) Phi == 1
// for unpolarized light) and outgoing fractional Stokes (outQ, outU) in scattering-plane
// normal basis outBasis.
void ThomsonPhaseWeightAndStokes(Vector3D const& incomingDir,
                                 Vector3D const& observerDir,
                                 double inQ,
                                 double inU,
                                 Vector3D const& inBasis,
                                 bool inPolInitialized,
                                 double& outPhaseWeight,
                                 double& outQ,
                                 double& outU,
                                 Vector3D& outBasis);

// Creation-parcel provenance state carried by a line or continuum photon packet.
// Creation fate weights are locked at net physical creation and strictly preserved
// across subsequent resonant and thermal electron scatterings.
struct LinePacketProvenance
{
    LineSpecies species = LineSpecies::HAlpha;
    ScatterChannel scatterChannel = ScatterChannel::Direct;
    EmissionTag emissionTag = EmissionTag::PhysicalRecombination;
    std::size_t creationCellID = std::numeric_limits<std::size_t>::max();
    FateWeights creationFateWeights = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    std::uint32_t resonantScatterCount = 0;
    std::uint32_t electronScatterCount = 0;
    std::uint32_t fleckEffectiveScatterCount = 0;
    bool isFleckPseudoEmission = false;

    static LinePacketProvenance CreatePhysical(LineSpecies speciesIn,
                                               EmissionTag tagIn,
                                               std::size_t creationCellIDIn,
                                               FateWeights const& fateWeightsIn);

    static LinePacketProvenance CreateFleckPseudoEmission(LineSpecies speciesIn,
                                                          std::size_t creationCellIDIn,
                                                          FateWeights const& fateWeightsIn,
                                                          EmissionTag fleckTag = EmissionTag::FleckPseudoEmission);

    // Resonant H-alpha (2->3->2) or He II line scattering: preserves creation fate & cell ID,
    // updates channel Direct -> Resonant (retaining ElectronScattered if already set).
    void recordResonantScattering() noexcept;

    // Thermal electron scattering: preserves creation fate & cell ID, sets ElectronScattered.
    void recordElectronScattering() noexcept;

    // IMC numerical (1-f) effective scattering encountered by an already-physical packet:
    // NEVER resets creation provenance and NEVER promotes physical scattering channel.
    void recordFleckEffectiveScattering() noexcept;

    bool isExcludedFleck() const noexcept
    {
        return isFleckPseudoEmission || IsFleckPseudoEmission(emissionTag);
    }

    ProvenanceChannel provenanceChannel() const noexcept
    {
        return MakeProvenanceChannel(species, scatterChannel);
    }

#ifdef RICH_MPI
    std::size_t dump(Serializer* serializer) const;
    std::size_t load(const Serializer* serializer, std::size_t byteOffset);
#endif
};

// Input event for the directional peel-off next-event estimator.
struct PeelOffEvent
{
    Vector3D position = Vector3D(0.0, 0.0, 0.0);    // r_emit [cm]
    Vector3D gasVelocity = Vector3D(0.0, 0.0, 0.0); // v_gas [cm/s]
    double emissionTime = 0.0;                      // t_emit [s]
    double comovingEnergyErg = 0.0;                 // h*nu_co [erg]
    double emittedWeight = 0.0;                     // L_emit [erg/s] or E_emit [erg]
    double phaseWeight = 1.0;                       // normalized phase function Phi (1 for isotropic)
    double splitFactor = 1.0;                       // variance lineage factor k >= 1
    double stokesQ = 0.0;                           // fractional q = Q/I in polBasis
    double stokesU = 0.0;                           // fractional u = U/I in polBasis
    Vector3D polBasis = Vector3D(0.0, 0.0, 0.0);
    bool polarizationInitialized = false;
    LinePacketProvenance provenance{};
};

// Deterministic evaluation of one peel-off contribution toward observerIndex.
struct PeelOffContribution
{
    std::size_t observerIndex = 0;
    double arrivalTime = 0.0;     // t_obs [s]
    double labEnergyErg = 0.0;    // h*nu_lab [erg]
    double velocityKmS = 0.0;     // observer-frame relativistic Delta v [km/s]
    double dopplerFactor = 1.0;   // delta_Dop
    double opticalDepth = 0.0;    // tau_LOS
    double observedWeight = 0.0;  // exp(-tau_LOS) * phaseWeight * emittedWeight / (4*pi) [* delta^3 if beaming]
    double skyStokesQ = 0.0;      // signed sky-frame Stokes Q contribution
    double skyStokesU = 0.0;      // signed sky-frame Stokes U contribution
    bool excludedFleck = false;
};

// Exact [R_low, R_high] and [R_blend,low, R_blend,high] bounds integrated over an
// observer arrival-time window and spectral velocity window (protocol §3).
struct ProvenanceBounds
{
    FateWeights haByFate{};
    double haTotal = 0.0;
    double haUnscattered = 0.0;
    double haResScattered = 0.0;
    double haEsScattered = 0.0;

    FateWeights heII6560ByFate{};
    double heII6560Total = 0.0;
    double heII6560Unscattered = 0.0;
    double heII6560ResScattered = 0.0;
    double heII6560EsScattered = 0.0;

    double continuumTotal = 0.0;
    double otherLinesTotal = 0.0;
    double allChannelsTotal = 0.0;

    double stokesQ = 0.0;
    double stokesU = 0.0;

    double R_low = 0.0;
    double R_high = 0.0;
    bool validHa = false;

    double R_blend_low = 0.0;
    double R_blend_high = 0.0;
    bool validBlend = false;
};

} // namespace line_provenance

// Dedicated creation-parcel line provenance & observer-clock spectral tally (Steps 6.1-6.3).
// Stores flat contiguous arrays indexed by (observer, arrival_time_bin, velocity_bin,
// channel, fate_class) so multi-rank MPI reductions execute cleanly in a single reduction pass.
class LineProvenanceObserverTally
{
public:
    using FateClass = line_provenance::FateClass;
    using FateWeights = line_provenance::FateWeights;
    using LineSpecies = line_provenance::LineSpecies;
    using ScatterChannel = line_provenance::ScatterChannel;
    using EmissionTag = line_provenance::EmissionTag;
    using ProvenanceChannel = line_provenance::ProvenanceChannel;
    using DopplerModel = line_provenance::DopplerModel;
    using LinePacketProvenance = line_provenance::LinePacketProvenance;
    using PeelOffEvent = line_provenance::PeelOffEvent;
    using PeelOffContribution = line_provenance::PeelOffContribution;
    using ProvenanceBounds = line_provenance::ProvenanceBounds;

    static constexpr std::size_t kFateClasses = line_provenance::kFateClasses;
    static constexpr std::size_t kProvenanceChannels = line_provenance::kProvenanceChannels;

    struct Config
    {
        std::vector<Vector3D> observerDirections;
        std::vector<double> timeEdges;          // size = numTimeBins + 1 [s]
        std::vector<double> velocityEdgesKmS;   // size = numVelBins + 1 [km/s]
        Vector3D referenceOrigin = Vector3D(0.0, 0.0, 0.0);
        double referencePlaneOffset = 0.0;      // [cm], 0 = center plane, R_obs = front-cap plane
        double lightSpeed = line_provenance::kSpeedOfLight;
        double restEnergyErg = line_provenance::WavelengthAngstromToEnergyErg(
            line_provenance::kHAlphaVacAngstrom, line_provenance::kSpeedOfLight);
        DopplerModel dopplerModel = DopplerModel::RelativisticExact;
        bool applyRelativisticBeaming = false;
        Vector3D skyReferenceAxis = Vector3D(0.0, 0.0, 1.0);
        Vector3D skyFallbackAxis = Vector3D(1.0, 0.0, 0.0);
    };

    explicit LineProvenanceObserverTally(Config config);

    Config const& config() const { return config_; }
    std::size_t numObservers() const { return numObservers_; }
    std::size_t numTimeBins() const { return numTimeBins_; }
    std::size_t numVelocityBins() const { return numVelocityBins_; }
    std::vector<Vector3D> const& observerDirections() const { return config_.observerDirections; }
    std::vector<Vector3D> const& skyBases() const { return skyE1_; }
    std::vector<double> const& timeEdges() const { return config_.timeEdges; }
    std::vector<double> const& velocityEdgesKmS() const { return config_.velocityEdgesKmS; }

    std::size_t findNearestObserver(Vector3D const& direction) const;
    bool findTimeBin(double arrivalTime, std::size_t& binOut) const;
    bool findVelocityBin(double velocityKmS, std::size_t& binOut) const;

    // Retarded observer arrival time relative to configured referenceOrigin & referencePlaneOffset.
    double computeArrivalTime(double eventTime,
                              Vector3D const& eventPosition,
                              Vector3D const& propagationDirection) const;

    // Deterministic directional peel-off next-event evaluation toward observerIndex.
    PeelOffContribution evaluatePeelOff(PeelOffEvent const& event,
                                        std::size_t observerIndex,
                                        double tauLOS,
                                        double phaseWeightOverride = -1.0) const;

    // Evaluate and record one directional peel-off contribution into the tally.
    // Fleck pseudo-emissions are strictly excluded (contribute 0.0 to all provenance bins).
    PeelOffContribution recordPeelOff(PeelOffEvent const& event,
                                      std::size_t observerIndex,
                                      double tauLOS,
                                      double phaseWeightOverride = -1.0);

    // Peel off an event simultaneously to every configured viewing direction n_hat.
    // tauLosCallback(observerIndex, position, observerUnitDir, labEnergyErg) returns tau_LOS >= 0.
    using TauLosCallback = std::function<double(std::size_t, Vector3D const&, Vector3D const&, double)>;
    void recordPeelOffAllObservers(PeelOffEvent const& event,
                                   TauLosCallback const& tauLosCallback);

    // Record a direct observer-sphere crossing (using rec.crossingTime & rec.crossingPoint & rec.direction).
    void recordDirectCrossing(::ObserverCrossingRecord const& rec,
                              LinePacketProvenance const& provenance);
    void recordDirectCrossing(STORM::ObserverCrossingRecord<Vector3D> const& rec,
                              LinePacketProvenance const& provenance);

    // Low-level recording entry point (strictly enforces Fleck exclusion and simplex invariance).
    void recordSample(std::size_t observerIndex,
                      double arrivalTime,
                      double labEnergyErg,
                      double weight,
                      double splitFactor,
                      LinePacketProvenance const& provenance,
                      double skyStokesQ = 0.0,
                      double skyStokesU = 0.0);

    // Element accessors.
    double fateChannelValue(std::size_t obs,
                            std::size_t tBin,
                            std::size_t vBin,
                            ProvenanceChannel channel,
                            FateClass fate) const;
    double totalValue(std::size_t obs, std::size_t tBin, std::size_t vBin) const;
    double totalWeightSqValue(std::size_t obs, std::size_t tBin, std::size_t vBin) const;
    double stokesQValue(std::size_t obs, std::size_t tBin, std::size_t vBin) const;
    double stokesUValue(std::size_t obs, std::size_t tBin, std::size_t vBin) const;
    double channelStokesQValue(std::size_t obs,
                               std::size_t tBin,
                               std::size_t vBin,
                               ProvenanceChannel channel) const;
    double channelStokesUValue(std::size_t obs,
                               std::size_t tBin,
                               std::size_t vBin,
                               ProvenanceChannel channel) const;
    std::uint64_t binCount(std::size_t obs, std::size_t tBin, std::size_t vBin) const;

    // Provenance interval bounds [R_low, R_high] and [R_blend,low, R_blend,high].
    ProvenanceBounds computeBoundsForBinRange(std::size_t observerIndex,
                                              std::size_t tBinBegin,
                                              std::size_t tBinEnd,
                                              std::size_t vBinBegin,
                                              std::size_t vBinEnd) const;

    ProvenanceBounds computeBounds(std::size_t observerIndex,
                                   double tMin,
                                   double tMax,
                                   double vMinKmS = -150.0,
                                   double vMaxKmS = 150.0) const;

    std::vector<ProvenanceBounds> computeBoundsPerVelocityBinForBinRange(std::size_t observerIndex,
                                                                         std::size_t tBinBegin,
                                                                         std::size_t tBinEnd) const;

    std::vector<ProvenanceBounds> computeBoundsPerVelocityBin(std::size_t observerIndex,
                                                              double tMin,
                                                              double tMax) const;

    // Spectral velocity profiles and arrival-time light curves.
    std::vector<double> computeVelocityProfile(std::size_t observerIndex,
                                               std::size_t tBinBegin,
                                               std::size_t tBinEnd) const;
    std::vector<double> computeChannelVelocityProfile(std::size_t observerIndex,
                                                      ProvenanceChannel channel,
                                                      std::size_t tBinBegin,
                                                      std::size_t tBinEnd) const;
    std::vector<double> computeFateVelocityProfile(std::size_t observerIndex,
                                                   FateClass fate,
                                                   std::size_t tBinBegin,
                                                   std::size_t tBinEnd) const;
    std::vector<double> computeTimeLightCurve(std::size_t observerIndex) const;

    // Conservation & diagnostic accessors.
    double maxFateChannelSumResidual() const;
    std::uint64_t totalRecordedCount() const { return totalRecordedCount_; }
    std::uint64_t excludedFleckCount() const { return excludedFleckCount_; }
    double excludedFleckEnergy() const { return excludedFleckEnergy_; }
    std::uint64_t outOfTimeRangeCount() const { return outOfTimeRangeCount_; }
    double outOfTimeRangeEnergy() const { return outOfTimeRangeEnergy_; }
    std::uint64_t outOfVelocityRangeCount() const { return outOfVelocityRangeCount_; }
    double outOfVelocityRangeEnergy() const { return outOfVelocityRangeEnergy_; }

    void clear();
    void add(LineProvenanceObserverTally const& other);

#ifdef RICH_MPI
    void mpiReduceToRank0(MPI_Comm comm = MPI_COMM_WORLD);
    void mpiAllReduce(MPI_Comm comm = MPI_COMM_WORLD);
#else
    void mpiReduceToRank0() {}
    void mpiAllReduce() {}
#endif

private:
    std::size_t spectrumFlatIndex(std::size_t obs, std::size_t tBin, std::size_t vBin) const noexcept;
    std::size_t channelFlatIndex(std::size_t obs,
                                 std::size_t tBin,
                                 std::size_t vBin,
                                 std::size_t channel) const noexcept;
    std::size_t fateChannelFlatIndex(std::size_t obs,
                                     std::size_t tBin,
                                     std::size_t vBin,
                                     std::size_t channel,
                                     std::size_t fate) const noexcept;
    void checkCompatible(LineProvenanceObserverTally const& other) const;

    Config config_;
    std::size_t numObservers_ = 0;
    std::size_t numTimeBins_ = 0;
    std::size_t numVelocityBins_ = 0;
    std::vector<Vector3D> skyE1_;

    // Flat contiguous tallies for single-pass MPI reduction.
    std::vector<double> fateChannelData_;  // [O * T * V * C * F]
    std::vector<double> totalSpectrum_;    // [O * T * V]
    std::vector<double> totalWeightSq_;    // [O * T * V]
    std::vector<double> stokesQ_;          // [O * T * V]
    std::vector<double> stokesU_;          // [O * T * V]
    std::vector<double> channelStokesQ_;   // [O * T * V * C]
    std::vector<double> channelStokesU_;   // [O * T * V * C]
    std::vector<std::uint64_t> binCounts_; // [O * T * V]

    std::uint64_t totalRecordedCount_ = 0;
    std::uint64_t excludedFleckCount_ = 0;
    double excludedFleckEnergy_ = 0.0;
    std::uint64_t outOfTimeRangeCount_ = 0;
    double outOfTimeRangeEnergy_ = 0.0;
    std::uint64_t outOfVelocityRangeCount_ = 0;
    double outOfVelocityRangeEnergy_ = 0.0;
};

#endif // RICH_LINE_PROVENANCE_OBSERVER_TALLY_HPP
