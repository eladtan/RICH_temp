#ifndef RICH_MULTI_SNAPSHOT_LINE_DRIVER_HPP
#define RICH_MULTI_SNAPSHOT_LINE_DRIVER_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "3D/elementary/Vector3D.hpp"
#include "LineProvenanceObserverTally.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace multi_snapshot_line
{

// CGS atomic constants matching frozen_protocol.json and inference/forward_model.py.
static constexpr double kProtonMassG = 1.67262192369e-24;       // [g]
static constexpr double kThomsonCrossSection = 6.65245873216e-25; // [cm^2]

// Case-B effective recombination rate coefficients [cm^3 / s]
// (Osterbrock & Ferland 2006 / Storey & Hummer 1995; matching inference/forward_model.py).
struct CaseBRecombinationRates
{
    double alphaHaEff = 0.0;
    double alphaHeII4686Eff = 0.0;
    double alphaHeII6560Eff = 0.0;
};

CaseBRecombinationRates ComputeCaseBRecombinationRates(double temperatureK);

// Local plasma emissivities and Thomson scattering opacity for one cell.
struct CellRadiationProperties
{
    double nElectron = 0.0;              // [cm^-3]
    double nHII = 0.0;                   // [cm^-3]
    double nHeIII = 0.0;                 // [cm^-3]
    double sigmaThomson = 0.0;           // [cm^-1]
    double alphaFreeFreeHa = 0.0;        // [cm^-1] H+He free-free true continuum absorption at H-alpha
    double emissivityHa = 0.0;           // [erg cm^-3 s^-1]
    double emissivityHeII6560 = 0.0;     // [erg cm^-3 s^-1]
    double emissivityHeII4686 = 0.0;     // [erg cm^-3 s^-1]
    double emissivityContinuum = 0.0;    // [erg cm^-3 s^-1]
};

// Per-cell hydro/ionization/fate input state for one snapshot frame.
struct SnapshotCellState
{
    std::size_t cellID = 0;
    Vector3D position = Vector3D(0.0, 0.0, 0.0);     // cell center r [cm]
    double volume = 0.0;                             // cell volume V [cm^3]
    double density = 0.0;                            // mass density rho [g/cm^3]
    double temperature = 0.0;                        // gas/electron temperature T [K]
    Vector3D velocity = Vector3D(0.0, 0.0, 0.0);     // gas bulk velocity v [cm/s]
    double electronFraction = 1.0;                   // x_e in [0, 1] relative to fully ionized H/He
    line_provenance::FateWeights fateFractions = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0}; // fate_cap..fate_unk

    // Optional physical overrides:
    double hydrogenMassFraction = 0.70;
    double heliumMassFraction = 0.28;
    double xHII = -1.0;                              // < 0 => auto from electronFraction
    double xHeIII = -1.0;                            // < 0 => auto from electronFraction & T
    double continuumEmissivity = 0.0;                // explicit volume continuum emissivity [erg cm^-3 s^-1]
    double resonantScatterFraction = 0.0;            // fraction of H-alpha/HeII tagged resonant-scattered
    double electronScatterFraction = -1.0;           // < 0 => auto 1 - exp(-tau_LOS) single-scatter split
    bool isFleckPseudoEmission = false;              // strictly excluded from creation-parcel provenance if true

    // Optional Stage 8A (RC-1A) radiation-field inputs (backward compatible: < 0 => absent in legacy snapshots):
    double radiationTemperature = -1.0;              // T_rad [K] derived from (rho * Erad / a_rad)^(1/4)
    double euvEnergyDensity54eV = -1.0;              // u_EUV [erg/cm^3] for h*nu >= 54.42 eV (GLOW groups 9..11)
};

// One time-stamped 3D snapshot slice in a multi-snapshot breakout sequence.
struct SnapshotFrame
{
    double time = 0.0;                               // snapshot lab-frame center time t_k [s]
    double dt = 0.0;                                 // frame duration [s] (<= 0 => auto from neighbor frames)
    double centralContinuumLuminosity = 0.0;         // unpolarized central continuum L_cont [erg/s]
    double photosphereRadius = 0.0;                  // opaque inner occultation radius R_phot [cm] (0 = off)
    Vector3D center = Vector3D(0.0, 0.0, 0.0);       // stellar/explosion center r_0 [cm]
    std::vector<SnapshotCellState> cells;            // local MPI rank's owned cells
};

// EUV photoionization equilibrium x_HeIII = R_pi / (R_pi + R_rec), floored by thermal Saha
// equilibrium at max(T_gas, T_rad). Returns a value in [0, 1].
double ComputePhotoionizedHeIIIFraction(SnapshotCellState const& cell,
                                        double nElectron,
                                        double xElectron);

CellRadiationProperties ComputeCellRadiationProperties(SnapshotCellState const& cell);

// Per-observer, per-arrival-time-bin summary exported into deterministic provenance JSON.
struct EpochProvenanceSummary
{
    std::size_t observerIndex = 0;
    std::size_t timeBinIndex = 0;
    double tStartSec = 0.0;
    double tEndSec = 0.0;
    double haCentroidKmS = 0.0;
    double heII4686CentroidKmS = 0.0;
    double continuumI = 0.0;
    double continuumQ = 0.0;
    double continuumU = 0.0;
    double totalI = 0.0;
    double totalQ = 0.0;
    double totalU = 0.0;
    double qFrac = 0.0;
    double uFrac = 0.0;
    line_provenance::ProvenanceBounds bounds{};
};

} // namespace multi_snapshot_line

// Multi-snapshot time-series line-emission & directional peel-off post-processing driver (Step 6.3).
// Renders a time series of 3D hydro/ionization/fate snapshots into observer-clocked H-alpha (+ He II 6560.1),
// He II 4685.7, and continuum Stokes (I, Q, U) spectra via LineProvenanceObserverTally, with MPI-invariant
// line-of-sight Thomson optical depth integration and deterministic JSON export for inference/.
class MultiSnapshotLineDriver
{
public:
    using SnapshotCellState = multi_snapshot_line::SnapshotCellState;
    using SnapshotFrame = multi_snapshot_line::SnapshotFrame;
    using EpochProvenanceSummary = multi_snapshot_line::EpochProvenanceSummary;

    struct Config
    {
        std::vector<Vector3D> observerDirections;
        std::vector<double> timeEdges;                 // observer arrival-time bin edges [s]
        std::vector<double> velocityEdgesKmS;          // H-alpha (+ He II 6560.1) velocity grid [km/s]
        std::vector<double> heII4686VelocityEdgesKmS;  // optional He II 4685.7 grid (empty => velocityEdgesKmS)
        Vector3D referenceOrigin = Vector3D(0.0, 0.0, 0.0);
        double referencePlaneOffset = 0.0;             // [cm]
        double lightSpeed = line_provenance::kSpeedOfLight;
        line_provenance::DopplerModel dopplerModel = line_provenance::DopplerModel::RelativisticExact;
        bool applyRelativisticBeaming = false;
        Vector3D skyReferenceAxis = Vector3D(0.0, 0.0, 1.0);
        Vector3D skyFallbackAxis = Vector3D(1.0, 0.0, 0.0);

        // Temporal quadrature and line-of-sight tau_es controls:
        std::size_t timeSubSamplesPerFrame = 8;        // sub-steps across [t_k - dt/2, t_k + dt/2]
        std::size_t losRadialBins = 64;                // radial shell fallback bins for huge meshes
        bool use3DLOSCellIntegration = true;           // exact 3D cell ray-sphere integration when <= max3DLOSCells
        std::size_t max3DLOSCells = 8192;
        double losMaxOpticalDepth = 50.0;
        bool includeCentralDirectContinuum = true;     // include unpolarized direct central continuum in I
        bool includeThomsonContinuumScattering = true; // include single-scattered central continuum Stokes (I,Q,U)
        // Stage 8A (RC-1F): track dynamic moving continuum photosphere r_phot(t) >= frame.photosphereRadius
        // where outward radial Thomson optical depth tau_es_out(r) == dynamicPhotosphereTauEs (default 2/3),
        // preventing opaque expanding ejecta shells (tau_in ~ 50-100) from crushing outer-CSM Stokes (Q, U)
        // while leaving line emission (H-alpha, He II) bit-for-bit unchanged.
        bool useDynamicPhotosphere = true;
        double dynamicPhotosphereTauEs = 2.0 / 3.0;
        double coreWindowVMinKmS = -150.0;
        double coreWindowVMaxKmS = 150.0;

        // Stage 8A (RC-1B): attenuate ES-wing photons by exact Rybicki-Lightman free-free
        // thermalization optical depth tau_* = sqrt(3 * tau_ff * (tau_ff + tau_es)) so
        // unshocked CSM (tau_* << 1) conserves ES-wing photons while deep opaque ejecta
        // (tau_* >> 1) thermalizes physically into the continuum. Set false for pure-scattering
        // (tau_abs == 0) photon-conservation benchmarks.
        bool includeFreeFreeThermalization = true;

        // Stage 8A (RC-1C) Balmer H-alpha escape probability beta_esc in (0, 1] (default 1.0 = optically thin Case B;
        // scales H-alpha emissivity only while leaving He II 4686 and He II 6560 unattenuated).
        double haEscapeProbability = 1.0;

        // Optional detected shock-breakout time t_breakout_s [s] recorded in output JSON metadata (< 0 => null).
        double breakoutTimeSec = -1.0;
    };

    explicit MultiSnapshotLineDriver(Config config);

    Config const& config() const { return config_; }
    LineProvenanceObserverTally const& hAlphaTally() const { return haTally_; }
    LineProvenanceObserverTally const& heII4686Tally() const { return heII4686Tally_; }
    std::size_t processedFrames() const { return processedFrames_; }
    std::vector<double> const& framePhotosphereRadiiCm() const { return framePhotosphereRadiiCm_; }

    void reset();

    // Process a time-ordered sequence of 3D snapshots across all MPI ranks and reduce results.
#ifdef RICH_MPI
    void processSnapshots(std::vector<SnapshotFrame> const& frames,
                          MPI_Comm comm = MPI_COMM_WORLD,
                          bool reduceAcrossRanks = true);
#else
    void processSnapshots(std::vector<SnapshotFrame> const& frames,
                          bool reduceAcrossRanks = true);
#endif

    // Compute per-(observer, time_bin) summaries including centroids, continuum (I,Q,U), and [R_low, R_high].
    std::vector<EpochProvenanceSummary> summarizeEpochs() const;

    // Export deterministic JSON compatible with /home/elads/rsg_fallback/inference/forward_model.py
    // (load_storm_line_provenance_json) and Step 6.3 provenance contracts.
    std::string buildProvenanceJson() const;
    void writeProvenanceJson(std::string const& filename) const;

private:
    struct RayCellOccluder
    {
        std::size_t cellID = 0;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double effRadius = 0.0;
        double sigmaThomson = 0.0;
        double alphaFreeFreeHa = 0.0;
    };

    struct LosOpticalDepths
    {
        double tauEs = 0.0;
        double tauFf = 0.0;
    };

    struct FrameLosModel
    {
        bool use3DCells = false;
        Vector3D center = Vector3D(0.0, 0.0, 0.0);
        double photosphereRadius = 0.0;          // static frame photosphere radius R_* (used by line transfer)
        double continuumPhotosphereRadius = 0.0; // RC-1F dynamic moving photosphere r_phot(t) >= R_* (continuum Stokes)
        double maxRadius = 0.0;
        std::vector<RayCellOccluder> cells3D;
        std::vector<double> radialEdges;
        std::vector<double> radialSigmaThomson;
        std::vector<double> radialAlphaFreeFreeHa;

        bool isOccludedBySphere(Vector3D const& origin,
                                Vector3D const& unitDir,
                                double sphereRadius) const;
        bool isOccludedByPhotosphere(Vector3D const& origin, Vector3D const& unitDir) const;
        LosOpticalDepths computeOpticalDepths(Vector3D const& origin,
                                              Vector3D const& unitDir,
                                              double maxTau) const;
        double computeOpticalDepth(Vector3D const& origin,
                                   Vector3D const& unitDir,
                                   double maxTau) const;
        double computeContinuumOpticalDepth(Vector3D const& origin,
                                            Vector3D const& unitDir,
                                            double maxTau) const;
        double computeRadialInwardOpticalDepth(Vector3D const& targetPoint, double maxTau) const;
        double computeRadialInwardOpticalDepthFrom(Vector3D const& targetPoint,
                                                   double innerRadius,
                                                   double maxTau) const;
    };

    static LineProvenanceObserverTally::Config makeHAlphaTallyConfig(Config const& cfg);
    static LineProvenanceObserverTally::Config makeHeII4686TallyConfig(Config const& cfg);
    static std::vector<double> resolveFrameDurations(std::vector<SnapshotFrame> const& frames);

#ifdef RICH_MPI
    FrameLosModel buildFrameLosModel(SnapshotFrame const& frame, MPI_Comm comm) const;
#else
    FrameLosModel buildFrameLosModel(SnapshotFrame const& frame) const;
#endif

    void accumulateFrame(SnapshotFrame const& frame,
                         double frameDt,
                         FrameLosModel const& losModel,
                         bool isRootRank);

    Config config_;
    LineProvenanceObserverTally haTally_;
    LineProvenanceObserverTally heII4686Tally_;
    std::size_t processedFrames_ = 0;
    std::vector<double> framePhotosphereRadiiCm_;
    std::vector<double> maxDirectContinuumArrivalSec_;
};

#endif // RICH_MULTI_SNAPSHOT_LINE_DRIVER_HPP
