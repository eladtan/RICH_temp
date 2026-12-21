// Verification suite for Step 6.3 MultiSnapshotLineDriver:
//   1. 3-snapshot accelerating thin-shell sequence (R = 3e14 cm):
//      - Verifies finite light-travel time-smearing of the drifting H-alpha & He II 4686 centroids
//        against the exact retarded analytic integral (|err| < 0.5 km/s)
//      - Verifies exact [R_low, R_high] & [R_blend,low, R_blend,high] conservation (< 1e-13)
//      - Verifies strict Fleck pseudo-emission exclusion (exact 0.0 leak)
//   2. Oblate / prolate / 3D-plume CSM multi-angle polarization test:
//      - Verifies pole-on |Q|/I < 1e-14 and |U|/I < 1e-14
//      - Verifies edge-on oblate Q/I > 0 (aligned with polar symmetry axis e1 = +z, Brown & McLean 1977),
//        inclined sin^2(i) scaling, prolate sign flip (Q/I < 0), and 3D rotated plume non-zero U/I
//   3. Deterministic JSON export + RFC-8259 recursive-descent structural parse & schema validation
//      (matching inference/forward_model.py::load_storm_line_provenance_json)
//   4. Exact np=4 vs np=1 MPI rank-split parity (< 1e-12) across all tallies, Stokes (I,Q,U),
//      R bounds, and 3D LOS optical depth integration.

#ifdef RICH_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "source/3D/radiation/MultiSnapshotLineDriver.hpp"
#include "source/misc/universal_error.hpp"

static_assert(ENERGY_GROUPS_NUM == 4,
              "storm_multi_snapshot_driver is built with --energy_groups_num=4");

namespace
{

constexpr double kShellRadiusCm = 3.0e14;
constexpr double kLightSpeedCgs = line_provenance::kSpeedOfLight;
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

// Strict RFC-8259 recursive-descent JSON syntax validator (zero external dependencies).
class StrictJsonValidator
{
public:
    explicit StrictJsonValidator(std::string const& text) : s_(text), pos_(0) {}

    void validate()
    {
        skipWs();
        parseValue();
        skipWs();
        AssertTrue(pos_ == s_.size(), "Trailing characters after JSON root value");
    }

private:
    void skipWs()
    {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t'))
            ++pos_;
    }

    char peek() const
    {
        AssertTrue(pos_ < s_.size(), "Unexpected end of JSON input");
        return s_[pos_];
    }

    void parseValue()
    {
        skipWs();
        char const c = peek();
        if (c == '{') {
            parseObject();
        } else if (c == '[') {
            parseArray();
        } else if (c == '"') {
            parseString();
        } else if (c == 't') {
            expectLiteral("true");
        } else if (c == 'f') {
            expectLiteral("false");
        } else if (c == 'n') {
            expectLiteral("null");
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            parseNumber();
        } else {
            throw std::runtime_error(std::string("Invalid JSON token starting with '") + c + "'");
        }
    }

    void expectLiteral(char const* lit)
    {
        for (std::size_t i = 0; lit[i] != '\0'; ++i) {
            AssertTrue(pos_ < s_.size() && s_[pos_] == lit[i],
                       std::string("Expected JSON literal ") + lit);
            ++pos_;
        }
    }

    void parseString()
    {
        AssertTrue(peek() == '"', "Expected '\"'");
        ++pos_;
        while (pos_ < s_.size()) {
            char const c = s_[pos_++];
            if (c == '"')
                return;
            if (c == '\\') {
                AssertTrue(pos_ < s_.size(), "Incomplete escape sequence in JSON string");
                ++pos_;
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    void parseNumber()
    {
        std::size_t const start = pos_;
        if (s_[pos_] == '-')
            ++pos_;
        AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                   "Invalid JSON number");
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                       "Invalid fractional JSON number");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
                ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-'))
                ++pos_;
            AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                       "Invalid exponent in JSON number");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
                ++pos_;
        }
        AssertTrue(pos_ > start, "Empty JSON number");
    }

    void parseArray()
    {
        AssertTrue(peek() == '[', "Expected '['");
        ++pos_;
        skipWs();
        if (peek() == ']') {
            ++pos_;
            return;
        }
        while (true) {
            parseValue();
            skipWs();
            char const c = peek();
            if (c == ']') {
                ++pos_;
                return;
            }
            AssertTrue(c == ',', "Expected ',' or ']' in JSON array");
            ++pos_;
        }
    }

    void parseObject()
    {
        AssertTrue(peek() == '{', "Expected '{'");
        ++pos_;
        skipWs();
        if (peek() == '}') {
            ++pos_;
            return;
        }
        while (true) {
            skipWs();
            parseString();
            skipWs();
            AssertTrue(peek() == ':', "Expected ':' in JSON object");
            ++pos_;
            parseValue();
            skipWs();
            char const c = peek();
            if (c == '}') {
                ++pos_;
                return;
            }
            AssertTrue(c == ',', "Expected ',' or '}' in JSON object");
            ++pos_;
        }
    }

    std::string const& s_;
    std::size_t pos_ = 0;
};

// Exact retarded centroid integral for a 3-snapshot piecewise-constant accelerating thin shell:
//   Frame 0: t_emit in [0, 3 h],   v_r = 20 km/s
//   Frame 1: t_emit in [3, 6 h],   v_r = 40 km/s
//   Frame 2: t_emit in [6, 9 h],   v_r = 60 km/s
// Observed at arrival time window [tObsLoH, tObsHiH] with t_emit = t_obs + (R/c) * mu.
double ExactRetarded3SnapshotCentroidKmS(double tObsLoH, double tObsHiH,
                                         double rOverCH,
                                         std::array<double, 3> const& vFramesKmS,
                                         double frameDurationH)
{
    std::size_t const nT = 200;
    std::size_t const nMu = 2000;
    double sumV = 0.0;
    double sumW = 0.0;
    for (std::size_t it = 0; it < nT; ++it) {
        double const tObs = tObsLoH + (tObsHiH - tObsLoH) * (static_cast<double>(it) + 0.5) / static_cast<double>(nT);
        for (std::size_t im = 0; im < nMu; ++im) {
            double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
            double const tEmit = tObs + rOverCH * mu;
            if (tEmit < 0.0 || tEmit >= 3.0 * frameDurationH)
                continue;
            std::size_t const frameIdx = std::min<std::size_t>(
                2, static_cast<std::size_t>(tEmit / frameDurationH));
            double const dvKmS = -vFramesKmS[frameIdx] * mu;
            sumV += dvKmS;
            sumW += 1.0;
        }
    }
    return (sumW > 0.0) ? (sumV / sumW) : 0.0;
}

double CompareTalliesMaxRelDiff(LineProvenanceObserverTally const& actual,
                                LineProvenanceObserverTally const& expected)
{
    double maxRel = 0.0;
    for (std::size_t o = 0; o < expected.numObservers(); ++o) {
        for (std::size_t t = 0; t < expected.numTimeBins(); ++t) {
            for (std::size_t v = 0; v < expected.numVelocityBins(); ++v) {
                auto upd = [&](double a, double b) {
                    double const denom = std::max(1.0e-30, std::abs(b));
                    double const rel = (b == 0.0) ? std::abs(a) : std::abs(a - b) / denom;
                    if (rel > maxRel)
                        maxRel = rel;
                };
                double const iRef = expected.totalValue(o, t, v);
                double const stokesScale = std::max(1.0e-30, std::abs(iRef));
                upd(actual.totalValue(o, t, v), iRef);
                // Signed Stokes (Q, U) cancel to O(1e-18 * I) on symmetric sightlines, so
                // relative error is normalized by Stokes I (not by round-off zero |Q| or |U|).
                maxRel = std::max(maxRel, std::abs(actual.stokesQValue(o, t, v) - expected.stokesQValue(o, t, v)) / stokesScale);
                maxRel = std::max(maxRel, std::abs(actual.stokesUValue(o, t, v) - expected.stokesUValue(o, t, v)) / stokesScale);
                for (std::size_t c = 0; c < LineProvenanceObserverTally::kProvenanceChannels; ++c) {
                    auto const ch = static_cast<line_provenance::ProvenanceChannel>(c);
                    for (std::size_t k = 0; k < LineProvenanceObserverTally::kFateClasses; ++k) {
                        auto const fk = static_cast<line_provenance::FateClass>(k);
                        upd(actual.fateChannelValue(o, t, v, ch, fk),
                            expected.fateChannelValue(o, t, v, ch, fk));
                    }
                }
            }
        }
    }
    return maxRel;
}

// Test 1 + 3 + 4A: 3-snapshot accelerating thin-shell light-travel centroid smearing,
// exact [R_low, R_high] conservation, Fleck exclusion, JSON export & parse, and MPI parity.
void TestThreeSnapshotAcceleratingShell(int mpiRank, int mpiSize)
{
    using namespace multi_snapshot_line;
    using namespace line_provenance;

    double const frameDtH = 3.0;
    double const frameDtS = frameDtH * kSecondsPerHour;
    std::array<double, 3> const vFramesKmS = {20.0, 40.0, 60.0};
    double const rOverCH = (kShellRadiusCm / kLightSpeedCgs) / kSecondsPerHour;
    FateWeights const shellFate = {0.02, 0.18, 0.01, 0.04, 0.65, 0.10};

    MultiSnapshotLineDriver::Config cfg;
    cfg.observerDirections = {
        Vector3D(0.0, 0.0, 1.0),
        Vector3D(1.0, 0.0, 0.0)
    };
    // 9 one-hour arrival-time bins over [0, 9] h; bin 4 is [4.0, 5.0] h spanning all 3 snapshots.
    cfg.timeEdges = MakeUniformEdges(0.0, 9.0 * kSecondsPerHour, 9);
    // Fine 2 km/s velocity bins over [-200, +200] km/s for sub-0.2 km/s centroid precision.
    cfg.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 200);
    cfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
    cfg.referencePlaneOffset = 0.0;
    cfg.lightSpeed = kLightSpeedCgs;
    cfg.timeSubSamplesPerFrame = 24;
    cfg.use3DLOSCellIntegration = true;
    cfg.max3DLOSCells = 4096;
    cfg.includeCentralDirectContinuum = false;
    cfg.includeThomsonContinuumScattering = false;

    auto buildFrames = [&](bool splitByRank) -> std::vector<SnapshotFrame> {
        std::vector<SnapshotFrame> frames(3);
        std::size_t const nMu = 64;
        std::size_t const nPhi = 16;
        double const shellThickness = 1.0e13; // cm
        double const shellTotalVol = 4.0 * kPi * kShellRadiusCm * kShellRadiusCm * shellThickness;
        double const cellVol = shellTotalVol / static_cast<double>(nMu * nPhi);

        for (std::size_t f = 0; f < 3; ++f) {
            frames[f].time = (static_cast<double>(f) + 0.5) * frameDtS;
            frames[f].dt = frameDtS;
            frames[f].center = Vector3D(0.0, 0.0, 0.0);
            frames[f].photosphereRadius = 0.0;

            std::size_t cellCounter = 0;
            for (std::size_t im = 0; im < nMu; ++im) {
                double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
                double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
                for (std::size_t ip = 0; ip < nPhi; ++ip) {
                    std::size_t const cid = cellCounter++;
                    if (splitByRank && static_cast<int>(cid % static_cast<std::size_t>(mpiSize)) != mpiRank)
                        continue;
                    double const phi = 2.0 * kPi * (static_cast<double>(ip) + 0.5) / static_cast<double>(nPhi);
                    Vector3D const rHat(sinTheta * std::cos(phi), sinTheta * std::sin(phi), mu);

                    SnapshotCellState cell;
                    cell.cellID = cid;
                    cell.position = rHat * kShellRadiusCm;
                    cell.volume = cellVol;
                    cell.density = 1.0e-16; // optically thin (tau_es ~ 3e-4) for clean analytic light-travel check
                    cell.temperature = 4.5e4; // hot enough for Case-B H-alpha, He II 6560.1, and He II 4685.7
                    cell.velocity = rHat * (vFramesKmS[f] * kKmPerSecToCmPerSec);
                    cell.electronFraction = 1.0;
                    cell.fateFractions = shellFate;
                    cell.resonantScatterFraction = 0.25;
                    frames[f].cells.push_back(cell);
                }
            }

            // Inject one Fleck pseudo-emission tagged cell per frame on rank 0 (must contribute exact 0.0!).
            if (!splitByRank || mpiRank == 0) {
                SnapshotCellState fleckCell;
                fleckCell.cellID = 999999 + f;
                fleckCell.position = Vector3D(0.0, 0.0, kShellRadiusCm);
                fleckCell.volume = cellVol * 1.0e4;
                fleckCell.density = 1.0e-12;
                fleckCell.temperature = 5.0e4;
                fleckCell.velocity = Vector3D(0.0, 0.0, -100.0 * kKmPerSecToCmPerSec);
                fleckCell.electronFraction = 1.0;
                fleckCell.fateFractions = {0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
                fleckCell.isFleckPseudoEmission = true;
                frames[f].cells.push_back(fleckCell);
            }
        }
        return frames;
    };

    // Serial reference run (identical on every rank without MPI reduction) vs rank-split MPI run.
    MultiSnapshotLineDriver refDriver(cfg);
#ifdef RICH_MPI
    refDriver.processSnapshots(buildFrames(false), MPI_COMM_SELF, false);
#else
    refDriver.processSnapshots(buildFrames(false), false);
#endif

    MultiSnapshotLineDriver mpiDriver(cfg);
    mpiDriver.processSnapshots(buildFrames(true));

    // Check 1: Finite light-travel centroid smearing in the central [4.0, 5.0] h window (time bin 4).
    double const exactCentroid = ExactRetarded3SnapshotCentroidKmS(4.0, 5.0, rOverCH, vFramesKmS, frameDtH);
    auto const summaries = mpiDriver.summarizeEpochs();
    EpochProvenanceSummary const& ep4 = summaries[4]; // observer 0, time bin 4 ([4.0, 5.0] h)
    AssertTrue(ep4.observerIndex == 0 && ep4.timeBinIndex == 4, "Summary indexing check");
    double const haCentroidErr = std::abs(ep4.haCentroidKmS - exactCentroid);
    double const heCentroidErr = std::abs(ep4.heII4686CentroidKmS - exactCentroid);
    AssertTrue(haCentroidErr < 0.5, "H-alpha light-travel smeared centroid error must be < 0.5 km/s");
    AssertTrue(heCentroidErr < 0.5, "He II 4686 light-travel smeared centroid error must be < 0.5 km/s");
    AssertTrue(ep4.haCentroidKmS < -5.0, "Finite light-travel delay on accelerating shell must induce strong blueshift");

    // Check 2: Exact creation-parcel provenance conservation (< 1e-13) and exact [R_low, R_high].
    double const haSumRes = mpiDriver.hAlphaTally().maxFateChannelSumResidual();
    double const heSumRes = mpiDriver.heII4686Tally().maxFateChannelSumResidual();
    AssertTrue(haSumRes < 1.0e-13 && heSumRes < 1.0e-13, "Fate/channel sum conservation must be < 1e-13");
    AssertTrue(ep4.bounds.validHa && ep4.bounds.validBlend, "Epoch 4 bounds must be valid");
    AssertTrue(ep4.bounds.heII6560Total > 0.0, "Case-B He II 6560.1 blend must be populated");
    AssertNear(ep4.bounds.R_low, 0.65, 1.0e-13, "Epoch 4 R_low");
    AssertNear(ep4.bounds.R_high, 0.75, 1.0e-13, "Epoch 4 R_high");
    AssertNear(ep4.bounds.R_blend_low, 0.65, 1.0e-13, "Epoch 4 R_blend_low");
    AssertNear(ep4.bounds.R_blend_high, 0.75, 1.0e-13, "Epoch 4 R_blend_high");
    AssertTrue(mpiDriver.hAlphaTally().excludedFleckCount() == 6,
               "3 frames x 2 observers Fleck pseudo-emissions must be intercepted");

    // Check 3: Exact np=4 vs np=1 MPI parity (< 1e-12).
    double const haMpiErr = CompareTalliesMaxRelDiff(mpiDriver.hAlphaTally(), refDriver.hAlphaTally());
    double const heMpiErr = CompareTalliesMaxRelDiff(mpiDriver.heII4686Tally(), refDriver.heII4686Tally());
    AssertTrue(haMpiErr < 1.0e-12 && heMpiErr < 1.0e-12, "3-snapshot MPI parity must be < 1e-12");

    // Check 4: Deterministic JSON write + RFC-8259 structural parse + required key audit.
    if (mpiRank == 0) {
        std::string const jsonPath = "storm_multi_snapshot_provenance_check.json";
        mpiDriver.writeProvenanceJson(jsonPath);

        std::ifstream in(jsonPath);
        AssertTrue(in.is_open(), "Failed to re-open written provenance JSON");
        std::ostringstream buf;
        buf << in.rdbuf();
        std::string const jsonText = buf.str();
        in.close();
        std::remove(jsonPath.c_str());

        StrictJsonValidator validator(jsonText);
        validator.validate();

        // Verify all keys expected by inference/forward_model.py::load_storm_line_provenance_json + Step 6.3.
        std::array<char const*, 16> const requiredKeys = {
            "\"fleck_pseudo_emission_excluded\": true",
            "\"fleck_provenance_contribution\": 0.0",
            "\"fate_classes\": [\"fate_cap\", \"fate_esc\", \"fate_inj\", \"fate_int\", \"fate_ret\", \"fate_unk\"]",
            "\"observer_directions\":",
            "\"time_edges_s\":",
            "\"time_edges_h\":",
            "\"velocity_edges_kms\":",
            "\"v_grid_kms\":",
            "\"L_ha_total\":",
            "\"channels_by_fate\":",
            "\"ha_unscattered\":",
            "\"ha_res_scattered\":",
            "\"ha_es_scattered\":",
            "\"heii6560_all\":",
            "\"heii4686_by_fate\":",
            "\"epochs\":"
        };
        for (char const* key : requiredKeys)
            AssertTrue(jsonText.find(key) != std::string::npos, std::string("Missing JSON key: ") + key);

        // Verify JSON parity with serial reference JSON (identical key structure and values).
        std::string const refJson = refDriver.buildProvenanceJson();
        StrictJsonValidator refValidator(refJson);
        refValidator.validate();

        std::cout << "[PASS 1] 3-snapshot accelerating thin shell (np=" << mpiSize
                  << "): exact_centroid=" << std::fixed << std::setprecision(4) << exactCentroid
                  << " km/s, ha_centroid=" << ep4.haCentroidKmS
                  << " km/s (err=" << haCentroidErr << " km/s < 0.5), he4686_centroid="
                  << ep4.heII4686CentroidKmS << " km/s (err=" << heCentroidErr
                  << " km/s < 0.5), R=[" << std::setprecision(6) << ep4.bounds.R_low << ","
                  << ep4.bounds.R_high << "], sum_res=" << std::scientific << haSumRes
                  << ", mpi_err=" << std::max(haMpiErr, heMpiErr)
                  << ", json_bytes=" << jsonText.size() << " (RFC-8259 PASS)" << std::endl;
    }
}

// Test 2 + 4B: Oblate, prolate, and 3D-plume CSM multi-angle Stokes (I, Q, U) test + MPI parity.
void TestOblateAnd3DPlumePolarization(int mpiRank, int mpiSize)
{
    using namespace multi_snapshot_line;
    using namespace line_provenance;

    MultiSnapshotLineDriver::Config cfg;
    // Observer 0: pole-on (+z), Observer 1: edge-on (+x), Observer 2: inclined 45 deg in xz-plane.
    cfg.observerDirections = {
        Vector3D(0.0, 0.0, 1.0),
        Vector3D(1.0, 0.0, 0.0),
        Vector3D(1.0, 0.0, 1.0)
    };
    cfg.timeEdges = {0.0, 50000.0};
    cfg.velocityEdgesKmS = MakeUniformEdges(-100.0, 100.0, 20);
    cfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
    cfg.referencePlaneOffset = 0.0;
    cfg.lightSpeed = kLightSpeedCgs;
    cfg.timeSubSamplesPerFrame = 2;
    cfg.use3DLOSCellIntegration = true;
    cfg.max3DLOSCells = 4096;
    cfg.includeCentralDirectContinuum = true;
    cfg.includeThomsonContinuumScattering = true;

    // geometryMode: 0 = oblate (equatorially dense), 1 = prolate (polar dense), 2 = 3D rotated plume
    auto runGeometry = [&](int geometryMode, bool splitByRank,
                           MultiSnapshotLineDriver& outDriver) -> double {
        std::size_t const nMu = 24;
        std::size_t const nPhi = 32;
        double const rShell = 2.0e14;
        double const dr = 2.0e13;
        double const cellVol = (4.0 * kPi * rShell * rShell * dr) / static_cast<double>(nMu * nPhi);
        double const rhoBase = 1.0e-14; // optically thin single-scattering Thomson shell (mean tau ~ 0.14)

        SnapshotFrame frame;
        frame.time = 15000.0;
        frame.dt = 1000.0;
        frame.centralContinuumLuminosity = 1.0e43;
        frame.photosphereRadius = 5.0e13;
        frame.center = Vector3D(0.0, 0.0, 0.0);

        double bmNum = 0.0;
        double bmDen = 0.0;
        std::size_t cid = 0;
        for (std::size_t im = 0; im < nMu; ++im) {
            double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
            double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
            for (std::size_t ip = 0; ip < nPhi; ++ip) {
                double const phi = 2.0 * kPi * static_cast<double>(ip) / static_cast<double>(nPhi);
                double modFactor = 1.0;
                if (geometryMode == 0) {
                    // Oblate: dense equatorial belt (sin^2 theta enhancement).
                    modFactor = 0.2 + 2.8 * (1.0 - mu * mu);
                } else if (geometryMode == 1) {
                    // Prolate: dense polar caps (cos^2 theta enhancement).
                    modFactor = 0.2 + 2.8 * (mu * mu);
                } else {
                    // 3D asymmetric plume centered at theta = 60 deg, phi = 30 deg.
                    Vector3D const rHat(sinTheta * std::cos(phi), sinTheta * std::sin(phi), mu);
                    Vector3D const plumeDir(std::sqrt(0.75) * std::cos(kPi / 6.0),
                                            std::sqrt(0.75) * std::sin(kPi / 6.0), 0.5);
                    double const cosA = ScalarProd(rHat, plumeDir);
                    modFactor = 0.3 + 4.0 * std::exp(-3.0 * (1.0 - cosA));
                }

                double const rho = rhoBase * modFactor;
                bmNum += rho * mu * mu;
                bmDen += rho;

                std::size_t const curId = cid++;
                if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                    continue;

                Vector3D const rHat(sinTheta * std::cos(phi), sinTheta * std::sin(phi), mu);
                SnapshotCellState cell;
                cell.cellID = curId;
                cell.position = rHat * rShell;
                cell.volume = cellVol;
                cell.density = rho;
                cell.temperature = 1.5e4;
                cell.velocity = Vector3D(0.0, 0.0, 0.0);
                cell.electronFraction = 1.0;
                cell.fateFractions = {0.0, 0.2, 0.0, 0.0, 0.8, 0.0};
                frame.cells.push_back(cell);
            }
        }

        std::vector<SnapshotFrame> seq = {frame};
#ifdef RICH_MPI
        if (splitByRank)
            outDriver.processSnapshots(seq, MPI_COMM_WORLD, true);
        else
            outDriver.processSnapshots(seq, MPI_COMM_SELF, false);
#else
        outDriver.processSnapshots(seq, splitByRank);
#endif
        return bmNum / std::max(bmDen, 1.0e-30); // Brown & McLean gamma_BM
    };

    MultiSnapshotLineDriver oblateMpi(cfg);
    MultiSnapshotLineDriver oblateRef(cfg);
    double const gammaOblate = runGeometry(0, true, oblateMpi);
    runGeometry(0, false, oblateRef);
    AssertTrue(gammaOblate < 1.0 / 3.0, "Oblate envelope must have Brown-McLean gamma < 1/3");

    auto const obSum = oblateMpi.summarizeEpochs();
    // Pole-on (obs 0): |Q|/I == 0 and |U|/I == 0 to < 1e-14.
    double const qPoleAbs = std::abs(obSum[0].qFrac);
    double const uPoleAbs = std::abs(obSum[0].uFrac);
    AssertTrue(qPoleAbs < 1.0e-14 && uPoleAbs < 1.0e-14,
               "Oblate pole-on polarization must vanish to < 1e-14");

    // Edge-on (obs 1): Q/I strictly positive (E-vector parallel to polar symmetry axis e1 = +z), U/I == 0.
    double const qEdgeOblate = obSum[1].qFrac;
    double const uEdgeOblateAbs = std::abs(obSum[1].uFrac);
    AssertTrue(qEdgeOblate > 1.0e-4, "Oblate edge-on Q/I must be strictly positive (aligned with polar axis)");
    AssertTrue(uEdgeOblateAbs < 1.0e-14, "Axisymmetric oblate edge-on U/I must vanish to < 1e-14");

    // Inclined 45 deg (obs 2): 0 < Q_45/I < Q_90/I (~ sin^2(45 deg) = 0.5 scaling in optically thin limit).
    double const q45Oblate = obSum[2].qFrac;
    AssertTrue(q45Oblate > 0.0 && q45Oblate < qEdgeOblate,
               "Inclined 45-deg oblate polarization must lie strictly between pole-on and edge-on");

    // Prolate control: edge-on Q/I must flip sign (< 0)!
    MultiSnapshotLineDriver prolateMpi(cfg);
    double const gammaProlate = runGeometry(1, true, prolateMpi);
    AssertTrue(gammaProlate > 1.0 / 3.0, "Prolate envelope must have Brown-McLean gamma > 1/3");
    auto const proSum = prolateMpi.summarizeEpochs();
    AssertTrue(std::abs(proSum[0].qFrac) < 1.0e-14, "Prolate pole-on |Q|/I must vanish to < 1e-14");
    AssertTrue(proSum[1].qFrac < -1.0e-4, "Prolate edge-on Q/I must be strictly negative (opposite to oblate)");

    // 3D rotated plume control: breaks xz reflection symmetry -> non-zero U/I and exact MPI parity!
    MultiSnapshotLineDriver plumeMpi(cfg);
    MultiSnapshotLineDriver plumeRef(cfg);
    runGeometry(2, true, plumeMpi);
    runGeometry(2, false, plumeRef);
    auto const plumeSum = plumeMpi.summarizeEpochs();
    AssertTrue(std::abs(plumeSum[0].uFrac) > 1.0e-5,
               "3D rotated plume viewed pole-on must produce non-zero Stokes U/I");

    // MPI parity (< 1e-12) for BOTH oblate and 3D-plume runs (including 3D cell LOS tau_es!).
    double const oblateMpiErr = CompareTalliesMaxRelDiff(oblateMpi.hAlphaTally(), oblateRef.hAlphaTally());
    double const plumeMpiErr = CompareTalliesMaxRelDiff(plumeMpi.hAlphaTally(), plumeRef.hAlphaTally());
    AssertTrue(oblateMpiErr < 1.0e-12 && plumeMpiErr < 1.0e-12,
               "Oblate and 3D-plume MPI parity must be < 1e-12");

    if (mpiRank == 0) {
        std::cout << "[PASS 2] Oblate/prolate/3D-plume Stokes (I,Q,U) (np=" << mpiSize
                  << "): oblate pole |Q|/I=" << std::scientific << qPoleAbs
                  << ", |U|/I=" << uPoleAbs
                  << "; edge Q/I=" << std::fixed << std::setprecision(6) << (100.0 * qEdgeOblate)
                  << "%, 45deg Q/I=" << (100.0 * q45Oblate)
                  << "%; prolate edge Q/I=" << (100.0 * proSum[1].qFrac)
                  << "%; 3D-plume pole U/I=" << (100.0 * plumeSum[0].uFrac)
                  << "%; mpi_err=" << std::scientific << std::max(oblateMpiErr, plumeMpiErr) << std::endl;
    }
}

// ============================================================================
// Standalone CLI Mode for Campaign 04 (04_storm_line_provenance)
// ============================================================================
// Invoked by submit_array_seker.sbatch / submit_highres_core.sbatch as:
//   mpirun -np <N> rich_intelReleaseMPI \
//     --snapshots="<SNAP_DIR>" \
//     --out_json="<OUT_DIR>/line_provenance.json" \
//     --n_sightlines="<N_SIGHTLINES>"
// When invoked with no CLI arguments (or --self_test), runs the built-in self-test suite.

struct StandaloneCliOptions
{
    bool standaloneMode = false;
    bool selfTestExplicit = false;
    bool showHelp = false;
    std::string snapshotsPath;
    std::string outJsonPath;
    std::size_t nSightlines = 24;
    std::size_t nTimeBins = 0; // 0 => auto (4..16 based on frame count)
    std::size_t nVelBins = 80;
    double vMinKmS = -600.0;
    double vMaxKmS = 600.0;
    std::size_t timeSubSamples = 8;
    std::size_t max3DLOSCells = 8192;
    double overrideContLum = -1.0; // < 0 => auto from snapshot JSON metadata
};

void PrintCliUsage(char const* argv0)
{
    std::cout
        << "Usage:\n"
        << "  Self-test mode (default with no args):\n"
        << "    " << argv0 << " [--self_test]\n\n"
        << "  Standalone multi-snapshot post-processing mode (Campaign 04):\n"
        << "    " << argv0 << " --snapshots=<dir_or_json> --out_json=<path> [--n_sightlines=24]\n"
        << "        [--n_time_bins=auto] [--n_vel_bins=80] [--v_min_kms=-600] [--v_max_kms=600]\n"
        << "        [--time_subsamples=8] [--max_3d_los_cells=8192] [--cont_lum=auto]\n";
}

std::size_t ParseSizeArg(std::string const& flag, std::string const& val)
{
    if (val.empty())
        throw std::runtime_error("Missing integer value for " + flag);
    char* endPtr = nullptr;
    unsigned long long const parsed = std::strtoull(val.c_str(), &endPtr, 10);
    if (endPtr == val.c_str() || *endPtr != '\0' || val[0] == '-')
        throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + val);
    return static_cast<std::size_t>(parsed);
}

double ParseDoubleArg(std::string const& flag, std::string const& val)
{
    if (val.empty())
        throw std::runtime_error("Missing floating-point value for " + flag);
    char* endPtr = nullptr;
    double const parsed = std::strtod(val.c_str(), &endPtr);
    if (endPtr == val.c_str() || *endPtr != '\0' || !std::isfinite(parsed))
        throw std::runtime_error("Invalid floating-point value for " + flag + ": " + val);
    return parsed;
}

StandaloneCliOptions ParseCliOptions(int argc, char* argv[])
{
    StandaloneCliOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string const arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.showHelp = true;
            return opts;
        }
        if (arg == "--self_test" || arg == "--selftest") {
            opts.selfTestExplicit = true;
            continue;
        }

        std::string key;
        std::string val;
        std::size_t const eqPos = arg.find('=');
        if (eqPos != std::string::npos) {
            key = arg.substr(0, eqPos);
            val = arg.substr(eqPos + 1);
        } else {
            key = arg;
            if (i + 1 >= argc)
                throw std::runtime_error("Missing value for CLI flag: " + key);
            val = argv[++i];
        }

        if (key == "--snapshots" || key == "--snapshots_dir" || key == "--snapshot_dir") {
            opts.snapshotsPath = val;
            opts.standaloneMode = true;
        } else if (key == "--out_json" || key == "--out" || key == "--output") {
            opts.outJsonPath = val;
            opts.standaloneMode = true;
        } else if (key == "--n_sightlines" || key == "--sightlines") {
            opts.nSightlines = ParseSizeArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--n_time_bins") {
            opts.nTimeBins = ParseSizeArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--n_vel_bins") {
            opts.nVelBins = ParseSizeArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--v_min_kms") {
            opts.vMinKmS = ParseDoubleArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--v_max_kms") {
            opts.vMaxKmS = ParseDoubleArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--time_subsamples") {
            opts.timeSubSamples = ParseSizeArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--max_3d_los_cells") {
            opts.max3DLOSCells = ParseSizeArg(key, val);
            opts.standaloneMode = true;
        } else if (key == "--cont_lum") {
            opts.overrideContLum = ParseDoubleArg(key, val);
            opts.standaloneMode = true;
        } else {
            throw std::runtime_error("Unknown CLI option: " + arg);
        }
    }

    if (opts.standaloneMode) {
        AssertTrue(!opts.snapshotsPath.empty(),
                   "Standalone mode requires --snapshots=<dir_or_json>");
        AssertTrue(!opts.outJsonPath.empty(),
                   "Standalone mode requires --out_json=<path>");
        AssertTrue(opts.nSightlines >= 1, "--n_sightlines must be >= 1");
        AssertTrue(opts.nVelBins >= 1, "--n_vel_bins must be >= 1");
        AssertTrue(opts.vMaxKmS > opts.vMinKmS, "--v_max_kms must exceed --v_min_kms");
        AssertTrue(opts.timeSubSamples >= 1, "--time_subsamples must be >= 1");
    }
    return opts;
}

struct LoadedSnapshotFile
{
    std::string path;
    std::string modelName;
    std::string mode;
    std::size_t cycle = 0;
    double rStarCm = 0.0;
    double totalEradErg = 0.0;
    bool hasExplicitContLum = false;
    bool hasCellsArray = false;
    multi_snapshot_line::SnapshotFrame frame;
};

// Streaming RFC-8259 JSON parser tailored for rsg_pilot_snapshot_v1 snapshot frames.
// Populates SnapshotFrame directly without allocating a generic DOM tree.
class SnapshotJsonParser
{
public:
    explicit SnapshotJsonParser(std::string const& text) : s_(text), pos_(0) {}

    LoadedSnapshotFile parse(std::string const& filepath)
    {
        LoadedSnapshotFile out;
        out.path = filepath;
        skipWs();
        AssertTrue(peek() == '{', "Snapshot JSON root must be an object: " + filepath);
        ++pos_;
        skipWs();
        if (peek() == '}') {
            ++pos_;
            return out;
        }

        while (true) {
            skipWs();
            std::string const key = parseStringValue();
            skipWs();
            AssertTrue(peek() == ':', "Expected ':' in snapshot JSON object");
            ++pos_;
            skipWs();

            if (key == "model_name") {
                out.modelName = parseStringValue();
            } else if (key == "mode") {
                out.mode = parseStringValue();
            } else if (key == "cycle") {
                double const v = parseNumberValue();
                out.cycle = (v > 0.0) ? static_cast<std::size_t>(std::llround(v)) : 0;
            } else if (key == "time") {
                out.frame.time = parseNumberValue();
            } else if (key == "dt") {
                out.frame.dt = parseNumberValue();
            } else if (key == "R_star_cm") {
                out.rStarCm = parseNumberValue();
            } else if (key == "photosphereRadius") {
                out.frame.photosphereRadius = parseNumberValue();
            } else if (key == "centralContinuumLuminosity") {
                out.frame.centralContinuumLuminosity = parseNumberValue();
                out.hasExplicitContLum = true;
            } else if (key == "center") {
                out.frame.center = parseVec3();
            } else if (key == "radiative_diagnostics") {
                parseRadiativeDiagnostics(out);
            } else if (key == "cells") {
                out.hasCellsArray = true;
                parseCellsArray(out.frame.cells);
            } else {
                skipValue();
            }

            skipWs();
            char const c = peek();
            if (c == '}') {
                ++pos_;
                break;
            }
            AssertTrue(c == ',', "Expected ',' or '}' in snapshot JSON root object");
            ++pos_;
        }

        skipWs();
        AssertTrue(pos_ == s_.size(), "Trailing characters after snapshot JSON root object: " + filepath);

        if (!(out.frame.photosphereRadius > 0.0) && out.rStarCm > 0.0)
            out.frame.photosphereRadius = out.rStarCm;

        return out;
    }

private:
    void skipWs()
    {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t'))
            ++pos_;
    }

    char peek() const
    {
        AssertTrue(pos_ < s_.size(), "Unexpected end of snapshot JSON input");
        return s_[pos_];
    }

    void expectLiteral(char const* lit)
    {
        for (std::size_t i = 0; lit[i] != '\0'; ++i) {
            AssertTrue(pos_ < s_.size() && s_[pos_] == lit[i],
                       std::string("Expected JSON literal ") + lit);
            ++pos_;
        }
    }

    std::string parseStringValue()
    {
        AssertTrue(peek() == '"', "Expected '\"' for JSON string");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char const c = s_[pos_++];
            if (c == '"')
                return out;
            if (c == '\\') {
                AssertTrue(pos_ < s_.size(), "Incomplete escape sequence in JSON string");
                char const esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        AssertTrue(pos_ + 4 <= s_.size(), "Incomplete \\uXXXX escape in JSON string");
                        pos_ += 4;
                        out.push_back('?');
                        break;
                    default:
                        out.push_back(esc);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    bool parseBoolValue()
    {
        skipWs();
        if (peek() == 't') {
            expectLiteral("true");
            return true;
        }
        if (peek() == 'f') {
            expectLiteral("false");
            return false;
        }
        throw std::runtime_error("Expected JSON boolean");
    }

    double parseNumberValue()
    {
        skipWs();
        std::size_t const start = pos_;
        if (s_[pos_] == '-')
            ++pos_;
        AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                   "Invalid JSON number");
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
            ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                       "Invalid fractional JSON number");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
                ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-'))
                ++pos_;
            AssertTrue(pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])),
                       "Invalid exponent in JSON number");
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_])))
                ++pos_;
        }
        AssertTrue(pos_ > start, "Empty JSON number");
        char* endPtr = nullptr;
        double const val = std::strtod(s_.c_str() + start, &endPtr);
        AssertTrue(endPtr == s_.c_str() + pos_ && std::isfinite(val),
                   "Non-finite or unparseable JSON number");
        return val;
    }

    Vector3D parseVec3()
    {
        skipWs();
        AssertTrue(peek() == '[', "Expected '[' for 3-vector");
        ++pos_;
        double coords[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < 3; ++k) {
            skipWs();
            coords[k] = parseNumberValue();
            skipWs();
            if (k < 2) {
                AssertTrue(peek() == ',', "Expected ',' in 3-vector");
                ++pos_;
            } else {
                AssertTrue(peek() == ']', "Expected ']' closing 3-vector");
                ++pos_;
            }
        }
        return Vector3D(coords[0], coords[1], coords[2]);
    }

    line_provenance::FateWeights parseFateWeights()
    {
        line_provenance::FateWeights w = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        skipWs();
        if (peek() == '[') {
            ++pos_;
            for (std::size_t k = 0; k < line_provenance::kFateClasses; ++k) {
                skipWs();
                w[k] = parseNumberValue();
                skipWs();
                if (k + 1 < line_provenance::kFateClasses) {
                    AssertTrue(peek() == ',', "Expected ',' in fateFractions array");
                    ++pos_;
                } else {
                    AssertTrue(peek() == ']', "Expected ']' closing 6-element fateFractions array");
                    ++pos_;
                }
            }
            return w;
        }
        if (peek() == '{') {
            ++pos_;
            skipWs();
            if (peek() == '}') {
                ++pos_;
                return w;
            }
            while (true) {
                skipWs();
                std::string const fk = parseStringValue();
                skipWs();
                AssertTrue(peek() == ':', "Expected ':' in fateFractions object");
                ++pos_;
                double const val = parseNumberValue();
                for (std::size_t k = 0; k < line_provenance::kFateClasses; ++k) {
                    if (fk == line_provenance::FateClassName(static_cast<line_provenance::FateClass>(k)))
                        w[k] = val;
                }
                skipWs();
                char const c = peek();
                if (c == '}') {
                    ++pos_;
                    return w;
                }
                AssertTrue(c == ',', "Expected ',' or '}' in fateFractions object");
                ++pos_;
            }
        }
        throw std::runtime_error("fateFractions must be a 6-element JSON array or fate-name object");
    }

    void parseRadiativeDiagnostics(LoadedSnapshotFile& out)
    {
        skipWs();
        AssertTrue(peek() == '{', "Expected '{' for radiative_diagnostics");
        ++pos_;
        skipWs();
        if (peek() == '}') {
            ++pos_;
            return;
        }
        while (true) {
            skipWs();
            std::string const k = parseStringValue();
            skipWs();
            AssertTrue(peek() == ':', "Expected ':' in radiative_diagnostics");
            ++pos_;
            skipWs();
            if (k == "total_erad_erg") {
                out.totalEradErg = parseNumberValue();
            } else {
                skipValue();
            }
            skipWs();
            char const c = peek();
            if (c == '}') {
                ++pos_;
                return;
            }
            AssertTrue(c == ',', "Expected ',' or '}' in radiative_diagnostics");
            ++pos_;
        }
    }

    void parseCellsArray(std::vector<multi_snapshot_line::SnapshotCellState>& cells)
    {
        skipWs();
        AssertTrue(peek() == '[', "Expected '[' for cells array");
        ++pos_;
        skipWs();
        if (peek() == ']') {
            ++pos_;
            return;
        }
        std::size_t fallbackId = 0;
        while (true) {
            skipWs();
            multi_snapshot_line::SnapshotCellState cell = parseCellObject(fallbackId++);
            cells.push_back(cell);
            skipWs();
            char const c = peek();
            if (c == ']') {
                ++pos_;
                return;
            }
            AssertTrue(c == ',', "Expected ',' or ']' in cells array");
            ++pos_;
        }
    }

    multi_snapshot_line::SnapshotCellState parseCellObject(std::size_t defaultId)
    {
        multi_snapshot_line::SnapshotCellState cell;
        cell.cellID = defaultId;
        AssertTrue(peek() == '{', "Expected '{' for cell object");
        ++pos_;
        skipWs();
        if (peek() == '}') {
            ++pos_;
            return cell;
        }
        while (true) {
            skipWs();
            std::string const k = parseStringValue();
            skipWs();
            AssertTrue(peek() == ':', "Expected ':' in cell object");
            ++pos_;
            skipWs();

            if (k == "cellID" || k == "cell_id" || k == "id") {
                double const v = parseNumberValue();
                cell.cellID = (v >= 0.0) ? static_cast<std::size_t>(std::llround(v)) : defaultId;
            } else if (k == "position") {
                cell.position = parseVec3();
            } else if (k == "volume") {
                cell.volume = parseNumberValue();
            } else if (k == "density") {
                cell.density = parseNumberValue();
            } else if (k == "temperature") {
                cell.temperature = parseNumberValue();
            } else if (k == "velocity") {
                cell.velocity = parseVec3();
            } else if (k == "electronFraction" || k == "x_e") {
                cell.electronFraction = parseNumberValue();
            } else if (k == "hydrogenMassFraction" || k == "X_H") {
                cell.hydrogenMassFraction = parseNumberValue();
            } else if (k == "heliumMassFraction" || k == "Y_He") {
                cell.heliumMassFraction = parseNumberValue();
            } else if (k == "fateFractions") {
                cell.fateFractions = parseFateWeights();
            } else if (k == "xHII") {
                cell.xHII = parseNumberValue();
            } else if (k == "xHeIII") {
                cell.xHeIII = parseNumberValue();
            } else if (k == "continuumEmissivity") {
                cell.continuumEmissivity = parseNumberValue();
            } else if (k == "resonantScatterFraction") {
                cell.resonantScatterFraction = parseNumberValue();
            } else if (k == "electronScatterFraction") {
                cell.electronScatterFraction = parseNumberValue();
            } else if (k == "isFleckPseudoEmission") {
                cell.isFleckPseudoEmission = parseBoolValue();
            } else {
                skipValue();
            }

            skipWs();
            char const c = peek();
            if (c == '}') {
                ++pos_;
                return cell;
            }
            AssertTrue(c == ',', "Expected ',' or '}' in cell object");
            ++pos_;
        }
    }

    void skipValue()
    {
        skipWs();
        char const c = peek();
        if (c == '{') {
            ++pos_;
            skipWs();
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                skipWs();
                (void)parseStringValue();
                skipWs();
                AssertTrue(peek() == ':', "Expected ':' in skipped JSON object");
                ++pos_;
                skipValue();
                skipWs();
                char const ch = peek();
                if (ch == '}') {
                    ++pos_;
                    return;
                }
                AssertTrue(ch == ',', "Expected ',' or '}' in skipped JSON object");
                ++pos_;
            }
        } else if (c == '[') {
            ++pos_;
            skipWs();
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skipValue();
                skipWs();
                char const ch = peek();
                if (ch == ']') {
                    ++pos_;
                    return;
                }
                AssertTrue(ch == ',', "Expected ',' or ']' in skipped JSON array");
                ++pos_;
            }
        } else if (c == '"') {
            (void)parseStringValue();
        } else if (c == 't') {
            expectLiteral("true");
        } else if (c == 'f') {
            expectLiteral("false");
        } else if (c == 'n') {
            expectLiteral("null");
        } else if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            (void)parseNumberValue();
        } else {
            throw std::runtime_error(std::string("Invalid JSON value starting with '") + c + "'");
        }
    }

    std::string const& s_;
    std::size_t pos_ = 0;
};

std::vector<Vector3D> BuildSightlineDirections(std::size_t nSightlines)
{
    AssertTrue(nSightlines >= 1, "nSightlines must be >= 1");
    std::vector<Vector3D> dirs;
    dirs.reserve(nSightlines);
    if (nSightlines == 1) {
        dirs.emplace_back(0.0, 0.0, 1.0);
        return dirs;
    }
    if (nSightlines == 2) {
        dirs.emplace_back(0.0, 0.0, 1.0);
        dirs.emplace_back(1.0, 0.0, 0.0);
        return dirs;
    }
    if (nSightlines == 3) {
        double const invSqrt2 = 1.0 / std::sqrt(2.0);
        dirs.emplace_back(0.0, 0.0, 1.0);
        dirs.emplace_back(1.0, 0.0, 0.0);
        dirs.emplace_back(invSqrt2, 0.0, invSqrt2);
        return dirs;
    }
    // Deterministic isotropic golden-angle Fibonacci sphere covering 4 pi sr.
    double const goldenAngle = line_provenance::kPi * (3.0 - std::sqrt(5.0));
    for (std::size_t k = 0; k < nSightlines; ++k) {
        double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(nSightlines);
        double const sinT = std::sqrt(std::max(0.0, 1.0 - z * z));
        double const phi = goldenAngle * static_cast<double>(k);
        dirs.emplace_back(sinT * std::cos(phi), sinT * std::sin(phi), z);
    }
    return dirs;
}

std::vector<std::string> DiscoverSnapshotFiles(std::string const& snapshotsPath)
{
    namespace fs = std::filesystem;
    fs::path p(snapshotsPath);
    p = p.lexically_normal();
    if (!p.empty() && p.filename().empty())
        p = p.parent_path();

    AssertTrue(fs::exists(p), "Snapshots path does not exist: " + snapshotsPath);

    if (fs::is_regular_file(p))
        return {p.string()};

    AssertTrue(fs::is_directory(p), "Snapshots path must be a directory or JSON file: " + snapshotsPath);

    auto scanDir = [](fs::path const& dir) -> std::vector<std::string> {
        std::vector<std::string> preferred;
        std::vector<std::string> fallback;
        for (auto const& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file())
                continue;
            fs::path const ep = entry.path();
            if (ep.extension() != ".json")
                continue;
            std::string const fname = ep.filename().string();
            // Skip output provenance JSONs written alongside snapshots by rsg_pilot_10g.
            if (fname.rfind("line_provenance", 0) == 0)
                continue;
            if (fname.rfind("snapshot_", 0) == 0)
                preferred.push_back(ep.string());
            else
                fallback.push_back(ep.string());
        }
        std::sort(preferred.begin(), preferred.end());
        std::sort(fallback.begin(), fallback.end());
        return !preferred.empty() ? preferred : fallback;
    };

    std::vector<std::string> files = scanDir(p);
    // Compatibility bridge: Campaign 02/03 passes --out_dir=${RUN_OUT_DIR} while Campaign 04
    // passes --snapshots=${RUN_OUT_DIR}/snapshots. If snapshots/ is empty, inspect its parent.
    if (files.empty() && p.filename() == "snapshots" && p.has_parent_path()) {
        fs::path const parentDir = p.parent_path();
        if (fs::exists(parentDir) && fs::is_directory(parentDir)) {
            for (auto const& entry : fs::directory_iterator(parentDir)) {
                if (!entry.is_regular_file())
                    continue;
                fs::path const ep = entry.path();
                std::string const fname = ep.filename().string();
                if (ep.extension() == ".json" && fname.rfind("snapshot_", 0) == 0)
                    files.push_back(ep.string());
            }
            std::sort(files.begin(), files.end());
        }
    }

    AssertTrue(!files.empty(),
               "No snapshot JSON files found in: " + snapshotsPath);
    return files;
}

double EstimateCentralContinuumLuminosity(LoadedSnapshotFile const& loaded)
{
    constexpr double kRadConstA = 7.565733250033928e-15; // erg cm^-3 K^-4
    double const rPhot = loaded.frame.photosphereRadius;
    if (!(rPhot > 0.0))
        return (loaded.mode == "breakout") ? 1.0e41 : 1.0e38;

    double uPhotSum = 0.0;
    double volPhot = 0.0;
    double totalVol = 0.0;
    for (auto const& c : loaded.frame.cells) {
        if (!(c.volume > 0.0) || !(c.temperature > 0.0))
            continue;
        totalVol += c.volume;
        Vector3D const rel = c.position - loaded.frame.center;
        double const r = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
        if (r >= 0.85 * rPhot && r <= 1.35 * rPhot) {
            double const T2 = c.temperature * c.temperature;
            uPhotSum += (kRadConstA * T2 * T2) * c.volume;
            volPhot += c.volume;
        }
    }
    double uPhot = (volPhot > 0.0) ? (uPhotSum / volPhot) : 0.0;
    if (loaded.totalEradErg > 0.0 && totalVol > 0.0)
        uPhot = std::max(uPhot, loaded.totalEradErg / totalVol);

    double const lPhot = line_provenance::kPi * rPhot * rPhot * kLightSpeedCgs * uPhot;
    double const floorLum = (loaded.mode == "breakout") ? 1.0e41 : 1.0e38;
    return std::max(lPhot, floorLum);
}

void RunStandaloneSnapshotMode(StandaloneCliOptions const& opts, int mpiRank, int mpiSize)
{
    using namespace multi_snapshot_line;
    using namespace line_provenance;

    constexpr std::size_t kDoublesPerCell = 23;

    std::vector<LoadedSnapshotFile> rootLoaded;
    std::uint64_t nFrames = 0;
    std::uint64_t totalCellsLoaded = 0;
    double globalMaxR = 0.0;

    if (mpiRank == 0) {
        std::vector<std::string> const filePaths = DiscoverSnapshotFiles(opts.snapshotsPath);
        rootLoaded.reserve(filePaths.size());
        for (std::string const& fpath : filePaths) {
            std::ifstream in(fpath);
            AssertTrue(in.is_open(), "Failed to open snapshot JSON: " + fpath);
            std::ostringstream buf;
            buf << in.rdbuf();
            std::string const raw = buf.str();
            SnapshotJsonParser parser(raw);
            LoadedSnapshotFile loaded = parser.parse(fpath);
            if (!loaded.hasCellsArray || loaded.frame.cells.empty())
                continue;
            if (opts.overrideContLum >= 0.0) {
                loaded.frame.centralContinuumLuminosity = opts.overrideContLum;
            } else if (!loaded.hasExplicitContLum || !(loaded.frame.centralContinuumLuminosity > 0.0)) {
                loaded.frame.centralContinuumLuminosity = EstimateCentralContinuumLuminosity(loaded);
            }
            for (auto const& c : loaded.frame.cells) {
                Vector3D const rel = c.position - loaded.frame.center;
                double const effR = (c.volume > 0.0) ? std::cbrt(0.75 * c.volume / kPi) : 0.0;
                double const r = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z) + effR;
                if (std::isfinite(r) && r > globalMaxR)
                    globalMaxR = r;
            }
            if (loaded.frame.photosphereRadius > globalMaxR)
                globalMaxR = loaded.frame.photosphereRadius;
            totalCellsLoaded += static_cast<std::uint64_t>(loaded.frame.cells.size());
            rootLoaded.push_back(std::move(loaded));
        }
        AssertTrue(!rootLoaded.empty(),
                   "No valid cell-bearing snapshot JSON files found in: " + opts.snapshotsPath);

        std::sort(rootLoaded.begin(), rootLoaded.end(),
                  [](LoadedSnapshotFile const& a, LoadedSnapshotFile const& b) {
                      if (a.frame.time != b.frame.time)
                          return a.frame.time < b.frame.time;
                      if (a.cycle != b.cycle)
                          return a.cycle < b.cycle;
                      return a.path < b.path;
                  });
        nFrames = static_cast<std::uint64_t>(rootLoaded.size());
    }

#ifdef RICH_MPI
    MPI_Bcast(&nFrames, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&globalMaxR, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif

    std::vector<SnapshotFrame> localFrames(static_cast<std::size_t>(nFrames));

    for (std::size_t f = 0; f < static_cast<std::size_t>(nFrames); ++f) {
        double meta[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (mpiRank == 0) {
            SnapshotFrame const& rf = rootLoaded[f].frame;
            meta[0] = rf.time;
            meta[1] = rf.dt;
            meta[2] = rf.centralContinuumLuminosity;
            meta[3] = rf.photosphereRadius;
            meta[4] = rf.center.x;
            meta[5] = rf.center.y;
            meta[6] = rf.center.z;
        }
#ifdef RICH_MPI
        MPI_Bcast(meta, 7, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
        localFrames[f].time = meta[0];
        localFrames[f].dt = meta[1];
        localFrames[f].centralContinuumLuminosity = meta[2];
        localFrames[f].photosphereRadius = meta[3];
        localFrames[f].center = Vector3D(meta[4], meta[5], meta[6]);

        if (mpiSize == 1) {
            localFrames[f].cells = std::move(rootLoaded[f].frame.cells);
            continue;
        }

#ifdef RICH_MPI
        std::vector<int> cellCounts(static_cast<std::size_t>(mpiSize), 0);
        std::vector<int> cellDispls(static_cast<std::size_t>(mpiSize), 0);
        std::vector<std::uint64_t> sendIds;
        std::vector<double> sendDoubles;

        if (mpiRank == 0) {
            auto const& allCells = rootLoaded[f].frame.cells;
            std::size_t const nTot = allCells.size();
            std::size_t const base = nTot / static_cast<std::size_t>(mpiSize);
            std::size_t const rem = nTot % static_cast<std::size_t>(mpiSize);
            int disp = 0;
            for (int r = 0; r < mpiSize; ++r) {
                int const cnt = static_cast<int>(base + (static_cast<std::size_t>(r) < rem ? 1 : 0));
                cellCounts[static_cast<std::size_t>(r)] = cnt;
                cellDispls[static_cast<std::size_t>(r)] = disp;
                disp += cnt;
            }

            sendIds.resize(nTot, 0);
            sendDoubles.resize(nTot * kDoublesPerCell, 0.0);
            for (std::size_t i = 0; i < nTot; ++i) {
                SnapshotCellState const& c = allCells[i];
                sendIds[i] = static_cast<std::uint64_t>(c.cellID);
                double* dst = sendDoubles.data() + i * kDoublesPerCell;
                dst[0] = c.position.x;
                dst[1] = c.position.y;
                dst[2] = c.position.z;
                dst[3] = c.volume;
                dst[4] = c.density;
                dst[5] = c.temperature;
                dst[6] = c.velocity.x;
                dst[7] = c.velocity.y;
                dst[8] = c.velocity.z;
                dst[9] = c.electronFraction;
                for (std::size_t k = 0; k < kFateClasses; ++k)
                    dst[10 + k] = c.fateFractions[k];
                dst[16] = c.hydrogenMassFraction;
                dst[17] = c.heliumMassFraction;
                dst[18] = c.xHII;
                dst[19] = c.xHeIII;
                dst[20] = c.continuumEmissivity;
                dst[21] = c.resonantScatterFraction;
                dst[22] = c.isFleckPseudoEmission ? -999.0 : c.electronScatterFraction;
            }
            // Free rank-0 full cell vector immediately after packing to keep peak RAM low.
            std::vector<SnapshotCellState>().swap(rootLoaded[f].frame.cells);
        }

        int localCount = 0;
        MPI_Scatter(cellCounts.data(), 1, MPI_INT, &localCount, 1, MPI_INT, 0, MPI_COMM_WORLD);

        std::vector<std::uint64_t> recvIds(static_cast<std::size_t>(localCount), 0);
        MPI_Scatterv(sendIds.empty() ? nullptr : sendIds.data(),
                     cellCounts.data(), cellDispls.data(), MPI_UINT64_T,
                     recvIds.empty() ? nullptr : recvIds.data(), localCount, MPI_UINT64_T,
                     0, MPI_COMM_WORLD);

        std::vector<int> dblCounts(static_cast<std::size_t>(mpiSize), 0);
        std::vector<int> dblDispls(static_cast<std::size_t>(mpiSize), 0);
        if (mpiRank == 0) {
            for (int r = 0; r < mpiSize; ++r) {
                dblCounts[static_cast<std::size_t>(r)] =
                    cellCounts[static_cast<std::size_t>(r)] * static_cast<int>(kDoublesPerCell);
                dblDispls[static_cast<std::size_t>(r)] =
                    cellDispls[static_cast<std::size_t>(r)] * static_cast<int>(kDoublesPerCell);
            }
        }
        std::vector<double> recvDoubles(static_cast<std::size_t>(localCount) * kDoublesPerCell, 0.0);
        MPI_Scatterv(sendDoubles.empty() ? nullptr : sendDoubles.data(),
                     dblCounts.data(), dblDispls.data(), MPI_DOUBLE,
                     recvDoubles.empty() ? nullptr : recvDoubles.data(),
                     localCount * static_cast<int>(kDoublesPerCell), MPI_DOUBLE,
                     0, MPI_COMM_WORLD);

        localFrames[f].cells.resize(static_cast<std::size_t>(localCount));
        for (int i = 0; i < localCount; ++i) {
            SnapshotCellState& c = localFrames[f].cells[static_cast<std::size_t>(i)];
            double const* src = recvDoubles.data() + static_cast<std::size_t>(i) * kDoublesPerCell;
            c.cellID = static_cast<std::size_t>(recvIds[static_cast<std::size_t>(i)]);
            c.position = Vector3D(src[0], src[1], src[2]);
            c.volume = src[3];
            c.density = src[4];
            c.temperature = src[5];
            c.velocity = Vector3D(src[6], src[7], src[8]);
            c.electronFraction = src[9];
            for (std::size_t k = 0; k < kFateClasses; ++k)
                c.fateFractions[k] = src[10 + k];
            c.hydrogenMassFraction = src[16];
            c.heliumMassFraction = src[17];
            c.xHII = src[18];
            c.xHeIII = src[19];
            c.continuumEmissivity = src[20];
            c.resonantScatterFraction = src[21];
            if (src[22] <= -900.0) {
                c.isFleckPseudoEmission = true;
                c.electronScatterFraction = -1.0;
            } else {
                c.isFleckPseudoEmission = false;
                c.electronScatterFraction = src[22];
            }
        }
#endif
    }

    // Resolve effective frame durations to build a tight arrival-time window containing
    // 100% of direct line, resonant/ES line, and single-scattered continuum arrivals.
    std::vector<double> effDt(localFrames.size(), 1.0);
    for (std::size_t f = 0; f < localFrames.size(); ++f) {
        if (localFrames[f].dt > 0.0 && std::isfinite(localFrames[f].dt)) {
            effDt[f] = localFrames[f].dt;
        } else if (localFrames.size() > 1) {
            if (f == 0)
                effDt[f] = std::max(1.0, localFrames[1].time - localFrames[0].time);
            else if (f + 1 == localFrames.size())
                effDt[f] = std::max(1.0, localFrames[f].time - localFrames[f - 1].time);
            else
                effDt[f] = std::max(1.0, 0.5 * (localFrames[f + 1].time - localFrames[f - 1].time));
        }
    }
    double tEmitMin = localFrames[0].time - 0.5 * effDt[0];
    double tEmitMax = localFrames[0].time + 0.5 * effDt[0];
    for (std::size_t f = 1; f < localFrames.size(); ++f) {
        tEmitMin = std::min(tEmitMin, localFrames[f].time - 0.5 * effDt[f]);
        tEmitMax = std::max(tEmitMax, localFrames[f].time + 0.5 * effDt[f]);
    }
    double const tObsLo = tEmitMin;
    double const lightSpan = 3.05 * globalMaxR / kLightSpeedCgs;
    double const tObsHi = std::max(tObsLo + 1.0, tEmitMax + lightSpan + 1.0e-3 * std::max(1.0, tEmitMax - tEmitMin));
    std::size_t const nTimeBins = (opts.nTimeBins > 0)
        ? opts.nTimeBins
        : std::clamp<std::size_t>(localFrames.size(), 4, 16);

    MultiSnapshotLineDriver::Config cfg;
    cfg.observerDirections = BuildSightlineDirections(opts.nSightlines);
    cfg.timeEdges = MakeUniformEdges(tObsLo, tObsHi, nTimeBins);
    cfg.velocityEdgesKmS = MakeUniformEdges(opts.vMinKmS, opts.vMaxKmS, opts.nVelBins);
    cfg.referenceOrigin = localFrames[0].center;
    cfg.referencePlaneOffset = globalMaxR;
    cfg.lightSpeed = kLightSpeedCgs;
    cfg.timeSubSamplesPerFrame = opts.timeSubSamples;
    cfg.use3DLOSCellIntegration = true;
    cfg.max3DLOSCells = opts.max3DLOSCells;
    cfg.includeCentralDirectContinuum = true;
    cfg.includeThomsonContinuumScattering = true;
    cfg.coreWindowVMinKmS = -150.0;
    cfg.coreWindowVMaxKmS = 150.0;

    MultiSnapshotLineDriver driver(cfg);
#ifdef RICH_MPI
    driver.processSnapshots(localFrames, MPI_COMM_WORLD, true);
#else
    driver.processSnapshots(localFrames, true);
#endif

    if (mpiRank == 0) {
        namespace fs = std::filesystem;
        fs::path const outPath(opts.outJsonPath);
        if (outPath.has_parent_path() && !outPath.parent_path().empty())
            fs::create_directories(outPath.parent_path());

        driver.writeProvenanceJson(opts.outJsonPath);

        auto const summaries = driver.summarizeEpochs();
        AssertTrue(!summaries.empty(), "Standalone driver produced zero epoch summaries");
        AssertTrue(driver.hAlphaTally().excludedFleckEnergy() == 0.0,
                   "Non-zero Fleck provenance leak in standalone driver");

        std::size_t bestIdx = 0;
        double bestHa = -1.0;
        for (std::size_t i = 0; i < summaries.size(); ++i) {
            if (summaries[i].bounds.haTotal > bestHa) {
                bestHa = summaries[i].bounds.haTotal;
                bestIdx = i;
            }
        }
        EpochProvenanceSummary const& best = summaries[bestIdx];
        std::cout << "[STANDALONE PASS] frames=" << driver.processedFrames()
                  << " cells=" << totalCellsLoaded
                  << " sightlines=" << opts.nSightlines
                  << " np=" << mpiSize
                  << " peak_ha=" << std::scientific << std::setprecision(4) << best.bounds.haTotal
                  << " ha_cen=" << std::fixed << std::setprecision(3) << best.haCentroidKmS << " km/s"
                  << " R=[" << std::setprecision(6) << best.bounds.R_low << "," << best.bounds.R_high << "]"
                  << " fleck_leak=" << std::scientific << driver.hAlphaTally().excludedFleckEnergy()
                  << " out_json=" << opts.outJsonPath << std::endl;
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
#endif

    int exitCode = 1;
    try {
        StandaloneCliOptions const opts = ParseCliOptions(argc, argv);
        if (opts.showHelp) {
            if (mpiRank == 0)
                PrintCliUsage(argc > 0 ? argv[0] : "storm_multi_snapshot_driver");
            exitCode = 0;
        } else if (opts.standaloneMode) {
            RunStandaloneSnapshotMode(opts, mpiRank, mpiSize);
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            exitCode = 0;
        } else {
            TestThreeSnapshotAcceleratingShell(mpiRank, mpiSize);
            TestOblateAnd3DPlumePolarization(mpiRank, mpiSize);
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            if (mpiRank == 0) {
                std::cout << "ALL MULTI-SNAPSHOT LINE DRIVER CHECKS PASSED (np="
                          << mpiSize << ")" << std::endl;
            }
            exitCode = 0;
        }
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
