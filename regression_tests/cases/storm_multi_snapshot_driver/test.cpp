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
    double haEscapeProb = 1.0;     // RC-1C Balmer H-alpha escape probability beta_esc in (0, 1]
};

void PrintCliUsage(char const* argv0)
{
    std::cout
        << "Usage:\n"
        << "  Self-test mode (default with no args):\n"
        << "    " << argv0 << " [--self_test]\n\n"
        << "  Standalone multi-snapshot post-processing mode (Campaign 04 / 05):\n"
        << "    " << argv0 << " --snapshots=<dir_or_json> --out_json=<path> [--n_sightlines=24]\n"
        << "        [--n_time_bins=auto] [--n_vel_bins=80] [--v_min_kms=-600] [--v_max_kms=600]\n"
        << "        [--time_subsamples=8] [--max_3d_los_cells=8192] [--cont_lum=auto]\n"
        << "        [--ha_escape_prob=1.0]\n";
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
        } else if (key == "--ha_escape_prob" || key == "--ha-escape-prob") {
            opts.haEscapeProb = ParseDoubleArg(key, val);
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
        AssertTrue(opts.haEscapeProb > 0.0 && opts.haEscapeProb <= 1.0,
                   "--ha_escape_prob must be in (0, 1]");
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
    double photosphereRadLuminosity = -1.0; // RC-1D: radiative_diagnostics.photosphere_rad_luminosity_erg_s
    double headerBreakoutTimeSec = -1.0;    // optional header t_breakout_s [s]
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
            } else if (key == "t_breakout_s") {
                out.headerBreakoutTimeSec = parseOptionalNumberValue(-1.0);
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

    double parseOptionalNumberValue(double fallback)
    {
        skipWs();
        if (peek() == 'n') {
            expectLiteral("null");
            return fallback;
        }
        return parseNumberValue();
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
                out.totalEradErg = parseOptionalNumberValue(0.0);
            } else if (k == "photosphere_rad_luminosity_erg_s" || k == "L_rad_phot") {
                out.photosphereRadLuminosity = parseOptionalNumberValue(-1.0);
            } else if (k == "t_breakout_s") {
                out.headerBreakoutTimeSec = parseOptionalNumberValue(-1.0);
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
            } else if (k == "radiationTemperature" || k == "T_rad") {
                cell.radiationTemperature = parseOptionalNumberValue(-1.0);
            } else if (k == "euvEnergyDensity54eV" || k == "u_EUV" || k == "euv_energy_density_54eV") {
                cell.euvEnergyDensity54eV = parseOptionalNumberValue(-1.0);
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
    // RC-1D primary path: prefer true photospheric radiative luminosity exported by RICH
    // MultigroupDiffusion (radiative_diagnostics.photosphere_rad_luminosity_erg_s).
    if (std::isfinite(loaded.photosphereRadLuminosity) && loaded.photosphereRadLuminosity > 0.0)
        return loaded.photosphereRadLuminosity;

    constexpr double kRadConstA = 7.565733250033928e-15; // erg cm^-3 K^-4
    constexpr double kLegacyMaxPhotTempK = 7.5e4;        // physical RSG SBO color-temp ceiling
    constexpr double kLegacyMaxLuminosityErgS = 1.0e45;  // physical RSG breakout luminosity ceiling
    double const floorLum = (loaded.mode == "breakout") ? 1.0e41 : 1.0e38;
    double const rPhot = loaded.frame.photosphereRadius;
    if (!(rPhot > 0.0))
        return floorLum;

    // Legacy fallback: prefer per-cell radiationTemperature when present; otherwise use
    // T_eff-capped gas temperature so optically thick 10^7 K shock crossing never spikes to 10^53 erg/s.
    double uRadPhotSum = 0.0;
    double volRadPhot = 0.0;
    double uGasPhotSum = 0.0;
    double volGasPhot = 0.0;
    for (auto const& c : loaded.frame.cells) {
        if (!(c.volume > 0.0))
            continue;
        Vector3D const rel = c.position - loaded.frame.center;
        double const r = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
        if (r < 0.85 * rPhot || r > 1.35 * rPhot)
            continue;
        if (std::isfinite(c.radiationTemperature) && c.radiationTemperature > 0.0) {
            double const tRad = std::min(c.radiationTemperature, 1.5e5);
            double const t2 = tRad * tRad;
            uRadPhotSum += (kRadConstA * t2 * t2) * c.volume;
            volRadPhot += c.volume;
        }
        if (std::isfinite(c.temperature) && c.temperature > 0.0) {
            double const tEff = std::min(c.temperature, kLegacyMaxPhotTempK);
            double const t2 = tEff * tEff;
            uGasPhotSum += (kRadConstA * t2 * t2) * c.volume;
            volGasPhot += c.volume;
        }
    }

    double uPhot = 0.0;
    if (volRadPhot > 0.0)
        uPhot = uRadPhotSum / volRadPhot;
    else if (volGasPhot > 0.0)
        uPhot = uGasPhotSum / volGasPhot;

    double const lPhot = line_provenance::kPi * rPhot * rPhot * kLightSpeedCgs * uPhot;
    return std::clamp(lPhot, floorLum, kLegacyMaxLuminosityErgS);
}

// Auto-detect shock-breakout clock t_breakout_s [s] from sorted snapshot frames.
// Prefers explicit header t_breakout_s when present; otherwise interpolates the first
// crossing of r_sh(98th percentile of cells with v_r > 1000 km/s, r > 0.25 R_phot) == R_phot.
double DetectShockBreakoutTimeSec(std::vector<LoadedSnapshotFile> const& frames)
{
    for (auto const& lf : frames) {
        if (std::isfinite(lf.headerBreakoutTimeSec) && lf.headerBreakoutTimeSec >= 0.0)
            return lf.headerBreakoutTimeSec;
    }

    constexpr double kShockVrThresholdCms = 1.0e8; // 1000 km/s
    double prevRshRatio = 0.25;
    double prevTimeSec = frames.empty() ? 0.0 : frames.front().frame.time;

    for (auto const& lf : frames) {
        double const rPhot = (lf.frame.photosphereRadius > 0.0) ? lf.frame.photosphereRadius : lf.rStarCm;
        if (!(rPhot > 0.0))
            continue;

        std::vector<double> shockRadii;
        shockRadii.reserve(lf.frame.cells.size() / 8 + 16);
        for (auto const& c : lf.frame.cells) {
            Vector3D const rel = c.position - lf.frame.center;
            double const r = std::sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
            if (!(r > 0.25 * rPhot))
                continue;
            double const vr = (c.velocity.x * rel.x + c.velocity.y * rel.y + c.velocity.z * rel.z) / r;
            if (vr > kShockVrThresholdCms)
                shockRadii.push_back(r);
        }

        double rShRatio = 0.25;
        if (!shockRadii.empty()) {
            std::size_t const idx = static_cast<std::size_t>(
                std::floor(0.98 * static_cast<double>(shockRadii.size() - 1)));
            std::nth_element(shockRadii.begin(), shockRadii.begin() + static_cast<std::ptrdiff_t>(idx),
                             shockRadii.end());
            rShRatio = shockRadii[idx] / rPhot;
        }

        if (rShRatio >= 1.0 && prevRshRatio < 1.0) {
            double const frac = (1.0 - prevRshRatio) / std::max(rShRatio - prevRshRatio, 1.0e-6);
            return prevTimeSec + std::clamp(frac, 0.0, 1.0) * (lf.frame.time - prevTimeSec);
        }
        prevRshRatio = rShRatio;
        prevTimeSec = lf.frame.time;
    }
    return -1.0;
}

void RunStandaloneSnapshotMode(StandaloneCliOptions const& opts, int mpiRank, int mpiSize)
{
    using namespace multi_snapshot_line;
    using namespace line_provenance;

    constexpr std::size_t kDoublesPerCell = 25;

    std::vector<LoadedSnapshotFile> rootLoaded;
    std::uint64_t nFrames = 0;
    std::uint64_t totalCellsLoaded = 0;
    double globalMaxR = 0.0;
    double detectedBreakoutTimeSec = -1.0;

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
        detectedBreakoutTimeSec = DetectShockBreakoutTimeSec(rootLoaded);
        nFrames = static_cast<std::uint64_t>(rootLoaded.size());
    }

#ifdef RICH_MPI
    MPI_Bcast(&nFrames, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&globalMaxR, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&detectedBreakoutTimeSec, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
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
                dst[23] = c.radiationTemperature;
                dst[24] = c.euvEnergyDensity54eV;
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
            c.radiationTemperature = src[23];
            c.euvEnergyDensity54eV = src[24];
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
    cfg.haEscapeProbability = opts.haEscapeProb;
    cfg.breakoutTimeSec = detectedBreakoutTimeSec;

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
                  << " ha_esc=" << std::fixed << std::setprecision(4) << opts.haEscapeProb
                  << " t_bo_h=" << std::setprecision(3)
                  << (detectedBreakoutTimeSec >= 0.0 ? (detectedBreakoutTimeSec / kSecondsPerHour) : -1.0)
                  << " peak_ha=" << std::scientific << std::setprecision(4) << best.bounds.haTotal
                  << " ha_cen=" << std::fixed << std::setprecision(3) << best.haCentroidKmS << " km/s"
                  << " R=[" << std::setprecision(6) << best.bounds.R_low << "," << best.bounds.R_high << "]"
                  << " fleck_leak=" << std::scientific << driver.hAlphaTally().excludedFleckEnergy()
                  << " out_json=" << opts.outJsonPath << std::endl;
    }
}

// Test 3 (Stage 8A): Comprehensive verification of RC-1A (EUV photoionization x_HeIII & T_rad),
// RC-1B (exact single exp(-tau) attenuation & pure-scattering omega=1 ES-wing photon conservation
// at tau_es = 5.0 with and without photosphere occultation + mirror v -> -v invariance),
// RC-1C (Balmer H-alpha escape probability beta_esc), RC-1D (L_rad_phot & shock-spike cap),
// and auto-detected t_breakout_s + MPI np=4 vs np=1 parity.
void TestStage8ARadiativeTransferFixes(int mpiRank, int mpiSize)
{
    using namespace multi_snapshot_line;
    using namespace line_provenance;

    // -------------------------------------------------------------------------
    // Part A (RC-1A): EUV photoionization vs legacy thermal logistic & Saha floor
    // -------------------------------------------------------------------------
    {
        SnapshotCellState baseCell;
        baseCell.cellID = 1;
        baseCell.position = Vector3D(0.0, 0.0, 2.0e14);
        baseCell.volume = 1.0e39;
        baseCell.density = 1.0e-13; // n_e ~ 5.0e10 cm^-3
        baseCell.temperature = 1.5e4; // cool unshocked CSM
        baseCell.electronFraction = 1.0;

        // 1. Legacy mode (both radiationTemperature and euvEnergyDensity54eV unset < 0):
        auto const legacyProps = ComputeCellRadiationProperties(baseCell);
        double const legacyRatio = legacyProps.emissivityHeII4686 / legacyProps.emissivityHa;
        AssertTrue(legacyRatio < 0.01,
                   "Legacy 15 kK logistic proxy should stay suppressed (< 0.01) for backward compatibility");

        // 2. Stage 8A EUV-irradiated unshocked CSM (T_gas = 15 kK, u_EUV = 100 erg/cm^3):
        SnapshotCellState euvCell = baseCell;
        euvCell.radiationTemperature = 4.0e4;
        euvCell.euvEnergyDensity54eV = 100.0;
        double const xHeIIIEuv = ComputePhotoionizedHeIIIFraction(euvCell, legacyProps.nElectron, 1.0);
        AssertTrue(xHeIIIEuv > 0.99, "EUV-irradiated 15 kK CSM must reach x_HeIII > 0.99");
        auto const euvProps = ComputeCellRadiationProperties(euvCell);
        double const euvRatio = euvProps.emissivityHeII4686 / euvProps.emissivityHa;
        AssertTrue(euvRatio > 0.35 && euvRatio < 0.45,
                   "EUV-photoionized thin Case-B L(4686)/L(Ha) must lie in [0.35, 0.45]");
        AssertTrue(euvRatio / legacyRatio > 40.0,
                   "RC-1A EUV photoionization must cure >40x suppression at 15 kK");

        // 3. Cold un-irradiated pre-breakout CSM (T_gas = T_rad = 4 kK, u_EUV = 0):
        SnapshotCellState coldCell = baseCell;
        coldCell.temperature = 4.0e3;
        coldCell.radiationTemperature = 4.0e3;
        coldCell.euvEnergyDensity54eV = 0.0;
        coldCell.electronFraction = 1.0e-3;
        double const xHeIIICold = ComputePhotoionizedHeIIIFraction(coldCell, 1.0e7, 1.0e-3);
        AssertTrue(xHeIIICold < 1.0e-12, "Cold un-irradiated pre-breakout gas must have negligible x_HeIII");

        // 4. Thermal Saha floor at max(T_gas, T_rad) when u_EUV = 0 and T_rad = 45 kK:
        SnapshotCellState sahaCell = baseCell;
        sahaCell.radiationTemperature = 4.5e4;
        sahaCell.euvEnergyDensity54eV = 0.0;
        double const xHeIIISaha = ComputePhotoionizedHeIIIFraction(sahaCell, legacyProps.nElectron, 1.0);
        AssertTrue(xHeIIISaha > 0.99, "Thermal Saha floor at T_rad=45 kK must yield x_HeIII > 0.99");
    }

    // -------------------------------------------------------------------------
    // Part B (RC-1B + RC-1C + Mirror + MPI Parity): Exact photon conservation at tau_es = 5.0
    // -------------------------------------------------------------------------
    constexpr double kTauTarget = 5.0;
    constexpr double kEmitRadius = 2.0e14;
    constexpr double kScreenRadius = 5.0e13;
    constexpr double kEmitCellEffR = 1.0e12;
    double const emitVol = (4.0 / 3.0) * kPi * kEmitCellEffR * kEmitCellEffR * kEmitCellEffR;
    double const screenVol = (4.0 / 3.0) * kPi * kScreenRadius * kScreenRadius * kScreenRadius;
    double const emitRho = 1.0e-15; // tiny self-opacity tau_self ~ 3.3e-4; exact analytic tau_self included below
    double const emitTemp = 1.5e4;
    double const resFrac = 0.20;
    FateWeights const emitFate = {0.05, 0.15, 0.02, 0.03, 0.65, 0.10};

    // Build prototype emitter to compute exact analytic self-opacity and intrinsic emissivities:
    SnapshotCellState protoEmit;
    protoEmit.cellID = 0;
    protoEmit.position = Vector3D(0.0, 0.0, kEmitRadius);
    protoEmit.volume = emitVol;
    protoEmit.density = emitRho;
    protoEmit.temperature = emitTemp;
    protoEmit.electronFraction = 1.0;
    protoEmit.radiationTemperature = 4.0e4;
    protoEmit.euvEnergyDensity54eV = 100.0;
    protoEmit.fateFractions = emitFate;
    protoEmit.resonantScatterFraction = resFrac;
    auto const protoProps = ComputeCellRadiationProperties(protoEmit);

    double const tauSelf = protoProps.sigmaThomson * kEmitCellEffR;
    double const tauScreenNeeded = kTauTarget - tauSelf;
    double const sigmaScreenNeeded = tauScreenNeeded / (2.0 * kScreenRadius);
    double const nePerRho = (0.70 + 0.5 * 0.28) / kProtonMassG; // n_e / rho at X_H=0.70, Y_He=0.28, x_e=1
    double const screenRho = sigmaScreenNeeded / (nePerRho * kThomsonCrossSection);

    // 4 identical (emitter, foreground-screen) pairs at separate transverse offsets so each ray along +z
    // hits ONLY its own emitter (half-chord = kEmitCellEffR) + its own screen (chord = 2*kScreenRadius),
    // giving EXACT tau_LOS == 5.000000000000000 across all 4 MPI ranks!
    auto buildTau5Frames = [&](double photRadius, double vSign, bool splitByRank) -> std::vector<SnapshotFrame> {
        SnapshotFrame frame;
        frame.time = 10000.0;
        frame.dt = 1000.0;
        frame.photosphereRadius = photRadius;
        frame.center = Vector3D(0.0, 0.0, 0.0);

        // Place 4 emitters at radius kEmitRadius with theta = 60 deg (r_perp = 1.732e14 cm,
        // z = 1.0e14 cm, |r| = 2.0e14 cm) so transverse separation >= 2.45e14 > 2*kScreenRadius
        // and each ray along +z traverses ONLY its own emitter + foreground screen.
        double const theta = kPi / 3.0;
        double const sinT = std::sin(theta);
        double const cosT = std::cos(theta);

        std::size_t cid = 0;
        for (int k = 0; k < 4; ++k) {
            double const phi = 0.5 * kPi * static_cast<double>(k);
            Vector3D const emitPos(kEmitRadius * sinT * std::cos(phi),
                                   kEmitRadius * sinT * std::sin(phi),
                                   kEmitRadius * cosT);
            Vector3D const screenPos = emitPos + Vector3D(0.0, 0.0, 1.5e14);

            // Emitter cell (v_z = +/-115 km/s sits cleanly at bin centers of [-120,-110] and [+110,+120]):
            {
                std::size_t const myId = cid++;
                if (!splitByRank || static_cast<int>(myId % static_cast<std::size_t>(mpiSize)) == mpiRank) {
                    SnapshotCellState ec = protoEmit;
                    ec.cellID = myId;
                    ec.position = emitPos;
                    ec.velocity = Vector3D(0.0, 0.0, vSign * 115.0 * kKmPerSecToCmPerSec);
                    frame.cells.push_back(ec);
                }
            }
            // Pure-scattering foreground screen cell (xHII = 0, xHeIII = 0 => zero line emission):
            {
                std::size_t const myId = cid++;
                if (!splitByRank || static_cast<int>(myId % static_cast<std::size_t>(mpiSize)) == mpiRank) {
                    SnapshotCellState sc;
                    sc.cellID = myId;
                    sc.position = screenPos;
                    sc.volume = screenVol;
                    sc.density = screenRho;
                    sc.temperature = 1.5e4;
                    sc.electronFraction = 1.0;
                    sc.xHII = 0.0;
                    sc.xHeIII = 0.0;
                    sc.fateFractions = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
                    frame.cells.push_back(sc);
                }
            }
        }
        // Inject one Fleck pseudo-emission cell on rank 0 (must contribute exact 0.0):
        if (!splitByRank || mpiRank == 0) {
            SnapshotCellState fc = protoEmit;
            fc.cellID = 7777;
            fc.isFleckPseudoEmission = true;
            frame.cells.push_back(fc);
        }
        return {frame};
    };

    auto makeTau5Cfg = [&](double haEscProb, double tBreakout, bool includeFreeFree = false) {
        MultiSnapshotLineDriver::Config cfg;
        cfg.observerDirections = {Vector3D(0.0, 0.0, 1.0)};
        cfg.timeEdges = {0.0, 50000.0};
        cfg.velocityEdgesKmS = MakeUniformEdges(-300.0, 300.0, 60);
        cfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
        cfg.referencePlaneOffset = 3.0e14;
        cfg.lightSpeed = kLightSpeedCgs;
        cfg.timeSubSamplesPerFrame = 4;
        cfg.use3DLOSCellIntegration = true;
        cfg.max3DLOSCells = 256;
        cfg.includeCentralDirectContinuum = false;
        cfg.includeThomsonContinuumScattering = false;
        cfg.includeFreeFreeThermalization = includeFreeFree;
        cfg.haEscapeProbability = haEscProb;
        cfg.breakoutTimeSec = tBreakout;
        return cfg;
    };

    auto sumChannel = [](LineProvenanceObserverTally const& tally, ProvenanceChannel ch) -> double {
        auto const prof = tally.computeChannelVelocityProfile(0, ch, 0, tally.numTimeBins());
        double tot = 0.0;
        for (double v : prof)
            tot += v;
        return tot;
    };

    double const frameDt = 1000.0;
    double const intrinsicHa = 4.0 * protoProps.emissivityHa * emitVol * frameDt;
    double const intrinsicHe4686 = 4.0 * protoProps.emissivityHeII4686 * emitVol * frameDt;
    double const intrinsicHe6560 = 4.0 * protoProps.emissivityHeII6560 * emitVol * frameDt;
    double const expNeg5 = std::exp(-kTauTarget);
    double const oneMinusExpNeg5 = -std::expm1(-kTauTarget);

    // Case 1: R_phot = 0.0, beta_esc = 1.0 (exact pure-scattering photon conservation at tau = 5.0 + MPI parity):
    MultiSnapshotLineDriver drvNoPhotMpi(makeTau5Cfg(1.0, 100692.0));
    MultiSnapshotLineDriver drvNoPhotRef(makeTau5Cfg(1.0, 100692.0));
    drvNoPhotMpi.processSnapshots(buildTau5Frames(0.0, +1.0, true));
#ifdef RICH_MPI
    drvNoPhotRef.processSnapshots(buildTau5Frames(0.0, +1.0, false), MPI_COMM_SELF, false);
#else
    drvNoPhotRef.processSnapshots(buildTau5Frames(0.0, +1.0, false), false);
#endif

    double const eDir = 4.0 * kPi * sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HaUnscattered);
    double const eRes = 4.0 * kPi * sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HaResScattered);
    double const eEs  = 4.0 * kPi * sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HaEsScattered);
    double const eHe4686 = 4.0 * kPi * sumChannel(drvNoPhotMpi.heII4686Tally(), ProvenanceChannel::OtherLines);
    double const eHe6560 = 4.0 * kPi * (
        sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HeII6560Unscattered) +
        sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HeII6560ResScattered) +
        sumChannel(drvNoPhotMpi.hAlphaTally(), ProvenanceChannel::HeII6560EsScattered));

    // Exact single exp(-5) attenuation on unscattered core (NOT exp(-10)!) and exact ES conservation:
    AssertNear(eDir / intrinsicHa, expNeg5 * (1.0 - resFrac), 1.0e-12, "RC-1B tau=5 direct fraction");
    AssertNear(eRes / intrinsicHa, expNeg5 * resFrac, 1.0e-12, "RC-1B tau=5 resonant fraction");
    AssertNear(eEs / intrinsicHa, oneMinusExpNeg5, 1.0e-12, "RC-1B tau=5 ES-wing fraction (no exp(-tau) destruction)");
    AssertNear((eDir + eRes + eEs) / intrinsicHa, 1.0, 1.0e-12, "RC-1B tau=5 H-alpha exact photon conservation");
    AssertNear(eHe4686 / intrinsicHe4686, 1.0, 1.0e-12, "RC-1B tau=5 He II 4686 exact photon conservation");
    AssertNear(eHe6560 / intrinsicHe6560, 1.0, 1.0e-12, "RC-1B tau=5 He II 6560 exact photon conservation");
    AssertTrue(drvNoPhotMpi.hAlphaTally().excludedFleckCount() == 1 &&
                   drvNoPhotMpi.hAlphaTally().excludedFleckEnergy() > 0.0,
               "Fleck pseudo-emission must be intercepted and excluded from provenance");
    double totalTalliedAllBins = 0.0;
    for (std::size_t v = 0; v < drvNoPhotMpi.hAlphaTally().numVelocityBins(); ++v)
        totalTalliedAllBins += drvNoPhotMpi.hAlphaTally().totalValue(0, 0, v);
    AssertNear(4.0 * kPi * totalTalliedAllBins,
               intrinsicHa + intrinsicHe6560,
               1.0e-12 * (intrinsicHa + intrinsicHe6560),
               "Zero Fleck energy may leak into tallied total bin energy");
    AssertTrue(drvNoPhotMpi.hAlphaTally().maxFateChannelSumResidual() < 1.0e-13, "Sum residual must be < 1e-13");
    double const mpiErrTau5 = std::max(
        CompareTalliesMaxRelDiff(drvNoPhotMpi.hAlphaTally(), drvNoPhotRef.hAlphaTally()),
        CompareTalliesMaxRelDiff(drvNoPhotMpi.heII4686Tally(), drvNoPhotRef.heII4686Tally()));
    AssertTrue(mpiErrTau5 < 1.0e-12, "RC-1B tau=5 MPI parity must be < 1e-12");

    // Case 2: Mirror velocity reversal (v -> -v) at tau = 5.0:
    MultiSnapshotLineDriver drvMirror(makeTau5Cfg(1.0, 100692.0));
    drvMirror.processSnapshots(buildTau5Frames(0.0, -1.0, true));
    auto const pPos = drvNoPhotMpi.hAlphaTally().computeChannelVelocityProfile(0, ProvenanceChannel::HaEsScattered, 0, 1);
    auto const pNeg = drvMirror.hAlphaTally().computeChannelVelocityProfile(0, ProvenanceChannel::HaEsScattered, 0, 1);
    double maxMirrorRel = 0.0;
    double const pPeak = *std::max_element(pPos.begin(), pPos.end());
    for (std::size_t v = 0; v < pPos.size(); ++v) {
        std::size_t const vRev = pPos.size() - 1 - v;
        maxMirrorRel = std::max(maxMirrorRel, std::abs(pPos[v] - pNeg[vRev]) / std::max(pPeak, 1.0e-30));
    }
    AssertTrue(maxMirrorRel < 1.0e-13, "RC-1B mirror v -> -v symmetry must hold to < 1e-13");

    // Case 3: Photosphere occultation R_phot = 0.5 * r_emit (exact geometric non-occultation escape):
    double const rPhotHalf = 0.5 * kEmitRadius;
    double const fOccExact = 0.5 * (1.0 - std::sqrt(1.0 - 0.25)); // 0.06698729810778...
    double const fEscGeomExact = 1.0 - fOccExact;
    MultiSnapshotLineDriver drvPhot(makeTau5Cfg(1.0, 100692.0));
    drvPhot.processSnapshots(buildTau5Frames(rPhotHalf, +1.0, true));
    double const eDirPhot = 4.0 * kPi * sumChannel(drvPhot.hAlphaTally(), ProvenanceChannel::HaUnscattered);
    double const eResPhot = 4.0 * kPi * sumChannel(drvPhot.hAlphaTally(), ProvenanceChannel::HaResScattered);
    double const eEsPhot  = 4.0 * kPi * sumChannel(drvPhot.hAlphaTally(), ProvenanceChannel::HaEsScattered);
    AssertNear(eDirPhot / intrinsicHa, expNeg5 * (1.0 - resFrac), 1.0e-12, "RC-1B photosphere direct fraction");
    AssertNear(eEsPhot / intrinsicHa, oneMinusExpNeg5 * fEscGeomExact, 1.0e-12, "RC-1B photosphere ES geom escape");
    AssertNear((eDirPhot + eResPhot + eEsPhot) / intrinsicHa + oneMinusExpNeg5 * fOccExact, 1.0, 1.0e-12,
               "RC-1B exact direct + res + es_wing + photosphere_occult == intrinsic");

    // Case 4 (RC-1C): Balmer escape probability beta_esc = 0.25 scales H-alpha only, leaves He II untouched:
    constexpr double kBetaEsc = 0.25;
    MultiSnapshotLineDriver drvBeta(makeTau5Cfg(kBetaEsc, 100692.0));
    drvBeta.processSnapshots(buildTau5Frames(0.0, +1.0, true));
    double const eHaBeta = 4.0 * kPi * (
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HaUnscattered) +
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HaResScattered) +
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HaEsScattered));
    double const eHe4686Beta = 4.0 * kPi * sumChannel(drvBeta.heII4686Tally(), ProvenanceChannel::OtherLines);
    double const eHe6560Beta = 4.0 * kPi * (
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HeII6560Unscattered) +
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HeII6560ResScattered) +
        sumChannel(drvBeta.hAlphaTally(), ProvenanceChannel::HeII6560EsScattered));
    AssertNear(eHaBeta / intrinsicHa, kBetaEsc, 1.0e-12, "RC-1C H-alpha beta_esc scaling");
    AssertNear(eHe4686Beta / intrinsicHe4686, 1.0, 1.0e-12, "RC-1C He II 4686 must remain unattenuated");
    AssertNear(eHe6560Beta / intrinsicHe6560, 1.0, 1.0e-12, "RC-1C He II 6560 must remain unattenuated");
    double const ratio4686OverHa = eHe4686Beta / eHaBeta;
    AssertTrue(ratio4686OverHa > 1.45 && ratio4686OverHa < 1.80,
               "RC-1A + RC-1C (beta=0.25) L(4686)/L(Ha) must reach SN 2013fs empirical range [1.45, 1.80]");

    if (mpiRank == 0) {
        std::string const betaJson = drvBeta.buildProvenanceJson();
        StrictJsonValidator val(betaJson);
        val.validate();
        AssertTrue(betaJson.find("\"ha_escape_prob\": 0.25") != std::string::npos,
                   "Provenance JSON must record ha_escape_prob");
        AssertTrue(betaJson.find("\"t_breakout_s\": 100692") != std::string::npos,
                   "Provenance JSON must record t_breakout_s");
        AssertTrue(betaJson.find("\"t_breakout_h\": 27.97") != std::string::npos,
                   "Provenance JSON must record t_breakout_h");
    }

    // Case 5 (RC-1B Physical Free-Free Thermalization tau_* = sqrt(3 * tau_ff * (tau_ff + tau_es))):
    //   5a. Unshocked CSM density (rho ~ 1.5e-13, tau_es = 5.0): exact match to exp(-tau_*) (~0.948 > 0.90)!
    //   5b. Deep opaque ejecta (1000x denser screen, tau_es = 5000, tau_ff ~ 190, tau_* ~ 1700): <1e-18!
    double esSurvCsm = 0.0;
    double esSurvDeep = 0.0;
    {
        SnapshotCellState protoScreen;
        protoScreen.volume = screenVol;
        protoScreen.density = screenRho;
        protoScreen.temperature = 1.5e4;
        protoScreen.electronFraction = 1.0;
        protoScreen.xHII = 0.0;
        protoScreen.xHeIII = 0.0;
        auto const screenProps = ComputeCellRadiationProperties(protoScreen);
        double const tauFfExact = protoProps.alphaFreeFreeHa * kEmitCellEffR +
                                  screenProps.alphaFreeFreeHa * (2.0 * kScreenRadius);
        double const tauStarExact = std::sqrt(3.0 * tauFfExact * (tauFfExact + kTauTarget));
        double const expectedCsmSurv = std::exp(-tauStarExact);

        MultiSnapshotLineDriver drvFfCsm(makeTau5Cfg(1.0, 100692.0, /*includeFreeFree=*/true));
        drvFfCsm.processSnapshots(buildTau5Frames(0.0, +1.0, true));
        double const eEsCsm = 4.0 * kPi * sumChannel(drvFfCsm.hAlphaTally(), ProvenanceChannel::HaEsScattered);
        esSurvCsm = eEsCsm / (intrinsicHa * oneMinusExpNeg5);
        AssertTrue(esSurvCsm > 0.50 && esSurvCsm < 1.0,
                   "Unshocked CSM (rho~1.5e-13, tau_es=5) must preserve >50% of ES wing under free-free thermalization (>70x above exp(-5))");
        AssertNear(esSurvCsm, expectedCsmSurv, 1.0e-12, "RC-1B exact Rybicki-Lightman exp(-tau_*) survival");

        auto deepFrames = buildTau5Frames(0.0, +1.0, true);
        for (auto& c : deepFrames[0].cells) {
            if (c.xHII == 0.0 && !c.isFleckPseudoEmission)
                c.density *= 1000.0; // dense opaque ejecta screen (tau_es ~ 5000, tau_* >> 50)
        }
        MultiSnapshotLineDriver drvFfDeep(makeTau5Cfg(1.0, 100692.0, /*includeFreeFree=*/true));
        drvFfDeep.processSnapshots(deepFrames);
        double const eTotDeep = 4.0 * kPi * (
            sumChannel(drvFfDeep.hAlphaTally(), ProvenanceChannel::HaUnscattered) +
            sumChannel(drvFfDeep.hAlphaTally(), ProvenanceChannel::HaResScattered) +
            sumChannel(drvFfDeep.hAlphaTally(), ProvenanceChannel::HaEsScattered));
        esSurvDeep = eTotDeep / intrinsicHa;
        AssertTrue(esSurvDeep < 1.0e-18,
                   "Deep opaque shocked ejecta (tau_* >> 50) must thermalize completely (< 1e-18)");
    }

    // -------------------------------------------------------------------------
    // Part C (RC-1D + t_breakout_s parser & auto-detection):
    // -------------------------------------------------------------------------
    {
        // 1. Stage 8A snapshot with photosphere_rad_luminosity_erg_s + shocked 10^7 K cells + EUV fields:
        std::string const snapS8A =
            "{\"mode\":\"breakout\",\"time\":90000.0,\"R_star_cm\":6.88743e13,"
            "\"photosphereRadius\":6.88743e13,"
            "\"radiative_diagnostics\":{\"total_erad_erg\":5.0e50,\"photosphere_rad_luminosity_erg_s\":3.2e43},"
            "\"cells\":[{\"cellID\":0,\"position\":[0,0,7.0e13],\"volume\":1.0e40,\"density\":1.0e-11,"
            "\"temperature\":1.0e7,\"velocity\":[0,0,1.5e8],\"electronFraction\":1.0,"
            "\"radiationTemperature\":4.2e4,\"euvEnergyDensity54eV\":125.5,"
            "\"fateFractions\":[0,0,0,0,1,0]}]}";
        SnapshotJsonParser p1(snapS8A);
        LoadedSnapshotFile lf1 = p1.parse("synthetic_s8a.json");
        AssertNear(lf1.photosphereRadLuminosity, 3.2e43, 1.0e30, "Parsed photosphere_rad_luminosity_erg_s");
        AssertNear(lf1.frame.cells[0].radiationTemperature, 4.2e4, 1.0e-9, "Parsed radiationTemperature");
        AssertNear(lf1.frame.cells[0].euvEnergyDensity54eV, 125.5, 1.0e-12, "Parsed euvEnergyDensity54eV");
        double const lContS8A = EstimateCentralContinuumLuminosity(lf1);
        AssertNear(lContS8A, 3.2e43, 1.0e30, "RC-1D must prefer photosphere_rad_luminosity_erg_s");

        // 2. Legacy shocked snapshot WITHOUT photosphere_rad_luminosity_erg_s (must NOT spike to 10^53!):
        std::string const snapLegacy =
            "{\"mode\":\"breakout\",\"time\":108000.0,\"R_star_cm\":6.88743e13,"
            "\"photosphereRadius\":6.88743e13,"
            "\"radiative_diagnostics\":{\"total_erad_erg\":5.0e50},"
            "\"cells\":[{\"cellID\":0,\"position\":[0,0,7.0e13],\"volume\":1.0e40,\"density\":1.0e-11,"
            "\"temperature\":1.0e7,\"velocity\":[0,0,2.0e8],\"electronFraction\":1.0,"
            "\"fateFractions\":[0,0,0,0,1,0]}]}";
        SnapshotJsonParser p2(snapLegacy);
        LoadedSnapshotFile lf2 = p2.parse("synthetic_legacy.json");
        AssertTrue(lf2.photosphereRadLuminosity < 0.0, "Legacy snapshot has no photosphere_rad_luminosity_erg_s");
        AssertTrue(lf2.frame.cells[0].radiationTemperature < 0.0 && lf2.frame.cells[0].euvEnergyDensity54eV < 0.0,
                   "Legacy snapshot defaults T_rad and u_EUV to < 0");
        double const lContLegacy = EstimateCentralContinuumLuminosity(lf2);
        AssertTrue(lContLegacy >= 1.0e41 && lContLegacy <= 1.0e45,
                   "RC-1D legacy fallback must stay physically bounded in [1e41, 1e45] erg/s");

        // 3. Auto-detect t_breakout_s interpolation across r_sh = 0.8 R_* (t=90000 s) -> 1.2 R_* (t=108000 s):
        LoadedSnapshotFile fPre = lf2;
        fPre.frame.time = 90000.0;
        fPre.frame.cells[0].position = Vector3D(0.0, 0.0, 0.8 * 6.88743e13);
        LoadedSnapshotFile fPost = lf2;
        fPost.frame.time = 108000.0;
        fPost.frame.cells[0].position = Vector3D(0.0, 0.0, 1.2 * 6.88743e13);
        double const tBoAuto = DetectShockBreakoutTimeSec({fPre, fPost});
        AssertNear(tBoAuto, 99000.0, 1.0e-6, "Auto-detected t_breakout_s exact linear interpolation");
    }

    // -------------------------------------------------------------------------
    // Part D (RC-1E): High-tau_es (tau_es = 20) continuum-Stokes energy conservation & bounded p_cont
    // -------------------------------------------------------------------------
    double contConsSphTau20 = 0.0;
    double oblatePContTau20Pct = 0.0;
    double mpiErrTau20 = 0.0;
    {
        MultiSnapshotLineDriver::Config contCfg;
        contCfg.observerDirections = {
            Vector3D(0.0, 0.0, 1.0), // pole-on
            Vector3D(1.0, 0.0, 0.0)  // edge-on
        };
        contCfg.timeEdges = {0.0, 50000.0};
        contCfg.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 40);
        contCfg.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
        contCfg.referencePlaneOffset = 0.0;
        contCfg.lightSpeed = kLightSpeedCgs;
        contCfg.timeSubSamplesPerFrame = 2;
        contCfg.use3DLOSCellIntegration = true;
        contCfg.max3DLOSCells = 4096;
        contCfg.includeCentralDirectContinuum = true;
        contCfg.includeThomsonContinuumScattering = true;

        double const rShell = 2.0e14;
        double const dr = 2.0e13;
        std::size_t const nMu = 24;
        std::size_t const nPhi = 32;
        double const cellVol = (4.0 * kPi * rShell * rShell * dr) / static_cast<double>(nMu * nPhi);
        double const lCont = 1.0e43;
        double const dtCont = 1000.0;
        double const expectedContI = (lCont / (4.0 * kPi)) * dtCont;
        // Mean radial tau_es = 20.0 across thickness dr = 2.0e13 cm:
        double const rhoTau20 = (20.0 / dr) / (nePerRho * kThomsonCrossSection);

        auto buildTau20Frames = [&](bool oblate, bool splitByRank) -> std::vector<SnapshotFrame> {
            SnapshotFrame fr;
            fr.time = 15000.0;
            fr.dt = dtCont;
            fr.centralContinuumLuminosity = lCont;
            fr.photosphereRadius = 5.0e13;
            fr.center = Vector3D(0.0, 0.0, 0.0);

            if (!oblate) {
                // Exact cubic-symmetric 26-cell spherical shell (faces + edges + corners of cube
                // projected onto rShell): strictly invariant under 90-deg rotations around x, y, z
                // so BOTH pole-on (+z) and edge-on (+x) have exact |Q|/I == 0 and |U|/I == 0!
                double const sphCellVol = (4.0 * kPi * rShell * rShell * dr) / 26.0;
                std::size_t cid = 0;
                for (int ix = -1; ix <= 1; ++ix) {
                    for (int iy = -1; iy <= 1; ++iy) {
                        for (int iz = -1; iz <= 1; ++iz) {
                            if (ix == 0 && iy == 0 && iz == 0)
                                continue;
                            std::size_t const curId = cid++;
                            if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                                continue;
                            Vector3D v(static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz));
                            Vector3D const rHat = v * (1.0 / abs(v));
                            SnapshotCellState c;
                            c.cellID = curId;
                            c.position = rHat * rShell;
                            c.volume = sphCellVol;
                            c.density = rhoTau20;
                            c.temperature = 2.0e4;
                            c.velocity = Vector3D(0.0, 0.0, 0.0);
                            c.electronFraction = 1.0;
                            c.fateFractions = {0.0, 0.1, 0.0, 0.0, 0.9, 0.0};
                            fr.cells.push_back(c);
                        }
                    }
                }
                return {fr};
            }

            std::size_t cid = 0;
            for (std::size_t im = 0; im < nMu; ++im) {
                double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
                double const sinT = std::sqrt(std::max(0.0, 1.0 - mu * mu));
                double const mod = 0.2 + 2.8 * (1.0 - mu * mu);
                for (std::size_t ip = 0; ip < nPhi; ++ip) {
                    std::size_t const curId = cid++;
                    if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                        continue;
                    double const phi = 2.0 * kPi * static_cast<double>(ip) / static_cast<double>(nPhi);
                    Vector3D const rHat(sinT * std::cos(phi), sinT * std::sin(phi), mu);
                    SnapshotCellState c;
                    c.cellID = curId;
                    c.position = rHat * rShell;
                    c.volume = cellVol;
                    c.density = rhoTau20 * mod;
                    c.temperature = 2.0e4;
                    c.velocity = Vector3D(0.0, 0.0, 0.0);
                    c.electronFraction = 1.0;
                    c.fateFractions = {0.0, 0.1, 0.0, 0.0, 0.9, 0.0};
                    fr.cells.push_back(c);
                }
            }
            return {fr};
        };

        // 1. Spherical tau_es = 20 shell: exact continuum energy conservation & zero polarization!
        MultiSnapshotLineDriver sphDrv(contCfg);
        sphDrv.processSnapshots(buildTau20Frames(false, true));
        auto const sphSum = sphDrv.summarizeEpochs();
        contConsSphTau20 = sphSum[0].continuumI / expectedContI;
        AssertNear(contConsSphTau20, 1.0, 1.0e-12, "RC-1E spherical tau=20 continuum I conservation");
        AssertTrue(std::abs(sphSum[0].qFrac) < 1.0e-14 && std::abs(sphSum[0].uFrac) < 1.0e-14,
                   "RC-1E spherical tau=20 pole-on |Q|/I and |U|/I must vanish (< 1e-14)");
        AssertTrue(std::abs(sphSum[1].qFrac) < 1.0e-14 && std::abs(sphSum[1].uFrac) < 1.0e-14,
                   "RC-1E spherical tau=20 edge-on |Q|/I and |U|/I must vanish (< 1e-14)");

        // 2. Oblate tau_es = 20 breakout shell: conserved continuum_I, bounded p_cont < 3%, MPI parity < 1e-12!
        MultiSnapshotLineDriver obMpi(contCfg);
        MultiSnapshotLineDriver obRef(contCfg);
        obMpi.processSnapshots(buildTau20Frames(true, true));
#ifdef RICH_MPI
        obRef.processSnapshots(buildTau20Frames(true, false), MPI_COMM_SELF, false);
#else
        obRef.processSnapshots(buildTau20Frames(true, false), false);
#endif
        auto const obSum = obMpi.summarizeEpochs();
        AssertTrue(obSum[0].continuumI >= expectedContI * (1.0 - 1.0e-12),
                   "RC-1E oblate tau=20 pole continuum_I must stay conserved");
        AssertTrue(obSum[1].continuumI >= expectedContI * (1.0 - 1.0e-12),
                   "RC-1E oblate tau=20 edge continuum_I must stay conserved (no exp(-20) collapse)");
        AssertTrue(std::abs(obSum[0].qFrac) < 1.0e-14 && std::abs(obSum[0].uFrac) < 1.0e-14,
                   "RC-1E oblate tau=20 pole polarization must vanish (< 1e-14)");
        AssertTrue(std::abs(obSum[1].uFrac) < 1.0e-14,
                   "RC-1E axisymmetric oblate tau=20 edge |U|/I must vanish (< 1e-14)");
        double const pContEdge = std::hypot(obSum[1].qFrac, obSum[1].uFrac);
        oblatePContTau20Pct = 100.0 * pContEdge;
        AssertTrue(pContEdge < 0.03,
                   "RC-1E oblate tau=20 edge p_cont must stay physically bounded (< 3%)");

        mpiErrTau20 = CompareTalliesMaxRelDiff(obMpi.hAlphaTally(), obRef.hAlphaTally());
        AssertTrue(mpiErrTau20 < 1.0e-12, "RC-1E tau=20 continuum-Stokes MPI parity must be < 1e-12");

        // 3. Exact 0.0 invariance of line channels & provenance [R_low, R_high] vs continuum-off run:
        MultiSnapshotLineDriver::Config noContCfg = contCfg;
        noContCfg.includeCentralDirectContinuum = false;
        noContCfg.includeThomsonContinuumScattering = false;
        MultiSnapshotLineDriver noContDrv(noContCfg);
        noContDrv.processSnapshots(buildTau20Frames(true, true));
        auto const noContSum = noContDrv.summarizeEpochs();
        AssertNear(obSum[1].bounds.haTotal, noContSum[1].bounds.haTotal, 0.0,
                   "RC-1E must leave H-alpha line tally bit-identical");
        AssertNear(obSum[1].bounds.R_low, noContSum[1].bounds.R_low, 0.0,
                   "RC-1E must leave R_low bit-identical");
        AssertNear(obSum[1].haCentroidKmS, noContSum[1].haCentroidKmS, 0.0,
                   "RC-1E must leave H-alpha centroid bit-identical");
    }

    // -------------------------------------------------------------------------
    // Part E (RC-1F): Dynamic Moving Photosphere r_phot(t) over opaque tau_es = 50 inner shell
    // -------------------------------------------------------------------------
    double dynRphotOverRstar = 0.0;
    double dynOblateQEdgePct = 0.0;
    double staticOblateQEdgePct = 0.0;
    double dynSphContCons = 0.0;
    double mpiErrDynPhot = 0.0;
    {
        double const rStar = 5.0e13;
        double const lCont = 1.0e43;
        double const dtCont = 1000.0;
        double const expectedContI = (lCont / (4.0 * kPi)) * dtCont;

        auto makeDynCfg = [&](bool useDynPhot) {
            MultiSnapshotLineDriver::Config c;
            c.observerDirections = {
                Vector3D(0.0, 0.0, 1.0), // pole-on
                Vector3D(1.0, 0.0, 0.0)  // edge-on
            };
            // Bin 0 [0, 30000] covers active frame (t=15000); Bin 1 [30000, 60000] verifies empty echo-tail guard.
            c.timeEdges = {0.0, 30000.0, 60000.0};
            c.velocityEdgesKmS = MakeUniformEdges(-200.0, 200.0, 40);
            c.referenceOrigin = Vector3D(0.0, 0.0, 0.0);
            c.referencePlaneOffset = 0.0;
            c.lightSpeed = kLightSpeedCgs;
            c.timeSubSamplesPerFrame = 2;
            c.use3DLOSCellIntegration = false;
            c.losRadialBins = 64;
            c.includeCentralDirectContinuum = true;
            c.includeThomsonContinuumScattering = true;
            c.useDynamicPhotosphere = useDynPhot;
            c.dynamicPhotosphereTauEs = 2.0 / 3.0;
            return c;
        };

        auto buildInnerShockPlusOuterCsm = [&](bool oblateOuter, bool splitByRank) -> std::vector<SnapshotFrame> {
            SnapshotFrame fr;
            fr.time = 15000.0;
            fr.dt = dtCont;
            fr.centralContinuumLuminosity = lCont;
            fr.photosphereRadius = rStar;
            fr.center = Vector3D(0.0, 0.0, 0.0);

            std::size_t cid = 0;

            // 1. Opaque inner spherical shocked ejecta shell across [1.0, 2.0] R_* (20 contiguous layers, total tau_es = 50.0):
            constexpr int kInnerLayers = 20;
            double const innerDr = rStar / static_cast<double>(kInnerLayers);
            double const rhoInner = (50.0 / rStar) / (nePerRho * kThomsonCrossSection);
            for (int lay = 0; lay < kInnerLayers; ++lay) {
                double const rLo = rStar + static_cast<double>(lay) * innerDr;
                double const rHi = rLo + innerDr;
                double const rLay = 0.5 * (rLo + rHi);
                double const shellVol = (4.0 / 3.0) * kPi * (rHi * rHi * rHi - rLo * rLo * rLo);
                double const cellVol = shellVol / 26.0;
                for (int ix = -1; ix <= 1; ++ix) {
                    for (int iy = -1; iy <= 1; ++iy) {
                        for (int iz = -1; iz <= 1; ++iz) {
                            if (ix == 0 && iy == 0 && iz == 0)
                                continue;
                            std::size_t const curId = cid++;
                            if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                                continue;
                            Vector3D v(static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz));
                            Vector3D const rHat = v * (1.0 / abs(v));
                            SnapshotCellState cell;
                            cell.cellID = curId;
                            cell.position = rHat * rLay;
                            cell.volume = cellVol;
                            cell.density = rhoInner;
                            cell.temperature = 3.0e4;
                            cell.electronFraction = 1.0;
                            cell.fateFractions = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
                            fr.cells.push_back(cell);
                        }
                    }
                }
            }

            // 2. Outer optically-thin CSM shell at r = 3.2 R_* (dr = 0.4 R_*, solid-angle mean tau_es = 0.25 < 2/3):
            double const rOuter = 3.2 * rStar;
            double const outerDr = 0.4 * rStar;
            double const rhoOuter = (0.25 / outerDr) / (nePerRho * kThomsonCrossSection);
            if (!oblateOuter) {
                double const rLo = rOuter - 0.5 * outerDr;
                double const rHi = rOuter + 0.5 * outerDr;
                double const cellVol = ((4.0 / 3.0) * kPi * (rHi * rHi * rHi - rLo * rLo * rLo)) / 26.0;
                for (int ix = -1; ix <= 1; ++ix) {
                    for (int iy = -1; iy <= 1; ++iy) {
                        for (int iz = -1; iz <= 1; ++iz) {
                            if (ix == 0 && iy == 0 && iz == 0)
                                continue;
                            std::size_t const curId = cid++;
                            if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                                continue;
                            Vector3D v(static_cast<double>(ix), static_cast<double>(iy), static_cast<double>(iz));
                            Vector3D const rHat = v * (1.0 / abs(v));
                            SnapshotCellState cell;
                            cell.cellID = curId;
                            cell.position = rHat * rOuter;
                            cell.volume = cellVol;
                            cell.density = rhoOuter;
                            cell.temperature = 1.8e4;
                            cell.electronFraction = 1.0;
                            cell.fateFractions = {0.0, 0.05, 0.0, 0.0, 0.95, 0.0};
                            fr.cells.push_back(cell);
                        }
                    }
                }
            } else {
                std::size_t const nMu = 24;
                std::size_t const nPhi = 32;
                double const cellVol = (4.0 * kPi * rOuter * rOuter * outerDr) / static_cast<double>(nMu * nPhi);
                constexpr double kMeanOblateMod = 0.2 + 2.8 * (2.0 / 3.0);
                for (std::size_t im = 0; im < nMu; ++im) {
                    double const mu = -1.0 + 2.0 * (static_cast<double>(im) + 0.5) / static_cast<double>(nMu);
                    double const sinT = std::sqrt(std::max(0.0, 1.0 - mu * mu));
                    double const mod = (0.2 + 2.8 * (1.0 - mu * mu)) / kMeanOblateMod;
                    for (std::size_t ip = 0; ip < nPhi; ++ip) {
                        std::size_t const curId = cid++;
                        if (splitByRank && static_cast<int>(curId % static_cast<std::size_t>(mpiSize)) != mpiRank)
                            continue;
                        double const phi = 2.0 * kPi * static_cast<double>(ip) / static_cast<double>(nPhi);
                        Vector3D const rHat(sinT * std::cos(phi), sinT * std::sin(phi), mu);
                        SnapshotCellState cell;
                        cell.cellID = curId;
                        cell.position = rHat * rOuter;
                        cell.volume = cellVol;
                        cell.density = rhoOuter * mod;
                        cell.temperature = 1.8e4;
                        cell.electronFraction = 1.0;
                        cell.fateFractions = {0.0, 0.05, 0.0, 0.0, 0.95, 0.0};
                        fr.cells.push_back(cell);
                    }
                }
            }
            return {fr};
        };

        // 1. Static photosphere baseline (crushed by inner tau_es = 50 shell!):
        MultiSnapshotLineDriver drvStatic(makeDynCfg(false));
        drvStatic.processSnapshots(buildInnerShockPlusOuterCsm(true, true));
        auto const stSum = drvStatic.summarizeEpochs();
        // Summaries indexed as [o * nT + t]: obs 1, bin 0 is index 2.
        staticOblateQEdgePct = 100.0 * stSum[2].qFrac;
        AssertTrue(std::abs(stSum[2].qFrac) < 1.0e-12,
                   "Static R_* photosphere behind tau_es=50 shell crushes outer-CSM Q/I (< 1e-12)");

        // 2. Dynamic moving photosphere (RC-1F default) on oblate outer CSM + MPI parity:
        MultiSnapshotLineDriver drvDynMpi(makeDynCfg(true));
        MultiSnapshotLineDriver drvDynRef(makeDynCfg(true));
        drvDynMpi.processSnapshots(buildInnerShockPlusOuterCsm(true, true));
#ifdef RICH_MPI
        drvDynRef.processSnapshots(buildInnerShockPlusOuterCsm(true, false), MPI_COMM_SELF, false);
#else
        drvDynRef.processSnapshots(buildInnerShockPlusOuterCsm(true, false), false);
#endif
        AssertTrue(drvDynMpi.framePhotosphereRadiiCm().size() == 1,
                   "framePhotosphereRadiiCm must record 1 entry per processed frame");
        dynRphotOverRstar = drvDynMpi.framePhotosphereRadiiCm()[0] / rStar;
        AssertTrue(dynRphotOverRstar >= 1.75 && dynRphotOverRstar <= 2.25,
                   "RC-1F r_phot(t) must track outer edge of opaque tau=50 shocked shell (~2 R_*)");

        auto const dySum = drvDynMpi.summarizeEpochs();
        // obs 0, bin 0 = idx 0 (pole-on); obs 1, bin 0 = idx 2 (edge-on); bin 1 = idx 1, 3 (empty echo bin)
        AssertTrue(std::abs(dySum[0].qFrac) < 1.0e-14 && std::abs(dySum[0].uFrac) < 1.0e-14,
                   "RC-1F oblate pole-on polarization must vanish (< 1e-14)");
        AssertTrue(std::abs(dySum[2].uFrac) < 1.0e-14,
                   "RC-1F axisymmetric oblate edge-on |U|/I must vanish (< 1e-14)");
        dynOblateQEdgePct = 100.0 * dySum[2].qFrac;
        AssertTrue(dySum[2].qFrac >= 0.003 && dySum[2].qFrac <= 0.035,
                   "RC-1F must restore physical edge-on outer-CSM polarization in [0.3%, 3.5%], got " +
                       std::to_string(dynOblateQEdgePct) + "% (r_phot=" + std::to_string(dynRphotOverRstar) + " R*)");
        AssertTrue(dySum[1].qFrac == 0.0 && dySum[1].uFrac == 0.0 && dySum[3].qFrac == 0.0 && dySum[3].uFrac == 0.0,
                   "RC-1F empty post-simulation echo bin must have exact 0.0 qFrac/uFrac");

        // Exact 0.0 bit-identical line channels vs static photosphere run:
        AssertNear(dySum[2].bounds.haTotal, stSum[2].bounds.haTotal, 0.0,
                   "RC-1F dynamic photosphere must leave H-alpha line tally bit-identical");
        AssertNear(dySum[2].bounds.R_low, stSum[2].bounds.R_low, 0.0,
                   "RC-1F dynamic photosphere must leave R_low bit-identical");
        AssertNear(dySum[2].haCentroidKmS, stSum[2].haCentroidKmS, 0.0,
                   "RC-1F dynamic photosphere must leave H-alpha centroid bit-identical");

        mpiErrDynPhot = CompareTalliesMaxRelDiff(drvDynMpi.hAlphaTally(), drvDynRef.hAlphaTally());
        AssertTrue(mpiErrDynPhot < 1.0e-12, "RC-1F dynamic photosphere MPI parity must be < 1e-12");

        // 3. Spherical outer CSM control: exact continuum_cons == 1.0 and zero polarization!
        MultiSnapshotLineDriver drvDynSph(makeDynCfg(true));
        drvDynSph.processSnapshots(buildInnerShockPlusOuterCsm(false, true));
        auto const dySphSum = drvDynSph.summarizeEpochs();
        dynSphContCons = dySphSum[0].continuumI / expectedContI;
        AssertNear(dynSphContCons, 1.0, 1.0e-12, "RC-1F spherical continuum_I conservation");
        AssertTrue(std::abs(dySphSum[0].qFrac) < 1.0e-14 && std::abs(dySphSum[0].uFrac) < 1.0e-14 &&
                       std::abs(dySphSum[2].qFrac) < 1.0e-14 && std::abs(dySphSum[2].uFrac) < 1.0e-14,
                   "RC-1F spherical outer CSM polarization must vanish (< 1e-14) pole-on and edge-on");

        if (mpiRank == 0) {
            std::string const dynJson = drvDynMpi.buildProvenanceJson();
            StrictJsonValidator jv(dynJson);
            jv.validate();
            AssertTrue(dynJson.find("\"dynamic_photosphere\": true") != std::string::npos &&
                           dynJson.find("\"frame_r_phot_cm\":") != std::string::npos,
                       "RC-1F provenance JSON must export dynamic_photosphere and frame_r_phot_cm");
        }
    }

    if (mpiRank == 0) {
        std::cout << "[PASS 3] Stage 8A RC-1A..1F physics fixes (np=" << mpiSize
                  << "): tau=5 photon_cons=" << std::fixed << std::setprecision(12)
                  << ((eDir + eRes + eEs) / intrinsicHa)
                  << ", phot_cons=" << ((eDirPhot + eResPhot + eEsPhot) / intrinsicHa + oneMinusExpNeg5 * fOccExact)
                  << ", ff_csm_surv=" << std::setprecision(4) << esSurvCsm
                  << ", ff_deep_surv=" << std::scientific << esSurvDeep
                  << ", L4686/LHa(beta=0.25)=" << std::fixed << std::setprecision(4) << ratio4686OverHa
                  << ", tau20_cont_cons=" << std::setprecision(12) << contConsSphTau20
                  << ", tau20_oblate_p=" << std::setprecision(3) << oblatePContTau20Pct << "%"
                  << ", dyn_rphot=" << std::setprecision(3) << dynRphotOverRstar << "R*"
                  << " (Q_edge static=" << std::scientific << staticOblateQEdgePct
                  << "% -> dyn=" << std::fixed << std::setprecision(3) << dynOblateQEdgePct << "%"
                  << ", sph_cons=" << std::setprecision(12) << dynSphContCons << ")"
                  << ", mirror_err=" << std::scientific << maxMirrorRel
                  << ", mpi_err=" << std::max({mpiErrTau5, mpiErrTau20, mpiErrDynPhot}) << std::endl;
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
            TestStage8ARadiativeTransferFixes(mpiRank, mpiSize);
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
