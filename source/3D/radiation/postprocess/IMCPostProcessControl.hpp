#ifndef IMC_POST_PROCESS_CONTROL_HPP
#define IMC_POST_PROCESS_CONTROL_HPP

#include <array>
#include <cstddef>
#include <limits>
#include <unordered_map>
#include <vector>

#include "3D/elementary/Vector3D.hpp"
#include "newtonian/three_dimensional/computational_cell.hpp"

struct IMCPostProcessExternalSource
{
    size_t faceIndex = std::numeric_limits<size_t>::max();
    size_t cellID = std::numeric_limits<size_t>::max();
    size_t interiorCellID = std::numeric_limits<size_t>::max();
    Vector3D location = Vector3D(0.0, 0.0, 0.0);
    Vector3D outwardNormal = Vector3D(0.0, 0.0, 1.0);
    double luminosity = 0.0;
    // Luminosity per group (erg/s), summing to `luminosity`; empty for a
    // Planck spectrum at the face's spectrum temperature.
    std::vector<double> groupLuminosity;
    // Per-face frozen snapshot radiation temperature (K). <= 0 falls back to
    // the cell-level spectrum temperature map or cell gas temperature.
    double spectrumTemperature = 0.0;
};

struct IMCSourceAllocationSummary
{
    bool adaptiveEnabled = false;
    size_t totalPhotons = 0;
    size_t sourceCells = 0;
    size_t boostedCells = 0;
    size_t learnedCells = 0;
    size_t learnedBoostedCells = 0;
    size_t learnedPhotons = 0;
    size_t learnedExtraPhotons = 0;
    size_t minPhotons = 0;
    size_t maxPhotons = 0;
    size_t learnedMinPhotons = 0;
    size_t learnedMaxPhotons = 0;
    double adaptiveScoreSum = 0.0;
    double adaptiveScoreP05 = 0.0;
    double adaptiveScoreP50 = 0.0;
    double adaptiveScoreP95 = 0.0;
    double adaptiveScoreMax = 0.0;
    double adaptiveScoreSpanLow = 0.0;
    double adaptiveScoreSpanHigh = 0.0;
    size_t learnedPhotonsAtLeast1000 = 0;
    size_t learnedPhotonsAtLeast2000 = 0;
    // Allocated cells raised to the learned packet-weight cap, and the
    // packets that added.
    size_t weightCappedCells = 0;
    size_t weightCapExtraPhotons = 0;
};

struct IMCGroupSamplingDiagnostics
{
    size_t totalSampled = 0;
    size_t cellsWithGroupScores = 0;
    double weightCorrectionMin = 1.0;
    double weightCorrectionMax = 1.0;
    double weightCorrectionSum = 0.0;
    size_t weightCorrectionCount = 0;
    size_t weightCorrectionCapped = 0;
    size_t weightCorrectionFallback = 0;
    size_t invalidPdfFallback = 0;
    size_t invalidPdfFallbackPackets = 0;
    double sampledEnergy = 0.0;
    double cappedEnergy = 0.0;
    double cappedEnergyFraction = 0.0;
    bool estimatorPotentiallyBiased = false;
    // Completed source births of one generation by lab-frame birth group:
    // [kind][group], kind = 2 * face + learned (volume/physical,
    // volume/learned, face/physical, face/learned); energy is the birth
    // weight. Per generation only: not accumulated or restarted.
    static constexpr size_t kBirthKinds = 4;
    std::array<std::array<size_t, ENERGY_GROUPS_NUM>, kBirthKinds> birthCount{};
    std::array<std::array<double, ENERGY_GROUPS_NUM>, kBirthKinds> birthEnergy{};
    // Completed-birth weight histogram (decades from 1e30 erg; bin 0 below,
    // last bin above 1e52) and maximum, by birth class (kind + 4 x
    // exploration-fallback cell).
    static constexpr size_t kBirthClasses = 8;
    static constexpr size_t kBirthWeightBins = 24;
    std::array<std::array<size_t, kBirthWeightBins>, kBirthClasses> birthWeightHistogram{};
    std::array<double, kBirthClasses> birthWeightMax{};
};

struct IMCPostProcessControl
{
    struct AdaptiveCells
    {
        bool enabled = false;
        std::unordered_map<size_t, double> scores;
        double strength = 0.0;
        double maxFactor = 1.0;
        double learnedReserveFraction = 0.0;
        double learnedMinFactor = 1.0;
        double observerBudgetMultiplier = 1.0;
        size_t learnedMinPhotons = 0;
        size_t learnedMaxPhotons = 0;
        double scorePower = 1.0;
        // Sum of score^scorePower over the learned cells of all ranks when
        // `scores` holds only this rank's cells; NaN: STORM sums `scores`.
        double globalScoreSum = std::numeric_limits<double>::quiet_NaN();
    } adaptiveCells;

    struct AdaptiveGroups
    {
        bool enabled = false;
        std::unordered_map<size_t, std::array<double, ENERGY_GROUPS_NUM>> scores;
        double strength = 0.0;
        double pdfFloor = 0.0;
        double maxBias = 1.0;
        double maxWeightCorrection = 1.0;
    } adaptiveGroups;

    struct Emission
    {
        bool enabled = false;
        bool useLearnedScores = false;
        bool includeUniformBase = true;
        size_t baseMultiplier = 1;
        size_t learnedBoostFactor = 20;
        size_t learnedExtraBudget = 0;
    } emission;

    std::vector<IMCPostProcessExternalSource> externalSources;
};

struct IMCPostProcessGenerationDiagnostics
{
    IMCSourceAllocationSummary sourceAllocation;
    IMCGroupSamplingDiagnostics groupSampling;
    std::vector<size_t> sourcePhotonsPerCell;
};

#endif // IMC_POST_PROCESS_CONTROL_HPP
