#include "CoolingLimitTimeStep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands_3d.hpp"
#endif

namespace imc_postprocess_tde {
namespace {

constexpr double kGravitationalConstantCgs = 6.67430e-8;  // cm^3 g^-1 s^-2
constexpr int kMaxItsRung = 30;

struct LimitingCellInfo
{
    double metric = std::numeric_limits<double>::infinity();
    size_t id = 0;
    double radius = 0.0;
    double density = 0.0;
    double temperature = 0.0;
};

void ReduceStartupSummary(
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells,
    LimitingCellInfo const& localLimiting,
    StartupDtResult& result)
{
    double localMinDt = std::numeric_limits<double>::infinity();
    double localMaxDt = 0.0;
    for (size_t i = 0; i < nCells; ++i) {
        double const dt = cells[i].dt;
        if (std::isfinite(dt) && dt > 0.0) {
            localMinDt = std::min(localMinDt, dt);
            localMaxDt = std::max(localMaxDt, dt);
        }
    }

    double globalMinDt = localMinDt;
    double globalMaxDt = localMaxDt;
    LimitingCellInfo globalLimiting = localLimiting;

#ifdef RICH_MPI
    MPI_Allreduce(&localMinDt, &globalMinDt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&localMaxDt, &globalMaxDt, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    int commRank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &commRank);
    struct { double value; int rank; } mine{localLimiting.metric, commRank}, owner{0.0, 0};
    MPI_Allreduce(&mine, &owner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

    unsigned long long minCellID = static_cast<unsigned long long>(localLimiting.id);
    double report[3] = {
        localLimiting.radius,
        localLimiting.density,
        localLimiting.temperature
    };
    MPI_Bcast(&minCellID, 1, MPI_UNSIGNED_LONG_LONG, owner.rank, MPI_COMM_WORLD);
    MPI_Bcast(report, 3, MPI_DOUBLE, owner.rank, MPI_COMM_WORLD);

    globalLimiting.metric = owner.value;
    globalLimiting.id = static_cast<size_t>(minCellID);
    globalLimiting.radius = report[0];
    globalLimiting.density = report[1];
    globalLimiting.temperature = report[2];
#endif

    result.globalMinDt = std::isfinite(globalMinDt) ? globalMinDt : 0.0;
    result.globalMaxDt = std::isfinite(globalMaxDt) ? globalMaxDt : 0.0;
    if (std::isfinite(globalLimiting.metric)) {
        result.minDtCellID = globalLimiting.id;
        result.minDtCellRadius = globalLimiting.radius;
        result.minDtCellDensity = globalLimiting.density;
        result.minDtCellTemperature = globalLimiting.temperature;
    }
}

std::vector<Vector3D> ComputeLagrangianFaceVelocities(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    size_t nCells)
{
    std::vector<double> velocity(3 * nCells, 0.0);
    for (size_t i = 0; i < nCells; ++i) {
        velocity[3 * i] = cells[i].velocity.x;
        velocity[3 * i + 1] = cells[i].velocity.y;
        velocity[3 * i + 2] = cells[i].velocity.z;
    }
#ifdef RICH_MPI
    double const zeroProto = 0.0;
    MPI_exchange_data(tess, velocity, true, 3, &zeroProto);
#endif
    size_t const nPoints = velocity.size() / 3;
    auto hasVelocity = [&](size_t point) {
        return point < nPoints && !tess.IsPointOutsideBox(point);
    };
    auto pointVelocity = [&](size_t point) {
        return Vector3D(velocity[3 * point], velocity[3 * point + 1], velocity[3 * point + 2]);
    };

    size_t const nFaces = tess.GetTotalFacesNumber();
    std::vector<Vector3D> faceVelocity(nFaces, Vector3D(0.0, 0.0, 0.0));
    for (size_t face = 0; face < nFaces; ++face) {
        std::pair<size_t, size_t> const& neighbors = tess.GetFaceNeighbors(face);
        bool const first = hasVelocity(neighbors.first);
        bool const second = hasVelocity(neighbors.second);
        if (first && second)
            faceVelocity[face] = 0.5 * (pointVelocity(neighbors.first) + pointVelocity(neighbors.second));
        else if (first)
            faceVelocity[face] = pointVelocity(neighbors.first);
        else if (second)
            faceVelocity[face] = pointVelocity(neighbors.second);
    }
    return faceVelocity;
}

} // namespace

CoolingLimitTimeMode ResolveCoolingLimitTimeMode(
    CoolingLimitTimeMode requested,
    std::vector<ComputationalCell3D> const& cells,
    size_t nOwned,
    bool legacyRestartGlobalCourant)
{
    if (requested != CoolingLimitTimeMode::Auto)
        return requested;
    if (legacyRestartGlobalCourant)
        return CoolingLimitTimeMode::GlobalCourant;

    size_t const count = std::min(nOwned, cells.size());
    double localMinDt = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < count; ++i) {
        double const dt = cells[i].dt;
        if (!std::isfinite(dt) || !(dt > 0.0)) {
            localMinDt = 0.0;
            break;
        }
        localMinDt = std::min(localMinDt, dt);
    }

    double globalMinDt = localMinDt;
#ifdef RICH_MPI
    MPI_Allreduce(&localMinDt, &globalMinDt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (std::isfinite(globalMinDt) && globalMinDt > 0.0)
        return CoolingLimitTimeMode::Snapshot;
    return CoolingLimitTimeMode::ItsRung;
}

Vector3D ComputeFluxLimitedRadiationAcceleration(
    Vector3D const& gradEr,
    double D,
    double Er_vol,
    double density)
{
    if (!(Er_vol > 0.0) || !std::isfinite(Er_vol) ||
        !(density > 0.0) || !std::isfinite(density) ||
        !(D > 0.0) || !std::isfinite(D) ||
        !std::isfinite(gradEr.x) || !std::isfinite(gradEr.y) || !std::isfinite(gradEr.z))
    {
        return Vector3D(0.0, 0.0, 0.0);
    }

    double const gradMag = std::hypot(gradEr.x, gradEr.y, gradEr.z);
    if (!(gradMag > 0.0) || !std::isfinite(gradMag))
        return Vector3D(0.0, 0.0, 0.0);

    double const tildeLambda = CG::CalcSingleFluxLimiter(gradEr, D, Er_vol);
    if (!std::isfinite(tildeLambda) || !(tildeLambda > 0.0))
        return Vector3D(0.0, 0.0, 0.0);

    double const clampedLambda = std::min(tildeLambda, 1.0);
    Vector3D const acc = gradEr * (-clampedLambda / (3.0 * density));
    if (!std::isfinite(acc.x) || !std::isfinite(acc.y) || !std::isfinite(acc.z))
        return Vector3D(0.0, 0.0, 0.0);
    return acc;
}

StartupDtResult ComputeStartupPerCellDt(
    Config const& cfg,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D>& cells,
    EquationOfState const& eos,
    int rank,
    std::vector<double> const& Er_vol,
    std::vector<double> const& D_cell,
    std::vector<Vector3D> const& gradEr,
    bool legacyRestartGlobalCourant)
{
    (void)rank;
    size_t const nCells = tess.GetPointNo();
    if (cells.size() < nCells) {
        UniversalError eo("ComputeStartupPerCellDt: fewer cells than tessellation points");
        eo.addEntry("Cell count", cells.size());
        eo.addEntry("Tessellation point count", nCells);
        throw eo;
    }

    StartupDtResult result;
    result.resolvedMode = ResolveCoolingLimitTimeMode(
        cfg.volumeEmissionCoolingLimitTimeMode, cells, nCells, legacyRestartGlobalCourant);

    if (!std::isfinite(cfg.volumeEmissionCoolingLimitDt) ||
        cfg.volumeEmissionCoolingLimitDt < 0.0)
    {
        UniversalError eo("ComputeStartupPerCellDt: explicit cooling-limit-dt must be non-negative and finite");
        eo.addEntry("coolingLimitDt", cfg.volumeEmissionCoolingLimitDt);
        throw eo;
    }

    // Explicit --volume-emission.cooling-limit-dt overrides the time step uniformly.
    if (cfg.volumeEmissionCoolingLimitDt > 0.0) {
        LimitingCellInfo localLimiting;
        for (size_t i = 0; i < nCells; ++i) {
            cells[i].dt = cfg.volumeEmissionCoolingLimitDt;
            if (i == 0) {
                localLimiting.metric = cfg.volumeEmissionCoolingLimitDt;
                localLimiting.id = cells[i].ID;
                localLimiting.radius = fastabs(tess.GetMeshPoint(i) - cfg.center);
                localLimiting.density = cells[i].density;
                localLimiting.temperature = cells[i].temperature;
            }
        }
        result.globalCourantDt = cfg.volumeEmissionCoolingLimitDt;
        ReduceStartupSummary(cells, nCells, localLimiting, result);
        return result;
    }

    // Snapshot mode preserves cells[i].dt loaded from /CellDt (or /TimeStep).
    if (result.resolvedMode == CoolingLimitTimeMode::Snapshot) {
        int localInvalid = 0;
        LimitingCellInfo localLimiting;
        for (size_t i = 0; i < nCells; ++i) {
            double const dt = cells[i].dt;
            if (!std::isfinite(dt) || !(dt > 0.0)) {
                localInvalid = 1;
                break;
            }
            if (dt < localLimiting.metric) {
                localLimiting.metric = dt;
                localLimiting.id = cells[i].ID;
                localLimiting.radius = fastabs(tess.GetMeshPoint(i) - cfg.center);
                localLimiting.density = cells[i].density;
                localLimiting.temperature = cells[i].temperature;
            }
        }
        int globalInvalid = localInvalid;
#ifdef RICH_MPI
        MPI_Allreduce(&localInvalid, &globalInvalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if (globalInvalid != 0) {
            throw UniversalError(
                "ComputeStartupPerCellDt: snapshot cooling-limit-time-mode requires positive finite cells[i].dt on all owned cells");
        }
        ReduceStartupSummary(cells, nCells, localLimiting, result);
        result.globalCourantDt = result.globalMinDt;
        return result;
    }

    if (!(cfg.volumeEmissionCoolingLimitCfl > 0.0) || !std::isfinite(cfg.volumeEmissionCoolingLimitCfl)) {
        UniversalError eo("ComputeStartupPerCellDt: cooling-limit CFL must be positive and finite");
        eo.addEntry("coolingLimitCfl", cfg.volumeEmissionCoolingLimitCfl);
        throw eo;
    }

    std::vector<Vector3D> const faceVelocity =
        ComputeLagrangianFaceVelocities(tess, cells, nCells);

    double const cfl = cfg.volumeEmissionCoolingLimitCfl;
    double const sourceCfl = cfg.volumeEmissionCoolingLimitSourceCfl;
    double const bhMass = cfg.volumeEmissionCoolingLimitBhMass;
    bool const needLocalOrIts =
        result.resolvedMode == CoolingLimitTimeMode::LocalCourant ||
        result.resolvedMode == CoolingLimitTimeMode::ItsRung;

    double localMinGasRaw = std::numeric_limits<double>::infinity();
    LimitingCellInfo localGasLimiting;
    std::vector<double> dtLim;
    LimitingCellInfo localLimLimiting;
    if (needLocalOrIts)
        dtLim.assign(nCells, std::numeric_limits<double>::infinity());

    for (size_t i = 0; i < nCells; ++i) {
        ComputationalCell3D const& cell = cells[i];
        double const csGas = eos.de2c(
            cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
        face_vec const& faces = tess.GetCellFaces(i);
        double signalGas = 0.0;
        double maxFaceArea = 0.0;
        double maxRelNormalVel = 0.0;
        for (size_t j = 0; j < faces.size(); ++j) {
            size_t const f = faces[j];
            Vector3D n = tess.Normal(f);
            double const nMag = fastabs(n);
            if (nMag > 0.0)
                n *= 1.0 / nMag;
            double const relVel = std::abs(ScalarProd(n, cell.velocity - faceVelocity[f]));
            maxRelNormalVel = std::max(maxRelNormalVel, relVel);
            signalGas = std::max(signalGas, csGas + relVel);
            maxFaceArea = std::max(maxFaceArea, tess.GetArea(f));
        }

        double const rEff = (maxFaceArea > 0.0)
            ? std::min(tess.GetWidth(i), tess.GetVolume(i) / maxFaceArea)
            : tess.GetWidth(i);
        double const dtGasRaw = (signalGas > 0.0 && std::isfinite(signalGas) && rEff > 0.0)
            ? (rEff / signalGas)
            : std::numeric_limits<double>::infinity();
        if (dtGasRaw < localMinGasRaw) {
            localMinGasRaw = dtGasRaw;
            localGasLimiting.metric = dtGasRaw;
            localGasLimiting.id = cell.ID;
            localGasLimiting.radius = fastabs(tess.GetMeshPoint(i) - cfg.center);
            localGasLimiting.density = cell.density;
            localGasLimiting.temperature = cell.temperature;
        }

        if (!needLocalOrIts)
            continue;

        double const D_i = (i < D_cell.size()) ? D_cell[i] : std::numeric_limits<double>::infinity();
        double const sigmaR = (D_i > 0.0 && std::isfinite(D_i))
            ? (CG::speed_of_light / (3.0 * D_i))
            : 0.0;
        double const tauR = sigmaR * rEff;
        double coupling = 0.0;
        if (tauR > 0.0 && std::isfinite(tauR))
            coupling = (tauR > 700.0) ? 1.0 : -std::expm1(-tauR);
        else if (std::isinf(tauR) && tauR > 0.0)
            coupling = 1.0;

        double eradSpec = 0.0;
        if (i < Er_vol.size()) {
            if (Er_vol[i] > 0.0 && std::isfinite(Er_vol[i]) &&
                cell.density > 0.0 && std::isfinite(cell.density))
                eradSpec = Er_vol[i] / cell.density;
        } else if (cell.Erad > 0.0 && std::isfinite(cell.Erad)) {
            eradSpec = cell.Erad;
        }

        double const cs2 = (csGas > 0.0 && std::isfinite(csGas)) ? (csGas * csGas) : 0.0;
        double const cEff = std::sqrt(std::max(0.0, cs2 + (4.0 / 9.0) * eradSpec * coupling));
        double const signalEff = cEff + maxRelNormalVel;
        double const dtWave = (signalEff > 0.0 && std::isfinite(signalEff) && rEff > 0.0)
            ? (cfl * rEff / signalEff)
            : std::numeric_limits<double>::infinity();

        Vector3D aBh(0.0, 0.0, 0.0);
        if (bhMass > 0.0 && std::isfinite(bhMass)) {
            Vector3D const rVec = tess.GetCellCM(i) - cfg.center;
            double const r = std::hypot(rVec.x, rVec.y, rVec.z);
            if (r > 0.0 && std::isfinite(r)) {
                double const invR = 1.0 / r;
                double const gMag = kGravitationalConstantCgs * bhMass / (r * r);
                if (std::isfinite(invR) && std::isfinite(gMag)) {
                    Vector3D const rHat = rVec * invR;
                    aBh = rHat * (-gMag);
                }
            }
        }
        Vector3D const aRad = (i < Er_vol.size() && i < D_cell.size() && i < gradEr.size())
            ? ComputeFluxLimitedRadiationAcceleration(gradEr[i], D_cell[i], Er_vol[i], cell.density)
            : Vector3D(0.0, 0.0, 0.0);
        Vector3D const aTot = aBh + aRad;
        double const aMag = std::hypot(aTot.x, aTot.y, aTot.z);

        double dtAcc = std::numeric_limits<double>::infinity();
        if (sourceCfl > 0.0 && std::isfinite(sourceCfl) &&
            aMag > 0.0 && std::isfinite(aMag) && rEff > 0.0)
        {
            dtAcc = sourceCfl * std::sqrt(2.0 * rEff / aMag);
        }

        double const dtCell = std::min(dtWave, dtAcc);
        if (!(dtCell > 0.0) || !std::isfinite(dtCell)) {
            UniversalError eo("ComputeStartupPerCellDt: non-positive or non-finite local time step");
            eo.addEntry("Cell ID", cell.ID);
            eo.addEntry("dt_wave", dtWave);
            eo.addEntry("dt_acc", dtAcc);
            eo.addEntry("r_eff", rEff);
            throw eo;
        }
        dtLim[i] = dtCell;
        if (dtCell < localLimLimiting.metric) {
            localLimLimiting.metric = dtCell;
            localLimLimiting.id = cell.ID;
            localLimLimiting.radius = fastabs(tess.GetMeshPoint(i) - cfg.center);
            localLimLimiting.density = cell.density;
            localLimLimiting.temperature = cell.temperature;
        }
    }

    double localCourantDt = std::isfinite(localMinGasRaw)
        ? (cfl * localMinGasRaw)
        : std::numeric_limits<double>::infinity();
    double globalCourantDt = localCourantDt;
#ifdef RICH_MPI
    MPI_Allreduce(&localCourantDt, &globalCourantDt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (!(globalCourantDt > 0.0) || !std::isfinite(globalCourantDt)) {
        UniversalError eo("ComputeStartupPerCellDt: global Courant time step is not positive and finite");
        eo.addEntry("globalCourantDt", globalCourantDt);
        throw eo;
    }
    result.globalCourantDt = globalCourantDt;

    if (result.resolvedMode == CoolingLimitTimeMode::GlobalCourant) {
        for (size_t i = 0; i < nCells; ++i)
            cells[i].dt = globalCourantDt;
        ReduceStartupSummary(cells, nCells, localGasLimiting, result);
        return result;
    }

    if (result.resolvedMode == CoolingLimitTimeMode::LocalCourant) {
        for (size_t i = 0; i < nCells; ++i)
            cells[i].dt = dtLim[i];
        ReduceStartupSummary(cells, nCells, localLimLimiting, result);
        return result;
    }

    // CoolingLimitTimeMode::ItsRung: quantize to power-of-2 rungs and enforce
    // 2:1 neighbor rung closure (skipping outer-box mirror ghosts).
    double localDtMin = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < nCells; ++i)
        localDtMin = std::min(localDtMin, dtLim[i]);
    double globalDtMin = localDtMin;
#ifdef RICH_MPI
    MPI_Allreduce(&localDtMin, &globalDtMin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (!(globalDtMin > 0.0) || !std::isfinite(globalDtMin)) {
        UniversalError eo("ComputeStartupPerCellDt: ItsRung minimum time step is not positive and finite");
        eo.addEntry("globalDtMin", globalDtMin);
        throw eo;
    }

    std::vector<int> k(nCells, 0);
    for (size_t i = 0; i < nCells; ++i) {
        double const ratio = dtLim[i] / globalDtMin;
        int rung = 0;
        if (std::isinf(ratio) && ratio > 0.0) {
            rung = kMaxItsRung;
        } else if (ratio > 1.0 && std::isfinite(ratio)) {
            double const log2Ratio = std::log2(ratio);
            rung = (log2Ratio >= static_cast<double>(kMaxItsRung))
                ? kMaxItsRung
                : static_cast<int>(std::floor(log2Ratio));
        }
        rung = std::clamp(rung, 0, kMaxItsRung);
        while (rung > 0 && std::ldexp(globalDtMin, rung) > dtLim[i] * (1.0 + 1e-12))
            --rung;
        k[i] = rung;
    }

#ifdef RICH_MPI
    int const ghostProto = kMaxItsRung;
#endif
    std::vector<size_t> neighbors;
    for (;;) {
        k.resize(nCells);
#ifdef RICH_MPI
        MPI_exchange_data(tess, k, true, 1, &ghostProto);
#endif
        uint64_t localChanged = 0;
        for (size_t i = 0; i < nCells; ++i) {
            tess.GetNeighbors(i, neighbors);
            int target = k[i];
            for (size_t nb : neighbors) {
                if (tess.IsPointOutsideBox(nb) || nb >= k.size())
                    continue;
                if (k[nb] < kMaxItsRung && k[nb] + 1 < target)
                    target = k[nb] + 1;
            }
            if (target < k[i]) {
                k[i] = target;
                ++localChanged;
            }
        }
        uint64_t globalChanged = localChanged;
#ifdef RICH_MPI
        MPI_Allreduce(&localChanged, &globalChanged, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
        if (globalChanged == 0)
            break;
    }

    for (size_t i = 0; i < nCells; ++i)
        cells[i].dt = std::ldexp(globalDtMin, k[i]);

    ReduceStartupSummary(cells, nCells, localLimLimiting, result);
    return result;
}

} // namespace imc_postprocess_tde
