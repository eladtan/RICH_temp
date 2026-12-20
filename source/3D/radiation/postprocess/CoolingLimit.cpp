#include "CoolingLimit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "AdaptiveStatistics.hpp"
#include "FluxSourceCalculation.hpp"
#include "TemperatureRelaxation.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/SourceTerm3D.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands_3d.hpp"
#endif

namespace imc_postprocess_tde {
namespace {

// Smallest s in (0, sMax] at which rate(s) reaches target, by bisection;
// rate(0) = 0 < target < rate(sMax). rate need not be monotonic (the opacity
// depends on temperature); any crossing is a valid cap.
double SolveForRate(std::function<double(double)> const& rate, double sMax, double target)
{
    double lo = 0.0;
    double hi = sMax;
    for(int iteration = 0; iteration < 4000; ++iteration)
    {
        if(hi - lo <= 1e-14 * hi)
            return 0.5 * (lo + hi);
        double const mid = 0.5 * (lo + hi);
        double const value = rate(mid);
        if(!std::isfinite(value))
        {
            UniversalError eo("Cooling limit: non-finite exchange rate during the temperature solve");
            eo.addEntry("s", mid);
            throw eo;
        }
        if(value > target)
            hi = mid;
        else
            lo = mid;
    }
    throw UniversalError("Cooling limit: temperature solve did not converge");
}

UniversalError CellError(std::string const& what, double T, double E, double V)
{
    UniversalError eo(what);
    eo.addEntry("Temperature", T);
    eo.addEntry("Radiation energy density", E);
    eo.addEntry("Volume", V);
    return eo;
}

struct CourantCell
{
    double time = std::numeric_limits<double>::max();  // without the CFL factor
    size_t id = 0;
    double radius = 0.0;
    double density = 0.0;
    double temperature = 0.0;
};

// Hydro time step from the RICH Courant condition. The snapshot has no mesh
// velocities; on RICH's Lagrangian mesh the faces move with the gas, so each
// face gets the mean velocity of its two cells (the one cell's velocity at
// the box boundary).
double CourantHydroTime(Config const& cfg, PostprocessRuntime& runtime, CourantCell& limiting)
{
    Voronoi3D& tess = runtime.tess;
    size_t const nCells = tess.GetPointNo();
    std::vector<double> velocity(3 * nCells);
    for(size_t i = 0; i < nCells; ++i)
    {
        velocity[3 * i] = runtime.cells[i].velocity.x;
        velocity[3 * i + 1] = runtime.cells[i].velocity.y;
        velocity[3 * i + 2] = runtime.cells[i].velocity.z;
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
    for(size_t face = 0; face < nFaces; ++face)
    {
        std::pair<size_t, size_t> const& neighbors = tess.GetFaceNeighbors(face);
        bool const first = hasVelocity(neighbors.first);
        bool const second = hasVelocity(neighbors.second);
        if(first && second)
            faceVelocity[face] = 0.5 * (pointVelocity(neighbors.first) + pointVelocity(neighbors.second));
        else if(first)
            faceVelocity[face] = pointVelocity(neighbors.first);
        else if(second)
            faceVelocity[face] = pointVelocity(neighbors.second);
    }

    ZeroForce3D noSource;
    CourantFriedrichsLewy courant(cfg.volumeEmissionCoolingLimitCfl, 1.0, noSource);
    double const hydroTime = courant(tess, runtime.cells, *runtime.eos, faceVelocity, runtime.snapshotTime);

    // Report only: the cell with the smallest Courant time, same expression
    // as CourantFriedrichsLewy::operator().
    CourantCell local;
    for(size_t i = 0; i < nCells; ++i)
    {
        ComputationalCell3D const& cell = runtime.cells[i];
        double const soundSpeed = runtime.eos->de2c(
            cell.density, cell.internal_energy, cell.tracers, ComputationalCell3D::tracerNames);
        face_vec const& faces = tess.GetCellFaces(i);
        double signal = 0.0;
        double maxFaceArea = 0.0;
        for(size_t j = 0; j < faces.size(); ++j)
        {
            Vector3D n = tess.Normal(faces[j]);
            n *= 1.0 / fastabs(n);
            signal = std::max(signal, soundSpeed + std::abs(ScalarProd(n, cell.velocity - faceVelocity[faces[j]])));
            maxFaceArea = std::max(maxFaceArea, tess.GetArea(faces[j]));
        }
        double const time = std::min(tess.GetWidth(i), tess.GetVolume(i) / maxFaceArea) / signal;
        if(time < local.time)
        {
            local.time = time;
            local.id = cell.ID;
            local.radius = fastabs(tess.GetMeshPoint(i) - cfg.center);
            local.density = cell.density;
            local.temperature = cell.temperature;
        }
    }
    limiting = local;
#ifdef RICH_MPI
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    struct { double value; int rank; } mine{local.time, rank}, owner{};
    MPI_Allreduce(&mine, &owner, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    double report[5] = {local.time, static_cast<double>(local.id), local.radius, local.density, local.temperature};
    MPI_Bcast(report, 5, MPI_DOUBLE, owner.rank, MPI_COMM_WORLD);
    limiting.time = report[0];
    limiting.id = static_cast<size_t>(report[1]);
    limiting.radius = report[2];
    limiting.density = report[3];
    limiting.temperature = report[4];
#endif
    if(!(hydroTime > 0.0) || !std::isfinite(hydroTime))
    {
        UniversalError eo("Cooling limit: the Courant hydro time step is not positive and finite");
        eo.addEntry("Hydro time", hydroTime);
        throw eo;
    }
    return hydroTime;
}

} // namespace

CoolingLimitOutcome LimitCellCooling(
    double const T,
    double const E,
    double const V,
    double const hydroTime,
    CoolingLimitMaterial const& material)
{
    if(!(T > 0.0) || !std::isfinite(T) || !(E >= 0.0) || !std::isfinite(E) ||
       !(V > 0.0) || !std::isfinite(V))
        throw CellError("Cooling limit received an invalid cell state", T, E, V);
    if(!(hydroTime > 0.0) || !std::isfinite(hydroTime))
        throw CellError("Cooling limit requires a positive, finite hydro time", T, E, V);

    double const a = CG::radiation_constant;
    double const c = CG::speed_of_light;
    double const aT4 = a * T * T * T * T;
    double const kappa = material.planckOpacity(T);
    if(!(kappa >= 0.0) || !std::isfinite(kappa))
        throw CellError("Cooling limit: invalid Planck opacity", T, E, V);

    CoolingLimitOutcome outcome;
    outcome.temperature = T;
    outcome.netBefore = c * kappa * (aT4 - E) * V;
    outcome.netAfter = outcome.netBefore;

    // Radiative equilibrium to round-off (snapshot E = rho * (aT^4 / rho)).
    if(std::abs(aT4 - E) <= 1e-12 * std::max(aT4, E))
        return outcome;
    if(aT4 > E)
    {
        double const cv = material.heatCapacity;
        double const u = material.snapshotInternalEnergyDensity;
        if(!(cv > 0.0) || !std::isfinite(cv) || !(u > 0.0) || !std::isfinite(u))
        {
            UniversalError eo = CellError("Cooling limit: invalid heat capacity or internal energy", T, E, V);
            eo.addEntry("Heat capacity", cv);
            eo.addEntry("Internal energy density", u);
            throw eo;
        }
        // Energy the hydro's Fleck step removes per step when
        // beta c kappa dt >> 1 (Diffusion.cpp), per hydro time.
        double const beta = std::max(1.0, 0.5 * cv * T / u) * 4.0 * a * T * T * T / cv;
        double const cap = (aT4 - E) * V / (beta * hydroTime);
        if(!(outcome.netBefore > cap))
            return outcome;
        // Net emission at T' with s = aT'^4 - E in (0, aT^4 - E].
        auto net = [&](double s) {
            return c * material.planckOpacity(std::pow((E + s) / a, 0.25)) * s * V;
        };
        double const s = SolveForRate(net, aT4 - E, cap);
        outcome.kind = CoolingLimitKind::Hot;
        outcome.temperature = std::pow((E + s) / a, 0.25);
        outcome.netAfter = net(s);
    }
    else if(aT4 < E)
    {
        double const radiationTemperature = std::pow(E / a, 0.25);
        double const deficit =
            (material.internalEnergyDensity(radiationTemperature) - material.internalEnergyDensity(T)) * V;
        if(!(deficit > 0.0) || !std::isfinite(deficit))
        {
            UniversalError eo = CellError(
                "Cooling limit: internal energy does not increase with temperature", T, E, V);
            eo.addEntry("Energy to reach the radiation temperature", deficit);
            throw eo;
        }
        double const cap = deficit / hydroTime;
        if(!(-outcome.netBefore > cap))
            return outcome;
        // Net absorption at T' with s = E - aT'^4 in (0, E - aT^4].
        auto absorption = [&](double s) {
            return c * material.planckOpacity(std::pow((E - s) / a, 0.25)) * s * V;
        };
        double const s = SolveForRate(absorption, E - aT4, cap);
        outcome.kind = CoolingLimitKind::Cold;
        outcome.temperature = std::pow((E - s) / a, 0.25);
        outcome.netAfter = -absorption(s);
    }
    return outcome;
}

namespace {

// Global counters of one limit sweep.
struct LimitSweep
{
    uint64_t counts[3] = {0, 0, 0};  // processed outside, hot limited, cold limited
    double sums[2] = {0.0, 0.0};      // net before, net after
    double maxChange = 0.0;
};

enum class LimitStage { Stage1, Stage2, Grey };

// Recomputes opacity scale factors alpha_i(T_snap) evaluated at origT for all
// owned cells (used when Rosseland scaling clears factors during Stage-1 and
// Phase B requires frozen alpha(T_snap)).
void RestoreSnapshotOpacityScaleFactors(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
#if ENERGY_GROUPS_NUM > 1
    if(cfg.opacityScaleMode == OpacityScaleMode::None || !runtime.opacity || !runtime.greyOpacity ||
       !runtime.applyOpacityScaleFactors)
        return;
    // Clear existing scale factors before evaluating unscaled MG opacity.
    runtime.applyOpacityScaleFactors(std::unordered_map<size_t, double>());
    size_t const nCells = runtime.tess.GetPointNo();
    std::unordered_map<size_t, double> factors;
    factors.reserve(nCells);
    for(size_t i = 0; i < nCells && i < runtime.cells.size(); ++i)
    {
        ComputationalCell3D atSnap = runtime.cells[i];
        if(runtime.localCellStateInitialized && i < runtime.localCellState.size() &&
           runtime.localCellState[i].origT > 0.0 && std::isfinite(runtime.localCellState[i].origT))
            atSnap.temperature = runtime.localCellState[i].origT;
        double alpha = 1.0;
        if(ComputeOpacityScaleFactor(*runtime.opacity, *runtime.greyOpacity, atSnap,
                                     cfg.opacityScaleMode, alpha))
        {
            if(cfg.opacityScaleAlphaMin > 0.0)
                alpha = std::max(alpha, cfg.opacityScaleAlphaMin);
            if(cfg.opacityScaleAlphaMax > 0.0)
                alpha = std::min(alpha, cfg.opacityScaleAlphaMax);
        }
        else
        {
            alpha = 1.0;
        }
        factors.emplace(runtime.cells[i].ID, alpha);
    }
    runtime.applyOpacityScaleFactors(std::move(factors));
#else
    (void)cfg;
    (void)runtime;
#endif
}

// Rank-local LimitCellCooling sweep over owned outside cells for Stage-1,
// Stage-2 fallback, or Grey pass (zero Allgatherv). Collective.
LimitSweep LimitLocalCells(
    Config const& cfg,
    PostprocessRuntime& runtime,
    double fallbackHydroTime,
    OpacityCalculator const& planckOpacity,
    bool rosselandScaled,
    LimitStage stage)
{
    size_t const nCells = runtime.tess.GetPointNo();
    if(runtime.cells.size() < nCells)
        throw UniversalError("Cooling limit: fewer cells than tessellation points");
    if(!runtime.localCellStateInitialized || runtime.localCellState.size() < nCells)
        throw UniversalError("Cooling limit: rank-local post-process cell state is not initialized");

    using State = PostprocessRuntime::LocalCellPostProcessState;
    bool const emissionMode = cfg.volumeEmissionCoolingLimitMode == CoolingLimitMode::Emission;
    bool const phaseBEnabled = cfg.temperatureRelaxationIterations > 0;
    LimitSweep sweep;
    int localHasCap = 0;

    for(size_t i = 0; i < nCells; ++i)
    {
        State& st = runtime.localCellState[i];
        if((st.flags & State::kOutside) == 0)
            continue;
        if(stage == LimitStage::Stage1)
        {
            // When Phase B is enabled, Stage-1 caps only non-LTE shock cells
            // (!kLteEligible); LTE cells are relaxed in Phase B (with Stage-2
            // fallback for under-sampled ones).
            if(phaseBEnabled && (st.flags & State::kLteEligible) != 0)
                continue;
        }
        else if(stage == LimitStage::Stage2)
        {
            if((st.flags & State::kLteEligible) == 0)
                continue;
            if(st.cumulativeLambda >= cfg.temperatureRelaxationMinCumulativeConfidence)
                continue;
            // Restore original snapshot state before applying fallback cooling limit.
            runtime.cells[i].temperature = st.origT;
            runtime.cells[i].Erad = st.origErad;
            st.effectiveElectronT = st.origT;
            st.emissionCap = 0.0;
            st.flags &= ~State::kPhaseBUpdated;
            if(runtime.localComptonEgActive && i < runtime.localComptonEg.size())
            {
                InitializeCellComptonEgFromSnapshot(
                    cfg, runtime.opacity.get(), runtime.cells[i], st.origErad, runtime.localComptonEg[i]);
            }
        }

        ComputationalCell3D& cell = runtime.cells[i];
        double const cellDt = (cfg.volumeEmissionCoolingLimitDt > 0.0)
            ? cfg.volumeEmissionCoolingLimitDt
            : ((cell.dt > 0.0 && std::isfinite(cell.dt)) ? cell.dt : fallbackHydroTime);
        double const rho = cell.density;
        CoolingLimitMaterial material;
        // Rosseland scaling: the cell at the trial temperature, copied once.
        ComputationalCell3D atTemperature;
        if(rosselandScaled)
            atTemperature = cell;
        material.planckOpacity = [&](double temperature) {
            double scale = 1.0;
            if(rosselandScaled)
            {
                atTemperature.temperature = temperature;
                if(!ComputeOpacityScaleFactor(*runtime.opacity, *runtime.greyOpacity, atTemperature,
                                              OpacityScaleMode::Rosseland, scale))
                {
                    UniversalError eo("Cooling limit: no Rosseland opacity scale factor");
                    eo.addEntry("Cell ID", cell.ID);
                    eo.addEntry("Temperature", temperature);
                    throw eo;
                }
                if(cfg.opacityScaleAlphaMin > 0.0)
                    scale = std::max(scale, cfg.opacityScaleAlphaMin);
                if(cfg.opacityScaleAlphaMax > 0.0)
                    scale = std::min(scale, cfg.opacityScaleAlphaMax);
            }
            return scale * planckOpacity.CalcPlanckOpacityAtTemperature(cell, temperature);
        };
        material.internalEnergyDensity = [&](double temperature) {
            return rho * runtime.eos->dT2e(rho, temperature, cell.tracers, ComputationalCell3D::tracerNames);
        };
        material.heatCapacity = runtime.eos->dT2cv(rho, cell.temperature, cell.tracers, ComputationalCell3D::tracerNames);
        material.snapshotInternalEnergyDensity = rho * cell.internal_energy;
        CoolingLimitOutcome outcome;
        try
        {
            outcome = LimitCellCooling(
                cell.temperature, rho * cell.Erad, runtime.tess.GetVolume(i), cellDt, material);
        }
        catch(UniversalError& eo)
        {
            eo.addEntry("Cell ID", cell.ID);
            eo.addEntry("Density", rho);
            eo.addEntry("Cell dt", cellDt);
            throw;
        }
        ++sweep.counts[0];
        sweep.sums[0] += outcome.netBefore;
        sweep.sums[1] += outcome.netAfter;
        if(outcome.kind == CoolingLimitKind::Unchanged)
            continue;
        ++sweep.counts[outcome.kind == CoolingLimitKind::Hot ? 1 : 2];
        uint32_t const stageFlag = (stage == LimitStage::Stage2)
            ? State::kStage2Cooled : State::kStage1Cooled;
        st.flags |= stageFlag;
        if(outcome.kind == CoolingLimitKind::Hot)
        {
            // Thermal-balance capped electron temperature for Compton and DDMC
            // Morel T_F in both Emission and Temperature modes.
            st.effectiveElectronT = outcome.temperature;
            if(emissionMode)
            {
                if(!(outcome.netAfter > 0.0) || !std::isfinite(outcome.netAfter))
                {
                    UniversalError eo("Cooling limit: a hot-limited cell has an invalid cap");
                    eo.addEntry("Cell ID", cell.ID);
                    eo.addEntry("Cap", outcome.netAfter);
                    throw eo;
                }
                st.emissionCap = outcome.netAfter;
                localHasCap = 1;
                continue;
            }
            sweep.maxChange = std::max(
                sweep.maxChange, std::abs(outcome.temperature - cell.temperature) / cell.temperature);
            cell.temperature = outcome.temperature;
            st.emissionCap = 0.0;
        }
        else
        {
            sweep.maxChange = std::max(
                sweep.maxChange, std::abs(outcome.temperature - cell.temperature) / cell.temperature);
            cell.temperature = outcome.temperature;
            st.effectiveElectronT = outcome.temperature;
            st.emissionCap = 0.0;
        }
    }

    int globalHasCap = localHasCap;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sweep.counts, 3, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, sweep.sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &sweep.maxChange, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &globalHasCap, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if(stage == LimitStage::Stage2)
        runtime.coolingLimitHasEmissionCaps = runtime.coolingLimitHasEmissionCaps || (globalHasCap != 0);
    else
        runtime.coolingLimitHasEmissionCaps = (globalHasCap != 0);
    return sweep;
}

void StoreSweep(LimitSweep const& sweep, PostprocessRuntime::CoolingLimitSummary& summary)
{
    summary.applied = true;
    summary.outsideCells = sweep.counts[0];
    summary.hotLimitedCells = sweep.counts[1];
    summary.coldLimitedCells = sweep.counts[2];
    summary.netEmissionBefore = sweep.sums[0];
    summary.netEmissionAfter = sweep.sums[1];
    summary.maxRelativeTemperatureChange = sweep.maxChange;
}

// Rank 0 prints the VOLUME_EMISSION_COOLING_LIMIT line; `pass` is empty for
// the multigroup pass's limit (the line it has always printed).
void PrintCoolingLimit(
    Config const& cfg,
    PostprocessRuntime const& runtime,
    PostprocessRuntime::CoolingLimitSummary const& summary,
    std::string const& pass,
    std::string const& planckOpacity)
{
    if(runtime.rank != 0)
        return;
    std::ostringstream line;
    line << std::setprecision(4) << "VOLUME_EMISSION_COOLING_LIMIT";
    if(!pass.empty())
        line << " pass=" << pass;
    line << " hydro_time=" << summary.hydroTime << " s";
    if(summary.hydroTimeFromCourant)
        line << " source=courant cfl=" << cfg.volumeEmissionCoolingLimitCfl
             << " courant_cell_id=" << summary.courantCellID
             << " courant_cell_r=" << summary.courantCellRadius
             << " courant_cell_rho=" << summary.courantCellDensity
             << " courant_cell_T=" << summary.courantCellTemperature;
    else
        line << " source=explicit";
    line << " planck_opacity=" << planckOpacity
         << " mode=" << (cfg.volumeEmissionCoolingLimitMode == CoolingLimitMode::Emission ? "emission" : "temperature")
         << " outside_cells=" << summary.outsideCells
         << " hot_limited=" << summary.hotLimitedCells
         << " cold_limited=" << summary.coldLimitedCells
         << " net_emission_before=" << summary.netEmissionBefore
         << " net_emission_after=" << summary.netEmissionAfter << " erg/s"
         << " max_relative_dT=" << summary.maxRelativeTemperatureChange;
    std::cout << line.str() << std::endl;
}

} // namespace

void InitializeCellComptonEgFromSnapshot(
    Config const& cfg,
    OpacityCalculator const* multigroupOpacity,
    ComputationalCell3D const& cell,
    double origErad,
    std::array<double, ENERGY_GROUPS_NUM>& outEg)
{
    outEg.fill(0.0);
    if(!(cell.density > 0.0) || !std::isfinite(cell.density))
        return;
    if(cfg.snapshotGroupEnergyUsable && cell.Eg.size() == static_cast<size_t>(ENERGY_GROUPS_NUM))
    {
        for(size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
        {
            double const egVol = cell.density * cell.Eg[g];
            outEg[g] = (egVol > 0.0 && std::isfinite(egVol)) ? egVol : 0.0;
        }
        return;
    }
    // Grey snapshot: split volumetric rho * E_rad by integrated Planck
    // fractions evaluated at T_rad = (rho * E_rad / a)^(1/4) (never at T_gas).
    double const eRadVol = cell.density * origErad;
    if(!(eRadVol > 0.0) || !std::isfinite(eRadVol))
        return;
    double const tRad = std::pow(eRadVol / CG::radiation_constant, 0.25);
    double const kTrad = CG::boltzmann_constant * tRad;
    if(!(kTrad > 0.0) || !std::isfinite(kTrad) || multigroupOpacity == nullptr ||
       multigroupOpacity->energy_groups_boundary.size() != static_cast<size_t>(ENERGY_GROUPS_NUM) + 1)
    {
        double const uniform = eRadVol / static_cast<double>(ENERGY_GROUPS_NUM);
        outEg.fill(uniform);
        return;
    }
    std::vector<double> const& edges = multigroupOpacity->energy_groups_boundary;
    std::array<double, ENERGY_GROUPS_NUM> weights{};
    double sumW = 0.0;
    for(size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
    {
        double const a = edges[g] / kTrad;
        double const b = std::min(edges[g + 1] / kTrad, 500.0);
        if(b > a && a < 500.0)
        {
            double const w = planck_integral::planck_integral(a, b);
            if(w > 0.0 && std::isfinite(w))
            {
                weights[g] = w;
                sumW += w;
            }
        }
    }
    if(sumW > 0.0)
    {
        for(size_t g = 0; g < static_cast<size_t>(ENERGY_GROUPS_NUM); ++g)
            outEg[g] = eRadVol * (weights[g] / sumW);
    }
}

void InitializeLocalCellPostProcessState(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    size_t const nCells = runtime.tess.GetPointNo();
    if(runtime.cells.size() < nCells)
        throw UniversalError("InitializeLocalCellPostProcessState: fewer cells than tessellation points");

    using State = PostprocessRuntime::LocalCellPostProcessState;
    std::vector<unsigned char> const outside =
        cfg.fluxSourceCompare ? BuildOutsideFluxSourceMask(cfg, runtime) : std::vector<unsigned char>();

    runtime.localCellState.assign(nCells, State{});
    bool const wantComptonEg = cfg.compton && (ENERGY_GROUPS_NUM > 1);
    runtime.localComptonEgActive = wantComptonEg;
    if(wantComptonEg)
        runtime.localComptonEg.resize(nCells);
    else
    {
        runtime.localComptonEg.clear();
        runtime.localComptonEg.shrink_to_fit();
    }

    for(size_t i = 0; i < nCells; ++i)
    {
        ComputationalCell3D const& cell = runtime.cells[i];
        State& st = runtime.localCellState[i];
        st.origT = cell.temperature;
        st.origErad = cell.Erad;
        st.effectiveElectronT = cell.temperature;
        st.emissionCap = 0.0;
        st.cumulativeLambda = 0.0;
        uint32_t flags = 0;
        bool const isOutside = (i < outside.size() && outside[i] != 0) &&
            (!runtime.fluxSourceEnclosedComputed ||
             runtime.fluxSourceEnclosedCellIDs.find(cell.ID) == runtime.fluxSourceEnclosedCellIDs.end());
        if(isOutside)
        {
            flags |= State::kOutside;
            double const eRadVol = cell.density * cell.Erad;
            double const tRadSnap = (eRadVol > 0.0 && std::isfinite(eRadVol))
                ? std::pow(eRadVol / CG::radiation_constant, 0.25) : 0.0;
            if(IsCellLteEligible(cell.temperature, tRadSnap, cfg.temperatureRelaxationMaxLteRatio))
                flags |= State::kLteEligible;
        }
        st.flags = flags;
        if(wantComptonEg)
            InitializeCellComptonEgFromSnapshot(
                cfg, runtime.opacity.get(), cell, cell.Erad, runtime.localComptonEg[i]);
    }
    runtime.localCellStateInitialized = true;
    runtime.coolingLimitHasEmissionCaps = false;
    runtime.greySnapshotRestored = false;
}

void ApplyVolumeEmissionCoolingLimit(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    ApplyStage1CoolingLimit(cfg, runtime);
}

void ApplyStage1CoolingLimit(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    if(!cfg.fluxSourceCompare || !cfg.volumeEmissionEnabled || !cfg.volumeEmissionCoolingLimit)
        return;
    if(runtime.coolingLimit.applied)
        throw UniversalError("Cooling limit applied twice to the same snapshot");
    if(!runtime.eos || !runtime.greyOpacity)
        throw UniversalError("Cooling limit needs the EOS and the grey opacity");
    if(cfg.opacityScaleMode == OpacityScaleMode::Auto)
        throw UniversalError("Cooling limit: opacity scaling mode auto was not resolved from the snapshot");
    if(!runtime.localCellStateInitialized)
        InitializeLocalCellPostProcessState(cfg, runtime);

    bool const multigroupPlanck = ENERGY_GROUPS_NUM > 1 && cfg.opacityScaleMode == OpacityScaleMode::None;
    bool const rosselandScaled = ENERGY_GROUPS_NUM > 1 && cfg.opacityScaleMode == OpacityScaleMode::Rosseland;
    if((multigroupPlanck || rosselandScaled) && !runtime.opacity)
        throw UniversalError("Cooling limit with multigroup Planck opacity needs the multigroup opacity");
    if(rosselandScaled)
    {
        if(!runtime.applyOpacityScaleFactors)
            throw UniversalError("Cooling limit with Rosseland scaling needs the opacity scaling policy");
        runtime.applyOpacityScaleFactors(std::unordered_map<size_t, double>());
    }
    OpacityCalculator const& planckOpacity = (multigroupPlanck || rosselandScaled) ? *runtime.opacity : *runtime.greyOpacity;

    PostprocessRuntime::CoolingLimitSummary summary;
    summary.hydroTimeFromCourant = !(cfg.volumeEmissionCoolingLimitDt > 0.0);
    if(!summary.hydroTimeFromCourant)
    {
        summary.hydroTime = cfg.volumeEmissionCoolingLimitDt;
    }
    else if(runtime.startupPerCellDtComputed && runtime.startupMinDt > 0.0 && std::isfinite(runtime.startupMinDt))
    {
        summary.hydroTime = runtime.startupMinDt;
        summary.courantCellID = runtime.startupMinDtCellID;
        summary.courantCellRadius = runtime.startupMinDtCellRadius;
        summary.courantCellDensity = runtime.startupMinDtCellDensity;
        summary.courantCellTemperature = runtime.startupMinDtCellTemperature;
    }
    else
    {
        CourantCell courantCell;
        summary.hydroTime = CourantHydroTime(cfg, runtime, courantCell);
        summary.courantCellID = courantCell.id;
        summary.courantCellRadius = courantCell.radius;
        summary.courantCellDensity = courantCell.density;
        summary.courantCellTemperature = courantCell.temperature;
    }
    summary.greyPlanckOpacity = !(multigroupPlanck || rosselandScaled);

    LimitSweep const sweep = LimitLocalCells(
        cfg, runtime, summary.hydroTime, planckOpacity, rosselandScaled, LimitStage::Stage1);

    if(rosselandScaled && cfg.temperatureRelaxationIterations > 0)
    {
        // Phase B keeps opacity scale factors frozen at alpha_i(T_snap).
        RestoreSnapshotOpacityScaleFactors(cfg, runtime);
    }

    StoreSweep(sweep, summary);
    runtime.coolingLimit = summary;
    runtime.greyCoolingLimit = PostprocessRuntime::CoolingLimitSummary();
    PrintCoolingLimit(cfg, runtime, summary,
                      cfg.temperatureRelaxationIterations > 0 ? "stage1_non_lte" : "",
                      multigroupPlanck ? "multigroup" : rosselandScaled ? "multigroup-rosseland-scaled" : "grey");
}

void ApplyStage2CoolingLimitFallback(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    if(!cfg.fluxSourceCompare || !cfg.volumeEmissionEnabled || !cfg.volumeEmissionCoolingLimit ||
       !runtime.temperatureRelaxation.applied || !runtime.localCellStateInitialized)
        return;
    if(!runtime.eos || !runtime.greyOpacity)
        throw UniversalError("Stage-2 cooling limit needs the EOS and the grey opacity");
    if(cfg.opacityScaleMode == OpacityScaleMode::Auto)
        throw UniversalError("Stage-2 cooling limit: opacity scaling mode auto was not resolved");

    bool const multigroupPlanck = ENERGY_GROUPS_NUM > 1 && cfg.opacityScaleMode == OpacityScaleMode::None;
    bool const rosselandScaled = ENERGY_GROUPS_NUM > 1 && cfg.opacityScaleMode == OpacityScaleMode::Rosseland;
    if((multigroupPlanck || rosselandScaled) && !runtime.opacity)
        throw UniversalError("Stage-2 cooling limit with multigroup Planck opacity needs the multigroup opacity");
    if(rosselandScaled)
    {
        if(!runtime.applyOpacityScaleFactors)
            throw UniversalError("Stage-2 cooling limit with Rosseland scaling needs the opacity scaling policy");
        runtime.applyOpacityScaleFactors(std::unordered_map<size_t, double>());
    }
    OpacityCalculator const& planckOpacity = (multigroupPlanck || rosselandScaled) ? *runtime.opacity : *runtime.greyOpacity;

    double const fallbackHydroTime = runtime.coolingLimit.applied && runtime.coolingLimit.hydroTime > 0.0
        ? runtime.coolingLimit.hydroTime
        : (cfg.volumeEmissionCoolingLimitDt > 0.0 ? cfg.volumeEmissionCoolingLimitDt : runtime.startupMinDt);

    LimitSweep const sweep = LimitLocalCells(
        cfg, runtime, fallbackHydroTime, planckOpacity, rosselandScaled, LimitStage::Stage2);

    PostprocessRuntime::CoolingLimitSummary stage2Summary = runtime.coolingLimit;
    StoreSweep(sweep, stage2Summary);
    stage2Summary.greyPlanckOpacity = !(multigroupPlanck || rosselandScaled);

    runtime.coolingLimit.applied = true;
    runtime.coolingLimit.outsideCells += sweep.counts[0];
    runtime.coolingLimit.hotLimitedCells += sweep.counts[1];
    runtime.coolingLimit.coldLimitedCells += sweep.counts[2];
    runtime.coolingLimit.netEmissionBefore += sweep.sums[0];
    runtime.coolingLimit.netEmissionAfter += sweep.sums[1];
    runtime.coolingLimit.maxRelativeTemperatureChange =
        std::max(runtime.coolingLimit.maxRelativeTemperatureChange, sweep.maxChange);

    PrintCoolingLimit(cfg, runtime, stage2Summary, "stage2_fallback",
                      multigroupPlanck ? "multigroup" : rosselandScaled ? "multigroup-rosseland-scaled" : "grey");
}

void ApplyGreyPassCoolingLimit(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    PostprocessRuntime::CoolingLimitSummary const& transport = runtime.coolingLimit;
    bool const needRestore = runtime.temperatureRelaxation.applied ||
        (transport.applied && cfg.volumeEmissionCoolingLimitPerPass && !transport.greyPlanckOpacity);
    if(!needRestore)
        return;
    if(runtime.greyCoolingLimit.applied)
        throw UniversalError("Grey-pass cooling limit applied twice");
    if(!runtime.localCellStateInitialized)
        return;
    size_t const nCells = runtime.tess.GetPointNo();
    if(runtime.cells.size() < nCells || runtime.localCellState.size() < nCells)
        throw UniversalError("Grey-pass cooling limit: cell or local state size mismatch");

    // O(N_owned) rank-local restore of original snapshot (T, Erad).
    using State = PostprocessRuntime::LocalCellPostProcessState;
    for(size_t i = 0; i < nCells; ++i)
    {
        State& st = runtime.localCellState[i];
        runtime.cells[i].temperature = st.origT;
        runtime.cells[i].Erad = st.origErad;
        st.effectiveElectronT = st.origT;
        st.emissionCap = 0.0;
        st.cumulativeLambda = 0.0;
        st.flags &= ~(State::kStage1Cooled | State::kPhaseBUpdated | State::kStage2Cooled);
    }
    runtime.coolingLimitHasEmissionCaps = false;
    runtime.fluxSourceLuminosityScale = 1.0;
    runtime.greySnapshotRestored = true;

    if(!cfg.fluxSourceCompare || !cfg.volumeEmissionEnabled || !cfg.volumeEmissionCoolingLimit)
        return;
    if(!runtime.eos || !runtime.greyOpacity)
        throw UniversalError("Grey-pass cooling limit needs the EOS and the grey opacity");

    PostprocessRuntime::CoolingLimitSummary summary;
    summary.hydroTimeFromCourant = !(cfg.volumeEmissionCoolingLimitDt > 0.0);
    if(transport.applied && transport.hydroTime > 0.0)
    {
        summary.hydroTime = transport.hydroTime;
        summary.hydroTimeFromCourant = transport.hydroTimeFromCourant;
        summary.courantCellID = transport.courantCellID;
        summary.courantCellRadius = transport.courantCellRadius;
        summary.courantCellDensity = transport.courantCellDensity;
        summary.courantCellTemperature = transport.courantCellTemperature;
    }
    else if(!summary.hydroTimeFromCourant)
    {
        summary.hydroTime = cfg.volumeEmissionCoolingLimitDt;
    }
    else if(runtime.startupPerCellDtComputed && runtime.startupMinDt > 0.0 && std::isfinite(runtime.startupMinDt))
    {
        summary.hydroTime = runtime.startupMinDt;
        summary.courantCellID = runtime.startupMinDtCellID;
        summary.courantCellRadius = runtime.startupMinDtCellRadius;
        summary.courantCellDensity = runtime.startupMinDtCellDensity;
        summary.courantCellTemperature = runtime.startupMinDtCellTemperature;
    }
    else
    {
        CourantCell courantCell;
        summary.hydroTime = CourantHydroTime(cfg, runtime, courantCell);
        summary.courantCellID = courantCell.id;
        summary.courantCellRadius = courantCell.radius;
        summary.courantCellDensity = courantCell.density;
        summary.courantCellTemperature = courantCell.temperature;
    }
    summary.greyPlanckOpacity = true;
    StoreSweep(LimitLocalCells(cfg, runtime, summary.hydroTime, *runtime.greyOpacity, false, LimitStage::Grey), summary);
    runtime.greyCoolingLimit = summary;
    PrintCoolingLimit(cfg, runtime, summary, "grey", "grey");
}

void BuildEscapeOriginHotCells(
    Config const& cfg,
    PostprocessRuntime& runtime)
{
    runtime.escapeOriginHotCells.clear();
    if(!cfg.fluxSourceCompare)
        return;
    std::vector<unsigned char> const outside = BuildOutsideFluxSourceMask(cfg, runtime);
    size_t const nCells = runtime.tess.GetPointNo();
    std::vector<uint64_t> localIDs;
    std::vector<unsigned char> localClasses;
    for(size_t i = 0; i < nCells && i < outside.size(); ++i)
    {
        double const T = runtime.cells[i].temperature;
        if(outside[i] == 0 || !(T >= 1e5))
            continue;
        localIDs.push_back(static_cast<uint64_t>(runtime.cells[i].ID));
        localClasses.push_back(static_cast<unsigned char>(T < 1e6 ? 2 : (T < 1e7 ? 3 : 4)));
    }
    std::vector<uint64_t> ids = localIDs;
    std::vector<unsigned char> classes = localClasses;
#ifdef RICH_MPI
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int const localCount = static_cast<int>(localIDs.size());
    std::vector<int> counts(size, 0), displs(size, 0);
    MPI_Allgather(&localCount, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    long long total = 0;
    for(int r = 0; r < size; ++r)
    {
        displs[r] = static_cast<int>(total);
        total += counts[r];
    }
    if(total > static_cast<long long>(std::numeric_limits<int>::max()))
        throw UniversalError("Escape-origin diagnostic: too many hot cells to gather");
    ids.assign(static_cast<size_t>(total), 0);
    classes.assign(static_cast<size_t>(total), 0);
    MPI_Allgatherv(localIDs.data(), localCount, MPI_UINT64_T,
                   ids.data(), counts.data(), displs.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    MPI_Allgatherv(localClasses.data(), localCount, MPI_UNSIGNED_CHAR,
                   classes.data(), counts.data(), displs.data(), MPI_UNSIGNED_CHAR, MPI_COMM_WORLD);
#endif
    runtime.escapeOriginHotCells.reserve(ids.size());
    for(size_t k = 0; k < ids.size(); ++k)
        runtime.escapeOriginHotCells.emplace_back(static_cast<size_t>(ids[k]), classes[k]);
    std::sort(runtime.escapeOriginHotCells.begin(), runtime.escapeOriginHotCells.end());
    runtime.escapeOriginHotCells.shrink_to_fit();
    if(runtime.rank == 0)
    {
        size_t perClass[5] = {0, 0, 0, 0, 0};
        for(auto const& entry : runtime.escapeOriginHotCells)
            ++perClass[entry.second];
        std::cout << "ESCAPE_ORIGIN_SETUP surface_cells=" << runtime.fluxSourceCellIDs.size()
                  << " hot_cells_1e5_1e6K=" << perClass[2]
                  << " hot_cells_1e6_1e7K=" << perClass[3]
                  << " hot_cells_ge1e7K=" << perClass[4] << std::endl;
    }
}

double CoolingLimitEmissionScale(
    PostprocessRuntime const& runtime,
    size_t localCellIndex,
    double gross,
    double absorbed)
{
    if(!runtime.coolingLimitHasEmissionCaps ||
       !runtime.localCellStateInitialized ||
       localCellIndex >= runtime.localCellState.size() ||
       !(gross > 0.0))
        return 1.0;
    double const cap = runtime.localCellState[localCellIndex].emissionCap;
    if(!(cap > 0.0))
        return 1.0;
    double const scale = (cap + std::max(0.0, absorbed)) / gross;
    if(!std::isfinite(scale))
    {
        UniversalError eo("Cooling limit: invalid emission scale");
        eo.addEntry("Local cell index", localCellIndex);
        if(localCellIndex < runtime.cells.size())
            eo.addEntry("Cell ID", runtime.cells[localCellIndex].ID);
        eo.addEntry("Gross emission", gross);
        eo.addEntry("Absorbed", absorbed);
        throw eo;
    }
    return std::min(1.0, scale);
}

void ReportVolumeSourceGroups(
    Config const& cfg,
    PostprocessRuntime& runtime,
    OpacityCalculator const& opacity,
    std::string const& stage)
{
    if(!cfg.fluxSourceCompare || !cfg.volumeEmissionEnabled)
        return;
    size_t const groups = static_cast<size_t>(ENERGY_GROUPS_NUM);
    std::vector<double> const& edges = opacity.energy_groups_boundary;
    if(groups < 2 || edges.size() != groups + 1 || opacity.energy_groups_center.size() != groups)
        return;
    double constexpr cLight = 2.99792458e10;
    double constexpr hardEdge = 0.999 * 0.3 * 1.602176634e-9;  // 0.3 keV in erg
    size_t constexpr kBins = 5;  // T < 1e4, [1e4, 1e5), [1e5, 1e6), [1e6, 1e7), >= 1e7 K

    std::vector<unsigned char> const outside = BuildOutsideFluxSourceMask(cfg, runtime);
    size_t const nCells = runtime.tess.GetPointNo();
    // [gross per group | snapshot absorbed per group | cells per T bin |
    //  gross per T bin | gross above 0.3 keV per T bin | cells without E_g]
    std::vector<double> sums(2 * groups + 3 * kBins + 1, 0.0);
    double maxT = 0.0;
    for(size_t i = 0; i < nCells && i < outside.size(); ++i)
    {
        if(outside[i] == 0)
            continue;
        ComputationalCell3D const& cell = runtime.cells[i];
        double const T = cell.temperature;
        double const volume = runtime.tess.GetVolume(i);
        size_t const bin = T < 1e4 ? 0 : (T < 1e5 ? 1 : (T < 1e6 ? 2 : (T < 1e7 ? 3 : 4)));
        maxT = std::max(maxT, T);
        bool const hasGroups = cfg.snapshotGroupEnergyUsable && cell.Eg.size() == groups;
        if(!hasGroups)
            sums.back() += 1.0;
        double gross = 0.0;
        double hard = 0.0;
        std::vector<double> emission(groups, 0.0);
        for(size_t g = 0; g < groups; ++g)
        {
            double const kappa = opacity.CalcAbsorptionOpacity(cell, opacity.energy_groups_center[g]);
            emission[g] = cLight * kappa *
                planck_integral::planck_energy_density_group_integral(edges[g], edges[g + 1], T) * volume;
            if(hasGroups)
                sums[groups + g] += cLight * kappa * cell.density * cell.Eg[g] * volume;
            gross += emission[g];
        }
        // Emission-mode cooling limit: the emission is scaled, with the
        // absorption of the snapshot radiation at the same Planck mean.
        double const aT4 = CG::radiation_constant * std::pow(T, 4);
        double const radiationEnergy = cell.density * cell.Erad;
        double const absorbed = aT4 > 0.0 && std::isfinite(radiationEnergy) && radiationEnergy > 0.0
            ? gross * radiationEnergy / aT4 : 0.0;
        double const scale = CoolingLimitEmissionScale(runtime, i, gross, absorbed);
        gross *= scale;
        for(size_t g = 0; g < groups; ++g)
        {
            sums[g] += emission[g] * scale;
            if(edges[g] >= hardEdge)
                hard += emission[g] * scale;
        }
        sums[2 * groups + bin] += 1.0;
        sums[2 * groups + kBins + bin] += gross;
        sums[2 * groups + 2 * kBins + bin] += hard;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sums.data(), static_cast<int>(sums.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maxT, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    if(runtime.rank != 0)
        return;
    size_t const none = std::numeric_limits<size_t>::max();
    // sums[offset + k], minus sums[subtract + k] unless subtract is none.
    auto list = [&](size_t offset, size_t count, size_t subtract) {
        std::ostringstream out;
        out << std::setprecision(4) << "[";
        for(size_t k = 0; k < count; ++k)
            out << (k ? "," : "")
                << sums[offset + k] - (subtract == none ? 0.0 : sums[subtract + k]);
        out << "]";
        return out.str();
    };
    double outsideCells = 0.0;
    for(size_t b = 0; b < kBins; ++b)
        outsideCells += sums[2 * groups + b];
    std::ostringstream line;
    line << std::setprecision(4)
         << "SOURCE_GROUP_VOLUME stage=" << stage
         << " outside_cells=" << outsideCells
         << " T_max=" << maxT << " K"
         << " cells_without_group_energy=" << sums.back()
         << " gross=" << list(0, groups, none)
         << " snapshot_absorbed="
         << (cfg.snapshotGroupEnergyUsable ? list(groups, groups, none) : std::string("n/a (snapshot type)"))
         << " net=" << (cfg.snapshotGroupEnergyUsable ? list(0, groups, groups) : std::string("n/a (snapshot type)"))
         << " erg/s\n"
         << "SOURCE_GROUP_VOLUME_T stage=" << stage
         << " T_bins=[<1e4,1e4-1e5,1e5-1e6,1e6-1e7,>=1e7]K"
         << " cells=" << list(2 * groups, kBins, none)
         << " gross=" << list(2 * groups + kBins, kBins, none)
         << " gross_ge_0.3keV=" << list(2 * groups + 2 * kBins, kBins, none)
         << " erg/s";
    std::cout << line.str() << std::endl;
}

void PrintCompressionReport(
    Config const& cfg,
    RadiationIMC const& physics,
    std::string const& label,
    size_t generation,
    int rank)
{
    if (!cfg.ddmc)
        return;
    double values[10] = {
        static_cast<double>(physics.getDDMCDiagnostics().compressionCutoffCount),
        physics.getDDMCDiagnostics().compressionCutoffEnergy,
        static_cast<double>(physics.getDDMCDiagnostics().compressionLimitedStepCount),
        physics.getDDMCDiagnostics().compressionWorkGain,
        physics.getDDMCDiagnostics().compressionWorkLoss,
        static_cast<double>(physics.getDDMCStepCount()),
        static_cast<double>(physics.getDDMCDiagnostics().compressionMovingStepCount),
        static_cast<double>(physics.getDDMCLeakCount()),
        static_cast<double>(physics.getDDMCCensusCount()),
        static_cast<double>(physics.getPostProcessImcClockExpiredSteps())};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, values, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (rank != 0)
        return;
    std::ostringstream line;
    line << std::setprecision(4) << "COMPRESSION " << label << " gen=" << generation
         << " max_dynamical_times=" << cfg.ddmcCompressionMaxDynamicalTimes
         << " band_top_conversions=" << values[0]
         << " conversion_energy=" << values[1] << " erg"
         << " clock_ran_out=" << values[2]
         << " imc_clock_expired_steps=" << values[9]
         << " work_gain=" << values[3] << " work_loss=" << values[4] << " erg"
         << " ddmc_steps=" << values[5] << " moving_steps=" << values[6]
         << " leaks=" << values[7] << " census=" << values[8];
    std::cout << line.str() << std::endl;
}

} // namespace imc_postprocess_tde
