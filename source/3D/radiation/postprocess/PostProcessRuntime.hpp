#ifndef IMC_POSTPROCESS_TDE_RUNTIME_HPP
#define IMC_POSTPROCESS_TDE_RUNTIME_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "PostProcessConfig.hpp"

#include "source/3D/output/read3D.hpp"
#include "source/3D/output/Snapshot3D.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/3D/monte/MonteCarloManager3D.hpp"
#include "source/3D/radiation/RadiationIMC.hpp"
#include "source/3D/radiation/SphericalObserver.hpp"
#include "source/monte/boundary/Vacuum.hpp"
#include "source/monte/population/NoPopulationControl.hpp"
#include "source/newtonian/three_dimensional/OndrejEOS.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/Radiation/MultigroupDiffusionCoefficientCalculator.hpp"
#include "source/Radiation/STAgreyOpacity.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "CMMC/src/units/units.hpp"
#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "source/misc/universal_error.hpp"
#include "source/misc/simple_io.hpp"
#include "source/misc/utils.hpp"

namespace imc_postprocess_tde {

class STAMGopacityMC : public OpacityCalculator
{
private:
    std::vector<double> rho_, T_;
    std::vector<std::vector<std::vector<double>>> planck_, scatter_;
    // Total (absorption + scattering) group Rosseland opacity, for the hydro's
    // group diffusion coefficient (CalcDiffusionCoefficient(cell, energy)).
    std::vector<std::vector<std::vector<double>>> rosseland_;
    std::unordered_map<size_t, double> rosselandScale_;

public:
    void SetRosselandScaleFactors(std::unordered_map<size_t, double> factors)
    {
        rosselandScale_ = std::move(factors);
    }

    STAMGopacityMC(std::string const& file_directory)
    {
        energy_groups_boundary = read_vector(file_directory + "frequency_edges.txt");
        for (double& Egb : energy_groups_boundary)
            Egb *= 11604.5 * CG::boltzmann_constant;
        energy_groups_center.resize(energy_groups_boundary.size() - 1);
        for (size_t i = 0; i < energy_groups_boundary.size() - 1; ++i)
            energy_groups_center[i] = std::sqrt(energy_groups_boundary[i] * energy_groups_boundary[i + 1]);
        size_t const Ng = energy_groups_boundary.size() - 1;

        T_ = read_vector(file_directory + "T.txt");
        for (size_t i = 0; i < T_.size(); ++i)
        {
            T_[i] *= 11604.5;
            T_[i] = std::log(T_[i]);
        }
        size_t const Nt = T_.size();

        rho_ = read_vector(file_directory + "rho.txt");
        size_t const Nrho = rho_.size();
        for (size_t i = 0; i < Nrho; ++i)
            rho_[i] = std::log(rho_[i]);

        planck_.resize(Ng);
        scatter_.resize(Ng);
        rosseland_.resize(Ng);
        for (size_t i = 0; i < Ng; ++i)
        {
            auto temp_planck = read_vector(file_directory + "sigma_absorption_rossland_" + std::to_string(i + 1) + ".txt");
            auto temp_scatter = read_vector(file_directory + "sigma_scattering_planck_" + std::to_string(i + 1) + ".txt");
            auto temp_rosseland = read_vector(file_directory + "sigma_rossland_" + std::to_string(i + 1) + ".txt");
            if (temp_rosseland.size() != Nrho * Nt)
                throw UniversalError("STAMGopacityMC: sigma_rossland_" + std::to_string(i + 1) +
                                     ".txt does not match the rho x T table size");
            planck_[i].resize(Nrho);
            scatter_[i].resize(Nrho);
            rosseland_[i].resize(Nrho);
            for (size_t j = 0; j < Nrho; ++j)
            {
                planck_[i][j].resize(Nt);
                scatter_[i][j].resize(Nt);
                rosseland_[i][j].resize(Nt);
                for (size_t k = 0; k < Nt; ++k)
                {
                    planck_[i][j][k] = std::log(temp_planck[j * Nt + k]) + rho_[j];
                    scatter_[i][j][k] = std::log(temp_scatter[j * Nt + k]) + rho_[j];
                    rosseland_[i][j][k] = std::log(temp_rosseland[j * Nt + k]) + rho_[j];
                }
            }
        }
    }

    // The hydro's group diffusion coefficient c / (3 sigma_Ross,g), as the
    // multigroup RHD runs compute it (runs/BaseTDECompton STAMGopacity, used by
    // MultigroupDiffusion): total group Rosseland table, temperature clamped
    // to the table, linear in density beyond it, and below the table's lowest
    // density at least c / (3 sigma_scattering). Without the post-process
    // opacity scale factors and without Compton's group-transfer term. The
    // transport does not use it; the flux-source diagnostics do.
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        size_t const group = findGroup(energy);
        double T = std::log(cell.temperature);
        double d = std::log(cell.density);
        double d_ratio = 1;
        if (T < T_[0])
            T = T_[0];
        if (T > T_.back())
            T = T_.back();
        bool const belowTable = d < rho_[0];
        if (belowTable)
        {
            d_ratio = cell.density / std::exp(rho_[0]);
            d = rho_[0];
        }
        if (d > rho_.back())
        {
            d_ratio = cell.density / std::exp(rho_.back());
            d = rho_.back();
        }
        double sigma = std::exp(BiLinearInterpolation(rho_, T_, rosseland_[group], d, T)) * d_ratio;
        if (belowTable)
            sigma = std::max(sigma, CalcScatteringOpacityAtTemperature(
                cell, energy_groups_center[group], cell.temperature));
        return CG::speed_of_light / (3.0 * sigma);
    }

    double CalcAbsorptionOpacity(const ComputationalCell3D &cell, double energy) const override
    {
        return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcAbsorptionOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const override
    {
        size_t const group = findGroup(energy);
        double T = std::log(temperature);
        double d = std::log(cell.density);
        double d_ratio = 1;
        double T_ratio = 1;
        if (d < rho_[0])
        {
            d_ratio = cell.density / std::exp(rho_[0]);
            d = rho_[0];
        }
        if (d > rho_.back())
        {
            d_ratio = cell.density / std::exp(rho_.back());
            d = rho_.back();
        }
        if (T < T_[0])
            T = T_[0];
        if (T > T_.back())
        {
            T_ratio = std::pow(temperature / std::exp(T_.back()), -1.5);
            T = T_.back();
        }
        double result = std::exp(BiLinearInterpolation(rho_, T_, planck_[group], d, T)) * d_ratio * T_ratio;
        if (!rosselandScale_.empty()) {
            auto it = rosselandScale_.find(cell.ID);
            if (it != rosselandScale_.end())
                result *= it->second;
            else
                throw UniversalError("Cell ID not found in rosselandScale_");
        }
        return result;
    }

    double CalcScatteringOpacity(const ComputationalCell3D &cell, double energy) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const override
    {
        size_t const group = findGroup(energy);
        double T = std::log(temperature);
        double d = std::log(cell.density);
        double d_ratio = 1;
        if (d < rho_[0])
        {
            d_ratio = cell.density / std::exp(rho_[0]);
            d = rho_[0];
        }
        if (d > rho_.back())
        {
            d_ratio = cell.density / std::exp(rho_.back());
            d = rho_.back();
        }
        if (T < T_[0])
            T = T_[0];
        if (T > T_.back())
            T = T_.back();
        return std::exp(BiLinearInterpolation(rho_, T_, scatter_[group], d, T)) * d_ratio;
    }

    double CalcScatteringOpacity(const ComputationalCell3D &cell) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, cell.temperature);
    }

    double CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double temperature) const override
    {
        double avg = 0.0;
        for (size_t g = 0; g < energy_groups_center.size(); ++g)
            avg += CalcScatteringOpacityAtTemperature(cell, energy_groups_center[g], temperature);
        return avg / static_cast<double>(energy_groups_center.size());
    }

    double CalcPlanckOpacity(const ComputationalCell3D &cell) const override
    {
        return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
    }

    double CalcPlanckOpacityAtTemperature(const ComputationalCell3D &cell, double temperature) const override
    {
        // Planck mean of the group opacities with the *integrated* Planck
        // fraction of each group as weight. This is the same average the
        // opacity scale factors are fitted with, so after scaling the mean
        // reproduces the grey Planck opacity, and it matches the group sums
        // used for thermal emission in the transport. (The former point
        // weights x^3/(e^x-1) at the group centres were off by ~2x for these
        // broad log-spaced groups.)
        double const kT = CG::boltzmann_constant * temperature;
        if (!(kT > 0.0) || !std::isfinite(kT))
            return 0.0;
        double weightedSum = 0.0;
        double totalWeight = 0.0;
        for (size_t g = 0; g < energy_groups_center.size(); ++g)
        {
            double const a = energy_groups_boundary[g] / kT;
            double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
            if (!(b > a) || a > 500.0)
                continue;
            double const planckWeight = planck_integral::planck_integral(a, b);
            if (!(planckWeight > 0.0) || !std::isfinite(planckWeight))
                continue;
            weightedSum += CalcAbsorptionOpacityAtTemperature(cell, energy_groups_center[g], temperature) * planckWeight;
            totalWeight += planckWeight;
        }
        return (totalWeight > 0.0) ? weightedSum / totalWeight : 0.0;
    }

    bool ComptonIncludedInTransport() const override { return true; }

    bool hasPiecewiseConstantGroupOpacities() const override { return true; }

    double CalcFreeElectronsPerAmu(ComputationalCell3D const& cell) const override
    {
        return CalcFreeElectronsPerAmuAtTemperature(cell, cell.temperature);
    }

    double CalcFreeElectronsPerAmuAtTemperature(
        ComputationalCell3D const& cell, double temperature) const override
    {
        if (!(cell.density > 0.0) || !std::isfinite(cell.density) ||
            !(temperature > 0.0) || !std::isfinite(temperature) ||
            energy_groups_center.empty() || T_.empty() || rho_.empty())
            return 0.0;
        double const sigmaS0 = CalcScatteringOpacityAtTemperature(
            cell, energy_groups_center[0], temperature);
        double const denom = cell.density * units::Navogadro * units::sigma_thomson;
        if (!(sigmaS0 >= 0.0) || !std::isfinite(sigmaS0) ||
            !(denom > 0.0) || !std::isfinite(denom))
            return 0.0;
        double ye = sigmaS0 / denom;
        double const tMin = std::exp(T_[0]);
        if (temperature < tMin && tMin > 0.0 && std::isfinite(tMin))
        {
            // Smooth Saha hydrogen-recombination decay below the lowest STA table temperature:
            // Y_e(T) / Y_e(T_min) = (T / T_min)^(3/4) * exp(-(I_H / (2 k_B)) * (1/T - 1/T_min))
            constexpr double kHalfIonizationTempK = 13.5984 * units::ev_kelvin * 0.5;
            double const exponent = -kHalfIonizationTempK * (1.0 / temperature - 1.0 / tMin);
            if (exponent <= -700.0)
                return 0.0;
            double const decay = std::pow(temperature / tMin, 0.75) * std::exp(exponent);
            if (!std::isfinite(decay) || decay <= 0.0)
                return 0.0;
            ye *= decay;
        }
        if (!std::isfinite(ye))
            return 0.0;
        return std::clamp(ye, 0.0, 1.0);
    }
};


using VacuumBoundary3D = VacuumBoundaryCondition<Vector3D, Tessellation3D>;
using NoPopulationControl3D = STORM::NoPopulationControl<Vector3D, Tessellation3D>;

class PostProcessSession
{
public:
    PostProcessSession(
        int rankIn,
        int mpiSizeIn,
        Voronoi3D& tessIn,
        std::vector<ComputationalCell3D>& cellsIn,
        std::vector<Conserved3D>& extensivesIn,
        std::shared_ptr<EquationOfState> eosIn,
        std::shared_ptr<OpacityCalculator> opacityIn,
        std::shared_ptr<OpacityCalculator> greyOpacityIn,
        std::shared_ptr<SphericalObserver> observerIn,
        std::shared_ptr<VacuumBoundary3D> boundaryIn,
        std::shared_ptr<NoPopulationControl3D> popControlIn,
        std::shared_ptr<RadiationIMC> physicsIn,
        std::shared_ptr<MonteCarloManager3D> managerIn,
        RadiationIMCParameters paramsIn,
        size_t nCellsIn,
        double snapshotTimeIn,
        int snapshotCycleIn,
        ComputationalCell3D dummyCellIn,
        std::vector<double> fldLuminosityIn,
        double totalFldLuminosityIn,
        std::function<void(std::unordered_map<size_t, double>)>
            applyOpacityScaleFactorsIn)
        : rank(rankIn), mpiSize(mpiSizeIn), tess(tessIn), cells(cellsIn),
          extensives(extensivesIn), eos(std::move(eosIn)),
          opacity(std::move(opacityIn)), greyOpacity(std::move(greyOpacityIn)),
          observer(std::move(observerIn)), boundary(std::move(boundaryIn)),
          popControl(std::move(popControlIn)), physics(std::move(physicsIn)),
          manager(std::move(managerIn)), params(std::move(paramsIn)),
          nCells(nCellsIn), snapshotTime(snapshotTimeIn),
          snapshotCycle(snapshotCycleIn), dummyCell(std::move(dummyCellIn)),
          fldLuminosity(std::move(fldLuminosityIn)),
          totalFldLuminosity(totalFldLuminosityIn),
          applyOpacityScaleFactors(std::move(applyOpacityScaleFactorsIn))
    {}

    PostProcessSession(PostProcessSession const&) = delete;
    PostProcessSession& operator=(PostProcessSession const&) = delete;
    PostProcessSession(PostProcessSession&&) = delete;
    PostProcessSession& operator=(PostProcessSession&&) = delete;

    int rank;
    int mpiSize;
    Voronoi3D& tess;
    std::vector<ComputationalCell3D>& cells;
    std::vector<Conserved3D>& extensives;
    std::shared_ptr<EquationOfState> eos;
    std::shared_ptr<OpacityCalculator> opacity;
    std::shared_ptr<OpacityCalculator> greyOpacity;
    std::shared_ptr<SphericalObserver> observer;
    std::shared_ptr<VacuumBoundary3D> boundary;
    std::shared_ptr<NoPopulationControl3D> popControl;
    std::shared_ptr<RadiationIMC> physics;
    std::shared_ptr<MonteCarloManager3D> manager;
    RadiationIMCParameters params;
    size_t nCells;
    double snapshotTime;
    int snapshotCycle;
    ComputationalCell3D dummyCell;
    std::vector<double> fldLuminosity;
    double totalFldLuminosity;
    std::function<void(std::unordered_map<size_t, double>)>
        applyOpacityScaleFactors;
    bool fluxSourceEnabled = false;
    double fluxSourceTau = 0.0;
    std::vector<Vector3D> fluxSourceDirections;
    // Angular patch directions used for NetReflective per-patch flux scaling.
    // Frozen on the first source setup so every later rebuild — including
    // RunGreyPostprocess after runtime.observer is released — uses the same
    // patch grid even when fluxSourceDirections has more construction rays
    // than observers.
    std::vector<Vector3D> fluxSourcePatchDirections;
    std::vector<double> fluxSourceRadius;
    std::vector<int> fluxSourceRadiusDirectlyResolved;
    // Probe channels kept for diagnostics: the grey radius per direction, and in
    // mg-innermost mode the per-group radii the surface was taken from.
    std::vector<double> fluxSourceGreyRadius;
    std::vector<int> fluxSourceGreyResolved;
    std::vector<std::vector<double>> fluxSourceGroupRadius;
    std::vector<std::vector<int>> fluxSourceGroupResolved;
    // Photosphere (total optical depth 2/3) along each construction ray: grey,
    // and per group in mg-innermost mode (-1 / 0 where the ray never reached
    // it); and per ray the deepest photosphere of the channels the surface is
    // built from (-1 if none), the smoothing ceiling and the face check's
    // reference.
    std::vector<double> fluxSourceGreyPhotosphere;
    std::vector<int> fluxSourceGreyPhotosphereResolved;
    std::vector<std::vector<double>> fluxSourceGroupPhotosphere;
    std::vector<std::vector<int>> fluxSourceGroupPhotosphereResolved;
    std::vector<double> fluxSourceSurfacePhotosphere;
    double fluxSourceDirectlyResolvedFraction = 0.0;
    double fluxSourceRawLuminosity = 0.0;
    double fluxSourceLuminosityScale = 1.0;
    double fluxSourceInjectedLuminosity = 0.0;
    double fluxSourceNetLuminosity = 0.0;
    double fluxSourceInwardLuminosity = 0.0;
    uint64_t fluxSourceBoundaryFaceCount = 0;
    uint64_t fluxSourceEmittingFaceCount = 0;
    // Outside cells removed because they were enclosed by the surface (cell
    // IDs, the same on every rank), and the positive face luminosity their
    // walls would have injected. Computed once; later decompositions reuse it.
    // Surface radii before smoothing, the directions smoothing raised, and the
    // per-run diagnostic file holding both (written by rank 0 at setup).
    std::vector<double> fluxSourceRawRadius;
    std::vector<size_t> fluxSourceSmoothedDirections;
    // Radii after smoothing and before the neighbour mapping (fluxSourceRadius
    // holds the final ones), the directions the photosphere ceiling held below
    // the smoothing value, the directions the mapping lowered, and the
    // neighbour count it used.
    std::vector<double> fluxSourceSmoothedRadius;
    std::vector<size_t> fluxSourceCappedDirections;
    std::vector<size_t> fluxSourceMappedDirections;
    size_t fluxSourceMappingNeighbours = 0;
    // The mapping's depth floor per ray (radius where tau_eff reaches
    // fluxSourceMappingFloorTau; 0 = none on that ray) and the directions it
    // held above their neighbours' radius.
    double fluxSourceMappingFloorTau = 0.0;
    std::vector<double> fluxSourceMappingFloor;
    std::vector<size_t> fluxSourceFloorHeldDirections;
    // First source setup: boundary faces lying above the photosphere of the
    // construction ray their outer cell is mapped to, and faces on a ray where
    // the channel never reaches total depth 2/3 (transparent), each with their
    // positive face luminosity. Entry 0 is grey, then one per group in
    // mg-innermost mode; "deepest" uses fluxSourceSurfacePhotosphere.
    struct FluxSourcePhotosphereCheck
    {
        bool computed = false;
        uint64_t faces = 0;
        double luminosity = 0.0;
        std::vector<uint64_t> facesAbove;
        std::vector<double> luminosityAbove;
        std::vector<uint64_t> facesTransparent;
        std::vector<double> luminosityTransparent;
        uint64_t facesAboveDeepest = 0;
        double luminosityAboveDeepest = 0.0;
        uint64_t facesTransparentDeepest = 0;
        double luminosityTransparentDeepest = 0.0;
    } fluxSourcePhotosphereCheck;
    std::string fluxSourceSurfaceFile;
    bool fluxSourceEnclosedComputed = false;
    std::unordered_set<size_t> fluxSourceEnclosedCellIDs;
    double fluxSourceEnclosedLuminosity = 0.0;
    // Global IDs of the cells that own emitting faces (all ranks hold the
    // full set; ~1e5 entries at most). Used to tell face cells from volume
    // cells in the learned allocation.
    std::unordered_set<size_t> fluxSourceCellIDs;
    // Volume emission of the current decomposition (global counts).
    uint64_t volumeEmissionOutsideCells = 0;
    uint64_t volumeEmissionCells = 0;
    double volumeEmissionLuminosity = 0.0;      // all outside cells
    double volumeEmissionKeptLuminosity = 0.0;  // cells above the cutoff
    // Volume emission luminosity of each local cell of the current
    // decomposition (erg/s, 0 for cells below the cutoff), from the last
    // ConfigureFluxSourceForCurrentDecomposition call. Empty when volume
    // emission is off. Predicts exploration packet counts for load balancing.
    std::vector<double> volumeEmissionCellLuminosity;
    // Face-source luminosity owned by each local cell of the current
    // decomposition (erg/s), from the last
    // ConfigureFluxSourceForCurrentDecomposition call.
    std::vector<double> fluxSourceCellLuminosity;
    bool volumeEmissionReported = false;
    // FLUX_SOURCE_GROUPS is printed at the first multigroup source setup.
    bool fluxSourceGroupsReported = false;
    // Signed luminosity of every CER face of the whole surface (erg/s), per
    // group for flux-source.face-flux hydro-multigroup, one grey value
    // otherwise, keyed by (outer cell ID, interior cell ID). Built at the
    // first source setup from the snapshot temperatures (with the multigroup
    // opacity, which the grey pass releases) and read by every later setup,
    // so both passes and every repartition emit the same faces. Flat, sorted
    // arrays: every rank holds the whole table.
    struct FluxSourceFaceRecord
    {
        double const* signedFlux = nullptr;   // [channels] erg/s
        double const* faceEnergy = nullptr;   // [channels] erg/cm^3 (optional)
        double tradSnap = 0.0;                // K (frozen snapshot T_rad,f)
        double advectiveVelocityNormal = 0.0; // cm/s (v_n on face)
    };

    struct FluxSourceFaceTable
    {
        size_t channels = 0;
        std::vector<std::pair<uint64_t, uint64_t>> keys;  // sorted
        std::vector<double> values;                      // channels per key, in key order
        std::vector<double> faceEnergies;                // optional channels per key (erg/cm^3)
        std::vector<double> faceTradSnap;                // optional K per key
        std::vector<double> faceVn;                      // optional cm/s per key

        bool empty() const { return keys.empty(); }

        // ids: (outer, interior) pairs flattened; values: channels per face.
        void Build(size_t channelCount, std::vector<uint64_t> const& ids, std::vector<double> const& faceValues)
        {
            size_t const faces = ids.size() / 2;
            if(channelCount == 0 || ids.size() != 2 * faces || faceValues.size() != faces * channelCount)
                throw UniversalError("Flux-source face table: inconsistent face data");
            std::vector<size_t> order(faces);
            for(size_t f = 0; f < faces; ++f)
                order[f] = f;
            std::sort(order.begin(), order.end(), [&ids](size_t a, size_t b) {
                return std::make_pair(ids[2 * a], ids[2 * a + 1]) < std::make_pair(ids[2 * b], ids[2 * b + 1]);
            });
            channels = channelCount;
            keys.resize(faces);
            values.resize(faces * channelCount);
            for(size_t k = 0; k < faces; ++k)
            {
                size_t const f = order[k];
                keys[k] = std::make_pair(ids[2 * f], ids[2 * f + 1]);
                if(k > 0 && keys[k] == keys[k - 1])
                {
                    UniversalError eo("Duplicate CER face in the flux-source face table");
                    eo.addEntry("Outer cell ID", keys[k].first);
                    eo.addEntry("Interior cell ID", keys[k].second);
                    throw eo;
                }
                std::copy(faceValues.begin() + static_cast<std::ptrdiff_t>(f * channelCount),
                          faceValues.begin() + static_cast<std::ptrdiff_t>((f + 1) * channelCount),
                          values.begin() + static_cast<std::ptrdiff_t>(k * channelCount));
            }
        }

        // The face's channels values, or nullptr when it is not in the table.
        double const* Find(uint64_t outer, uint64_t interior) const
        {
            auto const key = std::make_pair(outer, interior);
            auto const it = std::lower_bound(keys.begin(), keys.end(), key);
            if(it == keys.end() || *it != key)
                return nullptr;
            return values.data() + static_cast<size_t>(it - keys.begin()) * channels;
        }

        bool FindRecord(uint64_t outer, uint64_t interior, FluxSourceFaceRecord& out) const
        {
            auto const key = std::make_pair(outer, interior);
            auto const it = std::lower_bound(keys.begin(), keys.end(), key);
            if(it == keys.end() || *it != key)
                return false;
            size_t const idx = static_cast<size_t>(it - keys.begin());
            out.signedFlux = values.data() + idx * channels;
            out.faceEnergy = (faceEnergies.size() == keys.size() * channels)
                ? (faceEnergies.data() + idx * channels) : nullptr;
            out.tradSnap = (idx < faceTradSnap.size()) ? faceTradSnap[idx] : 0.0;
            out.advectiveVelocityNormal = (idx < faceVn.size()) ? faceVn[idx] : 0.0;
            return true;
        }
    } fluxSourceFaceTable;
    // Temperatures of the owned cells before the cooling limit, for the face
    // fluxes of the first source setup (then released).
    std::vector<double> fluxSourceSnapshotTemperature;
    // Escaping (observer-crossing) luminosity of the last transported
    // generation, erg/s; 0 before the first one. Reference for the volume
    // emission cutoff.
    double lastEscapingLuminosity = 0.0;
    // Volume-emission cooling limit (ApplyVolumeEmissionCoolingLimit), applied
    // once to the snapshot temperatures before the first source setup. Global
    // values, the same on every rank.
    struct CoolingLimitSummary
    {
        bool applied = false;
        double hydroTime = 0.0;            // s
        bool hydroTimeFromCourant = false; // false: explicit cooling-limit-dt
        size_t courantCellID = 0;          // cell with the smallest Courant time
        double courantCellRadius = 0.0;    // cm from the observer centre
        double courantCellDensity = 0.0;   // g/cm^3
        double courantCellTemperature = 0.0;
        uint64_t outsideCells = 0;
        uint64_t hotLimitedCells = 0;
        uint64_t coldLimitedCells = 0;
        double netEmissionBefore = 0.0;    // erg/s, c kappa_P (aT^4 - E) V summed
        double netEmissionAfter = 0.0;
        double maxRelativeTemperatureChange = 0.0;
        // The limit used the grey table's Planck mean, the one the grey pass
        // emits with (false: the group opacities, unscaled or alpha-scaled).
        bool greyPlanckOpacity = true;
    } coolingLimit;
    // The grey pass's own limit (ApplyGreyPassCoolingLimit), when the
    // multigroup one did not use the grey table; applied = false otherwise.
    CoolingLimitSummary greyCoolingLimit;
    // Startup per-cell hydro time-step summary populated by ComputeStartupPerCellDt.
    bool startupPerCellDtComputed = false;
    CoolingLimitTimeMode resolvedCoolingLimitTimeMode = CoolingLimitTimeMode::GlobalCourant;
    double startupMinDt = 0.0;
    double startupMaxDt = 0.0;
    double startupGlobalCourantDt = 0.0;
    size_t startupMinDtCellID = 0;
    double startupMinDtCellRadius = 0.0;
    double startupMinDtCellDensity = 0.0;
    double startupMinDtCellTemperature = 0.0;
    // True iff any cell (globally) holds an emission-mode cooling cap in localCellState.
    bool coolingLimitHasEmissionCaps = false;
    // Escape-origin diagnostic: (cell ID, class) of every volume cell at or
    // beyond the flux-source surface hotter than 1e5 K after the cooling limit
    // (class 2 [1e5,1e6) K, 3 [1e6,1e7) K, 4 >= 1e7 K), sorted by ID, the same
    // on every rank. See SphericalObserver::setEscapeOriginClassification.
    std::vector<std::pair<size_t, unsigned char>> escapeOriginHotCells;
    // Radiative-equilibrium temperature relaxation summary (Phase B).
    struct TemperatureRelaxationSummary
    {
        bool applied = false;
        size_t iterations = 0;
        uint64_t targetPacketsPerIteration = 0;
        uint64_t eligibleCells = 0;
        uint64_t updatedCells = 0;
        uint64_t totalSubsetRandomWalkSteps = 0;
        double cerLuminosityScale = 1.0;
        double finalLuminosityIn = 0.0;
        double finalLuminosityOut = 0.0;
        double finalTimedOutFraction = 0.0;
        double finalMedianRelDeltaT = 0.0;
        double finalP90RelDeltaT = 0.0;
        double finalMedianTempRatio = 1.0;
    } temperatureRelaxation;
    // Rank-local per-cell post-process state (zero-Allgatherv architecture,
    // migrated across MPI rebalances via MPI_exchange_data).
    struct LocalCellPostProcessState
    {
        static constexpr uint32_t kOutside       = 1u << 0;
        static constexpr uint32_t kLteEligible   = 1u << 1;
        static constexpr uint32_t kStage1Cooled  = 1u << 2;
        static constexpr uint32_t kPhaseBUpdated = 1u << 3;
        static constexpr uint32_t kStage2Cooled  = 1u << 4;
        double origT = 0.0;
        double origErad = 0.0;
        double effectiveElectronT = 0.0; // >0 => overrides T_e in Compton & DDMC Morel T_F
        double emissionCap = 0.0;        // >0 => net emission cap [erg/s] in Emission mode
        double cumulativeLambda = 0.0;   // 1 - prod_k (1 - lambda_{i,k})
        uint32_t flags = 0;
        uint32_t reserved = 0;
    };
    static_assert(std::is_trivially_copyable<LocalCellPostProcessState>::value,
                  "LocalCellPostProcessState must be trivially copyable for MPI_exchange_data");
    std::vector<LocalCellPostProcessState> localCellState;
    std::vector<std::array<double, ENERGY_GROUPS_NUM>> localComptonEg;
    bool localCellStateInitialized = false;
    bool localComptonEgActive = false;
    bool phaseBActive = false;
    bool greySnapshotRestored = false;
    bool temperatureRelaxationRestoredFromRestart = false;
};

using PostprocessRuntime = PostProcessSession;

// Migrates rank-local post-process state (localCellState, localComptonEg)
// unconditionally across MPI load-balance decompositions (empty-rank safe).
void MigrateLocalPostProcessState(PostprocessRuntime& runtime);

// Re-installs rank-local physics overrides (effectiveElectronT, localComptonEg,
// fleckZeroMask when active, absorbInward) onto `physics` after any rebuild.
void InstallLocalPhysicsOverrides(
    Config const& cfg,
    PostprocessRuntime& runtime,
    RadiationIMC& physics,
    bool multigroupPass);

struct ForwardPostprocessResult
{
    bool ran = false;
    // Final generations run this segment, and in the statistics overall
    // (they differ on a restart).
    size_t finalGenerationsAdded = 0;
    size_t finalGenerationsTotal = 0;
    bool usesVelocity = false;
    bool usesDDMC = false;
    bool usesPolarization = false;
    bool usesCompton = false;
    // Weight-window copies made over the pass (all generations).
    uint64_t splitCopies = 0;
    // Splits the copy budget reduced or refused, and the per-group window's
    // copies per lab-frame group (empty when that report is off).
    uint64_t splitRefusals = 0;
    std::vector<uint64_t> groupSplitCopies;
    // Packets added by the learned packet-weight cap over the pass, the cells
    // it raised and all cells given packets, summed over generations (global,
    // the same on every rank).
    uint64_t weightCapExtraPhotons = 0;
    uint64_t weightCappedCells = 0;
    uint64_t allocatedCells = 0;
    // Packets of the learned-only probe generation: predicted for the load
    // balance before it (0 when that balance did not run) and created.
    uint64_t probePredictedPackets = 0;
    uint64_t probePackets = 0;
    std::vector<double> fleckFactors;
    double sourceLuminosity = 0.0;
    double emittedLuminosity = 0.0;
    double crossingLuminosity = 0.0;
    double crossingLuminosityStderr = 0.0;
    double emittedEnergy = 0.0;
    double coreSinkEnergy = 0.0;
    double comptonWork = 0.0;
    double dopplerWork = 0.0;
    double timedOutFraction = 0.0;
    double luminosityWeightedPolarizationDegree = 0.0;
    uint64_t polarizedObserverCount = 0;
};

} // namespace imc_postprocess_tde

#endif // IMC_POSTPROCESS_TDE_RUNTIME_HPP
