#ifndef RSG_CONVECTIVE_RSG_PHYSICS_HPP
#define RSG_CONVECTIVE_RSG_PHYSICS_HPP

#include "runs/rsg_fallback_pilot/rsg_profile_loader.hpp"

#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/tessellation/Tessellation3D.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/MassTransferTracker.hpp"
#include "source/newtonian/three_dimensional/SourceTerm3D.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/conserved_3d.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/flux_calculator_3d.hpp"
#include "source/newtonian/three_dimensional/point_motion_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace rsg_conv
{

inline constexpr double kSolarLuminosity = 3.828e33; // erg s^-1
inline constexpr double kSolarRadius = 6.957e10;     // cm

// -----------------------------------------------------------------------------
// 1. CoreInsulatedOpacity: Wraps any OpacityCalculator (e.g. TabulatedLineForceOpacity)
//    so cells tagged with the "inner_core" sticker act as a strictly insulating inner
//    radiative sphere (D_core = 1e-40 cm^2/s => harmonic D_ij ~ 2e-40 => F_rad < 1e-53 L_*
//    with zero 0/0 NaN on core-core faces), zero gas-rad coupling inside the core, and
//    zero PostCG momentum kick (M_F = 0), while keeping E_{g,core} = B_g(T_MESA(r_0))
//    pinned so active Shell-1 cells receive exact outward hydrostatic -grad(E_r)/3 support!
// -----------------------------------------------------------------------------
class CoreInsulatedOpacity final : public OpacityCalculator
{
public:
    static constexpr double kCoreDiffusionFloor = 1.0e-40; // cm^2/s (finite positive, >53 decades below envelope D)
    static constexpr double kCoreOpacityFloor = 1.0e-30;   // cm^-1

    CoreInsulatedOpacity(OpacityCalculator const& inner, std::size_t inner_core_sticker_slot)
        : inner_(inner),
          core_slot_(inner_core_sticker_slot)
    {
        energy_groups_center = inner.energy_groups_center;
        energy_groups_boundary = inner.energy_groups_boundary;
    }

    bool isCoreCell(ComputationalCell3D const& cell) const noexcept
    {
        return core_slot_ < MAX_STICKERS && cell.stickers[core_slot_];
    }

    bool ComptonIncludedInTransport() const override
    {
        return inner_.ComptonIncludedInTransport();
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        if (isCoreCell(cell))
            return kCoreDiffusionFloor;
        return inner_.CalcDiffusionCoefficient(cell);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const override
    {
        if (isCoreCell(cell))
            return kCoreDiffusionFloor;
        return inner_.CalcDiffusionCoefficient(cell, energy);
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcPlanckOpacity(cell);
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcPlanckOpacityAtTemperature(cell, temperature);
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcAbsorptionOpacity(cell, energy);
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double energy,
                                              double temperature) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcAbsorptionOpacityAtTemperature(cell, energy, temperature);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcScatteringOpacity(cell);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcScatteringOpacity(cell, energy);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcScatteringOpacityAtTemperature(cell, temperature);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double energy,
                                              double temperature) const override
    {
        if (isCoreCell(cell))
            return kCoreOpacityFloor;
        return inner_.CalcScatteringOpacityAtTemperature(cell, energy, temperature);
    }

    double CalcFluxForceMultiplier(ComputationalCell3D const& cell, double energy) const override
    {
        if (isCoreCell(cell))
            return 0.0;
        return inner_.CalcFluxForceMultiplier(cell, energy);
    }

private:
    OpacityCalculator const& inner_;
    std::size_t core_slot_;
};

// -----------------------------------------------------------------------------
// 2. InnerCoreFreezingExtensiveUpdater: Delegates active updates (including optional
//    MassTransferTracker) to DefaultExtensiveUpdater in both Global TS and ITS
//    (UpdateIndividual), then restores exact frozen conserved variables on every
//    "inner_core" cell so the RigidWallFlux3D wall reaction never accelerates core cells.
// -----------------------------------------------------------------------------
class InnerCoreFreezingExtensiveUpdater final : public ExtensiveUpdater3D
{
public:
    explicit InnerCoreFreezingExtensiveUpdater(std::size_t inner_core_sticker_slot)
        : core_slot_(inner_core_sticker_slot)
    {}

    void SetMassTransferTracker(MassTransferTracker* tracker) const noexcept
    {
        regular_.SetMassTransferTracker(tracker);
    }

    void SetMassTransferStageWeight(double weight) const noexcept
    {
        regular_.SetMassTransferStageWeight(weight);
    }

    bool SupportsIndividualTimeSteps(void) const override { return true; }

    void operator()(const vector<Conserved3D>& fluxes,
                    const Tessellation3D& tess,
                    const double dt,
                    const vector<ComputationalCell3D>& cells,
                    vector<Conserved3D>& extensives,
                    double time,
                    const vector<Vector3D>& edge_velocities,
                    const vector<Vector3D>& point_velocities,
                    std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const& interp_values) const override
    {
        regular_(fluxes, tess, dt, cells, extensives, time, edge_velocities, point_velocities, interp_values);
        std::size_t const n_owned = tess.GetPointNo();
        for (std::size_t i = 0; i < n_owned; ++i)
        {
            if (isCoreCell(cells[i]))
                PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
        }
    }

    void UpdateIndividual(const vector<Conserved3D>& fluxes,
                          const Tessellation3D& tess,
                          const IndividualStepContext& context,
                          const vector<ComputationalCell3D>& cells,
                          vector<Conserved3D>& extensives,
                          double time,
                          const vector<Vector3D>& edge_velocities,
                          const vector<Vector3D>& point_velocities,
                          const std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>>& interp_values,
                          const vector<ComputationalCell3D>* canonical_cells = nullptr,
                          vector<Conserved3D>* canonical_extensives = nullptr) const override
    {
        regular_.UpdateIndividual(fluxes, tess, context, cells, extensives, time,
                                  edge_velocities, point_velocities, interp_values,
                                  canonical_cells, canonical_extensives);

        std::size_t const n_owned = tess.GetPointNo();
        for (std::size_t i = 0; i < n_owned && i < cells.size() && i < extensives.size(); ++i)
        {
            if (isCoreCell(cells[i]))
                PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
        }

        if (canonical_cells != nullptr && canonical_extensives != nullptr)
        {
            // Restore any canonical inner_core cell touched by active-neighbor RigidWallFlux3D
            // using its exact pre-write volume V_0 = pre_mass / rho_0 (frozen cell!).
            if (regular_.LastCanonicalWritesComplete())
            {
                auto const& writes = regular_.GetLastCanonicalWrites();
                for (auto const& w : writes)
                {
                    std::size_t const cidx = w.CanonicalIndex;
                    if (cidx < canonical_cells->size() && cidx < canonical_extensives->size() &&
                        isCoreCell((*canonical_cells)[cidx]))
                    {
                        double const rho0 = std::max((*canonical_cells)[cidx].density, 1e-300);
                        double const vol0 = w.Mass / rho0;
                        PrimitiveToConserved((*canonical_cells)[cidx], vol0, (*canonical_extensives)[cidx]);
                    }
                }
            }
            else
            {
                // Fallback when canonical write log is unavailable: map local core cells via ID/index.
                Tessellation3D::AllPointsMap const& all_map = tess.GetIndicesInAllPoints();
                std::unordered_map<std::size_t, std::size_t> id_to_canon;
                bool built_map = false;
                auto map_it = all_map.begin();
                for (std::size_t i = 0; i < n_owned && i < cells.size(); ++i)
                {
                    if (!isCoreCell(cells[i]))
                        continue;
                    while (map_it != all_map.end() && map_it->first < i)
                        ++map_it;
                    std::size_t cidx = canonical_cells->size();
                    if (map_it != all_map.end() && map_it->first == i &&
                        map_it->second < canonical_cells->size() &&
                        (*canonical_cells)[map_it->second].ID == cells[i].ID)
                    {
                        cidx = map_it->second;
                    }
                    else if (i < canonical_cells->size() && (*canonical_cells)[i].ID == cells[i].ID)
                    {
                        cidx = i;
                    }
                    else
                    {
                        if (!built_map)
                        {
                            id_to_canon.reserve(canonical_cells->size());
                            for (std::size_t k = 0; k < canonical_cells->size(); ++k)
                                id_to_canon.emplace((*canonical_cells)[k].ID, k);
                            built_map = true;
                        }
                        auto const it = id_to_canon.find(cells[i].ID);
                        if (it != id_to_canon.end())
                            cidx = it->second;
                    }
                    if (cidx < canonical_extensives->size())
                        (*canonical_extensives)[cidx] = extensives[i];
                }
            }
        }
    }

private:
    bool isCoreCell(ComputationalCell3D const& cell) const noexcept
    {
        return core_slot_ < MAX_STICKERS && cell.stickers[core_slot_];
    }

    std::size_t core_slot_;
    DefaultExtensiveUpdater regular_;
};

// -----------------------------------------------------------------------------
// 3. OutflowOnlyFlux3D: Diode outer box boundary preventing spurious vacuum infall
//    while letting outgoing acoustic/pulsation waves exit smoothly without reflection.
// -----------------------------------------------------------------------------
class OutflowOnlyFlux3D final : public ConditionActionFlux1::Action3D
{
public:
    explicit OutflowOnlyFlux3D(RiemannSolver3D const& rs) : rs_(rs) {}

    void operator()(size_t face_index,
                    const Tessellation3D& tess,
                    const Vector3D& face_velocity,
                    const vector<ComputationalCell3D>& /*cells*/,
                    const EquationOfState& eos,
                    const bool aux,
                    Conserved3D& res,
                    double /*time*/,
                    std::pair<ComputationalCell3D, ComputationalCell3D> const& face_values) const override
    {
        // tess.Normal(face_index) points from neighbors.first -> neighbors.second.
        // IsBoundaryFace3D sets aux=true when neighbors.first is interior (outward = +normal),
        // and aux=false when neighbors.second is interior (outward = -normal).
        Vector3D const normal = normalize(tess.Normal(face_index));
        Vector3D const outward = aux ? normal : (normal * (-1.0));
        std::pair<ComputationalCell3D, ComputationalCell3D> states(face_values);
        ComputationalCell3D ghost_state = aux ? states.first : states.second;
        double const v_out = ScalarProd(ghost_state.velocity, outward);
        if (v_out < 0.0)
            ghost_state.velocity -= outward * v_out; // clamp inward normal flow to 0
        if (aux)
            states.second = ghost_state;
        else
            states.first = ghost_state;
        RotateSolveBack3D(normal, states.first, states.second, face_velocity, rs_, res, eos);
    }

    bool ThreadSafe(void) const override { return rs_.ThreadSafe(); }

private:
    RiemannSolver3D const& rs_;
};

// -----------------------------------------------------------------------------
// 4. ExcisedCoreMonopoleGravity3D: Exact unsoftened central+envelope gravity for r >= r_core
//    (zero acceleration inside frozen core r < r_core, r_soft = 0 outside r_core).
//    Supports FixedMesa (static M_enc(r)) and DynamicMonopole (M_core + M_env(<r, t) via
//    256-bin log-radial MPI_Allreduce) in both Global TS and ITS EvaluateIndividualTargets.
// -----------------------------------------------------------------------------
class ExcisedCoreMonopoleGravity3D final : public Acceleration3D
{
public:
    enum class Mode
    {
        FixedMesa,
        DynamicMonopole
    };

    static constexpr std::size_t kRadialBins = 256;
    static constexpr std::size_t kFixedPotentialGrid = 2048;

    ExcisedCoreMonopoleGravity3D(rsg_pilot::RSGProfile1D const& profile,
                                 double r_core_cm,
                                 double r_outer_cm,
                                 Mode mode = Mode::DynamicMonopole)
        : profile_(profile),
          r_core_cm_(r_core_cm),
          r_outer_cm_(std::max(r_outer_cm, 2.0 * r_core_cm)),
          m_core_g_(rsg_pilot::InterpolateEnclosedMass(profile, r_core_cm)),
          log_r_min_(std::log(r_core_cm)),
          log_r_max_(std::log(std::max(r_outer_cm * 1.25, 2.0 * r_core_cm))),
          inv_dlog_r_(static_cast<double>(kRadialBins) / (log_r_max_ - log_r_min_)),
          mode_(mode)
    {
        RebuildFixedPotentialTable();
        InitDynamicCacheFromProfile();
    }

    double coreMassGrams() const noexcept { return m_core_g_; }

    void SetOuterRadius(double r_outer_cm)
    {
        r_outer_cm_ = std::max(r_outer_cm, 2.0 * r_core_cm_);
        log_r_max_ = std::log(std::max(r_outer_cm_ * 1.25, 2.0 * r_core_cm_));
        inv_dlog_r_ = static_cast<double>(kRadialBins) / (log_r_max_ - log_r_min_);
        RebuildFixedPotentialTable();
        InitDynamicCacheFromProfile();
    }

    // Collective under MPI: refresh cached spherical monopole mass & potential table from live 3D cells.
    void RefreshDynamicProfile(Tessellation3D const& tess,
                               std::vector<ComputationalCell3D> const& cells)
    {
        if (mode_ != Mode::DynamicMonopole)
            return;
        std::array<double, kRadialBins> bin_mass{};
        bin_mass.fill(0.0);
        std::size_t const n = tess.GetPointNo();
        for (std::size_t i = 0; i < n; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r < r_core_cm_)
                continue;
            double const m_i = std::max(cells[i].density * tess.GetVolume(i), 0.0);
            AccumulateBin(r, m_i, bin_mass);
        }
        cached_cum_mass_ = ReduceCumulativeMass(bin_mass);
        IntegrateDynamicPotential();
    }

    // Thread-safe exact point acceleration g(x) for WellBalancedHydrostaticReconstruction3D / WellBalancedGravitySource3D.
    Vector3D EvalAtPoint(Vector3D const& p) const noexcept
    {
        double const r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        if (!(r2 > 0.0))
            return Vector3D(0.0, 0.0, 0.0);
        double const r = std::sqrt(r2);
        double const r_cl = std::max(r, 0.5 * r_core_cm_);
        double m_enc = m_core_g_;
        if (mode_ == Mode::FixedMesa)
        {
            m_enc = rsg_pilot::InterpolateEnclosedMass(profile_, r_cl);
        }
        else
        {
            double const u = (std::log(r_cl) - log_r_min_) * inv_dlog_r_;
            if (u >= static_cast<double>(kRadialBins))
            {
                m_enc = cached_cum_mass_[kRadialBins];
            }
            else if (u > 0.0)
            {
                std::size_t const b = std::min<std::size_t>(kRadialBins - 1, static_cast<std::size_t>(u));
                double const frac = std::clamp(u - static_cast<double>(b), 0.0, 1.0);
                m_enc = cached_cum_mass_[b] + frac * (cached_cum_mass_[b + 1] - cached_cum_mass_[b]);
            }
        }
        double const factor = -rsg_pilot::kGravitationalConstant * m_enc / (r_cl * r_cl * r);
        return Vector3D(p.x * factor, p.y * factor, p.z * factor);
    }

    // Thread-safe exact radial gravitational potential Phi(r) satisfying -dPhi/dr = g_r(r) = -G M_enc(r)/r^2.
    double EvalPotential(Vector3D const& p) const noexcept
    {
        double const r = std::max(std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z), 0.5 * r_core_cm_);
        if (mode_ == Mode::FixedMesa)
        {
            double const r_lo = std::exp(fixed_log_r_.front());
            double const r_hi = std::exp(fixed_log_r_.back());
            if (r <= r_lo)
            {
                double const m_lo = rsg_pilot::InterpolateEnclosedMass(profile_, r_lo);
                return fixed_phi_.front() + rsg_pilot::kGravitationalConstant * m_lo * (1.0 / r_lo - 1.0 / r);
            }
            if (r >= r_hi)
            {
                double const m_hi = rsg_pilot::InterpolateEnclosedMass(profile_, r_hi);
                return fixed_phi_.back() + rsg_pilot::kGravitationalConstant * m_hi * (1.0 / r_hi - 1.0 / r);
            }
            double const lr = std::log(r);
            double const u = (lr - fixed_log_r_.front()) / (fixed_log_r_.back() - fixed_log_r_.front()) *
                             static_cast<double>(fixed_log_r_.size() - 1);
            std::size_t const idx = std::min<std::size_t>(
                static_cast<std::size_t>(std::max(0.0, u)), fixed_log_r_.size() - 2);
            double const frac = std::clamp(u - static_cast<double>(idx), 0.0, 1.0);
            return (1.0 - frac) * fixed_phi_[idx] + frac * fixed_phi_[idx + 1];
        }

        // DynamicMonopole exact piecewise-smooth potential consistent with cached_cum_mass_.
        double const lr = std::log(r);
        if (lr <= log_r_min_)
            return cached_phi_[0] + rsg_pilot::kGravitationalConstant * m_core_g_ * (1.0 / r_core_cm_ - 1.0 / r);
        if (lr >= log_r_max_)
        {
            double const r_max = std::exp(log_r_max_);
            return cached_phi_[kRadialBins] +
                   rsg_pilot::kGravitationalConstant * cached_cum_mass_[kRadialBins] * (1.0 / r_max - 1.0 / r);
        }
        double const u = (lr - log_r_min_) * inv_dlog_r_;
        std::size_t const b = std::min<std::size_t>(kRadialBins - 1, static_cast<std::size_t>(std::max(0.0, u)));
        double const frac = std::clamp(u - static_cast<double>(b), 0.0, 1.0);
        return (1.0 - frac) * cached_phi_[b] + frac * cached_phi_[b + 1];
    }

    bool SupportsIndividualTargetEvaluation(void) const override { return true; }

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    const vector<Conserved3D>& /*fluxes*/,
                    const double /*time*/,
                    vector<Vector3D>& acc) const override
    {
        std::size_t const n = tess.GetPointNo();
        acc.resize(n);

        if (mode_ == Mode::FixedMesa)
        {
            for (std::size_t i = 0; i < n; ++i)
                acc[i] = EvalFixedAtPoint(tess.GetCellCM(i));
            return;
        }

        std::array<double, kRadialBins> bin_mass{};
        bin_mass.fill(0.0);
        for (std::size_t i = 0; i < n; ++i)
        {
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r < r_core_cm_)
                continue;
            double const m_i = std::max(cells[i].density * tess.GetVolume(i), 0.0);
            AccumulateBin(r, m_i, bin_mass);
        }
        std::array<double, kRadialBins + 1> cum_mass = ReduceCumulativeMass(bin_mass);
        for (std::size_t i = 0; i < n; ++i)
            acc[i] = EvalDynamicAtPoint(tess.GetCellCM(i), cum_mass);
    }

    void EvaluateIndividualTargets(
        std::pair<Vector3D, Vector3D> const& /*bounds*/,
        vector<Vector3D> const& source_points,
        vector<double> const& source_masses,
        vector<std::uint64_t> const& /*source_ids*/,
        vector<Vector3D> const& target_points,
        vector<ComputationalCell3D> const& /*target_cells*/,
        double /*time*/,
        vector<Vector3D>& acc) const override
    {
        acc.resize(target_points.size());
        if (mode_ == Mode::FixedMesa)
        {
            for (std::size_t i = 0; i < target_points.size(); ++i)
                acc[i] = EvalFixedAtPoint(target_points[i]);
            return;
        }

        std::array<double, kRadialBins> bin_mass{};
        bin_mass.fill(0.0);
        std::size_t const n_src = std::min(source_points.size(), source_masses.size());
        for (std::size_t i = 0; i < n_src; ++i)
        {
            Vector3D const& p = source_points[i];
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r < r_core_cm_)
                continue;
            AccumulateBin(r, std::max(source_masses[i], 0.0), bin_mass);
        }
        std::array<double, kRadialBins + 1> cum_mass = ReduceCumulativeMass(bin_mass);
        for (std::size_t i = 0; i < target_points.size(); ++i)
            acc[i] = EvalDynamicAtPoint(target_points[i], cum_mass);
    }

private:
    void AccumulateBin(double r, double mass, std::array<double, kRadialBins>& bin_mass) const noexcept
    {
        double const u = (std::log(r) - log_r_min_) * inv_dlog_r_;
        std::size_t const b = (u <= 0.0)
                                  ? 0
                                  : std::min<std::size_t>(kRadialBins - 1, static_cast<std::size_t>(u));
        bin_mass[b] += mass;
    }

    std::array<double, kRadialBins + 1> ReduceCumulativeMass(
        std::array<double, kRadialBins>& local_bins) const
    {
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, local_bins.data(), static_cast<int>(kRadialBins),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        std::array<double, kRadialBins + 1> cum{};
        cum[0] = m_core_g_;
        for (std::size_t b = 0; b < kRadialBins; ++b)
            cum[b + 1] = cum[b] + local_bins[b];
        return cum;
    }

    Vector3D EvalFixedAtPoint(Vector3D const& p) const noexcept
    {
        double const r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        double const r = std::sqrt(r2);
        if (r < r_core_cm_ || !(r2 > 0.0))
            return Vector3D(0.0, 0.0, 0.0);
        double const m_enc = rsg_pilot::InterpolateEnclosedMass(profile_, r);
        double const factor = -rsg_pilot::kGravitationalConstant * m_enc / (r2 * r);
        return Vector3D(p.x * factor, p.y * factor, p.z * factor);
    }

    Vector3D EvalDynamicAtPoint(Vector3D const& p,
                                std::array<double, kRadialBins + 1> const& cum_mass) const noexcept
    {
        double const r2 = p.x * p.x + p.y * p.y + p.z * p.z;
        double const r = std::sqrt(r2);
        if (r < r_core_cm_ || !(r2 > 0.0))
            return Vector3D(0.0, 0.0, 0.0);
        double const u = (std::log(r) - log_r_min_) * inv_dlog_r_;
        double m_enc = m_core_g_;
        if (u >= static_cast<double>(kRadialBins))
        {
            m_enc = cum_mass[kRadialBins];
        }
        else if (u > 0.0)
        {
            std::size_t const b = std::min<std::size_t>(kRadialBins - 1, static_cast<std::size_t>(u));
            double const frac = std::clamp(u - static_cast<double>(b), 0.0, 1.0);
            m_enc = cum_mass[b] + frac * (cum_mass[b + 1] - cum_mass[b]);
        }
        double const factor = -rsg_pilot::kGravitationalConstant * m_enc / (r2 * r);
        return Vector3D(p.x * factor, p.y * factor, p.z * factor);
    }

    void RebuildFixedPotentialTable()
    {
        double const r_lo = std::max(0.4 * r_core_cm_, 1.0);
        double const r_hi = std::max(2.5 * r_outer_cm_, 4.0 * r_core_cm_);
        fixed_log_r_.resize(kFixedPotentialGrid);
        fixed_phi_.assign(kFixedPotentialGrid, 0.0);
        double const lr0 = std::log(r_lo);
        double const lr1 = std::log(r_hi);
        for (std::size_t k = 0; k < kFixedPotentialGrid; ++k)
            fixed_log_r_[k] = lr0 + (lr1 - lr0) * static_cast<double>(k) / static_cast<double>(kFixedPotentialGrid - 1);
        for (std::size_t k = 1; k < kFixedPotentialGrid; ++k)
        {
            double const ra = std::exp(fixed_log_r_[k - 1]);
            double const rb = std::exp(fixed_log_r_[k]);
            double const ga = rsg_pilot::kGravitationalConstant * rsg_pilot::InterpolateEnclosedMass(profile_, ra) / (ra * ra);
            double const gb = rsg_pilot::kGravitationalConstant * rsg_pilot::InterpolateEnclosedMass(profile_, rb) / (rb * rb);
            fixed_phi_[k] = fixed_phi_[k - 1] + 0.5 * (ga + gb) * (rb - ra);
        }
    }

    void InitDynamicCacheFromProfile()
    {
        double const dlog = (log_r_max_ - log_r_min_) / static_cast<double>(kRadialBins);
        for (std::size_t b = 0; b <= kRadialBins; ++b)
        {
            double const r = std::exp(log_r_min_ + dlog * static_cast<double>(b));
            cached_cum_mass_[b] = rsg_pilot::InterpolateEnclosedMass(profile_, r);
        }
        IntegrateDynamicPotential();
    }

    void IntegrateDynamicPotential() noexcept
    {
        double const dlog = (log_r_max_ - log_r_min_) / static_cast<double>(kRadialBins);
        cached_phi_[0] = 0.0;
        for (std::size_t b = 1; b <= kRadialBins; ++b)
        {
            double const ra = std::exp(log_r_min_ + dlog * static_cast<double>(b - 1));
            double const rb = std::exp(log_r_min_ + dlog * static_cast<double>(b));
            double const ga = rsg_pilot::kGravitationalConstant * cached_cum_mass_[b - 1] / (ra * ra);
            double const gb = rsg_pilot::kGravitationalConstant * cached_cum_mass_[b] / (rb * rb);
            cached_phi_[b] = cached_phi_[b - 1] + 0.5 * (ga + gb) * (rb - ra);
        }
    }

    rsg_pilot::RSGProfile1D const& profile_;
    double r_core_cm_;
    double r_outer_cm_;
    double m_core_g_;
    double log_r_min_;
    double log_r_max_;
    double inv_dlog_r_;
    Mode mode_;
    std::vector<double> fixed_log_r_;
    std::vector<double> fixed_phi_;
    std::array<double, kRadialBins + 1> cached_cum_mass_{};
    std::array<double, kRadialBins + 1> cached_phi_{};
};

// -----------------------------------------------------------------------------
// 5. CoreLuminositySource3D: Steady core luminosity injection L_* over the fixed-mesh
//    active heating shell [r_core, r_heat] (r_heat = 1.35 * r_core) with C^1 cosine taper,
//    normalized exact-to-machine-precision over discrete Voronoi volumes via MPI_Allreduce.
//    Full Global TS + IndividualStep (ITS) compatibility (no geometry needed in FirstHalf!).
// -----------------------------------------------------------------------------
class CoreLuminositySource3D final : public SourceTerm3D
{
public:
    CoreLuminositySource3D(double target_luminosity_erg_s,
                           double r_core_cm,
                           double r_heat_cm,
                           std::size_t inner_core_sticker_slot,
                           bool enabled = true)
        : target_L_(std::max(target_luminosity_erg_s, 0.0)),
          r_core_cm_(r_core_cm),
          r_heat_cm_(std::max(r_heat_cm, r_core_cm * 1.05)),
          core_slot_(inner_core_sticker_slot),
          enabled_(enabled)
    {}

    // Collective under MPI: builds exact global cell_id -> power_erg_s map normalized so
    // sum_{all active heating cells} power_i == target_L_ to < 1e-15.
    void InitializeFromMesh(Tessellation3D const& tess,
                            std::vector<ComputationalCell3D> const& cells)
    {
        power_by_id_.clear();
        std::size_t const n = tess.GetPointNo();
        std::vector<std::pair<std::size_t, double>> local_weights;
        double local_sum = 0.0;

        for (std::size_t i = 0; i < n; ++i)
        {
            if (core_slot_ < MAX_STICKERS && cells[i].stickers[core_slot_])
                continue;
            Vector3D const cm = tess.GetCellCM(i);
            double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
            if (r < r_core_cm_ || r >= r_heat_cm_)
                continue;
            double const x = (r - r_core_cm_) / (r_heat_cm_ - r_core_cm_);
            double const c = std::cos(0.5 * rsg_pilot::kPi * x);
            double const w = c * c * tess.GetVolume(i);
            if (w > 0.0)
            {
                local_weights.emplace_back(cells[i].ID, w);
                local_sum += w;
            }
        }

        double global_sum = local_sum;
#ifdef RICH_MPI
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
        if (target_L_ > 0.0 && !(global_sum > 0.0))
            throw std::runtime_error("CoreLuminositySource3D: zero active cells in heating shell");

        // Gather globally so every rank has the complete cell_id -> power map (immune to MPI rebalance!).
        std::vector<std::uint64_t> local_ids;
        std::vector<double> local_pw;
        local_ids.reserve(local_weights.size());
        local_pw.reserve(local_weights.size());
        double const scale = (global_sum > 0.0) ? (target_L_ / global_sum) : 0.0;
        for (auto const& kv : local_weights)
        {
            local_ids.push_back(static_cast<std::uint64_t>(kv.first));
            local_pw.push_back(kv.second * scale);
        }

        std::vector<std::uint64_t> all_ids;
        std::vector<double> all_pw;
#ifdef RICH_MPI
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        int local_cnt = static_cast<int>(local_ids.size());
        std::vector<int> counts(static_cast<std::size_t>(nprocs), 0);
        MPI_Allgather(&local_cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
        int total_cnt = 0;
        for (int p = 0; p < nprocs; ++p)
        {
            displs[static_cast<std::size_t>(p)] = total_cnt;
            total_cnt += counts[static_cast<std::size_t>(p)];
        }
        all_ids.resize(static_cast<std::size_t>(total_cnt));
        all_pw.resize(static_cast<std::size_t>(total_cnt));
        MPI_Allgatherv(local_ids.data(), local_cnt, MPI_UINT64_T,
                       all_ids.data(), counts.data(), displs.data(), MPI_UINT64_T, MPI_COMM_WORLD);
        MPI_Allgatherv(local_pw.data(), local_cnt, MPI_DOUBLE,
                       all_pw.data(), counts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
#else
        all_ids = std::move(local_ids);
        all_pw = std::move(local_pw);
#endif
        power_by_id_.reserve(all_ids.size() * 2 + 16);
        configured_total_L_ = 0.0;
        for (std::size_t k = 0; k < all_ids.size(); ++k)
        {
            power_by_id_.emplace(static_cast<std::size_t>(all_ids[k]), all_pw[k]);
            configured_total_L_ += all_pw[k];
        }
    }

    void setEnabled(bool on) noexcept { enabled_ = on; }
    bool isEnabled() const noexcept { return enabled_; }
    double targetLuminosityErgS() const noexcept { return target_L_; }
    double configuredTotalPowerErgS() const noexcept { return configured_total_L_; }
    std::size_t numHeatingCells() const noexcept { return power_by_id_.size(); }

    double powerForCellId(std::size_t cell_id) const noexcept
    {
        if (!enabled_ || power_by_id_.empty())
            return 0.0;
        auto const it = power_by_id_.find(cell_id);
        return (it != power_by_id_.end()) ? it->second : 0.0;
    }

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    const vector<Conserved3D>& /*fluxes*/,
                    const vector<Vector3D>& /*point_velocities*/,
                    const double /*t*/,
                    double dt,
                    vector<Conserved3D>& extensives) const override
    {
        if (!enabled_ || target_L_ <= 0.0 || dt <= 0.0)
            return;
        std::size_t const n = tess.GetPointNo();
        for (std::size_t i = 0; i < n; ++i)
        {
            double const p_i = powerForCellId(cells[i].ID);
            if (p_i > 0.0)
            {
                double const dE = p_i * dt;
                extensives[i].energy += dE;
                extensives[i].internal_energy += dE;
            }
        }
    }

    bool SupportsIndividualTimeSteps(void) const override { return true; }
    bool SupportsPartialMesh(void) const override { return true; }
    bool UsesIndividualAccelerationCache(void) const override { return false; }

    bool IndividualFirstHalfNeedsGeometry(const IndividualStepContext& /*context*/) const override
    {
        return false;
    }

    void ApplyIndividualFirstHalfFromCache(const vector<ComputationalCell3D>& cells,
                                           const vector<Vector3D>& /*point_velocities*/,
                                           double /*time*/,
                                           const IndividualStepContext& context,
                                           vector<Conserved3D>& extensives) const override
    {
        if (!enabled_ || target_L_ <= 0.0)
            return;
        for (std::size_t idx : context.active_indices)
        {
            if (idx >= cells.size() || idx >= extensives.size())
                continue;
            double const p_i = powerForCellId(cells[idx].ID);
            if (p_i > 0.0)
            {
                double const dE = p_i * (0.5 * context.cellTimeStep(idx));
                extensives[idx].energy += dE;
                extensives[idx].internal_energy += dE;
            }
        }
    }

    void ApplyIndividual(const Tessellation3D& /*tess*/,
                         const vector<ComputationalCell3D>& cells,
                         const vector<Conserved3D>& /*fluxes*/,
                         const vector<Vector3D>& /*point_velocities*/,
                         double /*time*/,
                         const IndividualStepContext& context,
                         IndividualSourcePhase phase,
                         vector<Conserved3D>& extensives) const override
    {
        if (!enabled_ || target_L_ <= 0.0)
            return;
        double const frac = (phase == IndividualSourcePhase::Full) ? 1.0 : 0.5;
        for (std::size_t idx : context.active_indices)
        {
            if (idx >= cells.size() || idx >= extensives.size())
                continue;
            double const p_i = powerForCellId(cells[idx].ID);
            if (p_i > 0.0)
            {
                double const dE = p_i * (frac * context.cellTimeStep(idx));
                extensives[idx].energy += dE;
                extensives[idx].internal_energy += dE;
            }
        }
    }

    void SuggestIndividualTimeSteps(const Tessellation3D& tess,
                                    const vector<ComputationalCell3D>& cells,
                                    const IndividualStepContext& context,
                                    vector<double>& time_step_limits) const override
    {
        if (!enabled_ || target_L_ <= 0.0)
            return;
        for (std::size_t idx : context.active_indices)
        {
            if (idx >= cells.size() || idx >= time_step_limits.size())
                continue;
            double const p_i = powerForCellId(cells[idx].ID);
            if (p_i > 0.0)
            {
                double const E_th = cells[idx].density * cells[idx].internal_energy * tess.GetVolume(idx);
                double const dt_heat = 0.15 * std::max(E_th, 1e-30) / p_i;
                time_step_limits[idx] = std::min(time_step_limits[idx], dt_heat);
            }
        }
    }

    void SynchronizedIndividualLimits(const Tessellation3D& tess,
                                      const vector<ComputationalCell3D>& cells,
                                      const vector<Conserved3D>& extensives,
                                      double /*time*/,
                                      vector<double>& limits,
                                      vector<Vector3D>& /*accelerations*/) const override
    {
        if (!enabled_ || target_L_ <= 0.0)
            return;
        std::size_t const n = std::min({tess.GetPointNo(), cells.size(), extensives.size(), limits.size()});
        for (std::size_t i = 0; i < n; ++i)
        {
            double const p_i = powerForCellId(cells[i].ID);
            if (p_i > 0.0)
            {
                double const E_th = std::max(extensives[i].internal_energy, 1e-30);
                double const dt_heat = 0.15 * E_th / p_i;
                limits[i] = std::min(limits[i], dt_heat);
            }
        }
    }

private:
    double target_L_;
    double r_core_cm_;
    double r_heat_cm_;
    std::size_t core_slot_;
    bool enabled_;
    double configured_total_L_ = 0.0;
    std::unordered_map<std::size_t, double> power_by_id_;
};

// -----------------------------------------------------------------------------
// 5b. VelocityDampingSource3D: Optional gentle exponential velocity damping
//     v <- v * exp(-dt / tau_damp) for t < t_damp_s (tau_damp = 0.25 * t_damp_s)
//     during initial 1D->3D relaxation (Ma+2025 / Goldberg+2022 practice).
//     Preserves internal_energy exactly while damping kinetic energy; full ITS support.
// -----------------------------------------------------------------------------
class VelocityDampingSource3D final : public SourceTerm3D
{
public:
    VelocityDampingSource3D(double t_damp_s, std::size_t inner_core_sticker_slot)
        : t_damp_s_(std::max(t_damp_s, 0.0)),
          tau_damp_s_(std::max(0.25 * t_damp_s, 1.0)),
          core_slot_(inner_core_sticker_slot)
    {}

    bool isActiveAt(double time) const noexcept
    {
        return t_damp_s_ > 0.0 && time < t_damp_s_;
    }

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    const vector<Conserved3D>& /*fluxes*/,
                    const vector<Vector3D>& /*point_velocities*/,
                    const double t,
                    double dt,
                    vector<Conserved3D>& extensives) const override
    {
        if (!isActiveAt(t) || dt <= 0.0)
            return;
        double const factor = std::exp(-dt / tau_damp_s_);
        std::size_t const n = tess.GetPointNo();
        for (std::size_t i = 0; i < n; ++i)
        {
            if (core_slot_ < MAX_STICKERS && cells[i].stickers[core_slot_])
                continue;
            ApplyDampCell(extensives[i], factor);
        }
    }

    bool SupportsIndividualTimeSteps(void) const override { return true; }
    bool SupportsPartialMesh(void) const override { return true; }
    bool UsesIndividualAccelerationCache(void) const override { return false; }
    bool IndividualFirstHalfNeedsGeometry(const IndividualStepContext& /*context*/) const override { return false; }

    void ApplyIndividualFirstHalfFromCache(const vector<ComputationalCell3D>& cells,
                                           const vector<Vector3D>& /*point_velocities*/,
                                           double time,
                                           const IndividualStepContext& context,
                                           vector<Conserved3D>& extensives) const override
    {
        if (!isActiveAt(time))
            return;
        for (std::size_t idx : context.active_indices)
        {
            if (idx >= cells.size() || idx >= extensives.size())
                continue;
            if (core_slot_ < MAX_STICKERS && cells[idx].stickers[core_slot_])
                continue;
            ApplyDampCell(extensives[idx], std::exp(-0.5 * context.cellTimeStep(idx) / tau_damp_s_));
        }
    }

    void ApplyIndividual(const Tessellation3D& /*tess*/,
                         const vector<ComputationalCell3D>& cells,
                         const vector<Conserved3D>& /*fluxes*/,
                         const vector<Vector3D>& /*point_velocities*/,
                         double time,
                         const IndividualStepContext& context,
                         IndividualSourcePhase phase,
                         vector<Conserved3D>& extensives) const override
    {
        if (!isActiveAt(time))
            return;
        double const frac = (phase == IndividualSourcePhase::Full) ? 1.0 : 0.5;
        for (std::size_t idx : context.active_indices)
        {
            if (idx >= cells.size() || idx >= extensives.size())
                continue;
            if (core_slot_ < MAX_STICKERS && cells[idx].stickers[core_slot_])
                continue;
            ApplyDampCell(extensives[idx], std::exp(-frac * context.cellTimeStep(idx) / tau_damp_s_));
        }
    }

private:
    static void ApplyDampCell(Conserved3D& ext, double factor) noexcept
    {
        if (!(ext.mass > 0.0))
            return;
        double const ek_old = 0.5 * ScalarProd(ext.momentum, ext.momentum) / ext.mass;
        ext.momentum *= factor;
        double const ek_new = 0.5 * ScalarProd(ext.momentum, ext.momentum) / ext.mass;
        ext.energy -= (ek_old - ek_new); // damp kinetic energy only, preserving internal_energy exactly!
    }

    double t_damp_s_;
    double tau_damp_s_;
    std::size_t core_slot_;
};

// -----------------------------------------------------------------------------
// 6. ConvectiveALE3D: Smooth radial ALE point motion honoring both "inner_core" and
//    "freeze_mesh" stickers (fixing r <= 0.17 R_* so heating-shell volumes stay invariant
//    and r >= 0.94 r_outer so outer guard shells stay clean).
// -----------------------------------------------------------------------------
class ConvectiveALE3D final : public PointMotion3D
{
public:
    ConvectiveALE3D(double r_fix_in_cm,
                    double r_ramp_in_cm,
                    double r_ramp_out_cm,
                    double r_fix_out_cm,
                    double ale_alpha,
                    std::size_t inner_core_slot,
                    std::size_t freeze_slot)
        : r_fix_in_(r_fix_in_cm),
          r_ramp_in_(std::max(r_ramp_in_cm, r_fix_in_cm * 1.05)),
          r_ramp_out_(r_ramp_out_cm),
          r_fix_out_(std::max(r_fix_out_cm, r_ramp_out_cm * 1.02)),
          ale_alpha_(std::clamp(ale_alpha, 0.0, 1.0)),
          core_slot_(inner_core_slot),
          freeze_slot_(freeze_slot)
    {}

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    double /*time*/,
                    vector<Vector3D>& res) const override
    {
        std::size_t const n = tess.GetPointNo();
        res.resize(n);
        auto smoothstep = [](double x) noexcept -> double {
            double const t = std::clamp(x, 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        for (std::size_t i = 0; i < n; ++i)
        {
            if ((core_slot_ < MAX_STICKERS && cells[i].stickers[core_slot_]) ||
                (freeze_slot_ < MAX_STICKERS && cells[i].stickers[freeze_slot_]))
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            Vector3D const p = tess.GetMeshPoint(i);
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r <= r_fix_in_ || r >= r_fix_out_)
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            double alpha = ale_alpha_;
            if (r < r_ramp_in_)
                alpha *= smoothstep((r - r_fix_in_) / (r_ramp_in_ - r_fix_in_));
            else if (r > r_ramp_out_)
                alpha *= smoothstep((r_fix_out_ - r) / (r_fix_out_ - r_ramp_out_));
            res[i] = cells[i].velocity * alpha;
        }
    }

    bool MovedPoints() const override { return ale_alpha_ > 0.0; }

    void SetOuterRamp(double r_ramp_out_cm, double r_fix_out_cm) noexcept
    {
        r_ramp_out_ = r_ramp_out_cm;
        r_fix_out_ = std::max(r_fix_out_cm, r_ramp_out_cm * 1.02);
    }

    double OuterFixRadiusCm() const noexcept { return r_fix_out_; }

private:
    double r_fix_in_;
    double r_ramp_in_;
    double r_ramp_out_;
    double r_fix_out_;
    double ale_alpha_;
    std::size_t core_slot_;
    std::size_t freeze_slot_;
};

// -----------------------------------------------------------------------------
// 7. Angularly-Matched Excised-Core + H_P-Adaptive Concentric Fibonacci Mesh Builder
// -----------------------------------------------------------------------------
struct ConvectiveMeshLayout
{
    std::vector<Vector3D> points;
    std::vector<std::uint8_t> is_core;
    std::vector<std::uint8_t> is_freeze;
    Vector3D ll = Vector3D(0.0, 0.0, 0.0);
    Vector3D ur = Vector3D(0.0, 0.0, 0.0);
    double r_core_cm = 0.0;
    double r_outer_cm = 0.0;
    double dr_inner_cm = 0.0;
    std::size_t n_core_cells = 0;
    std::size_t n_active_shells = 0;
};

inline double ComputeProfileScaleHeight(rsg_pilot::RSGProfile1D const& profile, double r_cm)
{
    double const r = std::clamp(r_cm, profile.r_cm.front(), profile.r_cm.back());
    rsg_pilot::RSGSample3D const s =
        rsg_pilot::SampleRSGProfile3D(profile, Vector3D(r, 0.0, 0.0), false);
    double const g = rsg_pilot::kGravitationalConstant * s.M_enc_g / std::max(r * r, 1.0);
    return std::max(s.P_tot_cgs / std::max(s.rho_cgs * g, 1e-300), 1e-4 * profile.R_star_cm);
}

inline ConvectiveMeshLayout BuildConvectiveRSGPoints(rsg_pilot::RSGProfile1D const& profile,
                                                     double r_core_frac,
                                                     double r_outer_rstar,
                                                     double n_cells_per_hp,
                                                     double dr_phot_min_frac,
                                                     std::size_t n_ang_core,
                                                     std::size_t n_ang_env,
                                                     std::size_t n_ang_outer,
                                                     double r_freeze_in_frac)
{
    ConvectiveMeshLayout out;
    double const Rstar = profile.R_star_cm;
    double const r_core = r_core_frac * Rstar;
    double const r_outer = r_outer_rstar * Rstar;
    double const L = 1.15 * r_outer;
    out.ll = Vector3D(-L, -L, -L);
    out.ur = Vector3D(L, L, L);
    out.r_core_cm = r_core;
    out.r_outer_cm = r_outer;

    double const golden_angle = rsg_pilot::kPi * (3.0 - std::sqrt(5.0));

    auto append_shell = [&](double r_shell,
                            std::size_t count,
                            double twist,
                            double jitter_scale,
                            std::uint8_t core_flag,
                            std::uint8_t freeze_flag,
                            std::size_t shell_tag) {
        for (std::size_t k = 0; k < count; ++k)
        {
            double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(count);
            double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
            double const phi = golden_angle * static_cast<double>(k) + twist;
            double const jitter = 1.0 + jitter_scale *
                                            std::sin(13.0 * static_cast<double>(k + 1) +
                                                     7.0 * static_cast<double>(shell_tag + 1));
            double const r = r_shell * jitter;
            out.points.emplace_back(r * sin_t * std::cos(phi), r * sin_t * std::sin(phi), r * z);
            out.is_core.push_back(core_flag);
            out.is_freeze.push_back(freeze_flag);
        }
    };

    // Determine exact inner shell spacing dr0 at r = r_core (keep dr0 <= 0.05 * r_core so
    // inner-face discrete HSE error stays < 0.3% regardless of outer photospheric floor).
    double const hp_core = ComputeProfileScaleHeight(profile, r_core);
    double const dr0_hi = 0.05 * r_core;
    double const dr0_lo = std::min(0.002 * Rstar, 0.5 * dr0_hi);
    double const dr0 = std::clamp(hp_core / std::max(n_cells_per_hp, 2.0), dr0_lo, dr0_hi);
    out.dr_inner_cm = dr0;

    // 1. Six octahedral center anchor points (inner_core, frozen) so inner backing cells stay bounded.
    double const r_anchor = 0.40 * r_core;
    std::array<Vector3D, 6> const anchors = {
        Vector3D(r_anchor, 0.0, 0.0), Vector3D(-r_anchor, 0.0, 0.0),
        Vector3D(0.0, r_anchor, 0.0), Vector3D(0.0, -r_anchor, 0.0),
        Vector3D(0.0, 0.0, r_anchor), Vector3D(0.0, 0.0, -r_anchor)
    };
    for (Vector3D const& a : anchors)
    {
        out.points.push_back(a);
        out.is_core.push_back(1);
        out.is_freeze.push_back(1);
    }

    // 2. Angularly matched two-shell reflecting inner core (ZERO twist difference with Shell 1!).
    //    Voronoi bisectors between Shell 0 and Shell 1 lie strictly on r = r_core with normal = r_hat!
    double const core_twist = 0.0;
    append_shell(r_core - 1.5 * dr0, n_ang_core, core_twist, 1e-6, 1, 1, 0);
    append_shell(r_core - 0.5 * dr0, n_ang_core, core_twist, 1e-6, 1, 1, 1);
    out.n_core_cells = out.points.size();

    // 3. First two active envelope shells: exact angular match across r = r_core
    //    (same n_ang_core & twist=0) so Shell 1 sits strictly sandwiched between Shell 0
    //    and Shell 2 (zero Shell-2 <-> Shell-0 piercing, centroid exact at r_core + 0.5*dr0!).
    std::size_t shell_idx = 0;
    double rc = r_core + 0.5 * dr0;
    append_shell(rc, n_ang_core, core_twist, 1e-6, 0, 1, 2);
    ++shell_idx;
    rc += dr0;
    append_shell(rc, n_ang_core, core_twist, 1e-6, 0, 1, 3);
    ++shell_idx;
    double prev_dr = dr0;
    rc += dr0;

    // 4. H_P-adaptive interior shells (r_core < r <= 1.05 R_*) + smooth geometric extended atmosphere.
    double const r_freeze_in = r_freeze_in_frac * Rstar;
    double const r_freeze_out = 0.94 * r_outer;
    while (rc < r_outer)
    {
        double dr_loc = 0.0;
        std::size_t nang = n_ang_env;
        if (rc <= 1.05 * Rstar)
        {
            double const hp = ComputeProfileScaleHeight(profile, rc);
            dr_loc = std::clamp(hp / std::max(n_cells_per_hp, 2.0),
                                dr_phot_min_frac * Rstar,
                                0.045 * Rstar);
            nang = (rc < 0.22 * Rstar) ? n_ang_core : n_ang_env;
        }
        else
        {
            double const dr_geo = (r_outer_rstar > 3.0) ? (0.040 * rc) : (0.035 * rc);
            dr_loc = std::clamp(dr_geo, dr_phot_min_frac * Rstar, 0.09 * rc);
            nang = (rc < 3.0 * Rstar) ? n_ang_env : n_ang_outer;
        }
        // Smooth radial grading: never jump shell thickness by > 1.25x in one step.
        dr_loc = std::min(dr_loc, 1.25 * prev_dr);

        std::uint8_t const freeze_flag = (rc <= r_freeze_in || rc >= r_freeze_out) ? 1 : 0;
        double const twist = 1.137 * static_cast<double>(shell_idx);
        append_shell(rc, nang, twist, 1e-5, 0, freeze_flag, shell_idx + 3);
        ++shell_idx;
        prev_dr = dr_loc;
        rc += dr_loc;
    }

    // 5. Outer guard shell right near r_outer (frozen) to anchor clean outer Voronoi faces.
    append_shell(r_outer, n_ang_outer, 1.137 * static_cast<double>(shell_idx), 1e-5, 0, 1, shell_idx + 3);
    ++shell_idx;
    out.n_active_shells = shell_idx;
    return out;
}

// -----------------------------------------------------------------------------
// 8. Pure l in [2, 8] Real Spherical-Harmonic Isobaric Convective Seed Perturbations
//    (strictly zero l=0 mass shift and zero l=1 center-of-mass kick!).
// -----------------------------------------------------------------------------
inline double AssocLegendre(int l, int m, double x) noexcept
{
    double pmm = 1.0;
    if (m > 0)
    {
        double const somx2 = std::sqrt(std::max(0.0, (1.0 - x) * (1.0 + x)));
        double fact = 1.0;
        for (int i = 1; i <= m; ++i)
        {
            pmm *= -fact * somx2;
            fact += 2.0;
        }
    }
    if (l == m)
        return pmm;
    double pmmp1 = x * (2.0 * m + 1.0) * pmm;
    if (l == m + 1)
        return pmmp1;
    double pll = 0.0;
    for (int ll = m + 2; ll <= l; ++ll)
    {
        pll = ((2.0 * ll - 1.0) * x * pmmp1 - (ll + m - 1.0) * pmm) / static_cast<double>(ll - m);
        pmm = pmmp1;
        pmmp1 = pll;
    }
    return pll;
}

inline double SplitMix64Uniform(std::uint64_t& state) noexcept
{
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

struct ConvectiveSeedField
{
    struct Mode
    {
        int l = 2;
        int m = 0;
        double a_cos = 0.0;
        double a_sin = 0.0;
        double norm = 1.0;
    };

    double amp_rms = 1.0e-3;
    double r_in_cm = 0.0;
    double r_out_cm = 0.0;
    std::vector<Mode> modes;

    ConvectiveSeedField(double amplitude_rms, double r_star_cm, std::uint64_t seed)
        : amp_rms(std::max(amplitude_rms, 0.0)),
          r_in_cm(0.20 * r_star_cm),
          r_out_cm(0.90 * r_star_cm)
    {
        std::uint64_t rng = seed ^ 0x525347434f4e56ULL;
        double sum_sq = 0.0;
        for (int l = 2; l <= 8; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                // Normalized real spherical harmonic prefactor
                double fac = 1.0;
                for (int k = l - m + 1; k <= l + m; ++k)
                    fac *= static_cast<double>(k);
                double const norm = std::sqrt((2.0 * l + 1.0) / (4.0 * rsg_pilot::kPi * fac));
                double const ac = 2.0 * SplitMix64Uniform(rng) - 1.0;
                double const as = (m == 0) ? 0.0 : (2.0 * SplitMix64Uniform(rng) - 1.0);
                double const scale = (m == 0) ? 1.0 : std::sqrt(2.0);
                Mode md{l, m, ac * scale, as * scale, norm};
                sum_sq += (md.a_cos * md.a_cos + md.a_sin * md.a_sin) / (4.0 * rsg_pilot::kPi);
                modes.push_back(md);
            }
        }
        double const inv_rms = (sum_sq > 0.0) ? (1.0 / std::sqrt(sum_sq)) : 0.0;
        for (Mode& md : modes)
        {
            md.a_cos *= inv_rms;
            md.a_sin *= inv_rms;
        }
    }

    // Evaluates smooth dimensionless perturbation delta in ~[-3*amp_rms, +3*amp_rms] with zero l=0,1 mean.
    double evalDelta(Vector3D const& p) const noexcept
    {
        if (amp_rms <= 0.0)
            return 0.0;
        double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        if (r <= r_in_cm || r >= r_out_cm)
            return 0.0;
        double const u = (r - r_in_cm) / (r_out_cm - r_in_cm);
        double const s = std::sin(rsg_pilot::kPi * u);
        double const W = s * s;
        double const cos_t = std::clamp(p.z / r, -1.0, 1.0);
        double const phi = std::atan2(p.y, p.x);

        double val = 0.0;
        for (Mode const& md : modes)
        {
            double const plm = md.norm * AssocLegendre(md.l, md.m, cos_t);
            if (md.m == 0)
                val += md.a_cos * plm;
            else
                val += plm * (md.a_cos * std::cos(md.m * phi) + md.a_sin * std::sin(md.m * phi));
        }
        return std::clamp(amp_rms * W * val, -0.1, 0.1);
    }
};

} // namespace rsg_conv

#endif // RSG_CONVECTIVE_RSG_PHYSICS_HPP
