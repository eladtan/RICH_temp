#ifndef OPACITY_CALCULATOR_HPP
#define OPACITY_CALCULATOR_HPP

#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include "3D/tessellation/Tessellation3D.hpp"
#include "3D/elementary/Vector3D.hpp"
#include "newtonian/three_dimensional/computational_cell.hpp"
#include "monte/particle/Particle.hpp"
#include "monte/radiation/PortableOpacity.hpp"
#include "misc/universal_error.hpp"
#include "CMMC/src/units/units.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#endif

class OpacityCalculator
{
public:
    using MCParticle = STORM::Particle<Vector3D>;

    OpacityCalculator()
    {
        int rank = 0;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
        rng_ = std::mt19937_64(static_cast<uint64_t>(rank) * 3 + 1);
    }
    virtual ~OpacityCalculator() = default;

    virtual double CalcPlanckOpacity(ComputationalCell3D const& cell) const
    { throw UniversalError("CalcPlanckOpacity not implemented"); }

    // Evaluate at an explicit temperature without copying or modifying the cell.
    // Models must override the temperature-dependent laws; ordinary entry points
    // should delegate with cell.temperature. The base scattering law is zero.
    virtual double CalcPlanckOpacityAtTemperature(ComputationalCell3D const & /*cell*/, double /*temperature*/) const
    {
        throw UniversalError("CalcPlanckOpacityAtTemperature not implemented");
    }

    virtual double CalcScatteringOpacity(ComputationalCell3D const& cell) const
    { return 0.0; }

    virtual double CalcScatteringOpacityAtTemperature(ComputationalCell3D const & /*cell*/, double /*temperature*/) const
    {
        return 0.0;
    }

    virtual double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const
    { throw UniversalError("CalcDiffusionCoefficient not implemented"); }

    virtual double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const
    { throw UniversalError("CalcAbsorptionOpacity not implemented"); }

    virtual double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const & /*cell*/, double /*energy*/, double /*temperature*/) const
    {
        throw UniversalError("CalcAbsorptionOpacityAtTemperature not implemented");
    }

    virtual double CalcScatteringOpacity(ComputationalCell3D const& cell, double /*energy*/) const
    { return CalcScatteringOpacity(cell); }

    virtual double CalcScatteringOpacityAtTemperature(ComputationalCell3D const &cell, double /*energy*/, double temperature) const
    {
        return CalcScatteringOpacityAtTemperature(cell, temperature);
    }

    virtual bool ComptonIncludedInTransport() const { return false; }

    // Effective free electrons per amu (n_e / (rho * N_A)) for Compton scattering.
    // Default 1.0 corresponds to fully ionized hydrogen (A = 1, Z = 1).
    virtual double CalcFreeElectronsPerAmu(ComputationalCell3D const& /*cell*/) const
    { return 1.0; }

    virtual double CalcFreeElectronsPerAmuAtTemperature(ComputationalCell3D const& cell, double /*temperature*/) const
    { return CalcFreeElectronsPerAmu(cell); }

    // Opt-in contracts that let STORM run multigroup transport through its portable
    // (GPU / Kokkos) kernels; see STORM::RadiationOpacityModel. Opting in also promises
    // isotropic, frequency-independent scattering. Unsupported keeps the host path.
    virtual STORM::PortableAbsorptionLaw GetPortableAbsorptionLaw() const
    { return STORM::PortableAbsorptionLaw::Unsupported; }
    virtual STORM::ThermalFrequencyLaw GetPortableThermalFrequencyLaw() const
    { return STORM::ThermalFrequencyLaw::Unsupported; }

    // Opt-in contract for STORM's per-step flat (abs, scat) group opacity cache:
    // absorption and scattering opacities at cell.temperature are piecewise-constant
    // within each group of energy_groups_boundary, CalcPlanckOpacity(cell) is the
    // Planck-integral-weighted mean of those group absorption opacities, and
    // CalcScatteringOpacity(cell) is the unweighted mean of the group scattering
    // opacities. Continuous-frequency opacity models must leave this false.
    virtual bool hasPiecewiseConstantGroupOpacities() const { return false; }

    virtual double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const
    { throw UniversalError("CalcDiffusionCoefficient(energy) not implemented"); }

    virtual Vector3D getRandomVelocity(ComputationalCell3D const& /*cell*/) const
    {
        // Sampling three Cartesian components uniformly and normalizing maps a
        // cube onto the sphere, overpopulating the body diagonals. Uniform
        // solid angle requires uniform mu = cos(theta) and azimuth.
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        double const mu = 1.0 - 2.0 * unit(rng_);
        double const phi = 2.0 * std::acos(-1.0) * unit(rng_);
        double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        return Vector3D(sinTheta * std::cos(phi),
                        sinTheta * std::sin(phi),
                        mu) * units::clight;
    }

    virtual Vector3D getRandomVelocity(ComputationalCell3D const& /*cell*/,
                                       double directionRandom1,
                                       double directionRandom2) const
    {
        double const mu = 1.0 - 2.0 * directionRandom1;
        double const phi = 2.0 * std::acos(-1.0) * directionRandom2;
        double const sinTheta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        return Vector3D(sinTheta * std::cos(phi),
                        sinTheta * std::sin(phi), mu) * units::clight;
    }

    virtual Vector3D getNewScatterVelocity(ComputationalCell3D const& cell, MCParticle& particle) const
    {
        return getRandomVelocity(cell);
    }

    virtual Vector3D getNewScatterVelocity(ComputationalCell3D const& cell,
                                           MCParticle& particle,
                                           double directionRandom1,
                                           double directionRandom2) const
    {
        (void) particle;
        return getRandomVelocity(
            cell, directionRandom1, directionRandom2);
    }

    std::size_t findGroup(double energy) const
    {
        if (energy_groups_boundary.empty())
            return 0;
        auto it = std::upper_bound(energy_groups_boundary.begin(), energy_groups_boundary.end(), energy);
        if (it == energy_groups_boundary.begin())
            return 0;
        std::size_t idx = static_cast<std::size_t>(std::distance(energy_groups_boundary.begin(), it)) - 1;
        if (idx >= energy_groups_center.size())
            idx = energy_groups_center.size() - 1;
        return idx;
    }

    std::vector<double> energy_groups_center;
    std::vector<double> energy_groups_boundary;
    mutable std::mt19937_64 rng_;
};

#endif // OPACITY_CALCULATOR_HPP
