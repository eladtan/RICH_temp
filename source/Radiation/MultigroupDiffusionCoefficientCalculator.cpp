#include "MultigroupDiffusionCoefficientCalculator.hpp"
#include "misc/simple_io.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

double interpolateTable(double const T,
                        double const d,
                        std::vector<double> const& T_,
                        std::vector<double> const& rho_,
                        std::vector<std::vector<double>> const& data,
                        double const T_high_slope) {

    constexpr std::size_t slope_length = 7;

    if (T < T_[0]) {
        if (d < rho_[0]) {
            double const d_slope = (data[0][slope_length - 1] -data[0][0]) / (rho_[slope_length - 1] - rho_[0]);
            double const T_slope = (data[slope_length - 1][0] -data[0][0]) / (T_[slope_length - 1] - T_[0]);

            return std::exp(data[0][0] + d_slope * (d - rho_[0]) + T_slope * (T - T_[0]));
        } else {
            double const data_T0 = BiLinearInterpolation(T_, rho_, data, T_[0] * 1.00001, d);
            double const T_slope = (BiLinearInterpolation(T_, rho_, data, T_[slope_length - 1], d) - data_T0) / (T_[slope_length - 1] - T_[0]);

            return std::exp(BiLinearInterpolation(T_, rho_, data, T_[0] * 1.00001, d) + T_slope * (T - T_[0]));
        }
    } if (T > T_.back()) {
        if (d < rho_[0]) {
            double const d_slope = (data[T_.size() - 1][slope_length - 1] -data[T_.size() - 1][0]) / (rho_[slope_length - 1] - rho_[0]);

            return std::exp(data[T_.size() - 1][0] + d_slope * (d - rho_[0]) + T_high_slope * (T - T_.back()));
        } else {
            return std::exp(BiLinearInterpolation(T_, rho_, data, T_.back() * 0.99999, d) + T_high_slope * (T - T_.back()));
        }
    }

    if (d < rho_[0]) {
        double const data_d0 = BiLinearInterpolation(T_, rho_, data, T, rho_[0] * 0.9999);
        double const d_slope =(BiLinearInterpolation(T_, rho_, data, T, rho_[slope_length - 1]) - data_d0) / (rho_[slope_length - 1] - rho_[0]);

        return std::exp(BiLinearInterpolation(T_, rho_, data, T, rho_[0] * 0.9999) + d_slope * (d - rho_[0]));
    }

    return std::exp(BiLinearInterpolation(T_, rho_, data, T, d));
}

GraySTAopacity::GraySTAopacity(std::string const file_directory) :
    rho_(),
    T_(),
    rossland_(),
    planck_(),
    scatter_() {

    constexpr std::size_t Nmatrix = 128;

    std::vector<double> temp = read_vector(file_directory + "ross.txt");
    rossland_.resize(Nmatrix);
    for (std::size_t i = 0; i < Nmatrix; ++i) {
        rossland_[i].resize(Nmatrix);
        for (std::size_t j=0; j < Nmatrix; ++j) {
            rossland_[i][j] = temp[i * Nmatrix + j];
        }
    }

    temp = read_vector(file_directory + "planck.txt");
    planck_.resize(Nmatrix);
    for (std::size_t i=0; i < Nmatrix; ++i) {
        planck_[i].resize(Nmatrix);
        for (std::size_t j=0; j < Nmatrix; ++j) {
            planck_[i][j] = temp[i*Nmatrix + j];
        }
    }

    temp = read_vector(file_directory + "scatter.txt");
    scatter_.resize(Nmatrix);
    for (std::size_t i=0; i < Nmatrix; ++i) {
        scatter_[i].resize(Nmatrix);
        for (std::size_t j=0; j < Nmatrix; ++j) {
            scatter_[i][j] = temp[i*Nmatrix + j];
        }
    }

    T_ = read_vector(file_directory + "T.txt");
    rho_ = read_vector(file_directory + "rho.txt");
}

double GraySTAopacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const {
    double const T = std::log(cell.temperature);
    double const d = std::log(cell.density);

    return CG::speed_of_light / (3.0 * interpolateTable(T, d, T_, rho_, rossland_));
}

double GraySTAopacity::CalcAbsorptionOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

double GraySTAopacity::CalcAbsorptionOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const
{
    double const T = std::log(temperature);
    double const d = std::log(cell.density);

    return interpolateTable(T, d, T_, rho_, planck_, -3.5);
}

double GraySTAopacity::CalcScatteringOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
}

double GraySTAopacity::CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const
{
    double const T = std::log(temperature);
    double const d = std::log(cell.density);
    return interpolateTable(T, d, T_, rho_, scatter_);
}

AnalyticOpacity::AnalyticOpacity(std::function<double(ComputationalCell3D const& cell, double)> diffusion_coefficient_groups_function_,
                                 std::function<double(ComputationalCell3D const& cell, double)> sigma_absorption_groups_function_,
                                 std::function<double(ComputationalCell3D const& cell, double)> sigma_scattering_groups_function_,
                                 std::vector<double> const& energy_groups_center_,
                                 std::vector<double> const& energy_groups_boundary_,
                                 TemperatureOpacityFunction absorption_at_temperature,
                                 TemperatureOpacityFunction scattering_at_temperature) :
    diffusion_coefficient_groups_function(diffusion_coefficient_groups_function_),
    sigma_absorption_groups_function(sigma_absorption_groups_function_),
    sigma_scattering_groups_function(sigma_scattering_groups_function_),
    absorption_at_temperature_(std::move(absorption_at_temperature)),
    scattering_at_temperature_(std::move(scattering_at_temperature)) {
    energy_groups_center = energy_groups_center_;
    energy_groups_boundary = energy_groups_boundary_;
}

double AnalyticOpacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell,
                                                      double energy) const {
    return diffusion_coefficient_groups_function(cell, energy);
}

double AnalyticOpacity::CalcAbsorptionOpacity(ComputationalCell3D const& cell,
                                                       double energy) const {
    return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

// A legacy callback has no way to observe a different temperature without a
// cell copy. Require an explicit callback instead of silently using stale T.
double AnalyticOpacity::CalcAbsorptionOpacityAtTemperature(
    const ComputationalCell3D &cell, double energy, double temperature) const
{
    if(absorption_at_temperature_)
        return absorption_at_temperature_(cell, energy, temperature);
    if(temperature == cell.temperature)
        return sigma_absorption_groups_function(cell, energy);
    throw UniversalError("AnalyticOpacity requires a temperature-aware absorption callback");
}

double AnalyticOpacity::CalcScatteringOpacity(ComputationalCell3D const& cell,
                                                       double energy) const {
    return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
}

// A legacy callback has no way to observe a different temperature without a
// cell copy. Require an explicit callback instead of silently using stale T.
double AnalyticOpacity::CalcScatteringOpacityAtTemperature(
    const ComputationalCell3D &cell, double energy, double temperature) const
{
    if(scattering_at_temperature_)
        return scattering_at_temperature_(cell, energy, temperature);
    if(temperature == cell.temperature)
        return sigma_scattering_groups_function(cell, energy);
    throw UniversalError("AnalyticOpacity requires a temperature-aware scattering callback");
}

GrayPowerLawOpacity::GrayPowerLawOpacity(double const D0,
                                         double const alpha,
                                         double const beta,
                                         double const planck0,
                                         double const alpha_planck,
                                         double const beta_planck) :
    D0_(D0),
    alpha_(alpha),
    beta_(beta),
    planck0_(planck0),
    alpha_planck_(alpha_planck),
    beta_planck_(beta_planck) {
}

double GrayPowerLawOpacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const {
    return D0_ * std::pow(cell.density, alpha_) * std::pow(cell.temperature, beta_);
}

double GrayPowerLawOpacity::CalcAbsorptionOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

double GrayPowerLawOpacity::CalcAbsorptionOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const
{
    return planck0_ * std::pow(cell.density, alpha_planck_) * std::pow(temperature, beta_planck_);
}

double GrayPowerLawOpacity::CalcScatteringOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
}

double GrayPowerLawOpacity::CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double /*temperature*/) const
{
    return 0.0;
}


FreeFreeAbsorptionOpacityMultigroup::FreeFreeAbsorptionOpacityMultigroup(double const Z_,
                                                                         std::vector<double> const& energy_groups_center_,
                                                                         std::vector<double> const& energy_groups_boundary_,
                                                                         bool const include_plasma_cutoff,
                                                                         bool const use_free_free_cgs_formula) :
    Z(Z_),
    include_plasma_cutoff_(include_plasma_cutoff),
    use_free_free_cgs_formula_(use_free_free_cgs_formula) {
    energy_groups_center = energy_groups_center_;
    energy_groups_boundary = energy_groups_boundary_;
}

double FreeFreeAbsorptionOpacityMultigroup::CalcDiffusionCoefficient(ComputationalCell3D const& cell, double energy) const {
    double const total_opacity = CalcAbsorptionOpacity(cell, energy) + CalcScatteringOpacity(cell, energy);
    double constexpr max_diffusion_coefficient = 1e100;
    if (!std::isfinite(total_opacity) || total_opacity <= 0.0)
        return max_diffusion_coefficient;
    double const min_transport_opacity = CG::speed_of_light / (3.0 * max_diffusion_coefficient);
    if (total_opacity < min_transport_opacity)
        return max_diffusion_coefficient;
    return CG::speed_of_light / (3.0 * total_opacity);
}

double FreeFreeAbsorptionOpacityMultigroup::CalcAbsorptionOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

double FreeFreeAbsorptionOpacityMultigroup::CalcAbsorptionOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double temperature) const
{
    double const nu_g = energy/h;
    double const e = energy;
    double const kT = kB*temperature;

    double const m_p = 1.6726231e-24;
    double const n_i = cell.density/m_p;
    double const n_e = Z*n_i;

    double g_ff = std::max(1.0, std::log(std::exp(5.960) * std::pow(temperature, 1.5) / (nu_g * Z)));

    double plasma_cutoff_factor = 1.0;
    if (include_plasma_cutoff_) {
        double const nu_p = std::sqrt(4.0*pi*n_e*q_e*q_e/m_e)/(2.0*pi);
        if (nu_g <= nu_p) {
            return 0.0;
        }
        double const plasma_ratio = nu_p/nu_g;
        plasma_cutoff_factor = 1.0/std::sqrt(1.0 - plasma_ratio*plasma_ratio);
    }

    double const absorption_opacity =
        use_free_free_cgs_formula_
            ? 3.7e8*Z*Z*n_e*n_i/std::sqrt(temperature)*(1.-std::exp(-e/kT))*std::pow(nu_g, -3)
            : 3.7e8*Z*Z*Z*std::pow(cell.density*6.02214076e23, 2)/std::sqrt(temperature)*
                  (1.-std::exp(-e/kT))*std::pow(nu_g, -3);

    return g_ff * absorption_opacity * plasma_cutoff_factor;
}

double FreeFreeAbsorptionOpacityMultigroup::CalcScatteringOpacity(const ComputationalCell3D &cell, double energy) const
{
    return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
}

double FreeFreeAbsorptionOpacityMultigroup::CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double energy, double /*temperature*/) const
{
    return 0.0;
}

bool FreeFreeAbsorptionOpacityMultigroup::SupportsProductionPair16() const noexcept {
    return Z == 1.0 && !include_plasma_cutoff_ &&
        use_free_free_cgs_formula_;
}

bool FreeFreeAbsorptionOpacityMultigroup::CalcProductionDiffusionCoefficientPair16(
    ComputationalCell3D const& first,
    ComputationalCell3D const& second,
    std::array<double, 16> const& group_energies,
    std::array<double, 16>& first_coefficients,
    std::array<double, 16>& second_coefficients) const {
    if(!SupportsProductionPair16())
        return false;
    if(std::memcmp(&first.temperature, &second.temperature,
                   sizeof(double)) != 0)
        return false;

    double const m_p = 1.6726231e-24;
    double const temperature = first.temperature;
    double const kT = kB*temperature;
    double const first_n_i = first.density/m_p;
    double const first_n_e = Z*first_n_i;
    double const second_n_i = second.density/m_p;
    double const second_n_e = Z*second_n_i;
    double const temperature_power = std::pow(temperature, 1.5);
    double const sqrt_temperature = std::sqrt(temperature);
    double constexpr max_diffusion_coefficient = 1e100;
    double const min_transport_opacity =
        CG::speed_of_light / (3.0 * max_diffusion_coefficient);

    for(std::size_t group = 0; group < 16; ++group) {
        double const energy = group_energies[group];
        double const nu_g = energy/h;
        double const e = energy;
        double g_ff = std::max(
            1.0,
            std::log(std::exp(5.960) * temperature_power / (nu_g * Z)));
        double plasma_cutoff_factor = 1.0;
        double const stimulated_factor = 1.-std::exp(-e/kT);
        double const nu_inverse_cube = std::pow(nu_g, -3);

        double const first_absorption_opacity =
            3.7e8*Z*Z*first_n_e*first_n_i/sqrt_temperature*
            stimulated_factor*nu_inverse_cube;
        double const first_absorption_result =
            g_ff * first_absorption_opacity * plasma_cutoff_factor;
        double const first_total_opacity = first_absorption_result + 0.0;
        if (!std::isfinite(first_total_opacity) ||
            first_total_opacity <= 0.0 ||
            first_total_opacity < min_transport_opacity)
            first_coefficients[group] = max_diffusion_coefficient;
        else
            first_coefficients[group] =
                CG::speed_of_light / (3.0 * first_total_opacity);

        double const second_absorption_opacity =
            3.7e8*Z*Z*second_n_e*second_n_i/sqrt_temperature*
            stimulated_factor*nu_inverse_cube;
        double const second_absorption_result =
            g_ff * second_absorption_opacity * plasma_cutoff_factor;
        double const second_total_opacity = second_absorption_result + 0.0;
        if (!std::isfinite(second_total_opacity) ||
            second_total_opacity <= 0.0 ||
            second_total_opacity < min_transport_opacity)
            second_coefficients[group] = max_diffusion_coefficient;
        else
            second_coefficients[group] =
                CG::speed_of_light / (3.0 * second_total_opacity);
    }
    return true;
}

ZeroAbsorptionZeroDiffusionMultigroup::ZeroAbsorptionZeroDiffusionMultigroup(
    std::vector<double> const& energy_groups_center_,
    std::vector<double> const& energy_groups_boundary_
) {
    energy_groups_center = energy_groups_center_;
    energy_groups_boundary = energy_groups_boundary_;
}
