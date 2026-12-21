#ifndef TABULATED_LINE_FORCE_OPACITY_HPP
#define TABULATED_LINE_FORCE_OPACITY_HPP

#include <cstddef>
#include <string>
#include <vector>

#include "OpacityCalculator.hpp"

/**
 * @brief Multigroup tabulated opacity calculator with UV bound-bound line-force multipliers.
 *
 * Loads N_g-group (e.g. 10-group) ASCII opacity tables produced for RSG fallback simulations:
 *   - frequency_edges.txt  (N_g + 1 photon energy edges in eV)
 *   - mid_frequencies.txt  (N_g group representative energies in eV)
 *   - rho.txt              (N_rho mass densities in g/cm^3)
 *   - T.txt                (N_T temperatures in eV)
 *   - sigma_rossland_{1..Ng}.txt             (N_rho x N_T mass opacities in cm^2/g)
 *   - sigma_absorption_planck_{1..Ng}.txt    (N_rho x N_T mass opacities in cm^2/g)
 *   - sigma_absorption_rossland_{1..Ng}.txt  (N_rho x N_T mass opacities in cm^2/g)
 *   - sigma_scattering_planck_{1..Ng}.txt    (N_rho x N_T mass opacities in cm^2/g)
 * plus an optional UV line-force multiplier bracket under:
 *   - uv_line_force/<bracket>/M_F_{1..Ng}.txt (N_rho x N_T dimensionless M_{F,g} >= 0)
 *
 * All OpacityCalculator overrides are thread-safe const, perform bilinear interpolation in
 * (log10 rho, log10 T) with boundary clamping (log10-space for mass opacities kappa, linear
 * for dimensionless M_{F,g}), and return strictly positive finite CGS linear opacities
 * sigma = rho * kappa (cm^-1) and diffusion coefficients D = c / (3 * sigma_R) (cm^2/s).
 * CalcFluxForceMultiplier affects only MultigroupDiffusion::PostCG momentum deposition and
 * never alters BuildMatrix transport diffusion coefficients D_g.
 */
class TabulatedLineForceOpacity : public OpacityCalculator
{
public:
    static constexpr double kEvToErg = 1.602176634e-12;
    static constexpr double kBoltzmannCgs = 1.380649e-16;
    static constexpr double kEvToKelvin = kEvToErg / kBoltzmannCgs;

    explicit TabulatedLineForceOpacity(std::string const& table_directory,
                                       std::string const& uv_line_force_bracket = "");

    ~TabulatedLineForceOpacity() override = default;

    // Grey / Planck-weighted overrides (CGS cm^-1 and cm^2/s)
    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override;
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell,
                                          double temperature) const override;

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override;
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double temperature) const override;

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override;

    // Multigroup overrides (energy in erg; returns CGS cm^-1 or cm^2/s)
    double CalcDiffusionCoefficient(ComputationalCell3D const& cell,
                                    double energy) const override;

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell,
                                 double energy) const override;
    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double energy,
                                              double temperature) const override;

    double CalcScatteringOpacity(ComputationalCell3D const& cell,
                                 double energy) const override;
    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double energy,
                                              double temperature) const override;

    // Dimensionless UV bound-bound line-force multiplier M_{F,g} = sigma_{F,g}^{cont+line} / sigma_{R,g}^{trans}.
    // Returns 1.0 when no UV bracket is loaded or bracket == "baseline_continuum".
    double CalcFluxForceMultiplier(ComputationalCell3D const& cell,
                                   double energy) const override;

    // sigma_rossland already contains electron scattering (Thomson/Klein-Nishina).
    bool ComptonIncludedInTransport() const override { return true; }

    // Direct read-only accessors for Rosseland absorption, mass opacities (cm^2/g), and M_{F,g}
    double CalcRosselandAbsorptionOpacity(ComputationalCell3D const& cell,
                                          double energy) const;
    double CalcRosselandAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                                       double energy,
                                                       double temperature) const;

    double CalcRosselandMassOpacity(double rho_cgs,
                                    double temperature_K,
                                    std::size_t group) const;
    double CalcAbsorptionPlanckMassOpacity(double rho_cgs,
                                           double temperature_K,
                                           std::size_t group) const;
    double CalcAbsorptionRosselandMassOpacity(double rho_cgs,
                                              double temperature_K,
                                              std::size_t group) const;
    double CalcScatteringMassOpacity(double rho_cgs,
                                     double temperature_K,
                                     std::size_t group) const;
    double CalcFluxForceMultiplierByGroup(double rho_cgs,
                                          double temperature_K,
                                          std::size_t group) const;

    std::size_t numGroups() const noexcept { return n_groups_; }
    std::size_t numRho() const noexcept { return n_rho_; }
    std::size_t numTemperature() const noexcept { return n_T_; }
    std::string const& tableDirectory() const noexcept { return table_directory_; }
    std::string const& uvLineForceBracket() const noexcept { return uv_bracket_; }
    bool hasUvLineForceTable() const noexcept { return has_uv_multiplier_; }

    std::vector<double> const& rhoGrid() const noexcept { return rho_grid_; }
    std::vector<double> const& temperatureGridEv() const noexcept { return T_grid_ev_; }
    std::vector<double> const& temperatureGridK() const noexcept { return T_grid_K_; }

private:
    struct BilinearStencil
    {
        std::size_t i0 = 0;
        std::size_t i1 = 0;
        std::size_t j0 = 0;
        std::size_t j1 = 0;
        double w_rho = 0.0;
        double w_T = 0.0;
    };

    BilinearStencil locateStencil(double rho_cgs, double temperature_K) const noexcept;
    double evalLog10Bilinear(std::vector<double> const& flat_log10_table,
                             std::size_t group,
                             BilinearStencil const& s) const noexcept;
    double evalLinearBilinear(std::vector<double> const& flat_table,
                              std::size_t group,
                              BilinearStencil const& s) const noexcept;
    double sanitizeDensity(double rho_cgs) const noexcept;
    double sanitizeTemperature(double temperature_K) const noexcept;
    std::size_t clampGroup(std::size_t group) const noexcept;

    std::string table_directory_;
    std::string uv_bracket_;
    bool has_uv_multiplier_ = false;
    std::size_t n_groups_ = 0;
    std::size_t n_rho_ = 0;
    std::size_t n_T_ = 0;

    std::vector<double> rho_grid_;
    std::vector<double> T_grid_ev_;
    std::vector<double> T_grid_K_;
    std::vector<double> log10_rho_;
    std::vector<double> log10_T_K_;

    // Row-major contiguous storage: index = group * (n_rho_ * n_T_) + i_rho * n_T_ + j_T
    std::vector<double> log10_kappa_rossland_;
    std::vector<double> log10_kappa_abs_planck_;
    std::vector<double> log10_kappa_abs_rossland_;
    std::vector<double> log10_kappa_scat_planck_;
    std::vector<double> line_force_mult_;
};

#endif // TABULATED_LINE_FORCE_OPACITY_HPP
