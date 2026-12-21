#include "TabulatedLineForceOpacity.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

#include "CMMC/src/planck_integral/planck_integral.hpp"
#include "conj_grad_solve.hpp"
#include "misc/universal_error.hpp"

namespace
{

constexpr double kSigmaFloorCgs = 1.0e-200;

std::string joinPath(std::string const& base, std::string const& leaf)
{
    if (base.empty())
        return leaf;
    if (base.back() == '/')
        return base + leaf;
    return base + "/" + leaf;
}

std::vector<double> readAsciiDoubles(std::string const& path)
{
    std::ifstream in(path);
    if (!in.is_open()) {
        throw UniversalError("TabulatedLineForceOpacity: failed to open file: " + path);
    }
    std::vector<double> values;
    double v = 0.0;
    while (in >> v) {
        if (!std::isfinite(v)) {
            throw UniversalError("TabulatedLineForceOpacity: non-finite entry in file: " + path);
        }
        values.push_back(v);
    }
    if (!in.eof()) {
        throw UniversalError("TabulatedLineForceOpacity: malformed numeric token in file: " + path);
    }
    if (values.empty()) {
        throw UniversalError("TabulatedLineForceOpacity: empty file: " + path);
    }
    return values;
}

void validateStrictlyIncreasingPositive(std::vector<double> const& axis,
                                        std::size_t const min_size,
                                        char const* const name,
                                        std::string const& path)
{
    if (axis.size() < min_size) {
        std::ostringstream msg;
        msg << "TabulatedLineForceOpacity: " << name << " in " << path
            << " has size " << axis.size() << ", expected >= " << min_size;
        throw UniversalError(msg.str());
    }
    for (std::size_t i = 0; i < axis.size(); ++i) {
        if (!std::isfinite(axis[i]) || !(axis[i] > 0.0)) {
            std::ostringstream msg;
            msg << "TabulatedLineForceOpacity: non-positive entry in " << name
                << " at index " << i << " (" << path << ")";
            throw UniversalError(msg.str());
        }
        if (i > 0 && !(axis[i] > axis[i - 1])) {
            std::ostringstream msg;
            msg << "TabulatedLineForceOpacity: axis " << name
                << " is not strictly increasing at index " << i << " (" << path << ")";
            throw UniversalError(msg.str());
        }
    }
}

void locateAxisBracket(double const x,
                       std::vector<double> const& axis,
                       std::size_t& idx0,
                       std::size_t& idx1,
                       double& weight) noexcept
{
    std::size_t const n = axis.size();
    if (n <= 1 || x <= axis.front()) {
        idx0 = 0;
        idx1 = 0;
        weight = 0.0;
        return;
    }
    if (x >= axis.back()) {
        idx0 = n - 1;
        idx1 = n - 1;
        weight = 0.0;
        return;
    }
    auto const it = std::upper_bound(axis.begin(), axis.end(), x);
    std::size_t const hi = static_cast<std::size_t>(it - axis.begin());
    if (hi == 0) {
        idx0 = 0;
        idx1 = 0;
        weight = 0.0;
        return;
    }
    if (hi >= n) {
        idx0 = n - 1;
        idx1 = n - 1;
        weight = 0.0;
        return;
    }
    idx0 = hi - 1;
    idx1 = hi;
    double const denom = axis[idx1] - axis[idx0];
    if (denom > 0.0) {
        weight = std::clamp((x - axis[idx0]) / denom, 0.0, 1.0);
    } else {
        weight = 0.0;
    }
}

} // namespace

TabulatedLineForceOpacity::TabulatedLineForceOpacity(
    std::string const& table_directory,
    std::string const& uv_line_force_bracket)
    : table_directory_(table_directory),
      uv_bracket_(uv_line_force_bracket)
{
    std::string const edges_path = joinPath(table_directory_, "frequency_edges.txt");
    std::string const mids_path = joinPath(table_directory_, "mid_frequencies.txt");
    std::string const rho_path = joinPath(table_directory_, "rho.txt");
    std::string const T_path = joinPath(table_directory_, "T.txt");

    std::vector<double> const edges_ev = readAsciiDoubles(edges_path);
    std::vector<double> const mids_ev = readAsciiDoubles(mids_path);
    validateStrictlyIncreasingPositive(edges_ev, 2, "frequency_edges", edges_path);
    validateStrictlyIncreasingPositive(mids_ev, 1, "mid_frequencies", mids_path);

    n_groups_ = edges_ev.size() - 1;
    if (mids_ev.size() != n_groups_) {
        std::ostringstream msg;
        msg << "TabulatedLineForceOpacity: mid_frequencies size (" << mids_ev.size()
            << ") does not match frequency_edges group count (" << n_groups_ << ")";
        throw UniversalError(msg.str());
    }

    energy_groups_boundary.resize(n_groups_ + 1);
    energy_groups_center.resize(n_groups_);
    for (std::size_t g = 0; g <= n_groups_; ++g)
        energy_groups_boundary[g] = edges_ev[g] * kEvToErg;
    for (std::size_t g = 0; g < n_groups_; ++g) {
        energy_groups_center[g] = mids_ev[g] * kEvToErg;
        if (!(energy_groups_boundary[g] < energy_groups_center[g] &&
              energy_groups_center[g] < energy_groups_boundary[g + 1])) {
            std::ostringstream msg;
            msg << "TabulatedLineForceOpacity: mid_frequency for group " << (g + 1)
                << " lies outside its frequency_edges bracket";
            throw UniversalError(msg.str());
        }
    }

    rho_grid_ = readAsciiDoubles(rho_path);
    T_grid_ev_ = readAsciiDoubles(T_path);
    validateStrictlyIncreasingPositive(rho_grid_, 2, "rho", rho_path);
    validateStrictlyIncreasingPositive(T_grid_ev_, 2, "T", T_path);

    n_rho_ = rho_grid_.size();
    n_T_ = T_grid_ev_.size();
    T_grid_K_.resize(n_T_);
    log10_rho_.resize(n_rho_);
    log10_T_K_.resize(n_T_);
    for (std::size_t i = 0; i < n_rho_; ++i)
        log10_rho_[i] = std::log10(rho_grid_[i]);
    for (std::size_t j = 0; j < n_T_; ++j) {
        T_grid_K_[j] = T_grid_ev_[j] * kEvToKelvin;
        log10_T_K_[j] = std::log10(T_grid_K_[j]);
    }

    std::size_t const table_plane = n_rho_ * n_T_;
    std::size_t const total_entries = n_groups_ * table_plane;
    log10_kappa_rossland_.resize(total_entries);
    log10_kappa_abs_planck_.resize(total_entries);
    log10_kappa_abs_rossland_.resize(total_entries);
    log10_kappa_scat_planck_.resize(total_entries);

    auto loadPositiveLog10Group = [&](std::string const& prefix,
                                      std::size_t const g,
                                      std::vector<double>& dest) {
        std::string const path = joinPath(table_directory_, prefix + "_" + std::to_string(g + 1) + ".txt");
        std::vector<double> const raw = readAsciiDoubles(path);
        if (raw.size() != table_plane) {
            std::ostringstream msg;
            msg << "TabulatedLineForceOpacity: file " << path << " has " << raw.size()
                << " entries, expected " << table_plane << " (" << n_rho_ << " x " << n_T_ << ")";
            throw UniversalError(msg.str());
        }
        std::size_t const offset = g * table_plane;
        for (std::size_t idx = 0; idx < table_plane; ++idx) {
            if (!std::isfinite(raw[idx]) || !(raw[idx] > 0.0)) {
                std::ostringstream msg;
                msg << "TabulatedLineForceOpacity: non-positive opacity in " << path
                    << " at flat index " << idx;
                throw UniversalError(msg.str());
            }
            dest[offset + idx] = std::log10(raw[idx]);
        }
    };

    for (std::size_t g = 0; g < n_groups_; ++g) {
        loadPositiveLog10Group("sigma_rossland", g, log10_kappa_rossland_);
        loadPositiveLog10Group("sigma_absorption_planck", g, log10_kappa_abs_planck_);
        loadPositiveLog10Group("sigma_absorption_rossland", g, log10_kappa_abs_rossland_);
        loadPositiveLog10Group("sigma_scattering_planck", g, log10_kappa_scat_planck_);
    }

    if (!uv_bracket_.empty()) {
        line_force_mult_.resize(total_entries, 1.0);
        std::string const uv_dir = joinPath(joinPath(table_directory_, "uv_line_force"), uv_bracket_);
        for (std::size_t g = 0; g < n_groups_; ++g) {
            std::string const path = joinPath(uv_dir, "M_F_" + std::to_string(g + 1) + ".txt");
            std::vector<double> const raw = readAsciiDoubles(path);
            if (raw.size() != table_plane) {
                std::ostringstream msg;
                msg << "TabulatedLineForceOpacity: UV multiplier file " << path << " has "
                    << raw.size() << " entries, expected " << table_plane;
                throw UniversalError(msg.str());
            }
            std::size_t const offset = g * table_plane;
            for (std::size_t idx = 0; idx < table_plane; ++idx) {
                if (!std::isfinite(raw[idx]) || raw[idx] < 0.0) {
                    std::ostringstream msg;
                    msg << "TabulatedLineForceOpacity: invalid negative/non-finite UV multiplier in "
                        << path << " at flat index " << idx;
                    throw UniversalError(msg.str());
                }
                line_force_mult_[offset + idx] = raw[idx];
            }
        }
        has_uv_multiplier_ = true;
    }
}

double TabulatedLineForceOpacity::sanitizeDensity(double const rho_cgs) const noexcept
{
    if (!std::isfinite(rho_cgs) || !(rho_cgs > 0.0))
        return rho_grid_.front();
    return rho_cgs;
}

double TabulatedLineForceOpacity::sanitizeTemperature(double const temperature_K) const noexcept
{
    if (!std::isfinite(temperature_K) || !(temperature_K > 0.0))
        return T_grid_K_.front();
    return temperature_K;
}

std::size_t TabulatedLineForceOpacity::clampGroup(std::size_t const group) const noexcept
{
    if (n_groups_ == 0)
        return 0;
    return (group < n_groups_) ? group : (n_groups_ - 1);
}

TabulatedLineForceOpacity::BilinearStencil
TabulatedLineForceOpacity::locateStencil(double const rho_cgs,
                                         double const temperature_K) const noexcept
{
    BilinearStencil s;
    double const rho_safe = sanitizeDensity(rho_cgs);
    double const T_safe = sanitizeTemperature(temperature_K);
    double const lr = std::clamp(std::log10(rho_safe), log10_rho_.front(), log10_rho_.back());
    double const lT = std::clamp(std::log10(T_safe), log10_T_K_.front(), log10_T_K_.back());

    locateAxisBracket(lr, log10_rho_, s.i0, s.i1, s.w_rho);
    locateAxisBracket(lT, log10_T_K_, s.j0, s.j1, s.w_T);
    return s;
}

double TabulatedLineForceOpacity::evalLinearBilinear(std::vector<double> const& flat_table,
                                                     std::size_t const group,
                                                     BilinearStencil const& s) const noexcept
{
    std::size_t const g = clampGroup(group);
    std::size_t const base = g * (n_rho_ * n_T_);
    double const v00 = flat_table[base + s.i0 * n_T_ + s.j0];
    double const v01 = flat_table[base + s.i0 * n_T_ + s.j1];
    double const v10 = flat_table[base + s.i1 * n_T_ + s.j0];
    double const v11 = flat_table[base + s.i1 * n_T_ + s.j1];

    double const r0 = (1.0 - s.w_T) * v00 + s.w_T * v01;
    double const r1 = (1.0 - s.w_T) * v10 + s.w_T * v11;
    return (1.0 - s.w_rho) * r0 + s.w_rho * r1;
}

double TabulatedLineForceOpacity::evalLog10Bilinear(std::vector<double> const& flat_log10_table,
                                                    std::size_t const group,
                                                    BilinearStencil const& s) const noexcept
{
    double const log10_val = evalLinearBilinear(flat_log10_table, group, s);
    return std::pow(10.0, log10_val);
}

double TabulatedLineForceOpacity::CalcRosselandMassOpacity(double const rho_cgs,
                                                           double const temperature_K,
                                                           std::size_t const group) const
{
    BilinearStencil const s = locateStencil(rho_cgs, temperature_K);
    return evalLog10Bilinear(log10_kappa_rossland_, group, s);
}

double TabulatedLineForceOpacity::CalcAbsorptionPlanckMassOpacity(double const rho_cgs,
                                                                  double const temperature_K,
                                                                  std::size_t const group) const
{
    BilinearStencil const s = locateStencil(rho_cgs, temperature_K);
    return evalLog10Bilinear(log10_kappa_abs_planck_, group, s);
}

double TabulatedLineForceOpacity::CalcAbsorptionRosselandMassOpacity(double const rho_cgs,
                                                                     double const temperature_K,
                                                                     std::size_t const group) const
{
    BilinearStencil const s = locateStencil(rho_cgs, temperature_K);
    return evalLog10Bilinear(log10_kappa_abs_rossland_, group, s);
}

double TabulatedLineForceOpacity::CalcScatteringMassOpacity(double const rho_cgs,
                                                            double const temperature_K,
                                                            std::size_t const group) const
{
    BilinearStencil const s = locateStencil(rho_cgs, temperature_K);
    return evalLog10Bilinear(log10_kappa_scat_planck_, group, s);
}

double TabulatedLineForceOpacity::CalcFluxForceMultiplierByGroup(double const rho_cgs,
                                                                 double const temperature_K,
                                                                 std::size_t const group) const
{
    if (!has_uv_multiplier_ || uv_bracket_ == "baseline_continuum")
        return 1.0;
    BilinearStencil const s = locateStencil(rho_cgs, temperature_K);
    double const mult = evalLinearBilinear(line_force_mult_, group, s);
    return (std::isfinite(mult) && mult >= 0.0) ? mult : 1.0;
}

double TabulatedLineForceOpacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell,
                                                           double const energy) const
{
    std::size_t const group = findGroup(energy);
    double const rho_safe = sanitizeDensity(cell.density);
    double const kappa_R = CalcRosselandMassOpacity(rho_safe, cell.temperature, group);
    double const sigma_R = std::max(rho_safe * kappa_R, kSigmaFloorCgs);
    return CG::speed_of_light / (3.0 * sigma_R);
}

double TabulatedLineForceOpacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell) const
{
    double const rho_safe = sanitizeDensity(cell.density);
    double const T_safe = sanitizeTemperature(cell.temperature);
    double const kT = CG::boltzmann_constant * T_safe;
    BilinearStencil const s = locateStencil(rho_safe, T_safe);

    double weighted_inv_sigma = 0.0;
    double total_weight = 0.0;
    for (std::size_t g = 0; g < n_groups_; ++g) {
        double const a = energy_groups_boundary[g] / kT;
        double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
        if (!(b > a) || a > 500.0)
            continue;
        double const w = planck_integral::planck_integral(a, b);
        if (!(w > 0.0) || !std::isfinite(w))
            continue;
        double const kappa_R = evalLog10Bilinear(log10_kappa_rossland_, g, s);
        double const sigma_R = std::max(rho_safe * kappa_R, kSigmaFloorCgs);
        weighted_inv_sigma += w / sigma_R;
        total_weight += w;
    }
    if (total_weight > 0.0 && weighted_inv_sigma > 0.0) {
        double const sigma_R_mean = total_weight / weighted_inv_sigma;
        return CG::speed_of_light / (3.0 * std::max(sigma_R_mean, kSigmaFloorCgs));
    }
    std::size_t const fallback_g = (energy_groups_boundary[0] / kT > 500.0) ? 0 : (n_groups_ - 1);
    double const kappa_R = evalLog10Bilinear(log10_kappa_rossland_, fallback_g, s);
    return CG::speed_of_light / (3.0 * std::max(rho_safe * kappa_R, kSigmaFloorCgs));
}

double TabulatedLineForceOpacity::CalcAbsorptionOpacity(ComputationalCell3D const& cell,
                                                        double const energy) const
{
    return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

double TabulatedLineForceOpacity::CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                                                     double const energy,
                                                                     double const temperature) const
{
    std::size_t const group = findGroup(energy);
    double const rho_safe = sanitizeDensity(cell.density);
    double const kappa_a = CalcAbsorptionPlanckMassOpacity(rho_safe, temperature, group);
    return std::max(rho_safe * kappa_a, kSigmaFloorCgs);
}

double TabulatedLineForceOpacity::CalcRosselandAbsorptionOpacity(ComputationalCell3D const& cell,
                                                                 double const energy) const
{
    return CalcRosselandAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
}

double TabulatedLineForceOpacity::CalcRosselandAbsorptionOpacityAtTemperature(
    ComputationalCell3D const& cell,
    double const energy,
    double const temperature) const
{
    std::size_t const group = findGroup(energy);
    double const rho_safe = sanitizeDensity(cell.density);
    double const kappa_ar = CalcAbsorptionRosselandMassOpacity(rho_safe, temperature, group);
    return std::max(rho_safe * kappa_ar, kSigmaFloorCgs);
}

double TabulatedLineForceOpacity::CalcScatteringOpacity(ComputationalCell3D const& cell,
                                                        double const energy) const
{
    return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
}

double TabulatedLineForceOpacity::CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                                                     double const energy,
                                                                     double const temperature) const
{
    std::size_t const group = findGroup(energy);
    double const rho_safe = sanitizeDensity(cell.density);
    double const kappa_s = CalcScatteringMassOpacity(rho_safe, temperature, group);
    return std::max(rho_safe * kappa_s, kSigmaFloorCgs);
}

double TabulatedLineForceOpacity::CalcScatteringOpacity(ComputationalCell3D const& cell) const
{
    return CalcScatteringOpacityAtTemperature(cell, cell.temperature);
}

double TabulatedLineForceOpacity::CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                                                     double const temperature) const
{
    double const rho_safe = sanitizeDensity(cell.density);
    double const T_safe = sanitizeTemperature(temperature);
    double const kT = CG::boltzmann_constant * T_safe;
    BilinearStencil const s = locateStencil(rho_safe, T_safe);

    double weighted_sum = 0.0;
    double total_weight = 0.0;
    for (std::size_t g = 0; g < n_groups_; ++g) {
        double const a = energy_groups_boundary[g] / kT;
        double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
        if (!(b > a) || a > 500.0)
            continue;
        double const w = planck_integral::planck_integral(a, b);
        if (!(w > 0.0) || !std::isfinite(w))
            continue;
        double const kappa_s = evalLog10Bilinear(log10_kappa_scat_planck_, g, s);
        weighted_sum += w * std::max(rho_safe * kappa_s, kSigmaFloorCgs);
        total_weight += w;
    }
    if (total_weight > 0.0)
        return std::max(weighted_sum / total_weight, kSigmaFloorCgs);
    std::size_t const fallback_g = (energy_groups_boundary[0] / kT > 500.0) ? 0 : (n_groups_ - 1);
    double const kappa_s = evalLog10Bilinear(log10_kappa_scat_planck_, fallback_g, s);
    return std::max(rho_safe * kappa_s, kSigmaFloorCgs);
}

double TabulatedLineForceOpacity::CalcPlanckOpacity(ComputationalCell3D const& cell) const
{
    return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
}

double TabulatedLineForceOpacity::CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell,
                                                                 double const temperature) const
{
    double const rho_safe = sanitizeDensity(cell.density);
    double const T_safe = sanitizeTemperature(temperature);
    double const kT = CG::boltzmann_constant * T_safe;
    BilinearStencil const s = locateStencil(rho_safe, T_safe);

    double weighted_sum = 0.0;
    double total_weight = 0.0;
    for (std::size_t g = 0; g < n_groups_; ++g) {
        double const a = energy_groups_boundary[g] / kT;
        double const b = std::min(energy_groups_boundary[g + 1] / kT, 500.0);
        if (!(b > a) || a > 500.0)
            continue;
        double const w = planck_integral::planck_integral(a, b);
        if (!(w > 0.0) || !std::isfinite(w))
            continue;
        double const kappa_a = evalLog10Bilinear(log10_kappa_abs_planck_, g, s);
        weighted_sum += w * std::max(rho_safe * kappa_a, kSigmaFloorCgs);
        total_weight += w;
    }
    if (total_weight > 0.0)
        return std::max(weighted_sum / total_weight, kSigmaFloorCgs);
    std::size_t const fallback_g = (energy_groups_boundary[0] / kT > 500.0) ? 0 : (n_groups_ - 1);
    double const kappa_a = evalLog10Bilinear(log10_kappa_abs_planck_, fallback_g, s);
    return std::max(rho_safe * kappa_a, kSigmaFloorCgs);
}

double TabulatedLineForceOpacity::CalcFluxForceMultiplier(ComputationalCell3D const& cell,
                                                          double const energy) const
{
    std::size_t const group = findGroup(energy);
    return CalcFluxForceMultiplierByGroup(cell.density, cell.temperature, group);
}
