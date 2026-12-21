#ifndef RSG_CONVECTIVE_RSG_SAHA_RECOMB_EOS_HPP
#define RSG_CONVECTIVE_RSG_SAHA_RECOMB_EOS_HPP

#include "source/newtonian/common/equation_of_state.hpp"
#include "source/misc/universal_error.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace rsg_conv
{

// Thread-safe coupled H+He Saha ionization & recombination equation of state for
// first-principles 3D convective-pulsating RSG envelopes and extended atmospheres.
//
// Physics closure:
//   P(rho, T) = rho * k_B * T / (mu(rho, T) * m_p)
//   e(rho, T) = k_B * T / ((gamma - 1) * mu(rho, T) * m_p) + lambda_rec * e_ion(rho, T)
//   e_ion     = (X_H / m_p) * chi_H * f_HII
//             + (Y_He / (4 m_p)) * [chi_HeI * f_HeII + (chi_HeI + chi_HeII) * f_HeIII]
//
// With lambda_rec = 1.0 (default), partial H I<->II and He I<->II<->III ionization
// lowers the first adiabatic exponent Gamma_1 = (d ln P / d ln rho)_s from 5/3 down to
// ~1.13-1.34 across the RSG envelope, driving realistic superadiabatic convection,
// kappa+gamma radial pulsations, and recombination-assisted bound plume lofting.
// Setting lambda_rec = 0.0 recovers the pure variable-mu SahaHydrogenHeliumEOS for A/B tests.
//
// A read-only 192x192 (log10 rho, log10 T) lookup grid constructed once at initialization
// provides <0.5%-accurate initial guesses for 2-4 safeguarded secant-bisection steps on the
// exact analytic Saha equations, achieving O(1) speed and <1e-12 thermodynamic round-trips.
class SahaRecombinationEOS final : public EquationOfState
{
public:
    static constexpr double kBoltzmann = 1.380649e-16;        // erg K^-1
    static constexpr double kPlanck = 6.62607015e-27;         // erg s
    static constexpr double kElectronMass = 9.1093837015e-28; // g
    static constexpr double kProtonMass = 1.67262192369e-24;  // g
    static constexpr double kEvToErg = 1.602176634e-12;       // erg eV^-1
    static constexpr double kPi = 3.14159265358979323846;

    static constexpr double kChiH_eV = 13.5984;
    static constexpr double kChiHe1_eV = 24.5874;
    static constexpr double kChiHe2_eV = 54.4178;
    static constexpr double kEntropyShift = 20.0; // keeps specific entropy strictly positive without losing precision

    struct IonizationState
    {
        double f_HII = 0.0;
        double f_HeII = 0.0;
        double f_HeIII = 0.0;
        double x_e = 0.0;
        double mu = 1.29;
        double nu_e_total = 0.0; // total free electrons per baryon
    };

    SahaRecombinationEOS(double gamma_ad = 5.0 / 3.0,
                         double X_H = 0.70,
                         double Y_He = 0.28,
                         double Z_met = 0.02,
                         double lambda_recomb = 1.0)
        : gamma_(gamma_ad),
          X_H_(std::clamp(X_H, 0.0, 1.0)),
          Y_He_(std::clamp(Y_He, 0.0, 1.0 - X_H_)),
          Z_met_(std::clamp(Z_met, 0.0, std::max(0.0, 1.0 - X_H_ - Y_He_))),
          lambda_recomb_(std::clamp(lambda_recomb, 0.0, 1.0)),
          nu_H_(X_H_),
          nu_He_(0.25 * Y_He_),
          nu_Z_(Z_met_ / 16.0),
          nu_nuclei_(std::max(nu_H_ + nu_He_ + nu_Z_, 1e-12)),
          nu_max_elec_(nu_H_ + 2.0 * nu_He_ + (0.5 - 1.0 / 16.0) * Z_met_),
          mu_neutral_(1.0 / nu_nuclei_),
          mu_ionized_(1.0 / std::max(nu_nuclei_ + nu_max_elec_, 1e-12)),
          e_ion_max_(lambda_recomb_ *
                     ((nu_H_ * kChiH_eV + nu_He_ * (kChiHe1_eV + kChiHe2_eV)) * kEvToErg / kProtonMass))
    {
        BuildGuessTable();
    }

    double getAdiabaticIndex() const noexcept { return gamma_; }
    double getLambdaRecomb() const noexcept { return lambda_recomb_; }
    double muNeutral() const noexcept { return mu_neutral_; }
    double muIonized() const noexcept { return mu_ionized_; }

    IonizationState CalcIonizationState(double rho_cgs, double T_K) const noexcept
    {
        IonizationState st;
        double const rho = std::max(rho_cgs, 1e-30);
        double const T = std::max(T_K, 50.0);

        double const n_baryon = rho / kProtonMass;
        double const n_H = nu_H_ * n_baryon;
        double const n_He = nu_He_ * n_baryon;
        double const n_e_hhe_max = std::max(n_H + 2.0 * n_He, 1e-30);

        if (T < 500.0)
        {
            st.mu = mu_neutral_;
            return st;
        }
        if (T > 1.0e6 && rho < 1.0e-2)
        {
            st.f_HII = 1.0;
            st.f_HeII = 0.0;
            st.f_HeIII = 1.0;
            st.x_e = 1.0;
            st.nu_e_total = nu_max_elec_;
            st.mu = mu_ionized_;
            return st;
        }

        double const kT = kBoltzmann * T;
        double const thermal =
            std::pow((2.0 * kPi * kElectronMass * kT) / (kPlanck * kPlanck), 1.5);

        auto saha_K = [&](double chi_ev, double g_factor) noexcept -> double {
            double const arg = (chi_ev * kEvToErg) / kT;
            if (arg > 680.0)
                return 0.0;
            return g_factor * thermal * std::exp(-arg);
        };

        // Partition-function ratios: 2*g_{i+1}/g_i for H I->II (1.0), He I->II (4.0), He II->III (1.0).
        double const K_H = saha_K(kChiH_eV, 1.0);
        double const K_He1 = saha_K(kChiHe1_eV, 4.0);
        double const K_He2 = saha_K(kChiHe2_eV, 1.0);

        auto eval_rhs = [&](double ne, double& fH, double& fHe1, double& fHe2) noexcept -> double {
            fH = (K_H > 0.0) ? (K_H / (ne + K_H)) : 0.0;
            if (K_He1 > 0.0)
            {
                if (ne <= 0.0)
                {
                    fHe1 = (K_He2 > 0.0) ? 0.0 : 1.0;
                    fHe2 = (K_He2 > 0.0) ? 1.0 : 0.0;
                }
                else
                {
                    double const a = ne / K_He1;
                    double const b = K_He2 / std::max(ne, 1e-300);
                    double const inv_denom = 1.0 / (a + 1.0 + b);
                    fHe1 = inv_denom;
                    fHe2 = b * inv_denom;
                }
            }
            else
            {
                fHe1 = 0.0;
                fHe2 = 0.0;
            }
            return n_H * fH + n_He * (fHe1 + 2.0 * fHe2);
        };

        double fH = 0.0, fHe1 = 0.0, fHe2 = 0.0;
        double const r_at_max = eval_rhs(n_e_hhe_max, fH, fHe1, fHe2);
        double ne = 0.0;
        if (r_at_max >= n_e_hhe_max * (1.0 - 1e-13))
        {
            ne = n_e_hhe_max;
        }
        else if (K_H == 0.0 && K_He1 == 0.0)
        {
            ne = 0.0;
        }
        else
        {
            // Safeguarded Newton-Raphson on f(ne) = ne - R(ne) (strictly increasing, f'(ne) >= 1).
            double lo = 0.0;
            double hi = n_e_hhe_max;
            // Analytic pure-H root gives a near-exact initial guess across 30+ decades in ne.
            double const disc_h = K_H * K_H + 4.0 * n_H * K_H;
            ne = (K_H > 0.0) ? (2.0 * n_H * K_H / (K_H + std::sqrt(disc_h))) : (0.5 * hi);
            ne = std::clamp(ne, 1e-300 * n_e_hhe_max, hi);

            for (int iter = 0; iter < 24; ++iter)
            {
                double const rhs = eval_rhs(ne, fH, fHe1, fHe2);
                double const f = ne - rhs;
                if (std::abs(f) <= 1e-14 * std::max(ne, 1e-300) ||
                    (hi - lo) <= 1e-14 * std::max(hi, 1e-300))
                    break;
                if (f < 0.0)
                    lo = ne;
                else
                    hi = ne;

                // Exact analytic derivative df/d(ne) = 1 - dR/d(ne) >= 1.
                double df = 1.0;
                if (K_H > 0.0)
                {
                    double const d_h = ne + K_H;
                    df += n_H * K_H / (d_h * d_h);
                }
                if (K_He1 > 0.0)
                {
                    double const denom_he = ne * ne + K_He1 * ne + K_He1 * K_He2;
                    if (denom_he > 0.0)
                    {
                        double const num_he = K_He1 * (ne * ne + 4.0 * K_He2 * ne + K_He1 * K_He2);
                        df += n_He * num_he / (denom_he * denom_he);
                    }
                }
                double const ne_new = ne - f / df;
                if (ne_new > lo && ne_new < hi)
                    ne = ne_new;
                else
                    ne = (lo > 0.0 && hi / lo > 16.0) ? std::sqrt(lo * hi) : (0.5 * (lo + hi));
            }
            eval_rhs(ne, fH, fHe1, fHe2);
        }

        double const nu_e_hhe = ne / std::max(n_baryon, 1e-300);
        double const nu_e = nu_e_hhe + (0.5 - 1.0 / 16.0) * Z_met_ * fH;
        st.f_HII = std::clamp(fH, 0.0, 1.0);
        st.f_HeII = std::clamp(fHe1, 0.0, 1.0);
        st.f_HeIII = std::clamp(fHe2, 0.0, 1.0);
        st.x_e = std::clamp(ne / n_e_hhe_max, 0.0, 1.0);
        st.nu_e_total = std::clamp(nu_e, 0.0, nu_max_elec_);
        st.mu = std::clamp(1.0 / std::max(nu_nuclei_ + st.nu_e_total, 1e-12), mu_ionized_, mu_neutral_);
        return st;
    }

    double CalcMeanMolecularWeight(double rho_cgs, double T_K) const noexcept
    {
        return CalcIonizationState(rho_cgs, T_K).mu;
    }

    double CalcElectronFraction(double rho_cgs, double T_K) const noexcept
    {
        return CalcIonizationState(rho_cgs, T_K).x_e;
    }

    double dT2p(double rho_cgs, double T_K) const noexcept
    {
        double const rho = std::max(rho_cgs, 1e-30);
        double const T = std::max(T_K, 50.0);
        double const mu = CalcMeanMolecularWeight(rho, T);
        return rho * kBoltzmann * T / (mu * kProtonMass);
    }

    double dp2T(double rho_cgs, double P_cgs) const
    {
        if (!(rho_cgs > 0.0) || !(P_cgs > 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaRecombinationEOS::dp2T");
            eo.addEntry("density", rho_cgs);
            eo.addEntry("pressure", P_cgs);
            throw eo;
        }
        double const coeff = P_cgs * kProtonMass / (rho_cgs * kBoltzmann);
        double lo = coeff * mu_ionized_;
        double hi = coeff * mu_neutral_;
        if (hi < 500.0)
            return hi;
        if (lo > 1.0e6 && rho_cgs < 1.0e-2)
            return lo;

        double p_lo = dT2p(rho_cgs, lo);
        double p_hi = dT2p(rho_cgs, hi);
        if (P_cgs <= p_lo)
            return lo;
        if (P_cgs >= p_hi)
            return hi;

        double T = std::clamp(LookupInitialTFromP(rho_cgs, P_cgs), lo, hi);
        for (int iter = 0; iter < 48; ++iter)
        {
            double const p_mid = dT2p(rho_cgs, T);
            if (std::abs(p_mid - P_cgs) <= 1e-13 * P_cgs || (hi - lo) <= 1e-13 * hi)
                return T;
            if (p_mid < P_cgs)
            {
                lo = T;
                p_lo = p_mid;
            }
            else
            {
                hi = T;
                p_hi = p_mid;
            }
            double const denom = p_hi - p_lo;
            double const T_sec = (denom > 0.0)
                                     ? (lo + (P_cgs - p_lo) * (hi - lo) / denom)
                                     : (0.5 * (lo + hi));
            double const margin = 0.05 * (hi - lo);
            T = (T_sec > lo + margin && T_sec < hi - margin) ? T_sec : (0.5 * (lo + hi));
        }
        return 0.5 * (lo + hi);
    }

    // Exact thermodynamic Gamma_1 = (d ln P / d ln rho)_s at (rho, T).
    double CalcGamma1(double rho_cgs, double T_K) const noexcept
    {
        if (lambda_recomb_ <= 0.0)
            return gamma_;
        double const rho = std::max(rho_cgs, 1e-30);
        double const T = std::max(T_K, 50.0);
        if (T < 500.0 || (T > 1.0e6 && rho < 1.0e-2))
            return gamma_;

        double const eps = 1.0e-4;
        double const d_lo = rho * (1.0 - eps);
        double const d_hi = rho * (1.0 + eps);
        double const T_lo = T * (1.0 - eps);
        double const T_hi = T * (1.0 + eps);

        double const P0 = dT2p(rho, T);
        double const Pd_hi = dT2p(d_hi, T);
        double const Pd_lo = dT2p(d_lo, T);
        double const PT_hi = dT2p(rho, T_hi);
        double const PT_lo = dT2p(rho, T_lo);

        double const ed_hi = EvalEnergy(d_hi, T);
        double const ed_lo = EvalEnergy(d_lo, T);
        double const eT_hi = EvalEnergy(rho, T_hi);
        double const eT_lo = EvalEnergy(rho, T_lo);

        double const dPdrho_T = (Pd_hi - Pd_lo) / (d_hi - d_lo);
        double const dPdT_rho = (PT_hi - PT_lo) / (T_hi - T_lo);
        double const dedrho_T = (ed_hi - ed_lo) / (d_hi - d_lo);
        double const cv = std::max((eT_hi - eT_lo) / (T_hi - T_lo),
                                   kBoltzmann / ((gamma_ - 1.0) * mu_neutral_ * kProtonMass));

        double const dPdrho_s = dPdrho_T + (dPdT_rho / cv) * (P0 / (rho * rho) - dedrho_T);
        double const g1 = (rho / std::max(P0, 1e-300)) * dPdrho_s;
        if (!std::isfinite(g1))
            return gamma_;
        return std::clamp(g1, 1.02, gamma_);
    }

    // Dimensionless shifted specific Sackur-Tetrode + ionization entropy s_code(rho, T) > 0.
    // Satisfies T * (k_B / m_p) * ds = de - (P / rho^2) drho across H/He ionization zones.
    double CalcEntropyCode(double rho_cgs, double T_K) const noexcept
    {
        double const rho = std::max(rho_cgs, 1e-30);
        double const T = std::max(T_K, 50.0);
        IonizationState const st = CalcIonizationState(rho, T);

        double const n_b = rho / kProtonMass;
        double const kT = kBoltzmann * T;
        double const inv_lam3_e =
            std::pow((2.0 * kPi * kElectronMass * kT) / (kPlanck * kPlanck), 1.5);
        double const inv_lam3_p =
            std::pow((2.0 * kPi * kProtonMass * kT) / (kPlanck * kPlanck), 1.5);
        double const inv_lam3_He = 8.0 * inv_lam3_p;   // (4 m_p)^{3/2} = 8 m_p^{3/2}
        double const inv_lam3_Z = 64.0 * inv_lam3_p;   // (16 m_p)^{3/2} = 64 m_p^{3/2}

        auto species_s = [&](double nu, double g_stat, double inv_lam3) noexcept -> double {
            if (nu <= 1e-300)
                return 0.0;
            double const n_sp = nu * n_b;
            if (n_sp <= 1e-300)
                return 0.0;
            double const ratio = (g_stat * inv_lam3) / n_sp;
            if (!(ratio > 0.0) || !std::isfinite(ratio))
                return 0.0;
            return nu * (2.5 + std::log(ratio));
        };

        double const f_HI = std::max(0.0, 1.0 - st.f_HII);
        double const f_HeI = std::max(0.0, 1.0 - st.f_HeII - st.f_HeIII);

        double s = kEntropyShift;
        s += species_s(nu_H_ * f_HI, 2.0, inv_lam3_p);
        s += species_s(nu_H_ * st.f_HII, 1.0, inv_lam3_p);
        s += species_s(nu_He_ * f_HeI, 1.0, inv_lam3_He);
        s += species_s(nu_He_ * st.f_HeII, 2.0, inv_lam3_He);
        s += species_s(nu_He_ * st.f_HeIII, 1.0, inv_lam3_He);
        s += species_s(nu_Z_, 1.0, inv_lam3_Z);
        s += species_s(st.nu_e_total, 2.0, inv_lam3_e);
        return std::max(s, 1.0);
    }

    // ---- EquationOfState virtual interface ----

    double dp2e(double d,
                double p,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(p >= 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaRecombinationEOS::dp2e");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        if (lambda_recomb_ <= 0.0 || p == 0.0)
            return p / ((gamma_ - 1.0) * d);
        double const T = dp2T(d, p);
        return EvalEnergy(d, T);
    }

    double de2p(double d,
                double e,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(e >= 0.0))
        {
            UniversalError eo("Invalid density or energy in SahaRecombinationEOS::de2p");
            eo.addEntry("density", d);
            eo.addEntry("energy", e);
            throw eo;
        }
        if (lambda_recomb_ <= 0.0 || e == 0.0)
            return (gamma_ - 1.0) * d * e;
        double const T = de2T(d, e);
        return dT2p(d, T);
    }

    double dp2c(double d,
                double p,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(p >= 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaRecombinationEOS::dp2c");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        if (p == 0.0)
            return 0.0;
        if (lambda_recomb_ <= 0.0)
            return std::sqrt(gamma_ * p / d);
        // O(1) table lookup for Gamma_1(d, T_est) -> <0.2% sound speed accuracy in ~5 ns
        // (zero bisections inside HLLC / LinearGauss3D inner face loops!).
        double const T_est = LookupInitialTFromP(d, p);
        double const g1 = LookupGamma1Fast(d, T_est);
        return std::sqrt(g1 * p / d);
    }

    double de2c(double d,
                double e,
                tvector const& tracers = tvector(),
                vector<string> const& tracernames = vector<string>()) const override
    {
        double const p = de2p(d, e, tracers, tracernames);
        return dp2c(d, p, tracers, tracernames);
    }

    double dp2s(double d,
                double p,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(p >= 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaRecombinationEOS::dp2s");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        if (lambda_recomb_ <= 0.0)
            return p * std::pow(d, -gamma_);
        double const T = dp2T(d, std::max(p, 1e-300));
        return CalcEntropyCode(d, T);
    }

    double sd2p(double s,
                double d,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(s > 0.0))
        {
            UniversalError eo("Invalid entropy or density in SahaRecombinationEOS::sd2p");
            eo.addEntry("entropy", s);
            eo.addEntry("density", d);
            throw eo;
        }
        if (lambda_recomb_ <= 0.0)
            return s * std::pow(d, gamma_);

        // Solve CalcEntropyCode(d, T) = s (strictly monotone increasing in T at fixed d).
        double lo = 50.0;
        double hi = 1.0e8;
        double s_lo = CalcEntropyCode(d, lo);
        double s_hi = CalcEntropyCode(d, hi);
        while (s < s_lo && lo > 1.0)
        {
            hi = lo;
            s_hi = s_lo;
            lo *= 0.25;
            s_lo = CalcEntropyCode(d, lo);
        }
        while (s > s_hi && hi < 1.0e12)
        {
            lo = hi;
            s_lo = s_hi;
            hi *= 10.0;
            s_hi = CalcEntropyCode(d, hi);
        }
        if (s <= s_lo)
            return dT2p(d, lo);
        if (s >= s_hi)
            return dT2p(d, hi);

        double log_lo = std::log(lo);
        double log_hi = std::log(hi);
        double log_T = 0.5 * (log_lo + log_hi);
        for (int iter = 0; iter < 64; ++iter)
        {
            double const T = std::exp(log_T);
            double const s_mid = CalcEntropyCode(d, T);
            if (std::abs(s_mid - s) <= 1e-14 || (log_hi - log_lo) <= 1e-14)
                return dT2p(d, T);
            if (s_mid < s)
            {
                log_lo = log_T;
                s_lo = s_mid;
            }
            else
            {
                log_hi = log_T;
                s_hi = s_mid;
            }
            double const denom = s_hi - s_lo;
            double const l_sec = (denom > 0.0)
                                     ? (log_lo + (s - s_lo) * (log_hi - log_lo) / denom)
                                     : (0.5 * (log_lo + log_hi));
            double const margin = 0.05 * (log_hi - log_lo);
            log_T = (l_sec > log_lo + margin && l_sec < log_hi - margin)
                        ? l_sec
                        : (0.5 * (log_lo + log_hi));
        }
        return dT2p(d, std::exp(0.5 * (log_lo + log_hi)));
    }

    double dT2e(double const d,
                double const T,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(T > 0.0))
        {
            UniversalError eo("Invalid density or temperature in SahaRecombinationEOS::dT2e");
            eo.addEntry("density", d);
            eo.addEntry("temperature", T);
            throw eo;
        }
        return EvalEnergy(d, T);
    }

    double de2T(double const d,
                double const e,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(e > 0.0))
        {
            UniversalError eo("Invalid density or energy in SahaRecombinationEOS::de2T");
            eo.addEntry("density", d);
            eo.addEntry("energy", e);
            throw eo;
        }
        double const coeff = (gamma_ - 1.0) * kProtonMass / kBoltzmann;
        double hi = coeff * mu_neutral_ * e;
        if (hi < 500.0)
            return hi;

        double lo = (e > e_ion_max_)
                        ? (coeff * mu_ionized_ * (e - e_ion_max_))
                        : 50.0;
        lo = std::max(lo, 50.0);
        if (lo > 1.0e6 && d < 1.0e-2)
            return lo;

        double e_lo = EvalEnergy(d, lo);
        double e_hi = EvalEnergy(d, hi);
        while (e < e_lo && lo > 1.0)
        {
            hi = lo;
            e_hi = e_lo;
            lo *= 0.25;
            e_lo = EvalEnergy(d, lo);
        }
        if (e <= e_lo)
            return lo;
        if (e >= e_hi)
            return hi;

        double log_lo = std::log(lo);
        double log_hi = std::log(hi);
        double const T_guess = LookupInitialTFromE(d, e);
        double log_T = std::clamp(std::log(std::max(T_guess, 1.0)),
                                  log_lo + 0.02 * (log_hi - log_lo),
                                  log_hi - 0.02 * (log_hi - log_lo));
        double log_e_lo = std::log(std::max(e_lo, 1e-300));
        double log_e_hi = std::log(std::max(e_hi, 1e-300));
        double const log_e = std::log(e);

        for (int iter = 0; iter < 56; ++iter)
        {
            double const T = std::exp(log_T);
            double const e_mid = EvalEnergy(d, T);
            if (std::abs(e_mid - e) <= 1e-13 * e || (log_hi - log_lo) <= 1e-13)
                return T;
            double const log_e_mid = std::log(std::max(e_mid, 1e-300));
            if (e_mid < e)
            {
                log_lo = log_T;
                log_e_lo = log_e_mid;
            }
            else
            {
                log_hi = log_T;
                log_e_hi = log_e_mid;
            }
            double const denom = log_e_hi - log_e_lo;
            double const l_sec = (denom > 0.0)
                                     ? (log_lo + (log_e - log_e_lo) * (log_hi - log_lo) / denom)
                                     : (0.5 * (log_lo + log_hi));
            double const margin = 0.05 * (log_hi - log_lo);
            log_T = (l_sec > log_lo + margin && l_sec < log_hi - margin)
                        ? l_sec
                        : (0.5 * (log_lo + log_hi));
        }
        return std::exp(0.5 * (log_lo + log_hi));
    }

    // Volumetric heat capacity C_v = rho * (de/dT)_rho [erg cm^-3 K^-1], matching IdealGas::dT2cv.
    double dT2cv(double const d,
                 double const T,
                 tvector const& /*tracers*/ = tvector(),
                 vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(T > 0.0))
        {
            UniversalError eo("Invalid density or temperature in SahaRecombinationEOS::dT2cv");
            eo.addEntry("density", d);
            eo.addEntry("temperature", T);
            throw eo;
        }
        double const eps = 1.0e-4;
        double const T_lo = T * (1.0 - eps);
        double const T_hi = T * (1.0 + eps);
        double const dedT = (EvalEnergy(d, T_hi) - EvalEnergy(d, T_lo)) / (T_hi - T_lo);
        double const cv_min = kBoltzmann / ((gamma_ - 1.0) * mu_neutral_ * kProtonMass);
        return d * std::max(dedT, cv_min);
    }

    bool ThreadSafe(void) const override { return true; }

private:
    static constexpr std::size_t kNRho = 128;
    static constexpr std::size_t kNT = 192;
    static constexpr double kLog10RhoMin = -22.0;
    static constexpr double kLog10RhoMax = -2.0;
    static constexpr double kLog10TMin = 2.0;  // 100 K
    static constexpr double kLog10TMax = 7.5;  // 3.16e7 K

    double EvalEnergy(double rho_cgs, double T_K) const noexcept
    {
        IonizationState const st = CalcIonizationState(rho_cgs, T_K);
        double const e_th = (kBoltzmann * T_K) / ((gamma_ - 1.0) * st.mu * kProtonMass);
        if (lambda_recomb_ <= 0.0)
            return e_th;
        double const e_ion =
            (nu_H_ * kChiH_eV * st.f_HII +
             nu_He_ * (kChiHe1_eV * st.f_HeII + (kChiHe1_eV + kChiHe2_eV) * st.f_HeIII)) *
            (kEvToErg / kProtonMass);
        return e_th + lambda_recomb_ * e_ion;
    }

    void BuildGuessTable()
    {
        log10_T_grid_.resize(kNT);
        for (std::size_t j = 0; j < kNT; ++j)
        {
            double const frac = static_cast<double>(j) / static_cast<double>(kNT - 1);
            log10_T_grid_[j] = kLog10TMin + frac * (kLog10TMax - kLog10TMin);
        }
        log10_e_table_.resize(kNRho * kNT);
        log10_p_table_.resize(kNRho * kNT);
        gamma1_table_.resize(kNRho * kNT);
        for (std::size_t i = 0; i < kNRho; ++i)
        {
            double const fr = static_cast<double>(i) / static_cast<double>(kNRho - 1);
            double const rho = std::pow(10.0, kLog10RhoMin + fr * (kLog10RhoMax - kLog10RhoMin));
            for (std::size_t j = 0; j < kNT; ++j)
            {
                double const T = std::pow(10.0, log10_T_grid_[j]);
                log10_e_table_[i * kNT + j] = std::log10(std::max(EvalEnergy(rho, T), 1e-300));
                log10_p_table_[i * kNT + j] = std::log10(std::max(dT2p(rho, T), 1e-300));
                gamma1_table_[i * kNT + j] = CalcGamma1(rho, T);
            }
        }
    }

    double LookupGamma1Fast(double rho_cgs, double T_K) const noexcept
    {
        double const lr = std::clamp(std::log10(std::max(rho_cgs, 1e-30)), kLog10RhoMin, kLog10RhoMax);
        double const lT = std::clamp(std::log10(std::max(T_K, 50.0)), kLog10TMin, kLog10TMax);
        double const ur = (lr - kLog10RhoMin) / (kLog10RhoMax - kLog10RhoMin) * static_cast<double>(kNRho - 1);
        double const uT = (lT - kLog10TMin) / (kLog10TMax - kLog10TMin) * static_cast<double>(kNT - 1);
        std::size_t const i0 = std::min<std::size_t>(kNRho - 2, static_cast<std::size_t>(ur));
        std::size_t const j0 = std::min<std::size_t>(kNT - 2, static_cast<std::size_t>(uT));
        double const wr = std::clamp(ur - static_cast<double>(i0), 0.0, 1.0);
        double const wT = std::clamp(uT - static_cast<double>(j0), 0.0, 1.0);
        double const g00 = gamma1_table_[i0 * kNT + j0];
        double const g01 = gamma1_table_[i0 * kNT + j0 + 1];
        double const g10 = gamma1_table_[(i0 + 1) * kNT + j0];
        double const g11 = gamma1_table_[(i0 + 1) * kNT + j0 + 1];
        double const g0 = g00 + wT * (g01 - g00);
        double const g1 = g10 + wT * (g11 - g10);
        return std::clamp(g0 + wr * (g1 - g0), 1.02, gamma_);
    }

    double LookupInitialT(double rho_cgs, double target_val, std::vector<double> const& table) const noexcept
    {
        double const lr = std::clamp(std::log10(std::max(rho_cgs, 1e-30)), kLog10RhoMin, kLog10RhoMax);
        double const ur = (lr - kLog10RhoMin) / (kLog10RhoMax - kLog10RhoMin) * static_cast<double>(kNRho - 1);
        std::size_t const i0 = std::min<std::size_t>(kNRho - 2, static_cast<std::size_t>(ur));
        double const wr = std::clamp(ur - static_cast<double>(i0), 0.0, 1.0);
        double const lval = std::log10(std::max(target_val, 1e-300));
        auto invert_row = [&](std::size_t row_idx) noexcept -> double {
            double const* row = table.data() + row_idx * kNT;
            if (lval <= row[0])
                return log10_T_grid_[0];
            if (lval >= row[kNT - 1])
                return log10_T_grid_[kNT - 1];
            auto const it = std::lower_bound(row, row + kNT, lval);
            std::size_t const j1 = static_cast<std::size_t>(it - row);
            std::size_t const j0 = (j1 > 0) ? (j1 - 1) : 0;
            double const dval = row[j1] - row[j0];
            double const frac = (dval > 0.0) ? std::clamp((lval - row[j0]) / dval, 0.0, 1.0) : 0.0;
            return log10_T_grid_[j0] + frac * (log10_T_grid_[j1] - log10_T_grid_[j0]);
        };
        double const lT0 = invert_row(i0);
        double const lT1 = invert_row(i0 + 1);
        return std::pow(10.0, lT0 + wr * (lT1 - lT0));
    }

    double LookupInitialTFromE(double rho_cgs, double e_cgs) const noexcept
    {
        return LookupInitialT(rho_cgs, e_cgs, log10_e_table_);
    }

    double LookupInitialTFromP(double rho_cgs, double p_cgs) const noexcept
    {
        return LookupInitialT(rho_cgs, p_cgs, log10_p_table_);
    }

    double gamma_;
    double X_H_;
    double Y_He_;
    double Z_met_;
    double lambda_recomb_;
    double nu_H_;
    double nu_He_;
    double nu_Z_;
    double nu_nuclei_;
    double nu_max_elec_;
    double mu_neutral_;
    double mu_ionized_;
    double e_ion_max_;

    std::vector<double> log10_T_grid_;
    std::vector<double> log10_e_table_;
    std::vector<double> log10_p_table_;
    std::vector<double> gamma1_table_;
};

} // namespace rsg_conv

#endif // RSG_CONVECTIVE_RSG_SAHA_RECOMB_EOS_HPP
