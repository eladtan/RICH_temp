#ifndef RSG_FALLBACK_PILOT_SAHA_EOS_HPP
#define RSG_FALLBACK_PILOT_SAHA_EOS_HPP

#include "source/newtonian/common/equation_of_state.hpp"
#include "source/misc/universal_error.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace rsg_pilot
{

// Thread-safe hydrogen + helium Saha ionization equation of state for RSG envelopes and CSM.
//
// Solves exact coupled charge-neutral Saha ionization equilibrium (H I <-> H II,
// He I <-> He II <-> He III) for the mean molecular weight mu(rho, T), smoothly spanning
// neutral photospheric/CSM gas (mu ~ 1.278 at T <= 4000 K) to fully ionized stellar interior
// plasma (mu ~ 0.610 at T >= 2.5e4 K).
//
// Thermodynamic closure:
//   P(rho, T) = rho * k_B * T / (mu(rho, T) * m_p)
//   e(rho, T) = P(rho, T) / ((gamma - 1) * rho) = k_B * T / ((gamma - 1) * mu(rho, T) * m_p)
//
// Because mu(rho, T) decreases monotonically with T at fixed rho, e(rho, T) is strictly
// monotonically increasing in T with guaranteed tight bracket [T_ion, T_neut] (ratio <= 2.1),
// giving exact, globally unique de2T inversion and strictly positive volumetric C_v = rho * (de/dT)_rho.
class SahaHydrogenHeliumEOS final : public EquationOfState
{
public:
    static constexpr double kBoltzmann = 1.380649e-16;        // erg K^-1
    static constexpr double kPlanck = 6.62607015e-27;         // erg s
    static constexpr double kElectronMass = 9.1093837015e-28; // g
    static constexpr double kProtonMass = 1.67262192369e-24;  // g
    static constexpr double kEvToErg = 1.602176634e-12;       // erg eV^-1
    static constexpr double kPi = 3.14159265358979323846;

    SahaHydrogenHeliumEOS(double gamma_ad = 5.0 / 3.0,
                          double X_H = 0.7145,
                          double Y_He = 0.2685,
                          double Z_met = 0.0170)
        : gamma_(gamma_ad),
          X_H_(std::clamp(X_H, 0.0, 1.0)),
          Y_He_(std::clamp(Y_He, 0.0, 1.0 - X_H_)),
          Z_met_(std::clamp(Z_met, 0.0, std::max(0.0, 1.0 - X_H_ - Y_He_))),
          nu_nuclei_(std::max(X_H_ + 0.25 * Y_He_ + Z_met_ / 16.0, 1e-12)),
          nu_max_elec_(X_H_ + 0.5 * Y_He_ + (0.5 - 1.0 / 16.0) * Z_met_),
          mu_neutral_(1.0 / nu_nuclei_),
          mu_ionized_(1.0 / std::max(nu_nuclei_ + nu_max_elec_, 1e-12))
    {}

    double getAdiabaticIndex() const noexcept { return gamma_; }
    double muNeutral() const noexcept { return mu_neutral_; }
    double muIonized() const noexcept { return mu_ionized_; }

    // Coupled H+He Saha ionization state (stateless, thread-safe).
    struct IonizationState
    {
        double f_HII = 0.0;
        double f_HeII = 0.0;
        double f_HeIII = 0.0;
        double x_e = 0.0; // n_e / n_e_max in [0, 1]
        double mu = 1.27;
    };

    IonizationState CalcIonizationState(double rho_cgs, double T_K) const noexcept
    {
        IonizationState st;
        double const rho = std::max(rho_cgs, 1e-30);
        double const T = std::max(T_K, 50.0);

        double const n_baryon = rho / kProtonMass;
        double const n_H = X_H_ * n_baryon;
        double const n_He = 0.25 * Y_He_ * n_baryon;
        double const n_e_hhe_max = std::max(n_H + 2.0 * n_He, 1e-30);

        // Fast asymptotic paths for very cold (< 1800 K) or very hot (> 3e5 K) gas.
        if (T < 1800.0)
        {
            st.mu = mu_neutral_;
            return st;
        }
        if (T > 3.0e5 && rho < 1.0e-2)
        {
            st.f_HII = 1.0;
            st.f_HeII = 0.0;
            st.f_HeIII = 1.0;
            st.x_e = 1.0;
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
        double const K_H = saha_K(13.5984, 1.0);
        double const K_He1 = saha_K(24.5874, 4.0);
        double const K_He2 = saha_K(54.4178, 1.0);

        auto eval_rhs = [&](double ne, double& fH, double& fHe1, double& fHe2) noexcept -> double {
            fH = (K_H > 0.0) ? (K_H / (ne + K_H)) : 0.0;
            if (K_He1 > 0.0)
            {
                double const a = ne / K_He1;
                double const b = K_He2 / std::max(ne, 1e-300);
                // Avoid overflow when ne -> 0 by factoring K_He1*ne.
                if (ne <= 0.0)
                {
                    fHe1 = (K_He2 > 0.0) ? 0.0 : 1.0;
                    fHe2 = (K_He2 > 0.0) ? 1.0 : 0.0;
                }
                else
                {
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

        // Unique root of ne = R(ne) in [0, n_e_hhe_max]; R(ne) is strictly decreasing in ne.
        double fH = 0.0;
        double fHe1 = 0.0;
        double fHe2 = 0.0;
        double const r_at_max = eval_rhs(n_e_hhe_max, fH, fHe1, fHe2);
        double ne = 0.0;
        if (r_at_max >= n_e_hhe_max * (1.0 - 1e-12))
        {
            ne = n_e_hhe_max;
        }
        else if (K_H == 0.0 && K_He1 == 0.0)
        {
            ne = 0.0;
        }
        else
        {
            double lo = 0.0;
            double hi = n_e_hhe_max;
            // Geometric-mean / bisection hybrid handles 30+ decades in ne cleanly.
            for (int iter = 0; iter < 64; ++iter)
            {
                double mid = (lo > 0.0 && hi / lo > 16.0)
                                 ? std::sqrt(lo * hi)
                                 : (0.5 * (lo + hi));
                double const rhs = eval_rhs(mid, fH, fHe1, fHe2);
                if (rhs > mid)
                    lo = mid;
                else
                    hi = mid;
                if (hi - lo <= 1e-13 * std::max(hi, 1e-300))
                    break;
            }
            ne = 0.5 * (lo + hi);
            eval_rhs(ne, fH, fHe1, fHe2);
        }

        double const nu_e = (ne / std::max(n_baryon, 1e-300)) +
                            (0.5 - 1.0 / 16.0) * Z_met_ * fH;
        st.f_HII = std::clamp(fH, 0.0, 1.0);
        st.f_HeII = std::clamp(fHe1, 0.0, 1.0);
        st.f_HeIII = std::clamp(fHe2, 0.0, 1.0);
        st.x_e = std::clamp(ne / n_e_hhe_max, 0.0, 1.0);
        st.mu = std::clamp(1.0 / std::max(nu_nuclei_ + nu_e, 1e-12), mu_ionized_, mu_neutral_);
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

    // ---- EquationOfState virtual interface ----

    double dp2e(double d,
                double p,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(p >= 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaHydrogenHeliumEOS::dp2e");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        return p / ((gamma_ - 1.0) * d);
    }

    double de2p(double d,
                double e,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(e >= 0.0))
        {
            UniversalError eo("Invalid density or energy in SahaHydrogenHeliumEOS::de2p");
            eo.addEntry("density", d);
            eo.addEntry("energy", e);
            throw eo;
        }
        return (gamma_ - 1.0) * d * e;
    }

    double dp2c(double d,
                double p,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(p >= 0.0))
        {
            UniversalError eo("Invalid density or pressure in SahaHydrogenHeliumEOS::dp2c");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        return std::sqrt(gamma_ * p / d);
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
            UniversalError eo("Invalid density or pressure in SahaHydrogenHeliumEOS::dp2s");
            eo.addEntry("density", d);
            eo.addEntry("pressure", p);
            throw eo;
        }
        return p * std::pow(d, -gamma_);
    }

    double sd2p(double s,
                double d,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(s > 0.0))
        {
            UniversalError eo("Invalid entropy or density in SahaHydrogenHeliumEOS::sd2p");
            eo.addEntry("entropy", s);
            eo.addEntry("density", d);
            throw eo;
        }
        return s * std::pow(d, gamma_);
    }

    double dT2e(double const d,
                double const T,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(T > 0.0))
        {
            UniversalError eo("Invalid density or temperature in SahaHydrogenHeliumEOS::dT2e");
            eo.addEntry("density", d);
            eo.addEntry("temperature", T);
            throw eo;
        }
        double const mu = CalcMeanMolecularWeight(d, T);
        return (kBoltzmann * T) / ((gamma_ - 1.0) * mu * kProtonMass);
    }

    double de2T(double const d,
                double const e,
                tvector const& /*tracers*/ = tvector(),
                vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(e > 0.0))
        {
            UniversalError eo("Invalid density or energy in SahaHydrogenHeliumEOS::de2T");
            eo.addEntry("density", d);
            eo.addEntry("energy", e);
            throw eo;
        }
        // Guaranteed tight bracket from mu in [mu_ionized_, mu_neutral_]:
        double const coeff = (gamma_ - 1.0) * kProtonMass * e / kBoltzmann;
        double lo = coeff * mu_ionized_;
        double hi = coeff * mu_neutral_;

        // Fast-path outside the H+He ionization zone:
        if (hi < 1800.0)
            return hi;
        if (lo > 3.0e5 && d < 1.0e-2)
            return lo;

        double e_lo = dT2e(d, lo);
        double e_hi = dT2e(d, hi);
        if (e <= e_lo)
            return lo;
        if (e >= e_hi)
            return hi;

        // Safeguarded secant-bisection in [lo, hi] (strictly monotone e(d, T)):
        double T = 0.5 * (lo + hi);
        for (int iter = 0; iter < 48; ++iter)
        {
            double const e_mid = dT2e(d, T);
            if (std::abs(e_mid - e) <= 1e-13 * e || (hi - lo) <= 1e-13 * hi)
                return T;
            if (e_mid < e)
            {
                lo = T;
                e_lo = e_mid;
            }
            else
            {
                hi = T;
                e_hi = e_mid;
            }
            double const denom = e_hi - e_lo;
            double T_sec = (denom > 0.0) ? (lo + (e - e_lo) * (hi - lo) / denom) : (0.5 * (lo + hi));
            // Keep secant strictly inside inner 90% of bracket to guarantee superlinear + global convergence.
            double const margin = 0.05 * (hi - lo);
            if (T_sec > lo + margin && T_sec < hi - margin)
                T = T_sec;
            else
                T = 0.5 * (lo + hi);
        }
        return 0.5 * (lo + hi);
    }

    // Volumetric heat capacity C_v = rho * (de/dT)_rho [erg cm^-3 K^-1], matching IdealGas::dT2cv.
    double dT2cv(double const d,
                 double const T,
                 tvector const& /*tracers*/ = tvector(),
                 vector<string> const& /*tracernames*/ = vector<string>()) const override
    {
        if (!(d > 0.0) || !(T > 0.0))
        {
            UniversalError eo("Invalid density or temperature in SahaHydrogenHeliumEOS::dT2cv");
            eo.addEntry("density", d);
            eo.addEntry("temperature", T);
            throw eo;
        }
        double const eps = 1.0e-4;
        double const T_lo = T * (1.0 - eps);
        double const T_hi = T * (1.0 + eps);
        double const dedT = (dT2e(d, T_hi) - dT2e(d, T_lo)) / (T_hi - T_lo);
        double const cv_min = kBoltzmann / ((gamma_ - 1.0) * mu_neutral_ * kProtonMass);
        return d * std::max(dedT, cv_min);
    }

    bool ThreadSafe(void) const override { return true; }

private:
    double gamma_;
    double X_H_;
    double Y_He_;
    double Z_met_;
    double nu_nuclei_;
    double nu_max_elec_;
    double mu_neutral_;
    double mu_ionized_;
};

} // namespace rsg_pilot

#endif // RSG_FALLBACK_PILOT_SAHA_EOS_HPP
