# Equations of State

RICH supports multiple equations of state (EOS) through the abstract `EquationOfState` interface (`source/newtonian/common/equation_of_state.hpp`). The EOS converts between thermodynamic variables (density, pressure, internal energy, entropy, temperature, heat capacity) and computes the sound speed.

## Available Equations of State

### IdealGas

The standard gamma-law EOS, suitable for most hydrodynamic test problems:

```text
P = (gamma - 1) * rho * e
```

```cpp
#include "source/newtonian/common/ideal_gas.hpp"

IdealGas eos(5.0 / 3.0);  // gamma = 5/3 (monatomic gas)
IdealGas eos14(1.4);      // gamma = 1.4 (diatomic gas)

// Optional temperature relation: e = f * T^beta * rho^(-mu)
IdealGas eos_temp(5.0 / 3.0, f, beta, mu);
```

| Parameter | Description |
|-----------|-------------|
| `AdiabaticIndex` (`gamma`) | Adiabatic index (ratio of specific heats; read back via `getAdiabaticIndex()`) |
| `f`, `beta`, `mu` | Optional prefactor and power-law exponents for `e = f * T^beta * rho^(-mu)` (enabling `de2T`, `dT2e`, `dT2cv`) |

Common values of `gamma`: `5/3` (monatomic), `7/5 = 1.4` (diatomic), `4/3` (relativistic / radiation-dominated).

`IdealGas` overrides `ThreadSafe()` to return `true` and implements the batch VOLT array methods (`dp2eArrays`, `de2pArrays`, `dp2cArrays`, `de2cArrays`) via portable `ideal_gas::*` formulas, enabling CPU OpenMP threading and GPU execution under `VOLT_CONFIG`.

### IdealGas_SR

Ideal-gas EOS for special-relativistic hydrodynamics (`source/relativistic/ideal_gas_SR.hpp`):

```cpp
#include "source/relativistic/ideal_gas_SR.hpp"

IdealGas_SR eos(4.0 / 3.0);
```

### Tillotson and TillotsonOrg

High-pressure equations of state used for impact and planetary science simulations, modeling materials across compressed, expanded-cold, and vaporized regimes:

```cpp
#include "source/newtonian/common/Tillotson.hpp"
#include "source/newtonian/common/TillotsonOrg.hpp"

Tillotson eos(a, b, A, B, rho0, E0, EIV, ECV, alpha, beta,
              /* negative_pressure */ false, /* e_index */ 0);

// Original Tillotson formulation (without negative_pressure / e_index)
TillotsonOrg eos_org(a, b, A, B, rho0, E0, EIV, ECV, alpha, beta);
```

### OndrejEOS

A tabular equation of state based on Tomida et al. (2013) covering densities from `1e-22` to `911 g/cm^3` and temperatures from `500 K` to `1e8 K`, used in stellar and tidal disruption event (TDE) simulations:

```cpp
#include "source/newtonian/three_dimensional/OndrejEOS.hpp"

std::string eos_dir = "data/EOS/";
OndrejEOS eos(
    eos_dir + "density.txt",
    eos_dir + "Pfile.txt",
    eos_dir + "csfile.txt",
    eos_dir + "Sfile.txt",
    eos_dir + "Ufile.txt",
    eos_dir + "Tfile.txt",
    eos_dir + "CVfile.txt",
    lscale,   // length unit in cm (e.g. 7e10 for solar radius)
    mscale,   // mass unit in g (e.g. 2e33 for solar mass)
    tscale    // time unit in s (e.g. 1603)
);
```

The three unit-scale arguments convert between internal code units and CGS for table lookups.

The EOS data directory (`data/EOS/`) contains:

| File | Content |
|------|---------|
| `density.txt` | Density grid |
| `Pfile.txt` | Pressure table |
| `csfile.txt` | Sound speed table |
| `Sfile.txt` | Entropy table |
| `Ufile.txt` | Internal energy table |
| `Tfile.txt` | Temperature table |
| `CVfile.txt` | Heat capacity table |

#### Extended Methods

Beyond the standard `EquationOfState` pure virtual methods, `OndrejEOS` provides additional thermodynamic conversions:

| Method | Conversion |
|--------|-----------|
| `dT2e(rho, T, tracers, tracernames)` | Density + temperature to specific internal energy |
| `dT2p(rho, T, tracers, tracernames)` | Density + temperature to pressure |
| `dp2s(rho, P, tracers, tracernames)` | Density + pressure to entropy |
| `dp2T(rho, P, tracers, tracernames)` | Density + pressure to temperature |
| `dp2cv(rho, P, tracers, tracernames)` | Density + pressure to heat capacity |
| `de2T(rho, e, tracers, tracernames)` | Density + specific internal energy to temperature |
| `dT2cv(rho, T, tracers, tracernames)` | Density + temperature to heat capacity |
| `sd2p(s, rho, tracers, tracernames)` | Entropy + density to pressure |

These are useful for setting up initial conditions from stellar profiles (e.g., Lane-Emden) where temperature or entropy is known.

### MixedEOS

Combines multiple equations of state in a single simulation (`source/newtonian/common/MixedEos.hpp`). Each entry in `eosList` corresponds to a tracer index: `MixedEOS` dispatches to `eosList[i]` for the first tracer with `tracers[i] > 0.5` (and throws a `UniversalError` if none matches).

```cpp
#include "source/newtonian/common/MixedEos.hpp"

IdealGas gas_eos(5.0 / 3.0);
Tillotson solid_eos(a, b, A, B, rho0, E0, EIV, ECV, alpha, beta);

// eosList[0] used when tracers[0] > 0.5, eosList[1] when tracers[1] > 0.5
std::vector<EquationOfState*> eos_list = {&gas_eos, &solid_eos};
MixedEOS eos(eos_list);
```

## EOS Interface

All equations of state inherit from `EquationOfState` (`source/newtonian/common/equation_of_state.hpp`).

### Pure Virtual Methods (Required)

| Method | Description |
|--------|-------------|
| `dp2e(d, p, tracers, tracernames)` | Density + pressure to specific thermal energy |
| `de2p(d, e, tracers, tracernames)` | Density + specific thermal energy to pressure |
| `de2c(d, e, tracers, tracernames)` | Density + specific thermal energy to sound speed |
| `dp2c(d, p, tracers, tracernames)` | Density + pressure to sound speed |
| `dp2s(d, p, tracers, tracernames)` | Density + pressure to specific entropy |
| `sd2p(s, d, tracers, tracernames)` | Specific entropy + density to pressure |

### Optional Virtual Methods

| Method | Default Behavior |
|--------|-----------------|
| `dT2cv(d, T, tracers, tracernames)` | Heat capacity per unit volume (throws if not overridden) |
| `de2T(d, e, tracers, tracernames)` | Temperature from density and internal energy |
| `dT2e(d, T, tracers, tracernames)` | Internal energy from density and temperature |
| `ThreadSafe()` | Returns `false` by default; override to return `true` if scalar methods have no mutable shared state and may be called concurrently on host threads |
| `dp2eArrays(EosArrays const&)` / `de2pArrays` / `dp2cArrays` / `de2cArrays` | Batch conversion over `VOLT::vector<double>` arrays; default loops on host (threaded if `ThreadSafe()`), while analytical EOS classes such as `IdealGas` override these with VOLT kernels that also run on GPUs |

The `tracers` (`tvector`) and `tracernames` (`std::vector<std::string>`) arguments allow composition-dependent behavior (e.g., `MixedEOS`).

## Choosing an EOS

| Use Case | Recommended EOS |
|----------|----------------|
| Hydrodynamic test problems (Sod, Sedov, Gresho) | `IdealGas` |
| Special-relativistic flows | `IdealGas_SR` |
| Astrophysical simulations (TDE, stars) | `OndrejEOS` |
| Planetary impacts | `Tillotson` / `TillotsonOrg` |
| Multi-material flows | `MixedEOS` |

## Adding a Custom EOS

Inherit from `EquationOfState` and implement all six pure virtual methods (plus optional temperature/heat-capacity methods and `ThreadSafe()` if safe for concurrent calls):

```cpp
#include "source/newtonian/common/equation_of_state.hpp"

class MyEOS : public EquationOfState
{
public:
    double dp2e(double d, double p,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // specific internal energy from density and pressure
    }

    double de2p(double d, double e,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // pressure from density and specific internal energy
    }

    double de2c(double d, double e,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // sound speed from density and specific internal energy
    }

    double dp2c(double d, double p,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // sound speed from density and pressure
    }

    double dp2s(double d, double p,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // entropy from density and pressure
    }

    double sd2p(double s, double d,
                tvector const& tracers = tvector(),
                std::vector<std::string> const& tracernames = std::vector<std::string>()) const override
    {
        // pressure from entropy and density
    }

    bool ThreadSafe(void) const override { return true; }
};
```
