# Equations of State

RICH abstracts thermodynamic relations behind the `EquationOfState` interface (`source/newtonian/common/equation_of_state.hpp`), converting between density, pressure, specific internal energy, sound speed, entropy, and temperature.

## Available Equations of State

### `IdealGas`

Gamma-law ideal gas ($P = (\gamma - 1)\rho e$), suitable for most hydrodynamic benchmarks and astrophysical flows:

```cpp
#include "source/newtonian/common/ideal_gas.hpp"

IdealGas eos(5.0 / 3.0);  // monatomic gas (gamma = 5/3)
IdealGas eos14(1.4);      // diatomic gas (gamma = 1.4)
```

An extended constructor `IdealGas(gamma, f, beta, mu)` supports power-law temperature relations $e = f T^\beta \rho^{-\mu}$. `IdealGas` overrides `ThreadSafe() == true` and implements VOLT `*Arrays` batch methods for OpenMP/GPU reconstruction and updates.

### `IdealGas_SR`

Constant-gamma special-relativistic ideal gas (`source/relativistic/ideal_gas_SR.hpp`, `IdealGas_SR(double AdiabaticIndex)`) for relativistic simulations (`SR = true`).

### `Tillotson` and `TillotsonOrg`

High-pressure equations of state for impacts and planetary science (`source/newtonian/common/Tillotson.hpp`, `source/newtonian/common/TillotsonOrg.hpp`), modeling solid, compressed, and expanded states:

```cpp
#include "source/newtonian/common/Tillotson.hpp"

Tillotson eos(a, b, A, B, rho0, E0, EIV, ECV, alpha, beta, negative_pressure, e_index);
```

### `OndrejEOS`

Tabular equation of state (`source/newtonian/three_dimensional/OndrejEOS.hpp`) based on the Tomida et al. (2013) tables for stellar interiors and tidal disruption events:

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
    lscale,   // length unit in cm (e.g. 7e10)
    mscale,   // mass unit in g (e.g. 2e33)
    tscale    // time unit in s (e.g. 1603)
);
```

The scale arguments convert RICH code units to CGS for table lookups. The data directory `data/EOS/` provides `density.txt`, `Pfile.txt`, `csfile.txt`, `Sfile.txt`, `Ufile.txt`, `Tfile.txt`, and `CVfile.txt`.

In addition to the pure-virtual `EquationOfState` methods, `OndrejEOS` implements `dT2e`, `dT2p`, `dp2s`, `dp2T`, `de2T`, `dT2cv`, `dp2cv`, and `sd2p`.

### `MixedEOS`

Combines multiple equations of state for multi-material flows (`source/newtonian/common/MixedEos.hpp`), selecting `eos_list[i]` for cells whose passive scalar tracer satisfies `tracers[i] > 0.5`:

```cpp
#include "source/newtonian/common/MixedEos.hpp"

IdealGas gas_eos(5.0 / 3.0);
Tillotson solid_eos(/* ... */);

std::vector<EquationOfState*> eos_list = {&gas_eos, &solid_eos};
MixedEOS eos(eos_list);
```

## `EquationOfState` Interface

### Pure Virtual Methods

| Method | Purpose |
|--------|---------|
| `dp2e(density, pressure, tracers, tracer_names)` | Density + pressure -> specific internal energy |
| `de2p(density, energy, tracers, tracer_names)` | Density + energy -> pressure |
| `de2c(density, energy, tracers, tracer_names)` | Density + energy -> sound speed |
| `dp2c(density, pressure, tracers, tracer_names)` | Density + pressure -> sound speed |
| `dp2s(density, pressure, tracers, tracer_names)` | Density + pressure -> entropy |
| `sd2p(entropy, density, tracers, tracer_names)` | Entropy + density -> pressure |

### Virtual Methods with Defaults (Overridable)

| Method | Purpose |
|--------|---------|
| `de2T(density, energy, tracers, tracer_names)` | Density + energy -> temperature |
| `dT2e(density, temperature, tracers, tracer_names)` | Density + temperature -> specific internal energy |
| `dT2cv(density, temperature, tracers, tracer_names)` | Density + temperature -> specific heat capacity $c_V$ |

## Choosing an EOS

| Use Case | Recommended EOS |
|----------|-----------------|
| Hydrodynamic benchmarks (Sod, Sedov, Gresho, Yee) | `IdealGas` |
| Stellar structure & TDE simulations | `OndrejEOS` (or `IdealGas` polytrope) |
| Planetary impacts / high-pressure solids | `Tillotson` / `TillotsonOrg` |
| Multi-material simulations | `MixedEOS` |
| Special-relativistic flows | `IdealGas_SR` |

## Adding a Custom EOS

Subclass `EquationOfState` and override the pure virtual methods (plus `de2T`, `dT2e`, `dT2cv` if used with radiation transport or temperature diagnostics):

```cpp
class MyEOS : public EquationOfState {
public:
    double dp2e(double density, double pressure,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
    double de2p(double density, double energy,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
    double de2c(double density, double energy,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
    double dp2c(double density, double pressure,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
    double dp2s(double density, double pressure,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
    double sd2p(double entropy, double density,
                tvector const& tracers,
                std::vector<std::string> const& tracer_names) const override { /* ... */ }
};
```

## See Also

- [Simulation Setup](Simulation-Setup) -- Using an EOS when initializing `ComputationalCell3D`
- [Radiation Transport](Radiation-Transport) -- Coupling temperature-aware EOS to diffusion and IMC
- [Code Architecture](Code-Architecture) -- Complete interface reference
