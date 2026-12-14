# Example: Marshak Wave

This walkthrough demonstrates a radiation-diffusion benchmark: the non-equilibrium supersonic Marshak wave with grey diffusion (`RadiationStep` + `Diffusion`).

## Physics

A Marshak wave is driven by a time-dependent radiation bath temperature `T_bath(t)` at the left boundary (`x = 0`) of a cold medium. Radiation diffuses inward and heats the gas, testing radiation transport and radiation–matter energy coupling against self-similar analytical solutions.

### Problem Variants

| Problem | Regression Case | Description & Bath Temperature |
|---------|-----------------|--------------------------------|
| 1 | `marshak_wave_1_diffusion` | Krief & McClarren (2024) Test 2: non-equilibrium (`κ_P = 10⁻³ κ_R`), `κ_R = 100 (T/keV)⁻³`, uniform `ρ = 1` on `[0, 0.2]`, `T_bath(t) = 1.008038 (t/ns)^{1/3} keV` |
| 2 | `marshak_wave_2_diffusion` | Krief & McClarren (2024) Test 3: equilibrium limit (`κ_P = κ_R = 100 (T/keV)⁻³`), uniform `ρ = 1` on `[0, 0.2]`, `T_bath(t) = 1.014565 (t/ns)^{1/3} keV` |
| 3 | `marshak_wave_3_diffusion` | Derei et al. (2024) Test 1: non-uniform `ρ(x) = x^{20/19}` on `[0, 1]`, `κ_R = 40 (T/keV)^{-1.5} ρ^{1.2}`, `κ_P = 0.0025 κ_R`, `T_bath(t) = 1.0470478 (t/ns)^{86/57} keV` |
| 4 | `marshak_wave_4_diffusion` | Derei et al. (2024) Test 3: divergent `ρ(x) = x^{-40/139}` on a stretched grid, `κ_R = 2 (T/keV)^{-4.5} ρ^{1.9}`, `κ_P = 5×10⁻⁴ κ_R`, `T_bath(t) = 1.01008116 (t/ns)^{14/139} keV` |

(For Compton-coupled Marshak wave benchmarks using both diffusion and Monte Carlo, see `regression_tests/cases/compton_marshak_wave*`.)

## Configuration

From `regression_tests/cases/marshak_wave_1_diffusion/test.cpp`:

- **Mesh**: quasi-1D slab built on a 3D `Voronoi3D` mesh via `CartesianMesh(Nx, 1, 1, ll, ur)` (default `Nx = 512`, overridable via `RICH_TEST_POINT_COUNT`) with `Eulerian3D` static motion
- **EOS**: power-law `IdealGas(1.4, f_eos, beta, mu)` matching each benchmark's internal-energy law `u(T, ρ)`
- **Radiation**: `Diffusion` (`source/Radiation/Diffusion.hpp`) with `PowerLawOpacity`, `DiffusionSideBoundary`, flux limiter disabled, and `RadiationStep(..., diffusion, /*no_hydro=*/true)`
- **End time**: `t_f = 1e-9 s` (`1 ns`)

## Build and Run

### Build

From the repository root:

```bash
./build_rich.sh gnuRelease --test_name=regression_tests/cases/marshak_wave_1_diffusion
```

### Run

```bash
cd regression_tests/cases/marshak_wave_1_diffusion
../../../build/gnuRelease/rich
```

### Via Regression Framework (recommended)

```bash
# Run Problem 1
./regression_tests/run_all.sh --test marshak_wave_1_diffusion --compiler gnu --build-type Release --verbose

# Run all four Marshak diffusion variants
./regression_tests/run_all.sh \
  --test marshak_wave_1_diffusion \
  --test marshak_wave_2_diffusion \
  --test marshak_wave_3_diffusion \
  --test marshak_wave_4_diffusion \
  --compiler gnu --build-type Release --verbose
```

## Output

The simulation writes two files (into `THUNDER_ARTIFACT_DIR` if set, otherwise the current working directory):

- `marshak_profile.txt` — whitespace-separated columns: `x` (cm), `Tgas` (K), `Trad` (K)
- `problem_number.txt` — the problem variant number (`1`–`4`)

## Analyze Results

### Quick Plot

Because `marshak_profile.txt` stores temperatures in **Kelvin**, convert to keV by dividing by `keV_K = 1.602176634e-9 / 1.380649e-16` (`≈ 1.16045e7 K/keV`):

```python
import numpy as np
import matplotlib.pyplot as plt

keV_K = 1.602176634e-9 / 1.380649e-16
data = np.loadtxt("regression_tests/cases/marshak_wave_1_diffusion/marshak_profile.txt")
x, Tgas, Trad = data[:, 0], data[:, 1] / keV_K, data[:, 2] / keV_K

plt.figure(figsize=(8, 5))
plt.plot(x, Tgas, 'b-', label="T_gas")
plt.plot(x, Trad, 'r--', label="T_rad")
plt.xlabel("x (cm)")
plt.ylabel("Temperature (keV)")
plt.title("Marshak Wave Problem 1")
plt.legend()
plt.savefig("marshak_wave.png")
plt.show()
```

### Compare with Analytical Solution

The regression checker `regression_tests/lib/check_marshak_wave.py` computes the self-similar analytical solution:

- **Problems 1–2**: ODE shooting method from Krief & McClarren (2024)
- **Problems 3–4**: Fitted profiles from Derei et al. (2024), Table III

### Use the Regression Plotter

```bash
python3 regression_tests/plot_results.py --test marshak_wave_1_diffusion
```

(Pass `--all` to plot all available regression cases into `regression_tests/plots/`.)

## Expected Results

- **Problem 1 (non-equilibrium)**: `T_rad` leads `T_gas`, with a clear non-equilibrium separation behind the front.
- **Problem 2 (equilibrium limit)**: `κ_P = κ_R` tightly couples radiation and matter so `T_gas ≈ T_rad`.
- **Problems 3–4 (inhomogeneous density)**: density gradients reshape wave propagation; Problem 4 uses a stretched grid near the divergent `x → 0` density profile.

## Pass Criteria

All four problems check `check_marshak_wave.py` with relative L1 error `<= 1%` (`1e-2`) for both `T_gas` and `T_rad`.

## Key Concepts Demonstrated

- Grey radiation diffusion (`Diffusion`, `RadiationStep`) with `no_hydro = true`
- Temperature- and density-dependent `PowerLawOpacity`
- Time-dependent `DiffusionSideBoundary` bath temperature
- Quasi-1D slab setup on a 3D `Voronoi3D` / `CartesianMesh` grid
- Self-similar analytical validation

## References

- Marshak, R. E. (1958). "Effect of radiation on shock wave behavior." *Phys. Fluids* 1, 24.
- Krief, M. & McClarren, R. G. (2024). *arXiv:2401.05138* — Self-similar non-equilibrium Marshak wave solutions.
- Derei, A. et al. (2024). *arXiv:2411.14891* — Non-uniform density Marshak wave benchmarks.
- Giron, J. F. et al. (2026). *arXiv:2601.05120*.
