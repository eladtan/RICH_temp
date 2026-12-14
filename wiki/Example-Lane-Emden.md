# Example: Lane–Emden Star with Self-Gravity

This walkthrough demonstrates a 3D self-gravitating polytropic star in hydrostatic equilibrium, testing the coupling between moving-mesh hydrodynamics and RICH's parallel self-gravity solver.

## Physics

The Lane–Emden equation describes the hydrostatic equilibrium of a self-gravitating polytropic gas sphere. For polytropic index `n = 3/2` (a fully convective star with adiabatic index `γ = 5/3`), the density profile is:

```text
ρ(r) = ρ_c * θ(ξ)^n,    ξ = r / α,    α = R / ξ_1
```

where `θ(ξ)` solves:

```text
(1/ξ²) d/dξ (ξ² dθ/dξ) = -θ^n,    θ(0) = 1,  θ'(0) = 0
```

In exact equilibrium, gravity balances pressure gradients and the density profile remains stationary over time.

## Configuration

From `regression_tests/cases/lane_self_gravity/test.cpp` and its `REGRESSION_INFO`:

| Parameter | Value |
|-----------|-------|
| Polytrope index | `n = 3/2` |
| Equation of state | `IdealGas(5.0 / 3.0)` |
| Stellar radius / mass / `G` | `R = 7e10 cm`, `M = 2e33 g`, `G = 6.674e-8` (CGS) |
| Domain box | `[-2R, 2R]^3` |
| Mesh points | `2,000,000` default (`RICH_TEST_POINT_COUNT`), layered with `RandSphereR` + `RandSphereR2` and smoothed with 10 `RoundGrid3D` iterations |
| Lane–Emden tables | `data/xsi32.txt`, `data/theta32.txt` |
| Gravity | `GravityAcceleration3D(0.7, true, G)` (quadrupole Barnes–Hut via `DistributedGravityCalculator` / `GravityTree`) wrapped in `ConservativeForce3D` |
| Mesh motion | `Lagrangian3D` + `RoundCells3D` |
| Hydro integrator | `Simulation` + `HDSim3D` + `HydroStep(sim, HydroStep::TIMEADVANCE_2)`, `CourantFriedrichsLewy(0.25, 1, force)` |
| Final time | `5000 s` default (`RICH_TEST_FINAL_TIME`) |
| Regression MPI size | `128` tasks (`8` nodes in `REGRESSION_INFO`) |

An FMM self-gravity counterpart (`lane_self_gravity_fmm`) using `FastMultipoleAcceleration3D` (`P = 3`, `theta = 0.9`) lives in `regression_tests/cases/lane_self_gravity_fmm/`. See [FMM Gravity](FMM-Gravity).

### Initial Conditions

Initial density and pressure are interpolated from `../../../data/xsi32.txt` and `../../../data/theta32.txt` relative to `regression_tests/cases/lane_self_gravity/`:

```cpp
auto xsi = read_vector("../../../data/xsi32.txt");
auto theta = read_vector("../../../data/theta32.txt");
double const alpha = R / xsi.back();
double const rho_c = M / (4 * M_PI * alpha * alpha * alpha * 2.714);
double const K = G * alpha * alpha * 4 * M_PI / ((1.5 + 1.0) * std::pow(rho_c, 1.0 / 1.5 - 1.0));

for (size_t i = 0; i < Nlocal; ++i) {
    double r = abs(tess.GetMeshPoint(i));
    double rho = (r < R)
        ? std::max(rho_c * std::pow(LinearInterpolation(xsi, theta, r / alpha), 1.5), 1e-5)
        : rho_c * std::pow(theta.back(), 1.5);
    cells[i].density = rho;
    cells[i].pressure = K * std::pow(rho, 5.0 / 3.0);
    cells[i].internal_energy = eos.dp2e(rho, cells[i].pressure,
                                        cells[i].tracers, ComputationalCell3D::tracerNames);
}
```

## Build

Load your cluster's compiler and MPI modules, then build from the repository root:

```bash
./build_rich.sh gnuReleaseMPI --test_name=regression_tests/cases/lane_self_gravity
```

## Run

### Via Regression Framework (recommended)

```bash
./regression_tests/run_all.sh --test lane_self_gravity --with-mpi --verbose
```

### Manual SLURM Submission

Launch from `regression_tests/cases/lane_self_gravity/` so relative paths to `data/xsi32.txt` and `data/theta32.txt` resolve:

```bash
cd regression_tests/cases/lane_self_gravity
sbatch --wait --exclusive --partition=<partition> --ntasks=128 \
  --wrap "mpirun -np 128 ../../../build/gnuReleaseMPI/rich"
```

For quick lower-resolution tests, override `RICH_TEST_POINT_COUNT` and `RICH_TEST_FINAL_TIME` in the environment.

## Output

Written into `THUNDER_ARTIFACT_DIR` if set, otherwise the current working directory:

- `lane_gravity_metrics.txt` — key–value summary including `final_metric` (volume-weighted mean absolute density deviation over cells with `density > 1e-2`), `pass` (`0` or `1`), `final_time`, `cycles`, `mode`, and global mass/energy totals
- `lane_profile.txt` — 300 volume-weighted radial bins with three columns: `r`, `density`, `density_analytic`

## Analyze Results

### Plot Density Profile

```python
import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("regression_tests/cases/lane_self_gravity/lane_profile.txt")
r, density, density_analytic = data[:, 0], data[:, 1], data[:, 2]

plt.figure(figsize=(8, 5))
plt.plot(r, density, 'b.', markersize=2, label="Simulation")
plt.plot(r, density_analytic, 'r-', label="Analytic Lane-Emden")
plt.xlabel("Radius (cm)")
plt.ylabel("Density (g/cm³)")
plt.title("Lane-Emden Star (n = 3/2) - Density Profile")
plt.legend()
plt.savefig("lane_profile.png")
plt.show()
```

### Use the Regression Plotter

```bash
python3 regression_tests/plot_results.py --test lane_self_gravity
```

## Expected Results and Pass Criteria

| Metric | Threshold |
|--------|-----------|
| `\|final_metric\|` | `< 0.04` (`4e-2`) |
| `pass` | `1` |

## References

- Lane, J. H. (1870). "On the theoretical temperature of the Sun." *Am. J. Sci.* 50, 57–74.
- Emden, R. (1907). *Gaskugeln*. Teubner.
- Chandrasekhar, S. (1939). *An Introduction to the Study of Stellar Structure*. University of Chicago Press.

## See Also

- [Gravity](Gravity) -- Barnes-Hut, FMM, multipole, and TDE gravity solvers
- [FMM Gravity](FMM-Gravity) -- Distributed Fast Multipole Method (`lane_self_gravity_fmm`)
- [Regression Test Catalog](Regression-Test-Catalog) -- Pass criteria for `lane_self_gravity` and `lane_self_gravity_fmm`
