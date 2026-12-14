# Example: 3D Sedov Blast Wave

`runs/sedov_3d/main.cpp` is the runnable example tracked in the public repository. It implements the 3D Sedov-Taylor point explosion on a moving Voronoi mesh using the modern `Simulation` + `HydroStep` orchestration API, and shares its core physics setup with the `sedov_3d_mpi` regression test (`regression_tests/cases/sedov_3d_mpi/test.cpp`, which adds test-harness and individual-timestep environment overrides).

## Physics and Setup

From `runs/sedov_3d/main.cpp`:

| Parameter | Value |
|-----------|-------|
| Domain | Cubic box `[-1, 1]^3` |
| Mesh points | `100,000` (serial / 1 rank); `5,000,000` (multi-rank MPI), relaxed with 10 iterations of `RoundGrid3D` |
| EOS | `IdealGas(5.0 / 3.0)` |
| Inner region (`r < 0.1`) | `density = 1`, `internal_energy = 8e5`, `velocity = (0, 0, 0)` |
| Outer region (`r >= 0.1`) | `density = 1`, `internal_energy = 0.1`, `velocity = (0, 0, 0)` |
| Solver | `Hllc3D` Riemann solver, `LinearGauss3D` with `RigidWallGenerator3D`, `ConditionActionFlux1` (`IsBoundaryFace3D` -> `RigidWallFlux3D`, `IsBulkFace3D` -> `RegularFlux3D`) |
| Mesh motion | `Lagrangian3D` wrapped by `RoundCells3D` |
| Time stepping | `CourantFriedrichsLewy(0.3, 1.0, force)`, `HydroStep::TIMEADVANCE_2` inside `Simulation` |
| Load balancing (MPI) | `simulation.PresetLoadBalance("hydro")` |
| Final time | `t = 0.0075` |

## Compile

From the repository root:

```bash
# Serial build
./build_rich.sh gnuRelease --test_name=sedov_3d

# MPI build
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

## Run

### Serial (100,000 points)

```bash
cd runs/sedov_3d
../../build/gnuRelease/rich
```

### MPI (5,000,000 points)

Because a multi-rank run initializes five million mesh points, submit it through SLURM on an allocation sized for that workload:

```bash
cd runs/sedov_3d
sbatch --wait --exclusive --partition=<partition> --ntasks=128 \
  --wrap "mpirun -np 128 ../../build/gnuReleaseMPI/rich"
```

## Output

When executed from `runs/sedov_3d/`, the program bins cells into 500 volume-weighted radial bins and writes `sedov_profile.txt` with four columns:

```text
r   density   pressure   radial_velocity
```

It does not write HDF5 snapshots (generated text outputs under `runs/sedov_3d/` are ignored by Git).

## Validation Against the Exact Solution

The analytical Sedov-Taylor ODE solution is implemented in `analytic/sedov_taylor.py` and checked by `regression_tests/lib/check_sedov_exact.py`. Run the regression case via THUNDER:

```bash
./regression_tests/run_all.sh --with-mpi --test sedov_3d_mpi --verbose
```

The regression case uses `regression_tests/cases/sedov_3d_mpi/test.cpp` and validates relative L1 errors in density, pressure, and radial velocity against the analytical profile. Plot the comparison with:

```bash
python3 regression_tests/plot_results.py --test sedov_3d_mpi
```

## See Also

- [Simulation Setup](Simulation-Setup) -- Full code walkthrough of `runs/sedov_3d/main.cpp`
- [Hydrodynamics](Hydrodynamics) -- Godunov finite-volume scheme and `HydroStep`
- [Regression Test Catalog](Regression-Test-Catalog) -- Pass criteria for `sedov_3d_mpi`
