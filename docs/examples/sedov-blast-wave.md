# Example: 3D Sedov Blast Wave

`runs/sedov_3d/main.cpp` is the public 3D hydrodynamics example tracked in the repository. It shares the same physics and mesh setup as the validated regression case `regression_tests/cases/sedov_3d_mpi/test.cpp` (which additionally supports optional environment-variable overrides for point count and individual-timestep testing).

## Setup

- **Domain**: cubic box `[-1, 1]^3` with rigid-wall boundaries (`RigidWallGenerator3D`, `RigidWallFlux3D`)
- **Mesh points**: `100,000` (`1e5`) in serial (`world_size == 1`); `5,000,000` (`5e6`) for multi-rank MPI (`world_size > 1`), generated via `RandRectangular` and smoothed with 10 iterations of `RoundGrid3D`
- **Equation of state**: `IdealGas(5.0 / 3.0)`
- **Initial conditions**: zero velocity, `density = 1.0` everywhere, specific internal energy `8e5` for `r < 0.1` and `0.1` outside
- **Solver stack**: moving `Voronoi3D` mesh with `Lagrangian3D` + `RoundCells3D`, `LinearGauss3D` reconstruction, `Hllc3D` via `ConditionActionFlux1`, `ConditionExtensiveUpdater3D`, `DefaultCellUpdater`, `ZeroForce3D`, `CourantFriedrichsLewy(0.3, 1.0, force)`, driven by `Simulation` + `HDSim3D` + `HydroStep(sim, HydroStep::TIMEADVANCE_2)` (with `PresetLoadBalance("hydro")` in MPI builds)
- **Final simulation time**: `0.0075`

## Compile

From the repository root:

```bash
# Serial
./build_rich.sh gnuRelease --test_name=sedov_3d

# MPI
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

These commands compile the executable to `build/gnuRelease/rich` or `build/gnuReleaseMPI/rich`; they do not run it.

## Run

For a serial run:

```bash
cd runs/sedov_3d
../../build/gnuRelease/rich
```

The multi-rank MPI setup uses 5,000,000 mesh points, so launch it inside an appropriately sized batch allocation (for example, `mpirun -np <N> ../../build/gnuReleaseMPI/rich` under SLURM).

## Output

The program writes `sedov_profile.txt` in the current working directory. It contains up to 500 volume-weighted radial bins with four whitespace-separated columns:

1. radius
2. density
3. pressure
4. radial velocity

The example does not write HDF5 snapshots.

## Regression validation

The regression suite (`regression_tests/cases/sedov_3d_mpi/`, configured for 128 MPI tasks) compares `sedov_profile.txt` against the Sedov–Taylor self-similar solution using `regression_tests/lib/check_sedov_exact.py`:

```bash
./regression_tests/run_all.sh --test sedov_3d_mpi --with-mpi --verbose
```

To plot the resulting profile against the analytical solution:

```bash
python3 regression_tests/plot_results.py --test sedov_3d_mpi
```
