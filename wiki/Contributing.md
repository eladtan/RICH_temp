# Contributing to RICH

## Code Style

### C++17

- **Standard:** C++17 (`-std=c++17`, strict warnings in `config/compiler_flags.cmake`, `-Werror=return-type`)
- **Naming:** CamelCase for classes (`Simulation`, `HDSim3D`, `Voronoi3D`), camelCase or snake_case for functions and variables
- **Headers:** Include what you use; keep `VOLT/VOLT.hpp` strictly in `.cpp` files that run `VOLT::Stage` kernels (headers and host-only files include `VOLT/Host.hpp` so GPU builds split cleanly between `VOLT::volt` and `VOLT::volt_host`)
- **Const correctness:** Pass large objects by `const&` and take `const` references to `VOLT::vector` when only reading on the host so GPU residency is not invalidated
- **Error handling:** Throw `UniversalError` (with named diagnostic fields) or standard exceptions with clear messages; validate collective MPI options on all ranks before proceeding
- **Determinism:** Preserve deterministic behavior across thread counts and avoid silent fallbacks that hide invalid states

### Bash Scripts

- Quote variable expansions (`"${VAR}"`)
- Validate arguments and fail loudly on stderr
- Use strict mode (`set -euo pipefail` or `set -u`) where appropriate

## Repository Structure

| Path | Contents |
|------|----------|
| `source/` | Core 3D/2D/1D C++17 hydrodynamics, gravity (Barnes-Hut & FMM), diffusion radiation, post-processing, and submodules (`VOLT`, `MadVoro`, `MadCart`, `MeshDecomposer3D`, `STORM`, `mpi_utils`, `spatial_ds`, `EasyRMA`, `EasyHDF5`, `vcl`, `planck_integral`) |
| `runs/` | Public runnable example (`runs/sedov_3d/main.cpp`); local user runs are ignored by Git |
| `regression_tests/` | THUNDER-orchestrated regression suite (`run_all.sh`, `config.json`, `cases/`, `lib/`, `THUNDER/`) |
| `tests/` | Standalone unit tests (including `tests/newtonian/three_dimensional/individual_time_steps/`) |
| `config/` | CMake compiler, MPI, and dependency-discovery modules |
| `submit/` | `rich-submit` manifest-based SLURM/VOLT planner (`submit/README.md`, `submit/features/*.json`) |
| `runner/` | `rich-runner` source-scanning SLURM/VOLT planner (`runner/README.md`) |
| `analytic/` | Analytical reference solvers (Python: Riemann, Sedov-Taylor, oblique shock) |
| `data/` | Reference EOS tables (`data/EOS/`), STA opacities (`data/STA/`), and Lane-Emden profiles |
| `visualisation/` | Python and MATLAB visualization helpers |
| `docs/` & `wiki/` | Documentation and synchronized GitHub/GitLab wiki pages |

## Adding a New Local Simulation

The public repository tracks only `runs/sedov_3d/main.cpp`. Local run directories under `runs/` are ignored by Git; reusable public validation belongs under `regression_tests/cases/`:

1. Create `runs/<my_simulation>/main.cpp` following [Simulation Setup](Simulation-Setup).
2. Build and test:
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=<my_simulation>
   ```

## Adding a New Regression Test

RICH uses **THUNDER** (`regression_tests/THUNDER/`) for test discovery, building, execution, and checking:

1. Create `regression_tests/cases/<your_test>/test.cpp` producing lightweight text metrics or profiles.
2. Add a case-local `regression_tests/cases/<your_test>/REGRESSION_INFO` file specifying `TEST_ID`, `CATEGORY` (`physics` or `code_correctness`), `TAGS` (`serial`, `mpi`, or `serial mpi`), `BUILD_TEST_NAME`, `RUN_DIR_REL`, `RUN_COMMAND`, `CHECK_FUNCTION`, and optional `BUILD_ARGS` / `SLURM_*` settings.
3. Add the validation function in `regression_tests/lib/regression_checks.sh` (or a case-local Python check script).
4. Verify discovery and execution:
   ```bash
   ./regression_tests/run_all.sh --list-tests | grep <your_test>
   ./regression_tests/run_all.sh --test <your_test> --local --verbose
   ```

See [Regression Tests Overview](Regression-Tests-Overview) for complete `REGRESSION_INFO` schema details.

## Adding a New Physics Module or VOLT Feature

1. Implement the relevant abstract interface (`PhysicsStep`, `EquationOfState`, `SourceTerm3D` / `Acceleration3D`, `PointMotion3D`, `CellUpdater3D`, `RadiationDriver`, `Ghost3D`, etc.) under `source/`.
2. If you add a new `VOLT::Stage` or `VOLT::HostParallelFor` feature string, declare it in `submit/features/<project>.json` and verify with `submit/rich-submit features --check` (and `runner/rich-runner features --locations`).
3. Add a focused unit or regression test validating the new capability.
4. Keep `README.md`, `docs/`, and `wiki/` synchronized.

## Build and Test Checklist

Before opening a merge request:

1. **Compile cleanly** with `build_rich.sh`:
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
   ```
2. **Run relevant regression tests** (and unit tests for the touched subsystem):
   ```bash
   ./regression_tests/run_all.sh --mode serial --verbose
   ```
3. **For core physics, MPI, or mesh changes**, run the MPI suite as well:
   ```bash
   ./regression_tests/run_all.sh --with-mpi --verbose
   ```
4. **If touching `submit/` or `runner/`**, run their unit tests:
   ```bash
   python3 -m unittest discover -s submit/tests
   python3 -m unittest discover -s runner/tests
   ```
5. **Report** the exact commands run and their outcomes in the merge request.

## Git Workflow

- Create a topic branch from `master`, keep commits focused, avoid committing build artifacts or local `runs/*` directories, and submit a merge request on GitLab for review.
