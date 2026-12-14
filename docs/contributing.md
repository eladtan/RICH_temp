# Contributing to RICH

## Code Style

### C++

- **Standard:** C++17
- **Naming:** CamelCase for classes (`Simulation`, `HDSim3D`, `Voronoi3D`), `snake_case` or `camelCase` for functions and variables
- **Headers:** Include what you use; avoid heavy includes in headers
- **VOLT header split:** Source files (`.cpp`) that run `VOLT::Stage` loops must directly `#include "VOLT/VOLT.hpp"` (CMake detects this to compile them with `VOLT::volt` / Kokkos' `launch_compiler`). Headers and host-only `.cpp` files must include `"VOLT/Host.hpp"` instead so VTK/HDF5 headers never meet `nvcc`/`hipcc`.
- **Const correctness:** Use `const` for references that should not be modified (especially with `VOLT::vector`, where `const` host reads keep any GPU copy current)
- **Error handling:** Use `UniversalError` with diagnostic context for failures
- **Performance:** Avoid unnecessary allocations and copies in hot loops; pass large objects by `const` reference

### General Principles

- Validate inputs at function boundaries with actionable error messages
- Prefer deterministic behavior in numerical code
- Avoid silent fallbacks that mask data issues
- Keep changes minimal and localized

```cpp
// DO: explicit precondition with clear error
if (cells.empty()) {
    throw std::runtime_error("Cells list is empty in remap step");
}

// DON'T: silent fallback hiding bugs
if (cells.empty()) {
    return;
}
```

```cpp
// DO: pass large objects by const reference
double computeMass(const std::vector<ComputationalCell3D>& cells);

// DON'T: pass large containers by value
double computeMass(std::vector<ComputationalCell3D> cells);
```

### Bash Scripts

- Quote variable expansions: `"${VAR}"` not `$VAR`
- Validate arguments and fail with clear stderr messages
- Check required files/directories before use
- Use `set -euo pipefail` (or `set -u`) for strict mode

## Repository Structure

- **`source/`** — Core C++17 source code and embedded submodules (`VOLT`, `STORM`, `MadVoro`, `MadCart`, `MeshDecomposer3D`, `EasyHDF5`, `EasyRMA`, `mpi_utils`, `spatial_ds`, `VCL`, `planck_integral`)
- **`config/`** — CMake toolchain, flag, MPI, and dependency-discovery modules
- **`runs/`** — Public `runs/sedov_3d/main.cpp` example and git-ignored local run checkouts
- **`regression_tests/`** — THUNDER regression harness (`config.json`, `run_all.sh`, `THUNDER/` submodule), RICH test cases (`cases/`), and checker libraries (`lib/`)
- **`tests/`** — Component and unit tests (including `tests/newtonian/three_dimensional/individual_time_steps/`)
- **`runner/`** — `rich-runner` GUI/CLI SLURM job configurator (source-scanned VOLT features)
- **`submit/`** — `rich-submit` GUI/CLI SLURM submitter (manifest-driven features)
- **`docs/`** & **`wiki/`** — User, architecture, radiation, and regression documentation
- **`examples/`** — Additional example drivers
- **`analytic/`** — Analytical reference solutions (Python)
- **`data/`** — Reference data (EOS tables, STA, Lane-Emden)
- **`analysis_files/`** — FMM trace and diagnostic scripts
- **`visualisation/`** — Visualization scripts (Python, MATLAB)
- **`scripts/`** — Development and operational helpers

## Adding a New Local Simulation

The public repository tracks only `runs/sedov_3d/main.cpp`. Other directories under `runs/` are local and ignored; reusable public validation belongs under `regression_tests/cases/`.

1. Create a directory under `runs/your_simulation/`
2. Write `main.cpp` following [Simulation Setup](user-guide/simulation-setup.md)
3. Build and test:
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=your_simulation
   ```

## Adding a New Regression Test

RICH uses [THUNDER](../regression_tests/THUNDER/README.md) with automatic metadata discovery — no central registry needs to be edited:

1. Create `regression_tests/cases/your_test/test.cpp` (or `main.cpp`).
2. Create `regression_tests/cases/your_test/REGRESSION_INFO` declaring the test metadata:
   ```bash
   TEST_ID="your_test"
   TAGS="serial"                   # serial, mpi, or "serial mpi"
   CATEGORY="code_correctness"     # physics or code_correctness
   BUILD_TEST_NAME="regression_tests/cases/your_test"
   RUN_DIR_REL="regression_tests/cases/your_test"
   RUN_COMMAND="\"${RICH_BIN}\""
   CHECK_FUNCTION="check_your_test_case"
   SLURM_TIME_LIMIT="00:30:00"
   ```
3. Add `check_your_test_case` to `regression_tests/lib/regression_checks.sh` (and any Python helper under `regression_tests/lib/`).
4. Verify discovery and run the test:
   ```bash
   ./regression_tests/run_all.sh --list-tests | grep your_test
   ./regression_tests/run_all.sh --test your_test --compiler gnu --build-type Release --verbose
   ```
   Add `--local` if running outside a SLURM cluster.

See [Regression Tests Overview](regression-tests/overview.md) and [Running Tests](regression-tests/running-tests.md) for all metadata fields and runner options.

## Adding a New Physics Module

1. Identify the appropriate abstract interface:
   - `PhysicsStep` (`HydroStep`, `LagrangianHydroStep`, `RadiationStep`, `RadiationMCStep`, or custom step) for top-level `Simulation` operators
   - `EquationOfState` for a new EOS
   - `SourceTerm3D` / `Acceleration3D` for external forces or self-gravity backends
   - `PointMotion3D` for mesh motion strategies
   - `CellUpdater3D` / `ExtensiveUpdater3D` for state updates
   - `RadiationDriver` for diffusion radiation solvers
2. Implement the interface in a `.hpp`/`.cpp` pair under the appropriate `source/` subdirectory (remember `source/CMakeLists.txt` discovers `.cpp`/`.c` files recursively, and `build_rich.sh` automatically re-runs CMake when source files are added or removed).
3. If your module introduces a new VOLT feature name, consider documenting it in `submit/features/*.json` (run `submit/rich-submit features --check` and `runner/rich-runner features` to inspect discovered features).
4. Add a regression test under `regression_tests/cases/` validating the new physics.
5. Update documentation under `docs/` and `wiki/`.

## Build and Test Workflow

Before submitting changes:

1. **Build cleanly** with at least one configuration:
   ```bash
   ./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
   ```
2. **Run relevant regression tests:**
   ```bash
   # Quick targeted verification
   ./regression_tests/run_all.sh --test sod_1d --local --verbose

   # Serial correctness and physics cases
   ./regression_tests/run_all.sh --mode serial --verbose
   ```
3. **For major physics or MPI changes**, run the relevant MPI and dual-mode tests (note that `--mode mpi` / `--mode serial_then_mpi` includes 128–512 rank cluster tests; filter with `--category` or `--test` when appropriate):
   ```bash
   ./regression_tests/run_all.sh --category code_correctness --mode serial_then_mpi --verbose
   ```
4. **If changing VOLT, `runner/`, or `submit/`**, also run their dedicated tests:
   ```bash
   ./regression_tests/THUNDER/run_all.sh \
     --thunder-config source/utils/VOLT/regression_tests/config.json
   python3 -m unittest discover -s runner/tests
   python3 -m unittest discover -s submit/tests
   ```
5. **Report** which configurations and tests were run and their outcomes.

## Documentation

When changing user-facing behavior (build flags, CMake variables, runtime environment variables, test options, or run workflows):

- Update `README.md`
- Update the relevant pages under `docs/` (and `runner/README.md` / `submit/README.md` if applicable)
- Keep `wiki/` pages synchronized with `docs/`
- Keep commands copy-pasteable and aligned with `build_rich.sh` and `regression_tests/run_all.sh`
- Prefer concrete examples over abstract descriptions
- State clearly when behavior differs by compiler (GNU vs Intel), architecture (x86-64 vs aarch64), execution mode (serial vs OpenMP vs GPU vs MPI), or cluster environment

## Git Workflow

- Work on a feature branch: `git checkout -b feature/my-feature`
- Keep commits focused and well-described
- Keep submodule gitlinks synchronized if changing any submodule under `source/` or `regression_tests/THUNDER`
- Test before pushing and open a merge request for review
