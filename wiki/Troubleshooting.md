# Troubleshooting

## Build Issues

### Error: `Required config (-DCONFIG=...)`

**Cause:** CMake was invoked directly without `-DCONFIG=...`.

**Solution:** Use `build_rich.sh`:

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

### Error: `Test directory not found`

**Cause:** `--test_name=<name>` was not found under `runs/<name>` or at repo-relative `<name>`. Remember that the public repository only tracks `runs/sedov_3d/main.cpp`.

**Solution:** Pass `--test_name=sedov_3d` or a valid repo-relative path such as `--test_name=regression_tests/cases/sod_1d`.

### Missing Dependencies (Boost, HDF5, VTK, Fortran, OpenMP, Kokkos)

- **Boost:** Load your Boost module or export `BOOST_ROOT` / `BOOST_DIR`.
- **HDF5:** Load a C++ + HL HDF5 module (`libhdf5`, `libhdf5_hl`, `libhdf5_cpp`). If static archives (`.a`) are absent on your system, pass `--shared` (`-DDYNAMIC_LIBS=1`).
- **VTK:** Load VTK 9.x (9.3+ recommended; MPI builds require parallel VTK).
- **MPI symbols undefined or incoherent headers:** Ensure an MPI module matching your compiler family (`gnu` vs `intel`) is loaded before building an `*MPI` config (`config/select_mpi.cmake`). `build_rich.sh` automatically unsets `CPATH` so Intel oneAPI MPI headers do not shadow OpenMPI under `icpx`. If multiple MPI suites are on `PATH`, pass `-DRICH_MPI_WRAPPER_DIR=/path/to/mpi/bin` and/or `-DRICH_MPI_IMPLEMENTATION=OpenMPI|IntelMPI|MPICH`.
- **Intel Release illegal instructions (`RICH_INTEL_ARCH_FLAG`):** Intel Release builds default to `-march=core-avx2` on `x86_64`/`AMD64`; override with `-DRICH_INTEL_ARCH_FLAG=""` or `-DRICH_INTEL_ARCH_FLAG="-march=<target>"` for other CPUs.
- **Kokkos not found with `--with-gpu`:** Export `Kokkos_ROOT=/path/to/kokkos` (pointing to a CUDA or HIP Kokkos installation with `launch_compiler` support).
- **VOLT compile error in a GPU build:** Any `.cpp` file calling `VOLT::Stage` must `#include "VOLT/VOLT.hpp"` directly (not through a header) so `source/CMakeLists.txt` places it in `rich_stages` (`VOLT::volt`). Headers and host-only files should include `VOLT/Host.hpp`.

### Stale CMake Cache or Interrupted Build

`build_rich.sh` tracks source additions/removals, CMake file mtimes, `PATH`/`LD_LIBRARY_PATH`, and cleans zero-byte `.o` files automatically. To force a completely fresh build:

```bash
rm -rf build/<config>/   # or build/<config>/<subdir>/
./build_rich.sh <config> --test_name=sedov_3d
```

## Runtime Issues

### `UniversalError` Exception

RICH throws `UniversalError` with diagnostic context (message, cell index, coordinates, primitive/conserved fields) followed by an `addr2line`-symbolized stack trace. Wrap `simulation.step()` and `RoundGrid3D(...)` in `try/catch (UniversalError const& e)` and call `reportError(e)` to print full context. On large debug binaries, `addr2line` can consume ~2 GB per symbolizing process (only one process per node symbolizes at a time; others print `object@0xaddress`); set `RICH_SYMBOLIZE_STACK=0` to disable stack symbolization.

### Segmentation Fault / Memory Errors

1. Rebuild in Debug mode: `./build_rich.sh gnuDebug --test_name=<target> --build-subdir=dbg`
2. Enable sanitizers (ASan + UBSan + bounds): add `--with_asan`
3. Keep assertions in optimized builds: add `--assert` (`FORCE_ASSERT=1`)
4. Track per-cycle RSS growth: add `--memory_debug` or `--memory_profile`
5. For Monte Carlo crashes, build with `--mc_debug` (`STORM_DEBUG`) or `--mc_trace_debug=<N>` (`STORM_WITH_TRACING_HISTORY=<N>`)

### NaN or Inf Values

Common causes: negative density/pressure, extreme timestep, degenerate Voronoi cell, or an inappropriate EOS range.

- Lower the hydro CFL (e.g., `0.3` -> `0.15`).
- Check initial conditions ensure `pressure = eos.de2p(...)` consistently.
- Run with `gnuDebug` or `--assert` to trap the first invalid state.
- For stiff velocity-coupled grey diffusion, keep `RICH_RADIATION_MOMENTUM_POSITIVITY` at its default (`1`, enabled).

### Individual Timesteps Errors

- **`Individual timestep limit ... is below the configured time quantum`:** Lower `options.time_quantum` or raise `options.initial_bin` while keeping `initial_dt` fixed.
- **`Physics step 'radiation-mc' does not support individual timesteps`:** `RadiationMCStep` (IMC/DDMC) requires global timesteps; remove `EnableIndividualTimeSteps()`.
- **Collective option mismatch error:** All `RICH_INDIVIDUAL_*`, `RICH_RUNTIME_*`, `RICH_MG_INDIVIDUAL_PASSIVE_POLICY`, and `RICH_RADIATION_MOMENTUM_POSITIVITY` environment variables must have identical valid values on every MPI rank.
- **Debugging partial Voronoi builds:** Export `RICH_VERIFY_PARTIAL_BUILD=1` (or set `options.verify_partial_build = true`) to compare partial builds against full reference builds.

### GPU / VOLT / Threading Issues

- **Unexpected GPU-to-host copies or slowdowns:** Export `VOLT_TRACE=1` to print every host/device transfer, and ensure host read-only access takes `const VOLT::vector<T>&`.
- **Malformed `VOLT_CONFIG` errors:** VOLT intentionally throws if `VOLT_CONFIG` cannot be read or parsed; every non-comment line must contain four fields (`feature backend threads gpus`).
- **Feature didn't run on GPU:** Verify the binary was built with `--with-gpu`, `VOLT_CONFIG` is exported and points to a valid file, and note that STORM falls back to host transport for Compton scattering, polarization, `STORM_DEBUG`, or tracing runs (post-process runs with observers/external sources can still run DDMC resident events in the wave kernel while returning IMC and weight-split candidates to the host), while MadVoro runs `madvoro.geometry` on GPU only when `madvoro.build.subdomains` is disabled.
- **Shutdown crash on AMD HIP + OFI:** Call `VOLT::Finalize()` before `MPI_Finalize()` so Kokkos shuts down before the MPI/OFI runtime finalizes.
- **OpenMP threads spanning NUMA sockets or oversubscribing cores:** Run `runner/rich-runner check ...` to detect socket-spanning threads, idle GPUs, or mismatched MPI launchers before submitting to SLURM.
- **MACE Compton table rebuilds on every run:** Ensure the shipped master HDF5 table (`data/compton/mace_compton_master_128g_64T_12a.h5`) is accessible (or set `STORM_COMPTON_MASTER_TABLE`), keep `angleBins = 0` (or a divisor of 12) so `auto` mode collapses from HDF5 in milliseconds, or export `STORM_COMPTON_TABLE_DIR=/shared/cache/dir` when running in `STORM_COMPTON_TABLE_MODE=build` so `.tbl` caches are reused across runs.

### MPI Issues

- **`MPI_ABORT` on one rank:** Inspect `stderr` across all ranks (or SLURM `.err` logs) to find the originating rank's exception or assertion.
- **Serial vs. MPI differences:** Small floating-point differences are expected due to reduction/tessellation ordering. Large discrepancies usually indicate missing ghost synchronization, uninitialized variables, or load-balance migration missing a registered buffer (`simulation.addMigrationBuffer`).
- **OFI/RDMA unavailable in STORM:** `AUTO_RDMA` falls back to `P2P` automatically when hardware OFI providers (Slingshot CXI / InfiniBand verbs) are absent; software TCP/sockets are intentionally rejected by the RDMA engine.
- **SLURM job fails immediately:** Check `sinfo`, verify modules and `LD_LIBRARY_PATH` inside the batch script, or test submission with `runner/rich-runner submit job.json --dry-run` / `submit/rich-submit submit --dry-run spec.json`.

## Regression Test Issues

- **Inspecting failures:** THUNDER always retains artifacts under `regression_results/<timestamp>/<test_id>/` (`build.stderr.log`, `run.stdout.log`, `run.stderr.log`, `check.stdout.log`, `check.stderr.log`). Re-run a single case with:
  ```bash
  ./regression_tests/run_all.sh --test <test_id> --local --verbose
  ```
- **Re-running only failed tests or checks (and cleaning up):** Use `--rerun-failed`, `--recheck`, or `--clean-results`.
- **Missing Python packages for checkers/plotting:** Install `numpy`, `matplotlib`, `scipy`, and `h5py`.
- **Old CLI flags (`--config`, `--mpi-np`) fail:** THUNDER replaced them with `--compiler`, `--build-type`, `--with-mpi`, `--mode`, `--category`, `--partition`, and `--use-threads`. Run `./regression_tests/run_all.sh --help`.

## See Also

- [Build System](Build-System) -- Build flags and dependency discovery
- [GPU and Threading](GPU-and-Threading) -- VOLT/Kokkos diagnostics and `VOLT_CONFIG`
- [Running Regression Tests](Running-Regression-Tests) -- THUNDER CLI and debugging options
