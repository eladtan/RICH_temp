# Troubleshooting

## Build Issues

### Error: "Required config (-DCONFIG=...)"

**Cause:** The `CONFIG` variable was not passed to CMake.

**Solution:** Use `build_rich.sh` instead of calling CMake directly:

```bash
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

### Error: "`-DBOOST_DIR` was not given... neither `BOOST_DIR` nor `BOOST_ROOT`..."

**Cause:** Boost location is not set in `BOOST_DIR` or `BOOST_ROOT` (`config/find_Boost.cmake` does not scan `LD_LIBRARY_PATH`).

**Solution:** Load your Boost module or export `BOOST_ROOT` / `BOOST_DIR`:

```bash
ml boost/1.78.0                 # site-specific module example
# or:
export BOOST_ROOT=/path/to/boost
```

### Error: "No HDF5 installation found" or "Multiple distinct HDF5 installations found"

**Cause:** `config/find_HDF5.cmake` scans `LD_LIBRARY_PATH` for entries containing `/hdf5` or `/HDF5` (unless `HDF5_DIRECTORY` is set) and fails if zero or more than one distinct installation is present.

**Solution:** Load exactly one HDF5 module (with C, HL, and C++ libraries) and inspect `LD_LIBRARY_PATH`:

```bash
ml hdf5/1.14.2/gcc/12.3.0_cxx   # site-specific module example
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -i hdf5
```

### Error: "No VTK installation found" or VTK / OpenMPI ABI mismatch

**Cause:** `config/find_VTK.cmake` locates VTK from `VTK_DIRECTORY` or `LD_LIBRARY_PATH`, and in MPI builds validates that `VTK::ParallelMPI` matches the selected MPI implementation (e.g., rejecting `libmpi.so.12` when building with OpenMPI).

**Solution:** Load a VTK module built with the same compiler and MPI implementation as your RICH build (and verify only one VTK path is in `LD_LIBRARY_PATH`).

### Error: "No coherent MPI wrapper suite matches ..." or "MPI headers and libraries are incoherent"

**Cause:** `config/select_mpi.cmake` checks `PATH` for a coherent MPI suite (`mpicc`/`mpicxx`/`mpifort` or Intel MPI wrappers) whose C++ backend matches the selected compiler family (`g++` for `gnu*`, `icpx` for `intel*`), and verifies header/library coherence. Mixing Intel OneAPI and OpenMPI modules or stale `CPATH` entries can cause mismatches.

**Solutions:**
1. Load an MPI module matching your compiler family (`gnu` vs `intel`).
2. `build_rich.sh` automatically unsets `CPATH`; if invoking CMake directly, unset `CPATH` first.
3. Override explicitly if multiple MPI suites are on `PATH`: pass `-DRICH_MPI_WRAPPER_DIR=/path/to/mpi/bin` and/or `-DRICH_MPI_IMPLEMENTATION=OpenMPI|IntelMPI|MPICH`.

### Error when building with `--with-gpu` (Kokkos / VOLT)

**Common causes & solutions:**
- **Kokkos not found (`find_package(Kokkos CONFIG REQUIRED COMPONENTS launch_compiler)` failed):** Export `Kokkos_ROOT=/path/to/kokkos` (pointing at a CUDA or HIP Kokkos installation built with `launch_compiler`) before running `./build_rich.sh ... --with-gpu`.
- **Compile error in a file using `VOLT::Stage`:** On separate-memory GPU builds, every `.cpp` file that runs `VOLT::Stage` loops must directly `#include "VOLT/VOLT.hpp"` so `source/CMakeLists.txt` compiles it in the `rich_stages` target with `VOLT::volt`. Headers and host-only files should include `"VOLT/Host.hpp"`.
- **HIP / ROCm `libomp.so` or `libstdc++` mismatch:** Ensure `CMAKE_CXX_COMPILER` is the GNU host compiler matching your cluster modules; `source/CMakeLists.txt` forwards `--gcc-install-dir` and `libomp.so` rpath automatically for HIP builds.

### Intel Release build fails or produces illegal instructions (`RICH_INTEL_ARCH_FLAG`)

**Cause:** `config/compiler_flags.cmake` sets `RICH_INTEL_ARCH_FLAG` to `-march=core-avx2` by default on `x86_64`/`AMD64` (and empty on other architectures).

**Solution:** Override or clear the flag for a different target CPU, e.g. `-DRICH_INTEL_ARCH_FLAG=""` or `-DRICH_INTEL_ARCH_FLAG="-march=sapphirerapids"`.

### Build fails after changing source files or "No rule to make target"

**Cause:** Stale CMake cache or interrupted build artifacts.

**Solution:** `build_rich.sh` normally detects added/removed `.cpp`/`.c`/`.cxx`/`.f90` files, CMake edits, and `PATH`/`LD_LIBRARY_PATH` changes (and removes zero-byte `.o` files), but you can always force a clean rebuild:

```bash
rm -rf build/gnuReleaseMPI/
./build_rich.sh gnuReleaseMPI --test_name=sedov_3d
```

## Runtime Issues

### Segmentation fault / core dumped

**Possible causes:**
- Array out-of-bounds access (often from degenerate mesh cells)
- Invalid mesh geometry (overlapping points or points outside domain)
- Memory exhaustion

**Debugging steps:**
1. Build with Debug config: `./build_rich.sh gnuDebug --test_name=<run>`
2. Build with AddressSanitizer/UBSan: `./build_rich.sh gnuDebug --test_name=<run> --with_asan`
3. Run under GDB: `gdb ./build/gnuDebug/rich`
4. Check stdout/stderr for a `UniversalError` report.

### `UniversalError` exception and stack symbolization memory

RICH throws `UniversalError` with diagnostic context (error message, variable names/values, cell indices, coordinates, and field values). Check stdout for `reportError` output to identify the failing cell and condition.

The report ends with a stack trace symbolized by `addr2line`, which can need about 2 GB on a large debug binary. When many ranks report at once (a collective error), only one process per node symbolizes at a time; the others print each frame as `object@0xaddress`, which `addr2line -C -f -e object 0xaddress` resolves later. Set `RICH_SYMBOLIZE_STACK=0` to skip symbolization altogether.

### VOLT / GPU runtime errors (`VOLT_CONFIG`, HIP + OFI)

- **`VOLT: cannot read VOLT_CONFIG file ...` or parse error:** VOLT intentionally throws rather than silently ignoring a malformed `VOLT_CONFIG`. Every non-comment line must have four fields: `feature backend threads gpus`.
- **Feature configured as `gpu` still runs on CPU:** Check that the binary was built with `--with-gpu` (`VOLT_WITH_KOKKOS=ON`). Without Kokkos, `gpu` features fall back to host OpenMP threads. Export `VOLT_TRACE=1` to confirm host↔device transfers.
- **Crash during shutdown on AMD HIP + OFI:** Call `VOLT::Finalize()` before `MPI_Finalize()` on HIP+OFI systems so Kokkos tears down before the MPI/OFI runtime finalizes.

### MACE Compton table not found

**Cause:** Multigroup Compton runs using precomputed MACE tables need the table directory when not configured explicitly in code.

**Solution:** Export `STORM_COMPTON_TABLE_DIR=/path/to/compton_tables` before launching.

### NaN or Inf values in output

**Possible causes:**
- Negative pressure or density (unphysical state)
- Division by zero in EOS calculations
- Timestep too large or degenerate Voronoi cells (zero volume)

**Solutions:**
1. Reduce the CFL number (e.g., from `0.3` to `0.1`)
2. Check initial conditions and EOS validity range
3. Enable Debug assertions (`gnuDebug` or `--assert`) to catch the failure early
4. In grey diffusion runs with strong velocity coupling, ensure `RICH_RADIATION_MOMENTUM_POSITIVITY` is left at its default (`1`, enabled)

### Simulation runs very slowly

**Possible causes:**
- Debug configuration instead of Release
- Thread oversubscription (e.g., MPI ranks × `OMP_NUM_THREADS` exceeding node cores, or threads spanning NUMA sockets)
- Too few or too many cells per MPI rank, or AMR producing excessive cells
- Very small global timestep driven by a small fraction of cells

**Solutions:**
1. Use Release builds (`gnuReleaseMPI` or `intelReleaseMPI`)
2. Validate rank/thread/NUMA layout with `runner/rich-runner check` and set `OMP_PROC_BIND=close OMP_PLACES=cores`
3. Profile hot phases with `--timing`, `RICH_INDIVIDUAL_PERF_TRACE=1`, `RICH_FMM_TRACE=1`, `MADVORO_LB_TIMING=1`, VTune, or ROCTx
4. For multi-scale 3D hydro + gravity + diffusion problems, consider [Individual Timesteps](user-guide/individual-timesteps.md)

### Simulation hangs (no output, no crash)

**Possible causes:**
- MPI deadlock (mismatched collectives or sends/receives, or inconsistent rank-agreed environment variables)
- SLURM job still queued (`PD`)
- Filesystem/NFS hang

**Solutions:**
1. Check SLURM queue: `squeue -u "$USER"`
2. Inspect live job stats: `sstat <job_id>`
3. Cancel and inspect logs: `scancel <job_id>`

## MPI Issues

### "MPI_ABORT was invoked on rank ..."

**Cause:** One rank encountered a fatal error (I/O error, assertion failure, invalid collective env var, or `UniversalError`) and called `MPI_Abort`.

**Solution:** Check stderr for the failing rank's message.

### Different results in serial vs MPI

Small differences (`< 1e-10` relative) can occur from floating-point reduction ordering. Larger differences may indicate load-balancing or ghost-exchange bugs, parallel I/O races, or uninitialized variables. Run the relevant code-correctness tests (e.g., `amr_random`, `root/voronoi_volume`, `fmm_gravity_mpi`) to isolate the subsystem.

### SLURM job fails immediately

**Check:**
1. Is the partition valid and up? `sinfo -p <partition>`
2. Are enough nodes available and within your QOS/account limits? `sinfo -N` (or run `runner/rich-runner partitions` and `runner/rich-runner check`)
3. Is the binary executable? `ls -la build/gnuReleaseMPI/rich`
4. Are the right modules and `LD_LIBRARY_PATH` loaded inside the batch script?

## Regression Test Issues

### "missing or stale ..._profile.txt"

**Cause:** The simulation did not produce the expected output file, or its timestamp predates the run start (e.g., NFS clock skew or cache lag).

**Solutions:**
1. Run with `--verbose` to inspect simulation output
2. Check `regression_results/<timestamp>/<test_id>/run.stderr.log` and `check.stderr.log`
3. Re-run just the checker with `./regression_tests/run_all.sh --recheck`

### "fatal marker found in stdout/stderr"

**Cause:** The checker detected keywords such as `Segmentation fault`, `UniversalError`, or `Aborted` in stdout/stderr.

**Solution:** Inspect `regression_results/<timestamp>/<test_id>/run.stdout.log` and `run.stderr.log` for the root cause.

### Python checker fails: "ModuleNotFoundError: numpy"

**Cause:** Required Python analysis packages are not installed in the active `python3` environment.

**Solution:**

```bash
pip3 install numpy matplotlib scipy h5py
```

### Managing regression test artifacts and re-running failures

THUNDER **always retains** logs and metadata under `regression_results/<timestamp>/<test_id>/` (the legacy `--keep-artifacts` flag is accepted as a compatibility no-op):

```bash
# Re-run checkers on the latest artifacts without re-executing simulations
./regression_tests/run_all.sh --recheck

# Re-run only the tests that failed in the latest campaign
./regression_tests/run_all.sh --rerun-failed

# Remove old regression artifacts
./regression_tests/run_all.sh --clean-results
```
