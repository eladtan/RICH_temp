# Regression Test Catalog

This catalog documents every regression test registered with RICH's unified THUNDER runner (`./regression_tests/run_all.sh --list-tests`), along with the standalone VOLT regression suite, CTest/MPI communication tests, manual verification harnesses, and C++ unit tests under `tests/`.

See [Framework Overview](overview.md) for architecture and `REGRESSION_INFO` schema, and [Running Tests](running-tests.md) for CLI flags and threshold environment variables.

## Unified Inventory Summary

Running `./regression_tests/run_all.sh --list-tests` discovers **108 tests** across three providers:

| Provider | Location | `physics` | `code_correctness` | Total |
|----------|----------|----------:|-------------------:|------:|
| **RICH** | `regression_tests/cases/` | 37 | 35 | **72** |
| **Embedded STORM** | `source/monte/examples/` | 22 | 2 | **24** |
| **Embedded MadVoro** | `source/3D/tessellation/voronoi/regression_tests/cases/` | 0 | 12 | **12** |
| **Unified Total** | — | **59** | **49** | **108** |

- **Execution tags:** 52 `serial`-tagged tests and 72 `mpi`-tagged tests, including 16 dual-tagged (`serial mpi`) tests (8 RICH + 8 MadVoro).
- **Dual-mode STORM benchmarks:** Four STORM directories (`branson_hohlraum`, `densmore2012`, `olson_2d_2020`, `su_olson`) set `DUAL_MODE=1`, expanding into distinct MPI `<id>` and serial `<id>_serial` entries.
- **Namespaced IDs:** Because both RICH and MadVoro declare `voronoi_volume`, THUNDER disambiguates them as `root/voronoi_volume` and `madvoro/voronoi_volume`.
- **Standalone suites (outside `--list-tests`):** 7 serial `code_correctness` tests in VOLT (`source/utils/VOLT/regression_tests/`), plus CTest/CMake communication tests, standalone harnesses (`linear_gauss_golden`, `gravity_threads`, etc.), and `tests/` unit tests (documented in [Part 5](#part-5-standalone-volt-regression-suite-7-tests) and [Part 6](#part-6-standalone-harnesses-ctest-targets-and-unit-tests)).

---

## Part 1: RICH Physics Benchmarks (37 Tests)

### Quick Reference Table

| Test ID | Tags | Ranks / Build Args | Validation Method | Key Pass Criterion |
|---------|------|--------------------|-------------------|--------------------|
| `sod_1d` | `serial` | 1 | `check_sod_profile.py` vs. `analytic/enrs.py` | Density & pressure GOF `<= 0.02` |
| `sedov_3d_mpi` | `mpi` | 128 (excl.) | `check_sedov_exact.py` vs. `analytic/sedov_taylor.py` | Rel. L1: rho `<= 0.50`, P `<= 0.30`, v `<= 0.60` |
| `gresho_euler` | `serial` | 1 | `check_gresho_profile.py` vs. analytic IC | Azimuthal `v_theta` rel. L1 `<= 0.10` |
| `gresho_lagrangian` | `mpi` | 8 (excl.) | `check_gresho_profile.py` vs. analytic IC | Azimuthal `v_theta` rel. L1 `<= 0.05` |
| `yee_vortex_64` | `mpi` | 8 (excl.) | `check_yee_vortex.py` vs. analytic vortex | Volume-weighted density L1 `<= 0.05` |
| `yee_vortex_128` | `mpi` | 16 (excl.) | `check_yee_vortex.py` vs. analytic vortex | Volume-weighted density L1 `<= 0.05` |
| `rayleigh_taylor_mpi` | `mpi` | 128 (excl.) | `check_rayleigh_taylor.py` linear growth fit | Growth rate rel. error `<= 0.25` |
| `spherical_collapse` | `mpi` | 64 (excl.) | `collapse_metrics.txt` spherical symmetry | Density/vel scatter & tangential RMS `<= 1e-4` |
| `lane_self_gravity` | `mpi` | 128, 8 nodes (excl.) | `lane_gravity_metrics.txt` (quadrupole tree) | `|final_metric| < 4e-2`, `pass=1` |
| `lane_self_gravity_fmm` | `mpi`, `manual`, `benchmark` | 128, 8 nodes (excl.) | `lane_gravity_metrics.txt` (FMM `P=3`, `theta=0.9`) | `|final_metric| < 4e-2`, `pass=1` |
| `mach2_diffusion` | `mpi` | 8 (excl.) | `check_mach2_profile.py` vs. NLTE solution | Density & temperature rel. L1 `<= 0.025` |
| `mach2_multigroup` | `mpi` | 8 (excl.), `--energy_groups_num=32` | `check_mach2_profile.py` vs. NLTE solution | Density & temperature rel. L1 `<= 0.025` |
| `marshak_wave_1_diffusion` | `serial` | 1 | `check_marshak_wave.py` (Krief & McClarren ODE) | `Tgas` & `Trad` rel. L1 `<= 1e-2` |
| `marshak_wave_2_diffusion` | `serial` | 1 | `check_marshak_wave.py` (Krief & McClarren ODE) | `Tgas` & `Trad` rel. L1 `<= 1e-2` |
| `marshak_wave_3_diffusion` | `serial` | 1 | `check_marshak_wave.py` (Derei et al. fit) | `Tgas` & `Trad` rel. L1 `<= 1e-2` |
| `marshak_wave_4_diffusion` | `serial` | 1 | `check_marshak_wave.py` (Derei et al. fit) | `Tgas` & `Trad` rel. L1 `<= 1e-2` |
| `till_compton` | `serial` | 1, `--energy_groups_num=32` | `check_till_case` equilibration & energy | `|Tgas-Trad|/max < 1%`, energy drift `< 1e-8` |
| `compton_marshak_wave` | `mpi` | 16, `--energy_groups_num=32` | `check_compton_marshak_wave.py` (`--mc`) | Strictly ordered 1024-cell profile, `T>0`, `0<f<=1`, front > tail |
| `compton_marshak_wave_diffusion` | `mpi` | 16, `--energy_groups_num=32` | `check_compton_marshak_wave.py` (MG diffusion) | Strictly ordered 1024-cell profile, `T>0`, wave propagation |
| `compton_marshak_wave_diffusion_no_compton` | `mpi` | 16, `--energy_groups_num=32` | `check_compton_marshak_wave.py` (no Compton) | Strictly ordered 1024-cell profile, `T>0`, wave propagation |
| `eulerian_diffusion_freefree_1d` | `mpi` | 16 | `check_eulerian_diffusion_freefree_1d.py` | Valid finite 5-col profile + shock/plots (512 cells, grey) |
| `eulerian_diffusion_freefree_1d_32` | `mpi` | 4 | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (32 cells, grey) |
| `eulerian_diffusion_freefree_1d_32_limited` | `mpi` | 4 | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (32 cells, grey, flux-limited) |
| `eulerian_diffusion_freefree_1d_512_limited` | `mpi` | 16 | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (512 cells, grey, flux-limited) |
| `eulerian_diffusion_freefree_suite` | `mpi` | 1 (`SKIP_BUILD=YES`, `DEPENDS_ON` above 4) | `plot_eulerian_diffusion_freefree_compare.py` | All 4 grey outputs present; 4-way comparison figures generated |
| `eulerian_diffusion_freefree_multigroup_1d` | `mpi` | 8, `--energy_groups_num=32` | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (512 cells, 32-group) |
| `eulerian_diffusion_freefree_multigroup_1d_32` | `mpi` | 4, `--energy_groups_num=32` | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (32 cells, 32-group) |
| `eulerian_diffusion_freefree_multigroup_1d_32_limited` | `mpi` | 4, `--energy_groups_num=32` | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (32 cells, 32-group, limited) |
| `eulerian_diffusion_freefree_multigroup_1d_512_limited` | `mpi` | 8, `--energy_groups_num=32` | `check_eulerian_diffusion_freefree_1d.py` | Valid finite profile + plots (512 cells, 32-group, limited) |
| `eulerian_diffusion_freefree_multigroup_suite` | `mpi` | 1 (`SKIP_BUILD=YES`, `DEPENDS_ON` above 4) | `plot_eulerian_diffusion_freefree_multigroup_compare.py` | All 4 MG outputs present; 4-way comparison figures generated |
| `imc_postprocess_cooling_limit` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | `imc_postprocess_cooling_limit_metrics.txt` | Exact single-cell cooling cap (`volume-emission.cooling-limit`), `pass=1` |
| `imc_postprocess_moving_frame` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | `imc_postprocess_moving_frame_metrics.txt` | Static energy conserved; outflow loses / inflow gains; DDMC matches IMC |
| `imc_postprocess_weight_split` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | `imc_postprocess_weight_split_metrics.txt` | Unbiased weight-window splitting (`transport.split-observer-fraction`), learned cap, and batched generation (grey & MG) |
| `imc_postprocess_weight_split_mpi` | `mpi` | 4, `--energy_groups_num=4 --montecarlo-polarization` | `imc_postprocess_weight_split_metrics.txt` | MPI parity of weight-window splitting, learned cap, and batched generation |
| `individual_hydro_multiscale` | `serial mpi` | 1 / 64 (excl.) | `individual_hydro_multiscale_metrics.txt` + `RICH_INDIVIDUAL_PERF_TRACE` | Partial builds `> 0`, 0 hard fallbacks, spread `>= 3`, mass/E/tracer drift `<= 1e-11`, `rho_L1 <= 0.10`, `p_L1 <= 0.15`, `r_diff <= 0.10`, snapshot auto-sync & restart |
| `individual_self_gravity_fmm_amr` | `serial mpi` | 1 / 64 (excl.) | `individual_self_gravity_fmm_amr_metrics.txt` + `RICH_INDIVIDUAL_PERF_TRACE` | Adaptive Global→ITS entry, 0 hard fallbacks, subset/pruned FMM (`warm_let_rebuilds == 0` MPI), AMR `+ref/-rem` + one-shot AMR, gravity box growth, direct-sum err `<= 0.05`, `eq_l1 <= 0.08`, `eq_diff <= 0.04` |
| `individual_radhydro_multigroup` | `serial mpi` | 1 / 32 (excl.), `--energy_groups_num=16` | `individual_radhydro_multigroup_metrics.txt` + `RICH_INDIVIDUAL_PERF_TRACE` | Stage A Grey+`DiffusionForce` & Stage B 16g MG+MACE Compton+Doppler+AMR+Dirichlet+restart: 0 hard fallbacks, `compton_hi_growth > 1e-4`, `tg_L1`/`tr_L1`/`spec_L1 <= 0.08`, `etot <= 5e-3`, `mass <= 1e-10` |

### Hydrodynamics Benchmarks

#### `sod_1d` — 1D Sod Shock Tube
- **Source:** `regression_tests/cases/sod_1d/test.cpp`
- **Setup:** 1D Euler equations on `[0, 1]` with 400 uniform cells, ideal gas (`gamma = 1.4`), left state `rho = 1.0, P = 1.0, v = 0`, right state `rho = 0.125, P = 0.1, v = 0`, discontinuity at `x = 0.5`, end time `t = 0.2`, HLLC + PLM reconstruction.
- **Output & validation:** `sod_profile.txt` (`x, rho, P`) checked by `regression_tests/lib/check_sod_profile.py` against `analytic/enrs.py`.
- **Pass criteria:** Density GOF `<= 0.02` (`SOD_MAX_DENSITY_GOF`), pressure GOF `<= 0.02` (`SOD_MAX_PRESSURE_GOF`).
- **References:** Sod (1978), *J. Comput. Phys.* 27, 1–31; Toro (2009), *Riemann Solvers and Numerical Methods for Fluid Dynamics*.

#### `sedov_3d_mpi` — 3D Sedov-Taylor Blast Wave
- **Source:** `regression_tests/cases/sedov_3d_mpi/test.cpp`
- **Setup:** 3D Euler equations on `[-1, 1]^3`, `5e6` Voronoi points in MPI (`1e5` in single-rank mode) relaxed with `RoundGrid3D`, ideal gas (`gamma = 5/3`), high-energy inner sphere (`r < 0.1`), HLLC + `LinearGauss3D`, Lagrangian + `RoundCells`, 128 MPI tasks (exclusive).
- **Output & validation:** `sedov_profile.txt` (`r, rho, P, v`) checked by `regression_tests/lib/check_sedov_exact.py` against `analytic/sedov_taylor.py`.
- **Pass criteria:** Relative L1 errors: density `<= 0.50` (`SEDOV_MAX_DENSITY_REL_L1`), pressure `<= 0.30` (`SEDOV_MAX_PRESSURE_REL_L1`), velocity `<= 0.60` (`SEDOV_MAX_VELOCITY_REL_L1`).
- **References:** Sedov (1959); Taylor (1950), *Proc. R. Soc. Lond. A* 201, 159–174.

#### `gresho_euler` & `gresho_lagrangian` — 2D Gresho Vortex
- **Sources:** `regression_tests/cases/gresho_euler/test.cpp`, `regression_tests/cases/gresho_lagrangian/test.cpp`
- **Setup:** Stationary 2D azimuthal vortex simulated in a 1-cell-thick 3D slab (`50 x 50 x 1` Cartesian initial mesh) to `t = 5` on either a fixed Eulerian mesh (serial) or a moving Lagrangian + `RoundCells` mesh (8 MPI ranks).
- **Output & validation:** `gresho_profile.txt` and `test_type.txt` checked by `regression_tests/lib/check_gresho_profile.py`.
- **Pass criteria:** Volume-weighted `v_theta` relative L1 error `<= 0.10` (`GRESHO_EULER_MAX_L1`) for Eulerian and `<= 0.05` (`GRESHO_LAGRANGIAN_MAX_L1`) for Lagrangian.
- **References:** Gresho & Chan (1990); Liska & Wendroff (2003).

#### `yee_vortex_64` & `yee_vortex_128` — 2D Isentropic Yee Vortex
- **Sources:** `regression_tests/cases/yee_vortex_64/test.cpp`, `regression_tests/cases/yee_vortex_128/test.cpp`
- **Setup:** Stationary smooth isentropic vortex (`gamma = 1.4`, `beta = 5.0`) at `64^2` (8 MPI ranks) and `128^2` (16 MPI ranks) resolutions on a moving Voronoi mesh.
- **Output & validation:** `vortex_profile.txt` checked by `regression_tests/lib/check_yee_vortex.py`.
- **Pass criteria:** Volume-weighted density L1 error `<= 0.05` (`YEE_VORTEX_MAX_DENSITY_L1`).
- **Reference:** Yee, Vinokur & Djomehri (2000), *J. Comput. Phys.* 162, 33–81.

#### `rayleigh_taylor_mpi` — 3D Rayleigh-Taylor Instability
- **Source:** `regression_tests/cases/rayleigh_taylor_mpi/test.cpp`
- **Setup:** 3D single-mode Rayleigh-Taylor instability (`rho_heavy = 2.0`, `rho_light = 1.0`, `g = 0.5`, `k = 2*pi`) on 128 MPI ranks (exclusive, timeout 5400 s).
- **Output & validation:** `rt_kinetic_energy.txt` and `rt_density_slice.txt` checked by `regression_tests/lib/check_rayleigh_taylor.py`, fitting `log(Ek_z) = a + 2*sigma*t` over `t in [2.0, 3.0]` against analytical `sigma = sqrt(A * g * k)`.
- **Pass criterion:** Relative growth-rate error `<= 0.25` (`RT_MAX_GROWTH_RATE_REL_ERROR`).

#### `spherical_collapse` — 3D Spherical Collapse Symmetry
- **Source:** `regression_tests/cases/spherical_collapse/test.cpp`
- **Setup:** Spherically symmetric 3D gravitational collapse on 64 MPI ranks verifying preservation of radial symmetry on a 3D Voronoi mesh.
- **Output & validation:** `collapse_metrics.txt` checked by `check_spherical_collapse_case`.
- **Pass criteria:** Density scatter `<= 1e-4` (`COLLAPSE_MAX_DENSITY_SCATTER`), radial velocity scatter `<= 1e-4` (`COLLAPSE_MAX_VELOCITY_SCATTER`), tangential velocity RMS `<= 1e-4` (`COLLAPSE_MAX_TANGENTIAL_VELOCITY_RMS`), `pass=1`.

### Self-Gravity Benchmarks

#### `lane_self_gravity` & `lane_self_gravity_fmm` — Polytropic Star Hydrostatic Equilibrium
- **Sources:** `regression_tests/cases/lane_self_gravity/test.cpp`, `regression_tests/cases/lane_self_gravity_fmm/test.cpp`
- **Setup:** Hydrostatic equilibrium of an `n = 3/2` Lane-Emden polytrope (`R = 7e10 cm`, ideal gas `gamma = 5/3`, reference tables `data/xsi32.txt` and `data/theta32.txt`), HLLC + `LinearGauss3D`, Lagrangian + `RoundCells`, 128 MPI tasks across 8 exclusive nodes. `lane_self_gravity` uses the distributed Barnes-Hut quadrupole tree; `lane_self_gravity_fmm` (tagged `mpi manual benchmark`) uses `FastMultipoleAcceleration3D` (`P = 3`, `theta = 0.9`).
- **Output & validation:** `lane_gravity_metrics.txt` and `lane_profile.txt`.
- **Pass criteria:** `|final_metric| < 4e-2` (`LANE_GRAVITY_MAX_METRIC` / `LANE_GRAVITY_FMM_MAX_METRIC`) and `pass=1`.

### Radiation Diffusion, Multigroup, and Compton Benchmarks

#### `mach2_diffusion` & `mach2_multigroup` — Mach 2 Radiative Shock
- **Sources:** `regression_tests/cases/mach2_diffusion/test.cpp`, `regression_tests/cases/mach2_multigroup/test.cpp`
- **Setup:** 1D Mach 2 Eulerian radiative shock (1024 cells, 8 MPI ranks, inflow boundary, end time `t = 0.01`). `mach2_diffusion` uses grey flux-limited diffusion; `mach2_multigroup` builds with `--energy_groups_num=32` and also outputs `mach2_spectrum.txt`.
- **Output & validation:** `mach2_profile.txt` checked by `regression_tests/lib/check_mach2_profile.py` against `analysis_files/radiative_shock/nlte_radiative_shock.py`.
- **Pass criteria:** Density and temperature relative L1 errors `<= 0.025` (`MACH2_MAX_DENSITY_REL_L1`, `MACH2_MAX_TEMPERATURE_REL_L1`).
- **References:** Lowrie & Rauenzahn (2007); Lowrie & Edwards (2008).

#### `marshak_wave_1_diffusion` through `marshak_wave_4_diffusion` — 1D Marshak Waves
- **Sources:** `regression_tests/cases/marshak_wave_1_diffusion/test.cpp` through `regression_tests/cases/marshak_wave_4_diffusion/test.cpp` (serial, 512 cells, grey diffusion without flux limiter).
- **Variants:**
  1. Krief & McClarren (2024) non-equilibrium Marshak wave (`kappa_R = 100 (T/keV)^{-3}`, `kappa_P = 0.001 kappa_R`, uniform density).
  2. Krief & McClarren (2024) equilibrium limit (`kappa_P = kappa_R`, uniform density).
  3. Derei et al. (2024) power-law density (`rho(x) = x^{20/19}`).
  4. Derei et al. (2024) divergent density on a stretched grid (`rho(x) = x^{-40/139}`).
- **Output & validation:** `marshak_profile.txt` and `problem_number.txt` checked by `regression_tests/lib/check_marshak_wave.py`.
- **Pass criteria:** `Tgas` and `Trad` relative L1 errors `<= 1e-2` (`MARSHAK_MAX_TGAS_REL_L1`, `MARSHAK_MAX_TRAD_REL_L1`).

#### `till_compton` — 32-Group Compton Equilibration (Diffusion)
- **Source:** `regression_tests/cases/till_compton/test.cpp` (serial, `--energy_groups_num=32`; reference data `regression_tests/cases/till_compton/data/in_fbc_reference.txt`).
- **Setup:** Homogeneous gas (`Tgas = 1 keV`) and radiation (`Trad = 10 keV`) equilibrating via multigroup Compton scattering ("Case 3" from Till et al. 2019 / McGraw et al. 2023).
- **Output & validation:** `time.txt`, `Tgas.txt`, `Trad.txt`, `Etotal.txt` checked by `check_till_case`.
- **Pass criteria:** Final `|Tgas - Trad| / max(Tgas, Trad) < 1%` (`TILL_MAX_TEMP_REL_DIFF`), relative total energy drift `< 1e-8` (`TILL_MAX_ENERGY_REL_ERR`), finite outputs.

#### `compton_marshak_wave`, `compton_marshak_wave_diffusion`, `compton_marshak_wave_diffusion_no_compton`
- **Sources:** `regression_tests/cases/compton_marshak_wave/test.cpp` (reused by all three cases, 16 MPI ranks, `--energy_groups_num=32`).
- **Setup:** 1024-cell 1D Compton-coupled Marshak wave comparing multigroup IMC (`--mc`), multigroup diffusion with Compton, and multigroup diffusion without Compton.
- **Validation:** `regression_tests/lib/check_compton_marshak_wave.py` validates strictly increasing `x`, positive finite `Tgas`/`Trad`, valid Fleck factors `0 < f <= 1` (for the MC run), and heated front vs. cold tail.

#### `eulerian_diffusion_freefree_*` (10 Tests: 5 Grey + 5 Multigroup)
- **Sources:** `regression_tests/cases/eulerian_diffusion_freefree_*` (1D Eulerian free-free radiation-diffusion shock profiles at 32 and 512 cells, with and without flux limiter, in both grey and 32-group modes).
- **Aggregate suites:** `eulerian_diffusion_freefree_suite` and `eulerian_diffusion_freefree_multigroup_suite` set `SKIP_BUILD=YES` and declare `DEPENDS_ON` on their four corresponding subcases, invoking `plot_eulerian_diffusion_freefree_compare.py` / `plot_eulerian_diffusion_freefree_multigroup_compare.py` to verify all four outputs and produce 4-way comparison figures.

### IMC Post-Processing Physics Benchmarks

All four tests build with `--energy_groups_num=4 --montecarlo-polarization` and validate the post-processing radiation transport driver (`source/3D/radiation/postprocess/`):

- **`imc_postprocess_cooling_limit`** (`serial`): Verifies `volume-emission.cooling-limit` caps emission of rapidly cooling cells to the exact single-cell energy limit and bounds planted cells (`imc_postprocess_cooling_limit_metrics.txt`, `pass=1`).
- **`imc_postprocess_moving_frame`** (`serial`): Hot opaque static core surrounded by a pure-scattering moving envelope; verifies static envelope energy conservation, negative energy gain in outflow, positive gain in inflow, and IMC vs. DDMC agreement (`imc_postprocess_moving_frame_metrics.txt`).
- **`imc_postprocess_weight_split` & `imc_postprocess_weight_split_mpi`** (`serial` / 4-rank `mpi`): Validates unbiasedness of `transport.split-observer-fraction` weight-window splitting, learned weight caps, and multi-batch source generation (`SOURCE_GENERATION_BATCHES > 1`) in both grey and multigroup transport.

### Individual-Timestep (ITS) Physics Benchmarks

All three physics benchmarks are dual-tagged (`serial mpi`), scaling down point counts in serial for fast turnaround while exercising full distributed scale (32–64 exclusive MPI ranks, `< 5 min` each) in MPI, and exporting `RICH_INDIVIDUAL_PERF_TRACE=1` so `regression_checks.sh` audits actual `INDIVIDUAL_MESH_BUILD` partial builds and asserts zero hard partial-mesh fallbacks:

#### `individual_hydro_multiscale` — Multi-Scale Moving-Mesh Hydrodynamics under ITS
- **Source:** `regression_tests/cases/individual_hydro_multiscale/test.cpp` (`serial`: 8,000 points; `mpi`: 100,000 points on 64 exclusive ranks).
- **Setup:** Off-center graded 3D Sedov blast with localized shear flow and a passive scalar tracer (`"blast_dye"`), evolved with `AutoPartial` Voronoi construction, Active-Hilbert `auto_rebalance` (MPI), `verify_partial_build` spot-check, mid-run auto-sync `WriteSnapshot3D` (`WriteSnapshot3DParallel` in MPI), and mid-run `WriteSimulation`/`ReadSimulation` checkpoint/restart, compared against a Global-timestep reference.
- **Output & validation:** `individual_hydro_multiscale_metrics.txt` and `INDIVIDUAL_MESH_BUILD` trace checked by `check_individual_hydro_multiscale_case`.
- **Pass criteria:** `partial_mesh_events > 0`, `0` hard partial-mesh fallbacks, `max_bin_spread >= 3`, sparse active fraction `< 0.50`, zero-active MPI rank events `> 0` (when ranks `>= 8`), `verify_partial_build_ok == 1`, `snapshot_autosync_ok == 1`, `restart_verified == 1`, mass/energy/tracer drift `<= 1e-11`, momentum parity vs. Global `<= 1e-2`, shock-radius rel. diff `<= 0.10`, radial density L1 `<= 0.10`, radial pressure L1 `<= 0.15`.

#### `individual_self_gravity_fmm_amr` — Self-Gravitating Polytrope with FMM Micro-LET, AMR, and Gravity Box Growth
- **Source:** `regression_tests/cases/individual_self_gravity_fmm_amr/test.cpp` (`serial`: 5,000 points; `mpi`: 80,000 points on 64 exclusive ranks).
- **Setup:** Graded 3D Lane–Emden $n = 3/2$ polytrope (`data/xsi32.txt`, `data/theta32.txt`) with `FastMultipoleAcceleration3D` (`expansionOrder = 4`, `thetaCritical = 0.5`, `leafCapacity = 64`) and `ConservativeForce3D`. Enables the 1-line drop-in `SetAdaptiveIntegrationMode(true, opts)` to verify automatic Global→Individual transition, exercises permanent `SetIndividualAMR` (both core refinements and envelope removals) plus one-shot `RequestIndividualAMR`, performs distributed direct-sum gravity spot-checks post-AMR and post-growth, and executes `GrowDomainAtSynchronizedIndividualState` with refreshed FMM accelerations followed by 4 post-growth ITS events, compared against a Global reference.
- **Output & validation:** `individual_self_gravity_fmm_amr_metrics.txt` and `INDIVIDUAL_MESH_BUILD` trace checked by `check_individual_self_gravity_fmm_amr_case`.
- **Pass criteria:** `entered_individual_adaptively == 1`, `partial_events > 0`, `0` hard partial-mesh fallbacks, `max_bin_spread >= 2`, `total_refined > 0 && total_removed > 0`, `one_shot_amr_executed == 1`, `fmm_subset_target_evals > 0`, distributed `fmm_target_pruned_solves > 0` and `warm_let_rebuilds == 0` (MPI), `growth_accelerations_refreshed == 1` (all cells marked `gravity_half_kick_pending`), direct-sum acceleration errors `<= 0.05` (post-AMR and post-growth), pre/post-growth mass drift `<= 1e-10`, equilibrium density L1 `<= 0.08`, Global vs. ITS L1 diff `<= 0.04`, peak central density rel. diff `<= 0.15`.

#### `individual_radhydro_multigroup` — Grey FLD + Directed `DiffusionForce` & 16-Group MG FLD + MACE Compton + Doppler + AMR + Restart
- **Source:** `regression_tests/cases/individual_radhydro_multigroup/test.cpp` (`serial`: 1,500 points; `mpi`: 16,384 points on 32 exclusive ranks; `--energy_groups_num=16`, `RICH_MG_INDIVIDUAL_PASSIVE_POLICY=dirichlet`).
- **Setup:** Two coupled rad-hydro stages on an off-center graded optically thick ($\tau_{\rm core} \approx 44$) non-equilibrium hot core ($T_{\rm gas} = 3.5\text{ keV}$, $T_{\rm rad} = 0.9\text{ keV}$, Compton $y \approx 1.31$, radial expansion up to $0.01\,c$), each compared against a Global reference:
  - **Stage A:** Grey FLD `Diffusion` + directed `DiffusionForce` + grey Compton + moving-mesh hydro under `AutoPartial` ITS.
  - **Stage B:** 16-group `MultigroupDiffusion` (`FreeFreeAbsorptionOpacityMultigroup`) + MACE Compton (`compton_on=true`) + Superbee Doppler (`doppler_on=true`) + moving-mesh hydro + controlled AMR (`+ref/-rem`) + post-AMR all-active fast path + Dirichlet active–passive defect ledger + mid-run `WriteSimulation`/`ReadSimulation` checkpoint/restart verifying repair and defect ledger preservation.
- **Output & validation:** `individual_radhydro_multigroup_metrics.txt`, `[mace]` table-collapse log, and `INDIVIDUAL_MESH_BUILD` trace checked by `check_individual_radhydro_multigroup_case`.
- **Pass criteria:** `0` hard partial-mesh fallbacks, partial builds `> 0` in both stages, MACE Compton table loaded and `compton_hi_growth > 1e-4` (`>= 3 keV` spectral upscattering), `mg_max_spread >= 2`, `mg_refined > 0 && mg_removed > 0`, `mg_all_active_post_amr_events > 0`, `mg_dirichlet_accepted > 0`, `mg_history_complete == 1`, `mg_restart_verified == 1`, mass drift `<= 1e-10` and total gas+radiation energy drift `<= 5e-3` in both stages, `T_gas`/`T_rad` radial L1 `<= 0.08` in both stages, and 16-group spectrum rel. L1 `<= 0.08` vs. Global.

---

## Part 2: RICH Code-Correctness Regressions (35 Tests)

### AMR, Individual Time-Stepping, and Mesh Ownership (9 Tests)

| Test ID | Tags | Ranks | Purpose & Pass Criterion |
|---------|------|-------|--------------------------|
| `amr_random` | `serial mpi` | 1 / 64 | Random refine/remove cycles on uniform gas (`rho=1, e=2.5`); extensive drift `<= 1e-8` serial (`AMR_RANDOM_MAX_DRIFT_SERIAL`) / `<= 1e-6` MPI (`AMR_RANDOM_MAX_DRIFT_MPI`), `pass=1` |
| `amr_random_individual` | `serial mpi` | 1 / 64 | Reuses `amr_random` binary with `RICH_TEST_INDIVIDUAL_AMR=1 RICH_TEST_PARTIAL_MESH_BEFORE_AMR=1`; verifies `AMR3D::ApplyIndividual` rebuilds from committed generators rather than gravity centroids, `pass=1` |
| `amr_distributed_clip` | `mpi` | 64 | Imbalanced distributed `clipCells` (4 refine + 5 remove + 55 idle ranks, `2e5` points); mass & energy `reldiff <= 1e-6` (`AMR_DISTRIBUTED_CLIP_THRESHOLD`), `pass=1` |
| `amr_neighbor_remove_high_coordinate` | `mpi` | 4 | Adjacent-pair AMR cell removal at large coordinates; verifies removed count, adjacent pairs, and bounded volume growth |
| `individual_box_growth` | `serial mpi` | 1 / 16 | Sedov blast under individual power-of-two bin stepping; checks synchronized box growth (`UpdateBoxSynchronized`/`BoxGrowthDue`), post-growth events, and mass conservation (`pass=1`) |
| `individual_time_steps_unit` | `serial mpi` | 1 / 4 (`--energy_groups_num=4`) | Comprehensive ITS unit/contract suite (`tests/newtonian/three_dimensional/individual_time_steps/`): ~40 legacy scheduler/closure/hydro/MG/Compton contracts + 1-line drop-in `SetAdaptiveIntegrationMode(true)` API + raw vs. auto-sync `WriteSnapshot3D` + `ApplySynchronizedIndividualAMR` / one-shot `RequestIndividualAMR` + mid-ITS `WriteSimulation`/`ReadSimulation` restart (including repair/defect ledgers and gravity cache) + all 4 online auto-tuners + 2-ply wake exact conservation + struct-size/FPE hygiene (`pass=1`) |
| `segmented_hilbert_ownership` | `mpi` | 64 | Segmented Hilbert ownership with multiple curve ranges per rank for load-balancing clustered active cells (`segmented_hilbert_ownership_metrics.txt`, `pass=1`) |
| `suppressed_exchange_ghosts` | `mpi` | 64 | Distributed Voronoi builds with point exchange suppressed (as used in individual-timestep hydro); verifies position-based ghost routing and owned-cell volume match to serial reference (`<= 1e-8`, `SUPPRESSED_EXCHANGE_MAX_VOLUME_REL_ERROR`) |
| `root/voronoi_volume` | `serial mpi` | 1 / 64 | Random points in `[0, 1]^3`; total Voronoi volume relative error `< 1e-10` (`VORONOI_VOLUME_MAX_REL_ERROR`), `pass=1` |

### Spatial Reconstruction (4 Tests)

| Test ID | Tags | Ranks | Purpose & Pass Criterion |
|---------|------|-------|--------------------------|
| `cartesian_gauss_linear` | `serial` | 1 | Exactness of Cartesian `LinearGauss3D` vs. `SphericalLinearGauss3D` on linear fields (`CART_GAUSS_LINEAR_MAX_SCALAR_REL=1e-6`, `CART_GAUSS_LINEAR_MAX_VEL_REL=0.1`, `CART_GAUSS_LINEAR_MAX_SPH_VEL_REL=0.5`) |
| `linear_gauss_periodic_mpi` | `mpi` | 4 | Periodic MPI `LinearGauss3D` ownership; verifies extended faces, MPI ghost faces, local periodic aliases, and centroid checks |
| `spherical_gauss_linear` | `serial` | 1 | `SphericalLinearGauss3D` linear radial reconstruction accuracy vs. Cartesian (`GAUSS_LINEAR_MAX_SCALAR_REL=1e-8`, `GAUSS_LINEAR_MAX_VEL_REL=0.1`; spherical scalar error strictly smaller than Cartesian) |
| `spherical_gauss_tangential` | `serial` | 1 | `SphericalLinearGauss3D` tangential face-basis accuracy (`SPH_TANGENTIAL_MAX_ABS=1e-8`, `pass=1`) |

### Fast Multipole Gravity (10 Tests)

| Test ID | Tags | Ranks | Purpose & Pass Criterion |
|---------|------|-------|--------------------------|
| `fmm_gravity_serial` | `serial` | 1 | Analytic 0/1/2-body cases, solid-harmonic storage, clustered tree, invalid-input guards, `M2L > 0`, `P2P < N(N-1)`, long-double direct-sum error (acc `< 2e-5`, pot `< 5e-5`), order-6 `<` order-2 error |
| `fmm_gravity_mpi` | `mpi` | 7 | Distributed FMM vs. direct sum (`< 2e-4`), duplicate IDs, empty rank, mass-only topology reuse, root-breach rebuild, collective rejection of inconsistent bounds, and resampling imbalance reduction |
| `fmm_gravity_mpi_guard` | `mpi` | 4 | `FastMultipoleAcceleration3D` accepts MPI initialization and collectively rejects unsupported `computePotential=true` (`pass=1`) |
| `fmm_gravity_mpi_redistribute` | `mpi` | 7 | Lifecycle of `spatiallyRedistributeForGravity` Hilbert-owner splitters across warm solves and topology refreshes (`pass=1`) |
| `fmm_let_staleness` | `mpi` | 2 | Validates `letStalenessDiagnostics` counters across 16 rank-solve rows (1 and 8 waves) on a hand-built two-rank retained LET geometry |
| `fmm_operator_cache` | `serial` | 1 | Bounded `FmmM2LOperatorCache` byte budget, warm cache hits, and bypass behavior |
| `fmm_peer_exchange_rebuild` | `mpi` | 7 | Multi-round `FmmPeerExchange` wire-record integrity and rebuild consistency (`pass=1`) |
| `fmm_process_pair_coverage` | `mpi` | 7 | Non-power-of-two process-tree geometries (3 cases); every ordered active-rank pair classified exactly once (process M2L, local, or cross-rank LET) |
| `fmm_quadrupole_benchmark` | `serial`, `benchmark` | 1 | Serial FMM vs. `GravityTree<Vector3D>` quadrupole tree at `N = 256..16384` against long-double direct sum; bounded errors (`< 5e-3` FMM, `< 5e-2` quad), competitive runtime and better scaling at `N = 16384` |
| `fmm_trace_smoke` | `mpi` | 8 | Full `HDSim3D` + FMM smoke run validating complete trace records across steps and LET rebuilds |

### Radiation, DDMC, Opacity, and IMC Post-Processing Correctness (13 Tests)

| Test ID | Tags | Ranks / Build Args | Purpose & Pass Criterion |
|---------|------|--------------------|--------------------------|
| `ddmc_mpi_zero_cell` | `mpi` | 8 | Two optically thick cells across 8 ranks (most ranks empty, cross-rank DDMC-DDMC face); verifies remote leakage, zero-cell ranks, weight conservation (`<= 1e-10`), and finite-volume reciprocity `V_i lambda_{i->j} = V_j lambda_{j->i}` (`<= 1e-12`) |
| `imc_ddmc_review_fixes` | `serial` | 1, `--energy_groups_num=4` | Checks Doppler path-length estimator, DDMC thermal admission statistics, and DDMC force invariant (`pass=1`) |
| `multigroup_thermal_sampling` | `serial` | 1, `--energy_groups_num=4` | `RICHRadiationOpacityAdapter::GetThermalEnergy` / `SampleThermalEnergyInGroup`: samples stay strictly inside groups, follow group PDF, and are invariant to opacity scale |
| `opacity_temperature` | `serial` | 1 | Explicit-temperature opacity formulas, log-linear table loaders/interpolators, callbacks, and cell preservation |
| `radiation_direction_sampling` | `serial` | 1 | Isotropy of sampled radiation directions (4th moments, chi-square) and observer Voronoi solid angles (`pass=1`) |
| `radiation_pressure_gradient_3d` | `serial` | 1 | 3D radiation pressure-gradient `postStep` accuracy for IMC, MMC, and DDMC (`<= 1e-10`, `RADIATION_PRESSURE_GRADIENT_3D_MAX_ABS`) |
| `imc_postprocess_band_window_unit` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | Deterministic unit checks (without transport) of per-group weight windows (`ComputeGroupWeightWindows`), packet provenance diagnostics, and seed offsets (`failures == 0`) |
| `imc_postprocess_cell_dt_and_its_rung_mpi` | `mpi` | 4, `--energy_groups_num=4 --montecarlo-polarization` | Per-cell time step (`/CellDt`) stamping and snapshot round trip, and snapshots with more or fewer pieces than MPI ranks: every cell read exactly once and spread evenly (`failures == 0`) |
| `imc_postprocess_group_adaptation` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | Analytic source records exercising group-adaptation production scoring, energy-unit invariance, and overflow handling |
| `imc_postprocess_group_adaptation_mpi` | `mpi` | 4, `--energy_groups_num=4 --montecarlo-polarization` | MPI totals and parity for group-adaptation scoring and overflow handling |
| `imc_postprocess_nearest_cell_mpi` | `mpi` | 4 | `NearestLocalCells` (`NearestCellOwner.hpp`): every query point assigned exactly once to the rank owning its global nearest generator |
| `imc_postprocess_restart` | `serial` | 1, `--energy_groups_num=4 --montecarlo-polarization` | `restart.from` round-trip exactness, multi-restart chain equivalence, and invalid-restart refusal checks |
| `imc_postprocess_restart_mpi` | `mpi` | 4, `--energy_groups_num=4 --montecarlo-polarization` | MPI `restart.from` round-trip exactness and invalid-restart refusal checks |

---

## Part 3: Embedded STORM Regression Suite (24 Tests)

Discovered automatically through `source/monte/regression_tests/config.json` (built with `STORM_BUILD_EXAMPLES=ON` and `STORM_MONTECARLO_POLARIZATION=ON`). Contains **22 `physics`** tests and **2 `code_correctness`** tests.

### STORM Physics Benchmarks (22 Tests)

| Test ID | Tags | Ranks / Resources | Description & Pass Criterion |
|---------|------|-------------------|------------------------------|
| `hohlraum_p2p` / `hohlraum_p2p_serial` | `mpi` / `serial` | 4 / 1 (`DUAL_MODE=1`) | Branson 3D hohlraum P2P benchmark (`RUN_ARGS=["4","2"]`, timeout 7200 s); passes on exit 0 |
| `hohlraum_parallel` | `mpi` | 512 | Large-scale 3D parallel hohlraum benchmark (timeout 7200 s); passes on clean completion without fatal markers |
| `crooked_pipe` | `mpi` | 512 (excl.) | Crooked Pipe benchmark (`--manager auto`, timeout 5400 s); `compare_reference.py` validates 5 probe temperature histories against Steinberg & Heizler (2022) Fig. 8(a) (RMSE `<= 0.05 keV`, max error `<= 0.10 keV`, arrival log10 error `<= 0.30`) |
| `ddmc_advection_pulse` | `serial` | 1 | Radiation pulse advected by uniformly moving purely scattering thick gas (`CHECK_LIBRARY=examples/ddmc_advection/regression_checks.sh`); centroid shift matches `v t` within `5%`, comoving energy conserved, static vs. moving mesh within `max(3%, 5 sigma)` |
| `ddmc_advection_interface` | `serial` | 1 | Uniform radiation carried across a DDMC–IMC interface in moving gas; profile remains flat within `3%` next to the interface (`<= 25%` for known moving-mesh fixed-interface variant) |
| `densmore2012` / `densmore2012_serial` | `mpi` / `serial` | 4 / 1 (`DUAL_MODE=1`) | Densmore et al. (2012) Fig. 4 step-opacity 1D slab IMC benchmark; stdout `PASS` (`DENSMORE2012_TGAS_L1 < 0.10 keV`) |
| `densmore2012_ddmc` | `mpi` | 4 | Densmore et al. (2012) benchmark with `--ddmc` enabled; `DENSMORE2012_TGAS_L1 <= 0.06 keV` |
| `hillier_polarization` | `mpi` | 16 | Hillier (1994) polarized Thomson scattering in a detached prolate envelope + spherical null control; both verdicts must print `PASS hillier_polarization` against analytic single-scattering limit |
| `shapiro_sutherland_polarization` | `mpi` | 16 | Shapiro & Sutherland (1982) plane-parallel polarized atmosphere (pure scattering + 2 absorption laws); all 3 verdicts must print `PASS shapiro_sutherland_polarization` matching deterministic `I/F` and `Q/I` |
| `marshak_wave_1`, `marshak_wave_2`, `marshak_wave_3` | `serial` | 1 | STORM IMC Marshak waves 1–3 (Krief & McClarren 2024 Tests 2–3; Derei et al. 2024 Test 1); `TGAS_REL_L1` check (`PASS` for `< 0.10`, `WARN` allowed for MC noise) |
| `marshak_wave_4` | `mpi` | 16 | STORM IMC Marshak wave 4 (Derei et al. 2024 Test 3, divergent density on stretched grid); `TGAS_REL_L1` check |
| `moving_slab` | `mpi` | 48, 16 nodes, `20G`/CPU (excl., cyclic) | McClarren & Gentile (2021) 124-group moving radiating slab (IMC + DDMC); `check_spectrum.py` reports `PASS` on spectral F-error & rel. L1 (benefits from `--use-threads`) |
| `moving_slab_mc_32` | `mpi` | 32, 8 nodes, `10G`/CPU (excl., cyclic) | 32-group moving radiating slab IMC benchmark; `check_moving_slab_mc_32.py` F-error `<= 0.30` (`MOVING_SLAB_MC_32_MAX_FERROR`) |
| `olson_2d_2020` / `olson_2d_2020_serial` | `mpi` / `serial` | 4 / 1 (`DUAL_MODE=1`) | Olson (2020) 2D multi-material transport at `ct = 2, 2.5, 3`; `compare.py --check` validates energy conservation and digitized `P_N` / published IMC references |
| `su_olson` / `su_olson_serial` | `mpi` / `serial` | 4 / 1 (`DUAL_MODE=1`) | Su & Olson (1996) gray IMC at `tau = 1, 10, 100`; `compare.py --check` requires late-time (`tau = 100`) radiation and material relative L1 `< 6%` against exact half-space diffusion |
| `till_compton_mc` | `serial` | 1 | Direct STORM IMC Till-McGraw-Warsa Compton equilibration; checks non-empty 4-column `till_compton_profile.txt` and `TILL_COMPTON_TOTAL_ENERGY_REL_DRIFT` diagnostic |

### STORM Code-Correctness Checks (2 Tests)

| Test ID | Tags | Ranks | Description & Pass Criterion |
|---------|------|-------|------------------------------|
| `cartesian_parallel_check` | `mpi` | Default (1+) | STORM Cartesian MPI decomposition check; stdout must contain `cartesian_parallel_check PASS` without fatal markers |
| `serial_cartesian` | `serial` | 1 | Serial Cartesian transport smoke test; passes on clean exit without fatal markers |

---

## Part 4: Embedded MadVoro Regression Suite (12 Tests)

Discovered automatically through `source/3D/tessellation/voronoi/regression_tests/config.json` (built with `MADVORO_BUILD_REGRESSION_TESTS=ON`). All 12 tests are categorized as `code_correctness`.

| Test ID | Tags | Ranks / Threads | Purpose & Pass Criterion |
|---------|------|-----------------|--------------------------|
| `voronoi_clipping_builder` | `serial mpi` | 1 / 8 | Half-space clipping builder matches Delaunay builder neighbors, volumes, and centroids (`pass=1`) |
| `voronoi_clipping_cartesian` | `serial mpi` | 1 / 8 | Clipping builder on a Cartesian grid produces exact cubes (`h^3` volume, point-centered centroids, `pass=1`) |
| `voronoi_face_cleanup` | `serial` | 1 | `CleanSameLine` collinear-vertex cleanup keeps `>= 3` vertices per face and one face per wall ghost (`pass=1`) |
| `voronoi_flat_layout` | `serial mpi` | 1 / 16 | `FlatMesh` and `FlatVoronoi` flat-array representations match `Delaunay3D`/`Voronoi3D` with zero errors (`flat_mesh_errors=0`, `flat_voronoi_errors=0`, `pass=1`) |
| `voronoi_geometry_backends` | `serial mpi` | 1 / 16 | VOLT `madvoro.geometry` loop parity across host threads and device backends against serial reference (`pass=1`) |
| `voronoi_mock_mesh_periodic` | `mpi` | 4 | Periodic `MockMesh` load-balance rebuild (`did_rebalance=1`, pre/post volume rel. error `< 1e-10` via `VORONOI_VOLUME_MAX_REL_ERROR`, `PASS=1`) |
| `voronoi_parallel_check` | `mpi` | 16 | Parallel MPI Voronoi neighbor/geometry consistency (`voronoi_parallel_check PASS` in stdout) |
| `voronoi_partial_build` | `serial mpi` | 1 / 16 | Partial Voronoi builds (`half_box`, `scattered_third`, `full_rebuild`) match full build on participating cells and preserve untouched points (`pass=1`) |
| `voronoi_thread_subdomains` | `serial mpi` | 1 rank × 8 threads (`THREADS_PER_RANK=8`) | Multi-thread subdomain Voronoi build matches single-domain build bit-for-bit (1 subdomain) and within tight moment tolerance (multi-subdomain) (`pass=1`) |
| `voronoi_thread_subdomains_mpi` | `mpi` | 8 ranks × 7 threads (`THREADS_PER_RANK=7`) | Hybrid MPI + thread-subdomain Voronoi builds match single-domain per-rank builds in ownership, neighbors, moments, and ghosts (`pass=1`) |
| `madvoro/voronoi_volume` | `serial mpi` | 1 / 64 | Unit-box Voronoi cell volume sum relative error `< 1e-10` (`VORONOI_VOLUME_MAX_REL_ERROR`, `pass=1`) |
| `voronoi_volume_periodic` | `serial mpi` | 1 / 64 | Periodic-boundary Voronoi volume sum (`periodic=1`, rel. error `< 1e-10` via `VORONOI_VOLUME_MAX_REL_ERROR`, `pass=1`) |

---

## Part 5: Standalone VOLT Regression Suite (7 Tests)

Located under `source/utils/VOLT/regression_tests/` (not registered in root `regression_tests/config.json`). Run with `./regression_tests/THUNDER/run_all.sh --thunder-config source/utils/VOLT/regression_tests/config.json` (supports `--with-kokkos`, `--kokkos-root`, and `--build-type`). All 7 tests are `serial`, `code_correctness`, request `--cpus-per-task=8`, and write `volt_metrics.txt` (`check <name> <0|1>` lines + `pass 1`).

| Test ID | Purpose |
|---------|---------|
| `volt_async` | Asynchronous loops and range copies: synchronization at `Wait()` or host access, partial-range copy bounds |
| `volt_backends` | Bit-for-bit parity (and ULP-bounded device reductions) across every compiled VOLT backend |
| `volt_coherence` | Lazy host/device transfer counting (verifies copies occur only when needed; zero copies on shared-memory devices) |
| `volt_config` | `VOLT_CONFIG` lazy loading, `Configure`/`SetExecution` overrides, and hierarchical feature-name fallback |
| `volt_failures` | Deterministic lowest-index failure recording in `stage.Failures()` / `stage.Check()` and host exception propagation |
| `volt_split` | Separate compilation split: host-only translation unit (`VOLT::volt_host`, no Kokkos) interoperates with a device-loop unit (`VOLT::volt`) |
| `volt_vector` | `VOLT::vector` value semantics, resizing, value-initialization, iteration, and stage span aliasing |

---

## Part 6: Standalone Harnesses, CTest Targets, and Unit Tests

### Standalone Harnesses in `regression_tests/cases/` (No `REGRESSION_INFO`)

Build directly via `./build_rich.sh <config> --test_name=regression_tests/cases/<name>`:

- **`linear_gauss_golden`** (`regression_tests/cases/linear_gauss_golden/test.cpp`): Bit-for-bit golden recording and verification harness (`write <dir> [points]` / `check <dir> [points]`, same rank count) across 9 configurations (`default`, `tde`, `energy`, `sr`, `nolimit`, `periodic`, `nolimit_jump`, `badupdate`, `fast_entropy`) exercising `LinearGauss3D`, fluxes, extensive update, CFL, point velocities, cell updater, and 2 steps of `HDSim3D`. Used to validate portable/VOLT device implementations against the host reference.
- **`gravity_threads`** (`regression_tests/cases/gravity_threads/test.cpp`): Fixed-mesh star+shell+halo gravity benchmark and cross-rank/cross-thread parity checker comparing `fmm` or `quad` (`GRAVITY_SOLVER`) accelerations sorted by mesh point (`RICH_OUTPUT_DIR`, `GRAVITY_POINTS`, `GRAVITY_SOLVES`, `GRAVITY_REDISTRIBUTE`, `GRAVITY_LEAF`, `GRAVITY_CACHE_MB`), utilizing `VOLT::Threads("madvoro.build.subdomains")`.
- **`lane_radiation_shock_individual`** (`regression_tests/cases/lane_radiation_shock_individual/`): Production-scale Lane-Emden multigroup radiation-shock A/B benchmark comparing global stepping, full-mesh individual timesteps, and AutoPartial individual timesteps (with rolling checkpoint/requeue harness).
- **`mg_cell_block_preconditioner`** (`regression_tests/cases/mg_cell_block_preconditioner/`): Unit test (block sizes 1, 2, 3, 7, 16) and MPI physical A/B harness for the multigroup cell-block Jacobi preconditioner.
- **Additional diagnostic cases:** `spherical_collapse_perturbed`, `lane_genoa_fmm_30m_20c`, `lane_genoa_quad_30m_20c`, and `densmore2012_interface_*` (MC/DDMC interface diagnostic variants).

### CTest and Standalone MPI Communication Tests

- **`regression_tests/mpi_particle_dtype/`:** Two 2-rank CTest MPI targets (`rich_particle_mpi_dtype_test` and `rich_particle_mpi_dtype_extended_test`) verifying `MPI_has_complex_dtype<Particle3D>` and STORM P2P `PackParticle`/`UnpackParticle` wire preservation of RNG counters/keys, source-cell identity, transport state, weight-window split factor, compression clock, debug state, tracing history, and polarization.
- **`regression_tests/mpi_rma/`:** Standalone CMake project testing EasyRMA `MPIRemoteMemoryAgent` (`mpi_rma_agent`), STORM `ReallocationAgent` shutdown request cleanup (`reallocation_cleanup`), and reduced Crooked Pipe P2P vs. MPI-3 RMA parity (`crooked_pipe_mpi_rma` via `run_benchmark.py`).

### Unit and Legacy Tests under `tests/`

- **`tests/newtonian/three_dimensional/individual_time_steps/` (registered in THUNDER as `individual_time_steps_unit`):** Comprehensive C++ unit-test suite (both serial and 4-rank MPI modes, built with `--energy_groups_num=4` or via `./regression_tests/run_all.sh --test individual_time_steps_unit`). Covers the power-of-two individual-timestep scheduler, bin-spread cap (`RICH_INDIVIDUAL_MAX_BIN_SPREAD`), wake accounting, anchored initialization, AMR coupling, partial Voronoi/ActiveMeshView geometry, remote-neighbor bin closure and competing MPI requests, distributed active exchanges and collective failure propagation, cell-block CSR / forward Gauss-Seidel / rank-local ILU(0), precomputed Compton linear tables, spectral positivity repair, radiation retry/entry-probe controllers, 1-line drop-in adaptive mode, auto-sync snapshot & mid-ITS checkpoint/restart round-trips, all 4 online auto-tuners, 2-ply wake conservation, and struct-size/FPE hygiene.
- **`tests/newtonian/three_dimensional/distributed_gravity_streaming/`:** 4-rank MPI unit test validating `DistributedGravityCalculator` streaming modes against direct summation (`1e-11` direct / `1e-14` mode tolerance).
- **Other `tests/` suites:** 3D tests (`conservation_lagrangian`, `riemann_profiles_1`, `sedov_taylor`), common/1D/2D Newtonian hydrodynamics tests (`tests/newtonian/common/`, `one_dimensional/`, `two_dimensional/`), and tessellation tests (`tests/tessellation/calc_face_vertex_velocity/`, `parallel_delaunay/`).
