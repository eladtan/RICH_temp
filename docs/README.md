# RICH Documentation

RICH is a compressible hydrodynamic simulation code on a 3D moving Voronoi (and static Cartesian) mesh, written in C++17 with runtime-selectable serial, OpenMP CPU-threaded, and GPU (CUDA/HIP via VOLT/Kokkos) execution alongside optional MPI parallelism. It supports radiation transport (grey and multigroup diffusion, STORM IMC/DDMC Monte Carlo), self-gravity (Barnes-Hut tree and serial/MPI FMM), power-of-two individual timesteps, adaptive mesh refinement, and multiple equations of state.

## Quick Links

| Section | Description |
|---------|-------------|
| [Getting Started](getting-started.md) | Prerequisites, installation, compiler environment, and your first build/run |
| [Build System](build-system.md) | `build_rich.sh`, configurations, VOLT/Kokkos GPU builds, CMake internals |
| [Running Simulations](running-simulations.md) | Serial, OpenMP, GPU, MPI, and SLURM execution; runtime environment variables |
| [Job Runner (`rich-runner`)](../runner/README.md) | Source-scanning VOLT feature planner, NUMA/MPI/QOS checker, and SLURM GUI/CLI |
| [Job Submitter (`rich-submit`)](../submit/README.md) | Manifest-driven SLURM job configurator, GPU binding, and Python API |
| [VOLT Execution Layer](../source/utils/VOLT/README.md) | Portable Serial / OpenMP / Kokkos-GPU loops, `VOLT::vector`, and `VOLT_CONFIG` |
| **User Guide** | |
| [Simulation Setup](user-guide/simulation-setup.md) | How to write `main.cpp` for a new problem using `Simulation` and `PhysicsStep` |
| [Individual Timesteps](user-guide/individual-timesteps.md) | Power-of-two scheduling, partial meshes, local diffusion, box growth, MPI, and tests |
| [Output and Visualization](user-guide/output-and-visualization.md) | HDF5 checkpoints/snapshots, VTK (`.vtu`/`.pvtu`), Python/MATLAB post-processing |
| [Equations of State](user-guide/equations-of-state.md) | `IdealGas`, `Tillotson`, `OndrejEOS`, `MixedEOS` |
| [Radiation Transport](user-guide/radiation.md) | Grey/multigroup diffusion, STORM IMC/DDMC/WaveTransport, MACE Compton, polarization |
| [Gravity](user-guide/gravity.md) | Barnes-Hut self-gravity trees, serial/MPI FMM, and external/TDE gravity models |
| [AMR](user-guide/amr.md) | 3D adaptive mesh refinement and derefinement |
| [Boundary Conditions](user-guide/boundary-conditions.md) | Rigid wall, periodic, inflow/outflow, axisymmetric wedge, 1D Lagrangian |
| **Radiation Deep Dives** | |
| [STORM GPU Offload](radiation/gpu_offload.md) | What runs on GPU via VOLT/Kokkos, what stays on host, and architecture notes |
| [DDMC Leakage & Moving Interfaces](radiation/ddmc_wollaeger_interface.md) | Contiguous grey-band DDMC and moving IMC-DDMC interface transport |
| [Post-Process Band Weight Window](radiation/postprocess-band-weight-window.md) | Per-group weight window, packet provenance, generation Stokes records, restart schema |
| [Post-Process Restart](radiation/postprocess-restart.md) | Adding Monte Carlo generations to an existing post-process result |
| [Post-Process Cooling Limit](radiation/postprocess-cooling-limit.md) | Capping volume emission of cells that cool faster than the hydro step |
| [Post-Process Generation Batches](radiation/postprocess-generation-batches.md) | Generating and transporting a generation in per-rank batches to bound memory |
| [Post-Process Sharded Learned Scores](radiation/postprocess-sharded-learned-scores.md) | Owner-rank sharded learned-cell score maps, Neyman allocation, and restart |
| **Architecture** | |
| [Code Overview](architecture/overview.md) | Directory layout, key abstractions, and VOLT/MPI execution model |
| [Mesh and Tessellation](architecture/mesh-and-tessellation.md) | MadVoro Delaunay/Clipping builders, thread subdomains, wedge planes, MadCart, point motion |
| [Hydrodynamics](architecture/hydrodynamics.md) | Godunov ALE scheme, HLLC, `LinearGauss3D`, VOLT kernels |
| [MPI Parallelism](architecture/mpi-parallelism.md) | Domain decomposition, load balancing, `mpi_utils`, parallel I/O |
| [Serial FMM Gravity](architecture/fmm-gravity.md) | Serial Fast Multipole Method self-gravity backend |
| [MPI FMM Gravity](architecture/mpi-fmm-gravity.md) | Distributed MPI Fast Multipole Method self-gravity |
| [MPI FMM Patch Forest](architecture/mpi-fmm-patch-forest.md) | Persistent patch-forest reuse and LET diagnostics |
| [Distributed AMR `clipCells`](distributed_amr_clipcells.md) | Load-balanced distributed cell clipping during MPI AMR |
| **Regression Tests** | |
| [Overview](regression-tests/overview.md) | How the THUNDER regression framework works |
| [Running Tests](regression-tests/running-tests.md) | CLI usage, modes, SLURM/local options, interpreting results |
| [Test Catalog](regression-tests/test-catalog.md) | All 108 unified regression tests (RICH, STORM, MadVoro) plus 7 standalone VOLT tests |
| **Examples** | |
| [Sod Shock Tube](examples/sod-shock-tube.md) | 1D serial example |
| [Sedov Blast Wave](examples/sedov-blast-wave.md) | 3D serial/MPI example (`runs/sedov_3d/main.cpp`) |
| [Marshak Wave](examples/marshak-wave.md) | Radiation diffusion example |
| [Lane-Emden](examples/lane-emden.md) | Self-gravity example |
| **Reference** | |
| [FAQ](faq.md) | Frequently asked questions |
| [Troubleshooting](troubleshooting.md) | Common build, runtime, GPU, MPI, and regression test errors |
| [Contributing](contributing.md) | Code style, adding physics/tests under THUNDER, git workflow |
| [Changelog](changelog.md) | Notable changes and version history |

## Publications

- Serial version: Yalinewich, Steinberg & Sari (2015), [ApJS 216, 35](https://doi.org/10.1088/0067-0049/216/2/35)
- Parallel version: Steinberg, Yalinewich & Sari (2015), [ApJS 216, 14](https://ui.adsabs.harvard.edu/abs/2015ApJS..216...14S/abstract)
