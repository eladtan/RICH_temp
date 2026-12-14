# Output and Visualization

RICH supports two HDF5 output layers — full `Simulation` checkpoints (`WriteSimulation` / `ReadSimulation`) and `HDSim3D` snapshots (`WriteSnapshot3D` / `WriteSnapshot3DParallel` / `ReadSnapshot3D`) — along with VTK XML (`.vtu` / `.pvtu`) output for ParaView and VisIt.

## Simulation Checkpoints (`WriteSimulation` / `ReadSimulation`)

For `Simulation`-based runs (including coupled hydro, radiation diffusion, Monte Carlo particles, load balancers, and individual-timestep scheduler state), use `WriteSimulation` and `ReadSimulation`:

```cpp
#include "source/3D/output/write3D.hpp"
#include "source/3D/output/read3D.hpp"

// Write full checkpoint (under RICH_MPI, 3rd arg parallel defaults to true)
WriteSimulation(simulation, "checkpoint_100.h5");

// Reload into a Simulation configured with the same PhysicsStep objects
ReadSimulation("checkpoint_100.h5", simulation);
```

In MPI builds with `parallel = true` (default), each rank writes `<stem>/<rank>.h5` concurrently and rank 0 creates `<filename>` containing global metadata (`/Box`, `/Time`, `/Cycle`, `/TimeStep`, `/WallclockTime`, `/load_balance/*`, and `/individual_time_steps/*` when active) plus HDF5 external links `/rank0`, `/rank1`, ... pointing to the per-rank files. Each rank piece stores `/cells`, `/extensives`, `/tess/{mesh_points,volumes,CM,points_manager}`, physics-step groups (via `PhysicsStepIOHandler`, including MC particles for `RadiationMCStep`), and per-rank individual-timestep state.

## HDF5 Snapshots (`WriteSnapshot3D`)

For field-oriented analysis snapshots of an `HDSim3D` object, use `WriteSnapshot3D` or `WriteSnapshot3DParallel`:

```cpp
#include "source/3D/output/write3D.hpp"

// Serial or serialized-MPI single-file snapshot (also writes .vtu/.pvtu by default)
WriteSnapshot3D(sim, "snap_100.h5");

// Disable VTU output if only HDF5 is needed:
#ifdef RICH_MPI
WriteSnapshot3D(sim, "snap_100.h5", {}, /* mpi_write */ true, /* write_vtu */ false);
// Or concurrent per-rank files + master file with external links:
WriteSnapshot3DParallel(sim, "snap_100.h5", {}, /* write_vtu */ false);
#else
WriteSnapshot3D(sim, "snap_100.h5", {}, /* write_vtu */ false);
#endif
```

Additional output helpers in `source/3D/output/write3D.hpp` include `WriteSnapshot3DParallel_AOS`, `WriteVoronoi`, `WriteVoronoiParallel`, `WriteVoronoiSerial`, `WriteVoronoiVTKOnly`, `WritePoints`, and `WritePointsParallel`.

### Snapshot HDF5 File Structure

**Serial snapshots** write all datasets to the root group `/`.

**MPI snapshots** place global metadata (`/Box`, `/Time`, `/Cycle`) at the root and per-rank datasets under `/rank0/`, `/rank1/`, ... (either directly in one file for `WriteSnapshot3D`, or via external links to `<stem>/<rank>.h5` for `WriteSnapshot3DParallel`).

| Dataset | Type | Description |
|---------|------|-------------|
| `X`, `Y`, `Z` | `double[]` | Voronoi generator (mesh point) coordinates |
| `CMx`, `CMy`, `CMz` | `double[]` | Cell center-of-mass coordinates |
| `Density` | `double[]` | Mass density |
| `Pressure` | `double[]` | Pressure |
| `InternalEnergy` | `double[]` | Specific internal energy |
| `Temperature` | `double[]` | Temperature |
| `Vx`, `Vy`, `Vz` | `double[]` | Velocity components |
| `Erad` | `double[]` | Radiation energy per unit mass |
| `Eg_0`, `Eg_1`, ... | `double[]` | Per-group radiation energy per unit mass (`ENERGY_GROUPS_NUM` groups) |
| `Volume` | `double[]` | Cell volume |
| `ID` | `size_t[]` | Stable cell ID |
| `Box` | `double[6]` | Domain bounds `[ll.x, ll.y, ll.z, ur.x, ur.y, ur.z]` |
| `Time` | `double` | Simulation time |
| `Cycle` | `size_t` | Simulation cycle number |
| `/tracers/<name>` | `double[]` | Passive tracer fields |
| `/stickers/<name>` | `double[]` | Boolean marker fields (stored as `0.0` / `1.0`) |

### Reading Snapshots in Python

```python
import h5py
import numpy as np

with h5py.File("snap_100.h5", "r") as f:
    x = f["X"][:]
    y = f["Y"][:]
    z = f["Z"][:]
    density = f["Density"][:]
    pressure = f["Pressure"][:]
    time = f["Time"][()]
    print(f"Time: {time}, Cells: {len(x)}")
```

For MPI snapshots (works identically for both single-file and externally linked parallel snapshots):

```python
import h5py
import numpy as np

with h5py.File("snap_100.h5", "r") as f:
    all_density = []
    all_x = []
    rank = 0
    while f"rank{rank}" in f:
        grp = f[f"rank{rank}"]
        all_x.append(grp["X"][:])
        all_density.append(grp["Density"][:])
        rank += 1
    x = np.concatenate(all_x)
    density = np.concatenate(all_density)
```

### Reading Snapshots in C++

```cpp
#include "source/3D/output/read3D.hpp"

Snapshot3D snap = ReadSnapshot3D("snap_100.h5");
// snap.mesh_points        -- std::vector<Vector3D>
// snap.cells              -- std::vector<ComputationalCell3D>
// snap.volumes            -- std::vector<double>
// snap.time               -- double
// snap.cycle              -- int
// snap.ll, snap.ur        -- domain box corners (Vector3D)
// snap.tracerstickernames -- pair of tracer and sticker name vectors
```

In MPI builds, `ReadSnapshot3D(fname, mpi_write = false, fake_rank = -1)`, `ReadSnapshot3DParallel(fname, fake_rank = -1)`, `ReadSnapshot3DParallel_AOS(fname, fake_rank = -1)`, `ReadVoronoiPointsParallel(fname)`, and `GetNumberOfRanksInHDF(fname)` are also available in `source/3D/output/read3D.hpp`.

### Diagnostic Appendices

Custom per-cell diagnostic fields can be added to `WriteSnapshot3D` / `WriteSnapshot3DParallel` by implementing `DiagnosticAppendix3D` (`source/3D/output/DiagnosticAppendix3D.hpp`):

```cpp
class MyDiagnostic : public DiagnosticAppendix3D {
public:
    std::string getName() const override { return "MyField"; }
    std::vector<double> operator()(const HDSim3D& sim) const override {
        // compute per-cell diagnostic field (length sim.getTessellation().GetPointNo())
    }
};
```

Pass appendices to `WriteSnapshot3D`:

```cpp
MyDiagnostic diag;
std::vector<DiagnosticAppendix3D*> appendices = {&diag};
#ifdef RICH_MPI
WriteSnapshot3D(sim, "snap.h5", appendices, /* mpi_write */ true, /* write_vtu */ true);
#else
WriteSnapshot3D(sim, "snap.h5", appendices, /* write_vtu */ true);
#endif
```

See [Simulation Setup > Diagnostic Appendices](simulation-setup.md#diagnostic-appendices) for built-in dissipation and gradient examples.

### Tracers and Stickers in Snapshots

Tracer fields (per-cell scalar values) are written under `/tracers/` and stickers under `/stickers/`. Register names at simulation startup before constructing cells or snapshots:

```cpp
ComputationalCell3D::tracerNames.push_back("Entropy");
ComputationalCell3D::tracerNames.push_back("Star");
ComputationalCell3D::stickerNames.push_back("Boundary");
```

### Reading Multigroup Radiation Data in Python

```python
import h5py
import numpy as np

with h5py.File("snap.h5", "r") as f:
    # Total radiation energy per mass
    Erad = f["Erad"][:]

    # Per-group radiation energy per mass
    n_groups = 0
    while f"Eg_{n_groups}" in f:
        n_groups += 1
    Eg = np.array([f[f"Eg_{g}"][:] for g in range(n_groups)])
    # Eg shape: (n_groups, n_cells)
```

## VTK / PVTU Output

`WriteSnapshot3D` and `WriteSnapshot3DParallel` write VTK unstructured-grid polyhedral meshes by default (`write_vtu = true`), using `write_vtu3d::write_vtu_3d` (`source/3D/output/write_vtu_3d.hpp`):

- **Serial builds**: writes a compressed `<stem>.vtu` file containing every Voronoi cell as a `VTK_POLYHEDRON`, all scalar/vector cell fields, tracers, stickers, appendices, and `TIME` / `CYCLE` field data.
- **MPI builds**: uses `vtkXMLPUnstructuredGridWriter` to write a parallel `<stem>.pvtu` master file and per-rank `.vtu` pieces inside a subdirectory (sanitizing any `.` in the stem to `_`), with an extra `mpi_rank` cell field. Open the `.pvtu` file directly in ParaView or VisIt.

For standalone VTK export without HDF5, use `WriteVoronoiVTKOnly` (`source/3D/output/write3D.hpp`) or call `write_vtu3d::write_vtu_3d(...)` directly.

## Visualization Scripts

RICH includes helper scripts under `visualisation/`:

### 3D / Radiation Analysis (Python & MATLAB)

| Script | Description |
|--------|-------------|
| `visualisation/plot_band_polarization.py` | Plot band-integrated polarization maps/profiles from polarized MC post-process outputs |
| `visualisation/lose_compression.py` | Lossy HDF5 compression utility for snapshots |
| `visualisation/three_dimensional/matlab/readHDF5Data.m` | 3D HDF5 reader for MATLAB |

### 2D Visualization (Python & MATLAB)

| Script | Description |
|--------|-------------|
| `visualisation/two_dimensional/python/hdf5_voronoi_plot.py` | Voronoi cell plot from HDF5 |
| `visualisation/two_dimensional/python/plot_unstructured.py` | Delaunay-based contour plots |
| `visualisation/two_dimensional/python/multiplot.py` | Multi-file snapshot plotting |
| `visualisation/two_dimensional/python/patch_plot.py` | PolyCollection Voronoi display |
| `visualisation/two_dimensional/matlab/read_hdf.m` | Read serial 2D HDF5 |
| `visualisation/two_dimensional/matlab/read_hdfMPI.m` | Read MPI 2D HDF5 |

### 1D Visualization (Python & MATLAB)

| Script | Description |
|--------|-------------|
| `visualisation/one_dimensional/python/plotit.py` | Simple 1D profile plotting |
| `visualisation/one_dimensional/matlab/read_hdf1D.m` | Read 1D HDF5 in MATLAB |

## Regression Test Plots

The regression framework includes a plotting tool (`regression_tests/plot_results.py`) that compares simulation profiles against analytical solutions and saves figures to `regression_tests/plots/`:

```bash
# Plot tests from the latest regression_results/<timestamp> directory
python3 regression_tests/plot_results.py

# Plot a specific results directory
python3 regression_tests/plot_results.py --results-dir regression_results/<timestamp>

# Plot all supported tests regardless of regression_results
python3 regression_tests/plot_results.py --all

# Plot specific test(s) into a custom directory
python3 regression_tests/plot_results.py --test sedov_3d_mpi --test mach2_diffusion --output-dir /tmp/plots
```

## Text Output

Many regression tests (and `runs/sedov_3d/main.cpp`) also write lightweight text profiles for fast analytical comparison:

```cpp
std::ofstream f("profile.txt");
for (size_t i = 0; i < cells.size(); ++i)
    f << x[i] << " " << cells[i].density << " " << cells[i].pressure << "\n";
```

## ParaView Workflow

1. Enable VTU output in `WriteSnapshot3D` / `WriteSnapshot3DParallel` (enabled by default, `write_vtu = true`) or call `WriteVoronoiVTKOnly`.
2. Open the `.vtu` (serial) or `.pvtu` (MPI) file in ParaView.
3. Use ParaView's **Clip**, **Slice**, and **Threshold** filters to inspect the 3D polyhedral Voronoi mesh.
4. Color cells by any field (`Density`, `Pressure`, `Temperature`, `Erad`, `Eg_0`, `mpi_rank`, tracers, or diagnostic appendices).
