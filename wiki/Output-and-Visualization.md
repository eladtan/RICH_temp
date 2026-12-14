# Output and Visualization

RICH writes 3D simulation state to HDF5 snapshots (`.h5`), optional VTK unstructured grids (`.vtu` / `.pvtu`) for ParaView/VisIt, and lightweight text profiles for regression validation and quick plotting.

## HDF5 Snapshots (`source/3D/output/write3D.hpp`)

### Writing Snapshots

```cpp
#include "source/3D/output/write3D.hpp"
#include "source/3D/output/read3D.hpp"

// From HDSim3D (serial or MPI; optional appendices, mpi_write, write_vtu=true by default):
WriteSnapshot3D(sim, "snap_100.h5");
WriteSnapshot3D(sim, "snap_100.h5", appendices,
#ifdef RICH_MPI
                /*mpi_write=*/true,
#endif
                /*write_vtu=*/true);

// Full Simulation checkpoints (includes PhysicsStepIOHandler & /individual_time_steps):
WriteSimulation(simulation, "checkpoint_100.h5");
ReadSimulation("checkpoint_100.h5", simulation);
```

Additional writers in `source/3D/output/write3D.hpp`:

| Function | Description |
|----------|-------------|
| `WriteSnapshot3D(sim, filename, appendices, [mpi_write], write_vtu)` | Write full HDF5 snapshot (and optionally VTU) from `HDSim3D` |
| `WriteSnapshot3DParallel(sim, filename, appendices, write_vtu)` | Parallel MPI snapshot writer |
| `WriteSnapshot3DParallel_AOS(...)` | Parallel array-of-structures HDF5 writer |
| `WriteSimulation(simulation, filename, [parallel])` | Write `Simulation` state (including `/individual_time_steps` when active) |
| `WriteVoronoi` / `WriteVoronoiParallel` / `WriteVoronoiSerial` / `WriteVoronoiVTKOnly` | Write Voronoi mesh + custom scalar/string arrays to HDF5 and/or VTU |
| `WritePoints` / `WritePointsParallel` | Write raw point coordinates and optional per-point data |

### HDF5 File Structure

- **Serial snapshots** store datasets under `/`.
- **MPI snapshots** store global metadata at `/` and per-rank datasets under `/rank0/`, `/rank1/`, etc.
- **Individual-timestep checkpoints** additionally store a versioned `/individual_time_steps` group (time origin, quantum, current tick, options, stable cell IDs, per-cell ticks/bins/pending sources, point velocities, cached accelerations, gravity half-kick flags, radiation defect/repair accounting, and partial-mesh target IDs). See [Individual Timesteps](Individual-Timesteps).

| Dataset | Type | Description |
|---------|------|-------------|
| `X`, `Y`, `Z` | `double[]` | Voronoi generator coordinates |
| `CMx`, `CMy`, `CMz` | `double[]` | Cell center-of-mass coordinates |
| `Density` | `double[]` | Mass density |
| `Pressure` | `double[]` | Thermal pressure |
| `InternalEnergy` | `double[]` | Specific internal energy |
| `Temperature` | `double[]` | Material temperature |
| `Vx`, `Vy`, `Vz` | `double[]` | Fluid velocity components |
| `Erad` | `double[]` | Grey radiation energy per unit mass |
| `Eg_0`, `Eg_1`, ... | `double[]` | Per-group radiation energy per unit mass (multigroup) |
| `Volume` | `double[]` | Cell volume |
| `ID` | `size_t[]` | Stable cell identifier |
| `Box` | `double[6]` | Domain bounds `[ll.x, ll.y, ll.z, ur.x, ur.y, ur.z]` |
| `Time` | `double` | Simulation time |
| `Cycle` | `int` | Simulation cycle number |
| `/tracers/<name>` | `double[]` | Passive tracer fields |
| `/stickers/<name>` | `bool[]` | Boolean cell markers |

### Reading Snapshots in Python

```python
import h5py
import numpy as np

with h5py.File("snap_final.h5", "r") as f:
    if "rank0" in f:
        ranks = []
        r = 0
        while f"rank{r}" in f:
            ranks.append(f[f"rank{r}"])
            r += 1
        x = np.concatenate([g["X"][:] for g in ranks])
        density = np.concatenate([g["Density"][:] for g in ranks])
    else:
        x = f["X"][:]
        density = f["Density"][:]
    time = f["Time"][()]
    print(f"Time: {time}, Cells: {len(x)}")
```

For multigroup radiation data, read `Erad` and `Eg_0`, `Eg_1`, ... up to `ENERGY_GROUPS_NUM - 1`.

### Reading Snapshots in C++ (`source/3D/output/read3D.hpp`)

```cpp
#include "source/3D/output/read3D.hpp"

Snapshot3D snap = ReadSnapshot3D("snap_final.h5");
// snap.mesh_points        -- std::vector<Vector3D>
// snap.cells              -- std::vector<ComputationalCell3D>
// snap.volumes            -- std::vector<double>
// snap.time, snap.cycle
// snap.ll, snap.ur, snap.tracerstickernames
```

In MPI builds, `ReadSnapshot3DParallel`, `ReadSnapshot3DParallel_AOS`, `ReadVoronoiPointsParallel`, and `GetNumberOfRanksInHDF` are also declared in `source/3D/output/read3D.hpp`.

### Diagnostic Appendices

Attach custom per-cell diagnostic datasets to HDF5 snapshots by subclassing `DiagnosticAppendix3D` (`source/3D/output/DiagnosticAppendix3D.hpp`):

```cpp
class MyDiagnostic : public DiagnosticAppendix3D {
public:
    std::string getName() const override { return "MyField"; }
    std::vector<double> operator()(const HDSim3D& sim) const override {
        std::vector<double> out(sim.getCells().size());
        // compute per-cell values
        return out;
    }
};
```

Pass a vector of `DiagnosticAppendix3D*` to `WriteSnapshot3D`. See [Simulation Setup](Simulation-Setup) for `Dissipation` and gradient appendix examples.

### Monte Carlo Post-Processing HDF5 Output

The IMC post-processing suite (`source/3D/radiation/postprocess/`) writes HDF5 results containing `/passes/forward/` (multigroup) and `/passes/grey/`, `/metadata/build/energy_groups`, `/restart/history/segment_NNNN/`, per-pass `statistics_state/`, `learned_state/` (including schema-3 `weight_split/` state), `load_balance/`, and optional `diagnostics/packet_provenance` and `diagnostics/generation_stokes`. See [Radiation Transport](Radiation-Transport).

## VTK / PVTU Output

VTK 9.x is a required dependency. `WriteSnapshot3D` and `WriteSnapshot3DParallel` write VTK polyhedral unstructured grids by default (`write_vtu = true`, via `write_vtu3d::write_vtu_3d` in `source/3D/output/write_vtu_3d.hpp`):

- **Serial builds:** writes a compressed `<stem>.vtu` file containing `VTK_POLYHEDRON` cells, all fields, tracers, stickers, appendices, and `TIME` / `CYCLE` field data.
- **MPI builds:** uses `vtkXMLPUnstructuredGridWriter` to write a parallel `<stem>.pvtu` master file and per-rank `.vtu` pieces (with an extra `mpi_rank` cell field).

1. Open the `.vtu` (serial) or `.pvtu` (MPI) file in ParaView or VisIt.
2. Apply **Slice**, **Clip**, or **Threshold** filters to inspect interior 3D structure.
3. Color by `Density`, `Pressure`, `Temperature`, `Erad`, `Eg_0`, `mpi_rank`, tracers, or custom appendices.

## Visualization Scripts (`visualisation/`)

| Script | Language | Purpose |
|--------|----------|---------|
| `visualisation/plot_band_polarization.py` | Python | Plot multigroup band spectra and Stokes linear polarization from MC post-process outputs |
| `visualisation/lose_compression.py` | Python | Lossy/compression utility for snapshot data |
| `visualisation/two_dimensional/python/hdf5_voronoi_plot.py` | Python | 2D Voronoi cell plot from HDF5 |
| `visualisation/two_dimensional/python/plot_unstructured.py` | Python | Delaunay-based 2D contour plots |
| `visualisation/two_dimensional/python/multiplot.py` | Python | Multi-file snapshot plotting |
| `visualisation/two_dimensional/python/patch_plot.py` | Python | Matplotlib `PolyCollection` Voronoi display |
| `visualisation/one_dimensional/python/plotit.py` | Python | 1D profile plotting |
| `visualisation/three_dimensional/matlab/readHDF5Data.m` | MATLAB | 3D HDF5 snapshot reader |
| `visualisation/two_dimensional/matlab/read_hdf.m`, `read_hdfMPI.m` | MATLAB | 2D serial / MPI HDF5 readers |
| `visualisation/one_dimensional/matlab/read_hdf1D.m` | MATLAB | 1D HDF5 reader |

## Regression Plots and Reports

```bash
# Plot regression results against analytical solutions
python3 regression_tests/plot_results.py --all --output-dir regression_tests/plots

# Generate LaTeX/PDF regression report
python3 regression_tests/generate_test_report.py
```

## Text Profile Output

Many examples (such as `runs/sedov_3d/main.cpp` writing `sedov_profile.txt`) and regression tests write lightweight ASCII profiles for fast analytical comparison and plotting with `numpy.loadtxt`.

## See Also

- [Simulation Setup](Simulation-Setup) -- Checkpointing and `DiagnosticAppendix3D`
- [Individual Timesteps](Individual-Timesteps) -- `/individual_time_steps` HDF5 checkpoint format
- [Radiation Transport](Radiation-Transport) -- Post-process HDF5 schema and polarization outputs
