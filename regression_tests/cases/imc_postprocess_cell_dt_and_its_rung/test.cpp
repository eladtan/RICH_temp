#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include <mpi_utils/serialize/Serializer.hpp>
#include "source/mpi/mpi_commands_3d.hpp"
#include "source/3D/tessellation/MeshDecomposer3D/load_balancing/HilbertLoadBalancer.hpp"
#include "source/3D/tessellation/MeshDecomposer3D/hilbert/rectangular/HilbertRectangularConvertor3D.hpp"
#endif

#include "VOLT/Finalize.hpp"
#include "source/3D/elementary/Vector3D.hpp"
#include "source/3D/output/Snapshot3D.hpp"
#include "source/3D/output/read3D.hpp"
#include "source/3D/output/write3D.hpp"
#include "source/3D/radiation/postprocess/CoolingLimitTimeStep.hpp"
#include "source/3D/radiation/postprocess/IMCPostProcess.hpp"
#include "source/3D/radiation/postprocess/PostProcessConfig.hpp"
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/SourceTerm3D.hpp"
#include "source/newtonian/three_dimensional/computational_cell.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/utils/hdf5/HDF5Writer.hpp"

namespace fs = std::filesystem;

namespace {

int gRank = 0;
int gSize = 1;
int gFailures = 0;

double RelDiff(double a, double b)
{
    double const scale = std::max({std::abs(a), std::abs(b), 1e-300});
    return std::abs(a - b) / scale;
}

void CheckAll(bool localCond, std::string const& label)
{
    int localOk = localCond ? 1 : 0;
    int globalOk = localOk;
#ifdef RICH_MPI
    MPI_Allreduce(&localOk, &globalOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (globalOk != 1) {
        ++gFailures;
        if (gRank == 0)
            std::cerr << "FAIL: " << label << std::endl;
    } else if (gRank == 0) {
        std::cout << "PASS: " << label << std::endl;
    }
}

void Barrier()
{
#ifdef RICH_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
}

std::vector<Vector3D> DistributePointsInitial(std::vector<Vector3D> const& globalPoints)
{
    std::vector<Vector3D> local;
    for (size_t i = 0; i < globalPoints.size(); ++i) {
        if (static_cast<int>(i % static_cast<size_t>(gSize)) == gRank)
            local.push_back(globalPoints[i]);
    }
    return local;
}

void WriteSyntheticSnapshotFile(
    std::string const& filename,
    int fileRanks,
    bool writeCellDt,
    bool writeTimeStep,
    double timeStepVal)
{
    if (gRank != 0)
        return;

    HDF5Writer writer(filename);
    std::vector<double> const box = {0.0, 0.0, 0.0, 10.0, 10.0, 10.0};
    writer.WriteElement("/Box", box);
    writer.WriteElement("/Time", 42.0);
    writer.WriteElement("/Cycle", 7);
    if (writeTimeStep)
        writer.WriteElement("/TimeStep", timeStepVal);

    auto writeGroup = [&](std::string const& prefix, int rankIdx) {
        size_t const n = 3;
        std::vector<double> x(n), y(n), z(n), rho(n), p(n), e(n), T(n), vx(n), vy(n), vz(n), erad(n), vol(n), dt(n);
        std::vector<size_t> ids(n);
        for (size_t i = 0; i < n; ++i) {
            size_t const gid = static_cast<size_t>(rankIdx) * n + i;
            x[i] = 0.5 + static_cast<double>(gid) * 0.1;
            y[i] = 1.0 + static_cast<double>(i);
            z[i] = 2.0 + static_cast<double>(rankIdx) * 0.25;
            rho[i] = 1.0e-3;
            p[i] = 1.0e5;
            e[i] = 1.5e8;
            T[i] = 1.0e4;
            vx[i] = 0.0;
            vy[i] = 0.0;
            vz[i] = 0.0;
            erad[i] = 1.0e3;
            vol[i] = 1.0;
            ids[i] = gid + 100;
            dt[i] = 0.5 * static_cast<double>(gid + 1);
        }
        writer.WriteElement(prefix + "/X", x);
        writer.WriteElement(prefix + "/Y", y);
        writer.WriteElement(prefix + "/Z", z);
        writer.WriteElement(prefix + "/Density", rho);
        writer.WriteElement(prefix + "/Pressure", p);
        writer.WriteElement(prefix + "/InternalEnergy", e);
        writer.WriteElement(prefix + "/Temperature", T);
        writer.WriteElement(prefix + "/Vx", vx);
        writer.WriteElement(prefix + "/Vy", vy);
        writer.WriteElement(prefix + "/Vz", vz);
        writer.WriteElement(prefix + "/Erad", erad);
        writer.WriteElement(prefix + "/Volume", vol);
        writer.WriteElement(prefix + "/ID", ids);
        for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g) {
            std::vector<double> eg(n, 1.0e3 / static_cast<double>(ENERGY_GROUPS_NUM));
            writer.WriteElement(prefix + "/Eg_" + std::to_string(g), eg);
        }
        if (writeCellDt)
            writer.WriteElement(prefix + "/CellDt", dt);
    };

    if (fileRanks <= 0) {
        writeGroup("", 0);
    } else {
        for (int r = 0; r < fileRanks; ++r)
            writeGroup("/rank" + std::to_string(r), r);
    }
    writer.Close();
}

// ---------------------------------------------------------------------------
// Test 1: ComputationalCell3D::dt constructors, copy/replace, AddMult/AddMult3
// ---------------------------------------------------------------------------
void TestComputationalCellDtHygiene()
{
    ComputationalCell3D c0;
    ComputationalCell3D c1(2.0, 3.0, 4.0, 11, Vector3D(1.0, -2.0, 3.0));
    std::array<double, MAX_TRACERS> tr{};
    std::array<bool, MAX_STICKERS> st{};
    tr[0] = 0.25;
    st[0] = true;
    ComputationalCell3D c2(5.0, 6.0, 7.0, 22, Vector3D(-1.0, 0.5, 2.0), tr, st);

    CheckAll(c0.dt == 0.0 && c1.dt == 0.0 && c2.dt == 0.0,
             "ComputationalCell3D constructors initialize dt to 0.0");

    c1.dt = 3.25;
    ComputationalCell3D c1Copy(c1);
    ComputationalCell3D c1Assign;
    c1Assign = c1;
    ComputationalCell3D c1Replace;
    ReplaceComputationalCell(c1Replace, c1);
    CheckAll(c1Copy.dt == 3.25 && c1Assign.dt == 3.25 && c1Replace.dt == 3.25,
             "ComputationalCell3D copy/assign/replace preserve dt");

    ComputationalCell3D slope;
    slope.density = 1.5;
    slope.velocity = Vector3D(2.0, 3.0, 4.0);
    slope.Erad = 9.0;
    slope.dt = 999.0;

    ComputationalCell3D res = c1;
    res.dt = 7.75;
    ComputationalCellAddMult(res, slope, 2.0);
    CheckAll(res.dt == 7.75 && RelDiff(res.density, 5.0) < 1e-14 && RelDiff(res.Erad, 18.0) < 1e-14,
             "ComputationalCellAddMult preserves res.dt while updating physical fields");

    ComputationalCell3D dx = slope;
    ComputationalCell3D dy = slope;
    ComputationalCell3D dz = slope;
    dx.dt = 100.0;
    dy.dt = -250.0;
    dz.dt = 750.0;
    ComputationalCell3D res3 = c1;
    res3.dt = 11.5;
    ComputationalCellAddMult3(res3, dx, dy, dz, 0.5, -0.25, 1.0);
    CheckAll(res3.dt == 11.5 && RelDiff(res3.density, 2.0 + 1.5 * 1.25) < 1e-14,
             "ComputationalCellAddMult3 preserves res.dt while updating physical fields");
}

// ---------------------------------------------------------------------------
// Test 2: ComputationalCell3D::dt MPI Serializer & Ghost/Migration Round-Trip
// ---------------------------------------------------------------------------
void TestMpiSerializerAndExchange()
{
#ifdef RICH_MPI
    ComputationalCell3D src(1.23, 4.56, 7.89, 98765, Vector3D(0.1, -0.2, 0.3));
    src.temperature = 1.5e5;
    src.dt = 12.345678901234;
    src.Erad = 9.87e6;
    src.Erad_dt = -1.2e3;
    src.Erad_dt_dt = 3.4e2;
    src.cs = 5.6e4;
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        src.Eg[g] = 100.0 * static_cast<double>(g + 1);
    src.tracers[0] = 0.75;
    src.stickers[0] = true;

    Serializer ser;
    size_t const dumped = src.dump(&ser);
    ComputationalCell3D dst;
    size_t const loaded = dst.load(&ser, 0);

    bool serOk = (dumped == loaded) &&
                 (dst.ID == src.ID) &&
                 (dst.dt == src.dt) &&
                 (dst.density == src.density) &&
                 (dst.Erad == src.Erad) &&
                 (dst.temperature == src.temperature) &&
                 (dst.cs == src.cs) &&
                 (dst.Eg == src.Eg);
    CheckAll(serOk, "ComputationalCell3D Serializer dump/load round-trips dt bit-for-bit");

    // Multi-rank Voronoi3D migration + ghost exchange round-trip
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(4.0, 4.0, 4.0);
    std::vector<Vector3D> const allPts = CartesianMesh(4, 4, 4, ll, ur);
    std::vector<Vector3D> localPts;
    std::vector<ComputationalCell3D> localCells;
    if (gRank == 0) {
        // Put all points initially on rank 0 so all other ranks start empty (N_owned == 0)
        // before BuildParallel migrates them!
        localPts = allPts;
        localCells.resize(allPts.size());
        for (size_t i = 0; i < allPts.size(); ++i) {
            localCells[i].ID = i + 1;
            localCells[i].density = 1.0;
            localCells[i].pressure = 1.0;
            localCells[i].internal_energy = 1.5;
            localCells[i].temperature = 1.0e4;
            localCells[i].dt = 0.25 * static_cast<double>(i + 1);
        }
    }

    Voronoi3D tess(ll, ur);
    tess.BuildParallel(localPts);
    ComputationalCell3D proto;
    MPI_exchange_data(tess, localCells, false, 1, &proto);
    MPI_exchange_data(tess, localCells, true, 1, &proto);

    size_t const nOwned = tess.GetPointNo();
    bool exchOk = (localCells.size() == tess.GetTotalPointNumber());
    for (size_t i = 0; exchOk && i < nOwned; ++i) {
        double const expected = 0.25 * static_cast<double>(localCells[i].ID);
        if (localCells[i].dt != expected)
            exchOk = false;
    }
    for (auto const& ghostList : tess.GetGhostIndeces()) {
        for (size_t gIdx : ghostList) {
            if (gIdx >= localCells.size()) {
                exchOk = false;
                break;
            }
            double const expected = 0.25 * static_cast<double>(localCells[gIdx].ID);
            if (localCells[gIdx].dt != expected)
                exchOk = false;
        }
    }
    CheckAll(exchOk, "MPI_exchange_data (sent + ghost) preserves ComputationalCell3D::dt bit-for-bit");
#else
    CheckAll(true, "ComputationalCell3D MPI serializer test skipped in serial build");
#endif
}

// ---------------------------------------------------------------------------
// Test 3: HDSim3D::timeAdvance2, WriteSnapshot3D*, ReadSnapshot3D* (/CellDt,
//         /TimeStep fallback, mpiSize > fileRanks, mpiSize < fileRanks)
// ---------------------------------------------------------------------------
void TestSnapshotCellDtPersistence(fs::path const& workDir)
{
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(4.0, 4.0, 4.0);
    std::vector<Vector3D> const globalPts = CartesianMesh(4, 4, 4, ll, ur);
    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    std::vector<Vector3D> initPts = DistributePointsInitial(globalPts);
    tess.BuildParallel(initPts);
#else
    tess.Build(globalPts);
#endif
    size_t const nOwned = tess.GetPointNo();
    IdealGas eos(5.0 / 3.0);
    std::vector<ComputationalCell3D> cells(nOwned);
    for (size_t i = 0; i < nOwned; ++i) {
        Vector3D const p = tess.GetMeshPoint(i);
        size_t const ix = static_cast<size_t>(std::floor(p.x));
        size_t const iy = static_cast<size_t>(std::floor(p.y));
        size_t const iz = static_cast<size_t>(std::floor(p.z));
        cells[i].ID = 1 + ix + 4 * (iy + 4 * iz);
        cells[i].density = 1.0;
        cells[i].pressure = 1.0;
        cells[i].internal_energy = eos.dp2e(1.0, 1.0, cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].temperature = 1.0e4;
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].Erad = 0.0;
        cells[i].dt = 0.0;
    }

    Eulerian3D pm;
    ZeroForce3D force;
    CourantFriedrichsLewy tsc(0.3, 1.0, force);
    Hllc3D rs;
    RigidWallFlux3D rigidFlux(rs);
    RegularFlux3D regularFlux(rs);
    IsBoundaryFace3D boundaryFace;
    IsBulkFace3D bulkFace;
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>> fluxVec = {
        {&boundaryFace, &rigidFlux},
        {&bulkFace, &regularFlux}
    };
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);
    ConditionActionFlux1 fc(fluxVec, interp);
    DefaultCellUpdater cu;
    ConditionExtensiveUpdater3D eu(
        std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                              const ConditionExtensiveUpdater3D::Action3D*>>{});

    std::vector<Conserved3D> extensives(nOwned);
    for (size_t i = 0; i < nOwned; ++i)
        PrimitiveToConserved(cells[i], tess.GetVolume(i), extensives[i]);
    ProgressTracker pt;

    HDSim3D sim(tess, cells, extensives, eos, pt, pm, tsc, fc, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
    sim.SetTimeStep(10.0);
    sim.timeAdvance2();
    double const hydroDt = sim.getTimeStep();
    bool hdsimDtOk = std::isfinite(hydroDt) && hydroDt > 0.0;
    for (size_t i = 0; hdsimDtOk && i < sim.getTessellation().GetPointNo(); ++i) {
        if (RelDiff(sim.getCells()[i].dt, hydroDt) > 1e-15)
            hdsimDtOk = false;
    }
    CheckAll(hdsimDtOk, "HDSim3D::timeAdvance2 stamps cells_[i].dt = dt");

    // Stamp distinct per-cell dt values and round-trip via WriteSnapshot3D / ReadSnapshot3D
    for (size_t i = 0; i < sim.getTessellation().GetPointNo(); ++i)
        sim.getCells()[i].dt = 0.125 * static_cast<double>(sim.getCells()[i].ID);

    std::string const snapPath = (workDir / "hdsim_celldt.h5").string();
#ifdef RICH_MPI
    WriteSnapshot3DParallel(sim, snapPath, {}, false);
    Barrier();
    Snapshot3D loaded = ReadSnapshot3DParallel(snapPath);
#else
    WriteSnapshot3D(sim, snapPath, {}, false);
    Snapshot3D loaded = ReadSnapshot3D(snapPath);
#endif
    bool snapRoundTripOk = (loaded.cells.size() == sim.getTessellation().GetPointNo());
    for (size_t i = 0; snapRoundTripOk && i < loaded.cells.size(); ++i) {
        double const expected = 0.125 * static_cast<double>(loaded.cells[i].ID);
        if (RelDiff(loaded.cells[i].dt, expected) > 1e-15)
            snapRoundTripOk = false;
    }
    CheckAll(snapRoundTripOk, "WriteSnapshot3D*/ReadSnapshot3D* round-trips per-cell /CellDt");

    // Verify Snapshot3D copy constructor / assignment preserve cells[i].dt
    Snapshot3D copied(loaded);
    Snapshot3D assigned;
    assigned = loaded;
    bool copyOk = (copied.cells.size() == loaded.cells.size()) &&
                  (assigned.cells.size() == loaded.cells.size());
    for (size_t i = 0; copyOk && i < loaded.cells.size(); ++i) {
        if (copied.cells[i].dt != loaded.cells[i].dt ||
            assigned.cells[i].dt != loaded.cells[i].dt)
            copyOk = false;
    }
    CheckAll(copyOk, "Snapshot3D copy constructor and assignment preserve cells[i].dt");

    // Fallback test: missing /CellDt -> /TimeStep
    std::string const tsFallbackPath = (workDir / "fallback_timestep.h5").string();
    std::string const legacyZeroPath = (workDir / "legacy_nodt.h5").string();
#ifdef RICH_MPI
    int const synthFileRanks = gSize;
#else
    int const synthFileRanks = 0;
#endif
    WriteSyntheticSnapshotFile(tsFallbackPath, synthFileRanks, false, true, 123.45);
    WriteSyntheticSnapshotFile(legacyZeroPath, synthFileRanks, false, false, 0.0);
    Barrier();
    {
#ifdef RICH_MPI
        Snapshot3D tsSnap = ReadSnapshot3DParallel(tsFallbackPath);
        Snapshot3D zeroSnap = ReadSnapshot3DParallel(legacyZeroPath);
#else
        Snapshot3D tsSnap = ReadSnapshot3D(tsFallbackPath);
        Snapshot3D zeroSnap = ReadSnapshot3D(legacyZeroPath);
#endif
        bool fallbackOk = !tsSnap.cells.empty() && !zeroSnap.cells.empty();
        for (auto const& c : tsSnap.cells)
            if (RelDiff(c.dt, 123.45) > 1e-15) fallbackOk = false;
        for (auto const& c : zeroSnap.cells)
            if (c.dt != 0.0) fallbackOk = false;
        CheckAll(fallbackOk, "ReadSnapshot3D falls back to /TimeStep then 0.0 when /CellDt is absent");
    }

#ifdef RICH_MPI
    // mpiSize > fileRanks test (fileRanks = 1, read on gSize ranks)
    std::string const fewerRanksPath = (workDir / "fewer_file_ranks.h5").string();
    WriteSyntheticSnapshotFile(fewerRanksPath, 1, true, true, 999.0);
    // mpiSize < fileRanks test (fileRanks = gSize + 3, read on gSize ranks with extra rank loop on rank 0)
    int const moreFileRanks = gSize + 3;
    std::string const moreRanksPath = (workDir / "more_file_ranks.h5").string();
    WriteSyntheticSnapshotFile(moreRanksPath, moreFileRanks, true, true, 999.0);
    Barrier();
    {
        Snapshot3D fewer = ReadSnapshot3DParallel(fewerRanksPath);
        bool fewerOk = (gRank == 0) ? (fewer.cells.size() == 3) : fewer.cells.empty();
        for (auto const& c : fewer.cells) {
            double const expected = 0.5 * static_cast<double>(c.ID - 100 + 1);
            if (RelDiff(c.dt, expected) > 1e-15)
                fewerOk = false;
        }
        auto const resolved = imc_postprocess_tde::ResolveCoolingLimitTimeMode(
            imc_postprocess_tde::CoolingLimitTimeMode::Auto, fewer.cells, fewer.cells.size(), false);
        fewerOk = fewerOk && (resolved == imc_postprocess_tde::CoolingLimitTimeMode::Snapshot);
        CheckAll(fewerOk, "mpiSize >= fileRanks ReadSnapshot3DParallel + Auto->Snapshot safe on empty ranks");
    }
    {
        Snapshot3D more = ReadSnapshot3DParallelAllPieces(moreRanksPath);
        int const fileRanks = GetNumberOfRanksInHDF(moreRanksPath);
        unsigned long long localCells = more.cells.size();
        unsigned long long totalCells = 0;
        MPI_Allreduce(&localCells, &totalCells, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        bool moreOk = (fileRanks == moreFileRanks) &&
                      (totalCells == static_cast<unsigned long long>(moreFileRanks) * 3ULL) &&
                      (more.mesh_points.size() == more.cells.size()) &&
                      (more.volumes.size() == more.cells.size());
        for (auto const& c : more.cells) {
            double const expected = 0.5 * static_cast<double>(c.ID - 100 + 1);
            if (RelDiff(c.dt, expected) > 1e-15)
                moreOk = false;
        }
        auto const resolved = imc_postprocess_tde::ResolveCoolingLimitTimeMode(
            imc_postprocess_tde::CoolingLimitTimeMode::Auto, more.cells, more.cells.size(), false);
        moreOk = moreOk && (resolved == imc_postprocess_tde::CoolingLimitTimeMode::Snapshot);
        CheckAll(moreOk, "mpiSize < fileRanks ReadSnapshot3DParallelAllPieces reads every piece and preserves /CellDt");

        // Every cell exactly once, and no rank left with the remainder.
        std::vector<int> seen(static_cast<size_t>(moreFileRanks) * 3, 0);
        bool idsOk = true;
        for (auto const& c : more.cells) {
            size_t const slot = static_cast<size_t>(c.ID) - 100;
            if (slot < seen.size()) ++seen[slot];
            else idsOk = false;
        }
        MPI_Allreduce(MPI_IN_PLACE, seen.data(), static_cast<int>(seen.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        for (int const count : seen)
            idsOk = idsOk && (count == 1);
        CheckAll(idsOk, "ReadSnapshot3DParallelAllPieces returns every cell exactly once");
        size_t const maxPieces = static_cast<size_t>((moreFileRanks + gSize - 1) / gSize);
        CheckAll(more.cells.size() <= maxPieces * 3,
                 "ReadSnapshot3DParallelAllPieces spreads the pieces evenly over the ranks");
    }
#endif
}

// ---------------------------------------------------------------------------
// Test 4: Active 3D ITS (Simulation + IndividualTimeStepScheduler) Stamping,
//         WriteSimulation/ReadSimulation round-trip & CGS timeScale check
// ---------------------------------------------------------------------------
void TestActiveItsStampingAndCgsScaling(fs::path const& workDir)
{
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(6.0, 3.0, 3.0);
    std::vector<Vector3D> const globalPts = CartesianMesh(6, 3, 3, ll, ur);
    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    std::vector<Vector3D> initPts = DistributePointsInitial(globalPts);
    tess.BuildParallel(initPts);
#else
    tess.Build(globalPts);
#endif
    size_t const nOwned = tess.GetPointNo();
    IdealGas eos(5.0 / 3.0);
    std::vector<ComputationalCell3D> cells(nOwned);
    for (size_t i = 0; i < nOwned; ++i) {
        Vector3D const p = tess.GetMeshPoint(i);
        size_t const ix = static_cast<size_t>(std::floor(p.x));
        size_t const iy = static_cast<size_t>(std::floor(p.y));
        size_t const iz = static_cast<size_t>(std::floor(p.z));
        cells[i].ID = 1 + ix + 6 * (iy + 3 * iz);
        cells[i].density = 1.0;
        // High sound speed at ix == 0 to force multiple distinct ITS time_bins.
        cells[i].pressure = (ix == 0) ? 100.0 : 1.0;
        cells[i].internal_energy = eos.dp2e(cells[i].density, cells[i].pressure,
                                            cells[i].tracers, ComputationalCell3D::tracerNames);
        cells[i].temperature = (ix == 0) ? 1.0e6 : 1.0e4;
        cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
        cells[i].Erad = 0.0;
        cells[i].dt = 0.0;
    }

    Eulerian3D pm;
    ZeroForce3D force;
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
    Hllc3D rs;
    RigidWallFlux3D rigidFlux(rs);
    RegularFlux3D regularFlux(rs);
    IsBoundaryFace3D boundaryFace;
    IsBulkFace3D bulkFace;
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>> fluxVec = {
        {&boundaryFace, &rigidFlux},
        {&bulkFace, &regularFlux}
    };
    RigidWallGenerator3D ghost;
    LinearGauss3D interp(eos, ghost);
    ConditionActionFlux1 fc(fluxVec, interp);
    DefaultCellUpdater cu;
    ConditionExtensiveUpdater3D eu(
        std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D*,
                              const ConditionExtensiveUpdater3D::Action3D*>>{});

    // 4a. Global Simulation::step() stamping
    {
        Voronoi3D globalTess(ll, ur);
#ifdef RICH_MPI
        globalTess.BuildParallel(initPts);
#else
        globalTess.Build(globalPts);
#endif
        std::vector<ComputationalCell3D> gCells = cells;
        Simulation gSim(globalTess, gCells, eos);
        gSim.SetTimeStepFunction(tsf);
        HDSim3D gHdSim(globalTess, gSim.getCells(), gSim.getExtensives(), eos, gSim.getTracker(),
                       pm, *tsf, fc, cu, eu, force,
                       std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
        auto gHydro = std::make_shared<HydroStep>(gHdSim, HydroStep::TIMEADVANCE_2);
        gSim.addPhysics(gHydro);
        gSim.SetTimeStep(0.01);
        gSim.step();

        bool globalOk = !gSim.getCells().empty();
        for (size_t i = 0; globalOk && i < gSim.getTessellation().GetPointNo(); ++i) {
            if (!(gSim.getCells()[i].dt > 0.0) || !std::isfinite(gSim.getCells()[i].dt))
                globalOk = false;
        }
        CheckAll(globalOk, "Simulation::step() global path stamps positive finite cells[i].dt");
    }

    // 4b. Active 3D ITS Simulation stamping + WriteSimulation/ReadSimulation round-trip
    {
        auto itsTsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
        Simulation sim(tess, cells, eos);
        sim.SetTimeStepFunction(itsTsf);
        HDSim3D hdSim(tess, sim.getCells(), sim.getExtensives(), eos, sim.getTracker(),
                      pm, *itsTsf, fc, cu, eu, force,
                      std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
        auto hydroStep = std::make_shared<HydroStep>(hdSim, HydroStep::TIMEADVANCE_2);
        sim.addPhysics(hydroStep);

        double const initDt = 0.01;
        sim.SetTimeStep(initDt);
        IndividualTimeStepOptions opts;
        opts.initial_bin = 10;
        opts.maximum_bin = 30;
        opts.maximum_neighbor_bin_difference = 1;
        opts.time_quantum = std::ldexp(initDt, -static_cast<int>(opts.initial_bin));
        opts.force_synchronized = false;
        opts.mesh_build_policy = IndividualMeshBuildPolicy::FullReference;
        EnableIndividualTimeSteps(sim, opts);
#ifdef RICH_MPI
        sim.PresetLoadBalance("hydro");
#endif
        for (int stepIdx = 0; stepIdx < 4; ++stepIdx)
            sim.step();

        IndividualTimeStepScheduler const* sched = GetIndividualTimeStepScheduler(sim);
        bool itsOk = (sched != nullptr && sched->initialized());
        double const quantum = itsOk ? sched->timeQuantum() : 0.0;
        std::vector<CellTimeState> const& states = sched->states();
        std::vector<ComputationalCell3D> const& simCells = sim.getCells();
        itsOk = itsOk && (states.size() == simCells.size());
        uint8_t localMinBin = 255, localMaxBin = 0;
        for (size_t i = 0; itsOk && i < states.size(); ++i) {
            double const expected = std::ldexp(quantum, static_cast<int>(states[i].time_bin));
            if (RelDiff(simCells[i].dt, expected) > 1e-15)
                itsOk = false;
            localMinBin = std::min(localMinBin, states[i].time_bin);
            localMaxBin = std::max(localMaxBin, states[i].time_bin);
        }
        unsigned int minBin = localMinBin;
        unsigned int maxBin = localMaxBin;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &minBin, 1, MPI_UNSIGNED, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maxBin, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
#endif
        CheckAll(itsOk && maxBin > minBin,
                 "Active 3D ITS stamps cells[i].dt = ldexp(timeQuantum, states[i].time_bin) across multiple bins");

        // WriteSimulation / ReadSimulation round-trip
        std::string const simPath = (workDir / "its_sim_checkpoint.h5").string();
#ifdef RICH_MPI
        WriteSimulation(sim, simPath, true);
        Barrier();
#else
        WriteSimulation(sim, simPath);
#endif
        Voronoi3D rTess(ll, ur);
        std::vector<ComputationalCell3D> rCells;
        auto rTsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);
        Simulation rSim(rTess, rCells, eos);
        rSim.SetTimeStepFunction(rTsf);
        HDSim3D rHdSim(rTess, rSim.getCells(), rSim.getExtensives(), eos, rSim.getTracker(),
                       pm, *rTsf, fc, cu, eu, force,
                       std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
        auto rHydro = std::make_shared<HydroStep>(rHdSim, HydroStep::TIMEADVANCE_2);
        rSim.addPhysics(rHydro);
#ifdef RICH_MPI
        ReadSimulation(simPath, rSim, true);
#else
        ReadSimulation(simPath, rSim);
#endif
        IndividualTimeStepScheduler const* rSched = GetIndividualTimeStepScheduler(rSim);
        bool restoreOk = (rSched != nullptr && rSched->initialized() &&
                          rSched->states().size() == rSim.getCells().size());
        for (size_t i = 0; restoreOk && i < rSim.getCells().size(); ++i) {
            double const expected = std::ldexp(rSched->timeQuantum(),
                                               static_cast<int>(rSched->states()[i].time_bin));
            if (RelDiff(rSim.getCells()[i].dt, expected) > 1e-15)
                restoreOk = false;
        }
        // Also simulate restoring a legacy zero-dt file and calling SetTimeStep(...)
        for (auto& c : rSim.getCells())
            c.dt = 0.0;
        rSim.SetTimeStep(rSched->nextEventTimeStep());
        for (size_t i = 0; restoreOk && i < rSim.getCells().size(); ++i) {
            double const expected = std::ldexp(rSched->timeQuantum(),
                                               static_cast<int>(rSched->states()[i].time_bin));
            if (RelDiff(rSim.getCells()[i].dt, expected) > 1e-15)
                restoreOk = false;
        }
        CheckAll(restoreOk, "WriteSimulation/ReadSimulation + SetTimeStep restore preserves per-cell ITS dt");
    }

    // 4c. CGS timeScale conversion in MakeStaSnapshotScenario::transformSnapshot
    {
        PostProcessIMC::PostProcessScenario scenario =
            PostProcessIMC::MakeStaSnapshotScenario("cell-dt-scale-test");
        Snapshot3D snap;
        snap.ll = Vector3D(-1.0, -1.0, -1.0);
        snap.ur = Vector3D(1.0, 1.0, 1.0);
        snap.time = 2.5;
        snap.mesh_points.push_back(Vector3D(0.0, 0.0, 0.0));
        ComputationalCell3D cell;
        cell.density = 1.0;
        cell.pressure = 1.0;
        cell.internal_energy = 1.0;
        cell.temperature = 1.0e4;
        cell.dt = 0.05;
        snap.cells.push_back(cell);

        PostProcessIMC::ParallelContext parallel;
        parallel.rank = gRank;
        parallel.size = gSize;
        scenario.factories.transformSnapshot(snap, parallel);
        double const expectedTimeScale = 1603.0;
        CheckAll(RelDiff(snap.time, 2.5 * expectedTimeScale) < 1e-12 &&
                 RelDiff(snap.cells[0].dt, 0.05 * expectedTimeScale) < 1e-12,
                 "MakeStaSnapshotScenario::transformSnapshot scales cell.dt by CGS timeScale (1603)");
    }
}

// ---------------------------------------------------------------------------
// Test 5: Dimensionally Exact, NaN-Free Radiation Acceleration a_rad
// ---------------------------------------------------------------------------
void TestFluxLimitedRadiationAcceleration()
{
    using imc_postprocess_tde::ComputeFluxLimitedRadiationAcceleration;

    double const inf = std::numeric_limits<double>::infinity();
    double const qnan = std::numeric_limits<double>::quiet_NaN();
    Vector3D const grad(1.0e-2, -2.0e-2, 3.0e-2);

    // Zero-opacity / D -> inf NaN immunity (including 0 * inf guard!)
    std::vector<Vector3D> const zeroCases = {
        ComputeFluxLimitedRadiationAcceleration(grad, inf, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(Vector3D(0.0, 0.0, 0.0), inf, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, 0.0, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, -1.0, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, qnan, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, 1.0e10, 0.0, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, 1.0e10, -5.0, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(grad, 1.0e10, 1.0e8, 0.0),
        ComputeFluxLimitedRadiationAcceleration(Vector3D(qnan, 0.0, 0.0), 1.0e10, 1.0e8, 1.0e-3),
        ComputeFluxLimitedRadiationAcceleration(Vector3D(0.0, 0.0, 0.0), 1.0e10, 1.0e8, 1.0e-3)
    };
    bool guardsOk = true;
    for (Vector3D const& a : zeroCases) {
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
            a.x != 0.0 || a.y != 0.0 || a.z != 0.0)
            guardsOk = false;
    }
    CheckAll(guardsOk, "ComputeFluxLimitedRadiationAcceleration is NaN-free and zero for D->inf, Er<=0, rho<=0");

    // Optically thick limit: R << 1 => tilde_lambda -> 1 => a_rad = -grad(E_r) / (3 * rho) [cm/s^2]
    double const rhoThick = 1.0e-3;
    double const erThick = 1.0e10;
    double const dThick = 1.0e-6;
    Vector3D const aThick = ComputeFluxLimitedRadiationAcceleration(grad, dThick, erThick, rhoThick);
    Vector3D const aThickExact = grad * (-1.0 / (3.0 * rhoThick));
    Vector3D const diffThick = aThick - aThickExact;
    double const thickRelErr =
        std::hypot(diffThick.x, diffThick.y, diffThick.z) /
        std::hypot(aThickExact.x, aThickExact.y, aThickExact.z);
    CheckAll(thickRelErr < 1e-12,
             "Optically thick a_rad matches exact CGS -grad(E_r)/(3*rho) to < 1e-12 (no c/3 units bug)");

    // Optically thin limit: R = 3*|grad|*D/(c*Er) ~ 1e8 >> 1 => tilde_lambda ~ 3/R => |a_rad| ~ (sigma_R / rho) * Er
    double const rhoThin = 1.0e-10;
    double const erThin = 1.0e6;
    double const dThin = 1.0e28;
    Vector3D const gradThin(1.0e-4, 0.0, 0.0);
    Vector3D const aThin = ComputeFluxLimitedRadiationAcceleration(gradThin, dThin, erThin, rhoThin);
    double const expectedThinMag = (CG::speed_of_light / (3.0 * dThin)) * erThin / rhoThin;
    CheckAll(aThin.x < 0.0 && RelDiff(-aThin.x, expectedThinMag) < 1e-6 &&
             aThin.y == 0.0 && aThin.z == 0.0,
             "Optically thin a_rad matches exact free-streaming limit -(sigma_R/rho)*Er*grad_hat");

    // Smooth monotonic decay as D -> inf
    std::vector<double> const dSweep = {1.0e8, 1.0e14, 1.0e20, 1.0e40, 1.0e100, 1.0e300, inf};
    double prevMag = std::numeric_limits<double>::infinity();
    bool monoOk = true;
    for (double D : dSweep) {
        Vector3D const a = ComputeFluxLimitedRadiationAcceleration(gradThin, D, erThin, rhoThin);
        double const mag = std::hypot(a.x, a.y, a.z);
        if (!std::isfinite(mag) || mag > prevMag * (1.0 + 1e-12))
            monoOk = false;
        prevMag = mag;
    }
    CheckAll(monoOk && prevMag == 0.0,
             "ComputeFluxLimitedRadiationAcceleration decays monotonically to 0 as D -> inf without NaN");
}

// ---------------------------------------------------------------------------
// Test 6: ComputeStartupPerCellDt (GlobalCourant parity, Auto resolution,
//         LocalCourant physics, ItsRung 2:1 mirror-ghost safety, empty MPI rank)
// ---------------------------------------------------------------------------
void RunItsRungAndStartupChecks(
    Tessellation3D const& tess,
    std::vector<Vector3D> const& /*allPts*/,
    std::string const& tag)
{
    using namespace imc_postprocess_tde;

    size_t const nOwned = tess.GetPointNo();
    IdealGas eos(5.0 / 3.0);

    auto makeGradedCells = [&]() {
        std::vector<ComputationalCell3D> cells(nOwned);
        for (size_t i = 0; i < nOwned; ++i) {
            Vector3D const p = tess.GetMeshPoint(i);
            size_t const ix = static_cast<size_t>(std::clamp<int>(static_cast<int>(std::floor(p.x)), 0, 11));
            size_t const iy = static_cast<size_t>(std::clamp<int>(static_cast<int>(std::floor(p.y)), 0, 2));
            size_t const iz = static_cast<size_t>(std::clamp<int>(static_cast<int>(std::floor(p.z)), 0, 2));
            cells[i].ID = 1 + ix + 12 * (iy + 3 * iz);
            cells[i].density = 1.0e-5;
            // Cell ix == 0 has sound speed 160x larger than ix >= 1 (comfortably inside [2^7, 2^8)),
            // so initial rungs are 0 at ix == 0 and 7 at ix >= 1 with ample margin against FP jitter.
            double const speedFactor = (ix == 0) ? 160.0 : 1.0;
            double const csTarget = 1.0e5 * speedFactor;
            double const gamma = 5.0 / 3.0;
            cells[i].pressure = cells[i].density * csTarget * csTarget / gamma;
            cells[i].internal_energy = eos.dp2e(cells[i].density, cells[i].pressure,
                                                cells[i].tracers, ComputationalCell3D::tracerNames);
            cells[i].temperature = 1.0e4 * speedFactor * speedFactor;
            cells[i].velocity = Vector3D(1.0e4 * static_cast<double>(ix), 0.0, 0.0);
            cells[i].Erad = 0.0;
            cells[i].dt = 0.0;
        }
        return cells;
    };

    Config cfg;
    cfg.center = Vector3D(0.0, 1.5, 1.5);
    cfg.volumeEmissionCoolingLimitCfl = 0.25;
    cfg.volumeEmissionCoolingLimitSourceCfl = 0.3;
    cfg.volumeEmissionCoolingLimitBhMass = 0.0;
    cfg.volumeEmissionCoolingLimitDt = 0.0;

    // 6a. GlobalCourant exact parity (< 1e-12) against CourantFriedrichsLewy
    {
        std::vector<ComputationalCell3D> cells = makeGradedCells();
        std::vector<double> Er_vol(nOwned, 0.0);
        std::vector<double> D_cell(nOwned, std::numeric_limits<double>::infinity());
        std::vector<Vector3D> gradEr(nOwned, Vector3D(0.0, 0.0, 0.0));

        cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Auto;
        StartupDtResult const res = ComputeStartupPerCellDt(
            cfg, tess, cells, eos, gRank, Er_vol, D_cell, gradEr, /*legacyRestartGlobalCourant=*/true);

        // Independent direct CourantFriedrichsLewy evaluation with Lagrangian face velocities
        std::vector<double> vel(3 * nOwned, 0.0);
        for (size_t i = 0; i < nOwned; ++i) {
            vel[3 * i] = cells[i].velocity.x;
            vel[3 * i + 1] = cells[i].velocity.y;
            vel[3 * i + 2] = cells[i].velocity.z;
        }
#ifdef RICH_MPI
        double const zeroProto = 0.0;
        MPI_exchange_data(tess, vel, true, 3, &zeroProto);
#endif
        size_t const nPts = vel.size() / 3;
        std::vector<Vector3D> faceVel(tess.GetTotalFacesNumber(), Vector3D(0.0, 0.0, 0.0));
        for (size_t f = 0; f < faceVel.size(); ++f) {
            auto const nb = tess.GetFaceNeighbors(f);
            bool const f1 = nb.first < nPts && !tess.IsPointOutsideBox(nb.first);
            bool const f2 = nb.second < nPts && !tess.IsPointOutsideBox(nb.second);
            auto pv = [&](size_t idx) { return Vector3D(vel[3 * idx], vel[3 * idx + 1], vel[3 * idx + 2]); };
            if (f1 && f2) faceVel[f] = 0.5 * (pv(nb.first) + pv(nb.second));
            else if (f1) faceVel[f] = pv(nb.first);
            else if (f2) faceVel[f] = pv(nb.second);
        }
        ZeroForce3D noSource;
        CourantFriedrichsLewy cflCalc(0.25, 1.0, noSource);
        double const directDt = cflCalc(tess, cells, eos, faceVel, 0.0);

        bool gcOk = (res.resolvedMode == CoolingLimitTimeMode::GlobalCourant) &&
                    (RelDiff(res.globalCourantDt, directDt) < 1e-12) &&
                    (RelDiff(res.globalMinDt, directDt) < 1e-12) &&
                    (RelDiff(res.globalMaxDt, directDt) < 1e-12);
        for (size_t i = 0; gcOk && i < nOwned; ++i) {
            if (RelDiff(cells[i].dt, directDt) > 1e-12)
                gcOk = false;
        }
        CheckAll(gcOk, "[" + tag + "] Legacy Auto->GlobalCourant matches CourantFriedrichsLewy to < 1e-12");
    }

    // 6b. Auto -> Snapshot preserves per-cell dt across all ranks (including empty ranks)
    {
        std::vector<ComputationalCell3D> cells = makeGradedCells();
        for (size_t i = 0; i < nOwned; ++i)
            cells[i].dt = 1.5 * static_cast<double>(cells[i].ID);
        std::vector<double> Er_vol(nOwned, 0.0);
        std::vector<double> D_cell(nOwned, std::numeric_limits<double>::infinity());
        std::vector<Vector3D> gradEr(nOwned, Vector3D(0.0, 0.0, 0.0));

        cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Auto;
        StartupDtResult const res = ComputeStartupPerCellDt(
            cfg, tess, cells, eos, gRank, Er_vol, D_cell, gradEr, false);
        bool snapOk = (res.resolvedMode == CoolingLimitTimeMode::Snapshot) &&
                      (RelDiff(res.globalMinDt, 1.5) < 1e-12) &&
                      (RelDiff(res.globalMaxDt, 1.5 * 108.0) < 1e-12);
        for (size_t i = 0; snapOk && i < nOwned; ++i) {
            if (RelDiff(cells[i].dt, 1.5 * static_cast<double>(cells[i].ID)) > 1e-15)
                snapOk = false;
        }
        CheckAll(snapOk, "[" + tag + "] Auto resolves to Snapshot when all owned cells have dt > 0");
    }

    // 6c. Quantitative (< 1e-12) LocalCourant checks:
    //     (i) c_eff alone (optically thick tau_R >> 1 and thin tau_R << 1),
    //     (ii) dt_acc = sourceCfl * sqrt(2 * r_eff / |a_BH + a_rad|) with opposing
    //          a_BH vs a_rad vector cancellation and tiny-r finite-gMag NaN-immunity,
    //     (iii) explicit coolingLimitDt > 0 override, negative/NaN rejection, and
    //           collective Snapshot throw when a single rank has dt == 0.
    {
        constexpr double kG = 6.67430e-8;
        auto computeCellREff = [&](size_t i) {
            face_vec const& faces = tess.GetCellFaces(i);
            double maxFaceArea = 0.0;
            for (size_t f : faces)
                maxFaceArea = std::max(maxFaceArea, tess.GetArea(f));
            return (maxFaceArea > 0.0)
                ? std::min(tess.GetWidth(i), tess.GetVolume(i) / maxFaceArea)
                : tess.GetWidth(i);
        };

        // (i-a) Optically thick c_eff alone (a_BH = 0, a_rad = 0, v = 0, tau_R >> 1 => coupling == 1)
        {
            std::vector<ComputationalCell3D> cells = makeGradedCells();
            std::vector<double> ErThick(nOwned, 0.0);
            std::vector<double> DThick(nOwned, 1.0e-2);
            std::vector<Vector3D> gradZero(nOwned, Vector3D(0.0, 0.0, 0.0));
            for (size_t i = 0; i < nOwned; ++i) {
                cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
                cells[i].Erad = 9.0e13;
                ErThick[i] = cells[i].density * cells[i].Erad;
            }
            cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::LocalCourant;
            cfg.volumeEmissionCoolingLimitBhMass = 0.0;
            cfg.volumeEmissionCoolingLimitDt = 0.0;
            ComputeStartupPerCellDt(cfg, tess, cells, eos, gRank, ErThick, DThick, gradZero, false);

            bool thickOk = true;
            for (size_t i = 0; thickOk && i < nOwned; ++i) {
                double const cs = eos.de2c(cells[i].density, cells[i].internal_energy,
                                           cells[i].tracers, ComputationalCell3D::tracerNames);
                double const rEff = computeCellREff(i);
                double const cEffExpected = std::sqrt(cs * cs + (4.0 / 9.0) * cells[i].Erad);
                double const dtExpected = cfg.volumeEmissionCoolingLimitCfl * rEff / cEffExpected;
                if (RelDiff(cells[i].dt, dtExpected) > 1e-12)
                    thickOk = false;
            }
            CheckAll(thickOk, "[" + tag + "] LocalCourant optically thick c_eff matches exact formula to < 1e-12");
        }

        // (i-b) Optically thin c_eff alone (tau_R ~ 0.1 => verifies sigma_R = c/(3*D) and 4/9 factor)
        {
            std::vector<ComputationalCell3D> cells = makeGradedCells();
            double const DThinVal = CG::speed_of_light / (3.0 * 0.1);  // sigma_R = 0.1 cm^-1
            std::vector<double> ErThin(nOwned, 0.0);
            std::vector<double> DThin(nOwned, DThinVal);
            std::vector<Vector3D> gradZero(nOwned, Vector3D(0.0, 0.0, 0.0));
            for (size_t i = 0; i < nOwned; ++i) {
                cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
                cells[i].Erad = 9.0e13;
                ErThin[i] = cells[i].density * cells[i].Erad;
            }
            cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::LocalCourant;
            cfg.volumeEmissionCoolingLimitBhMass = 0.0;
            cfg.volumeEmissionCoolingLimitDt = 0.0;
            ComputeStartupPerCellDt(cfg, tess, cells, eos, gRank, ErThin, DThin, gradZero, false);

            bool thinOk = true;
            for (size_t i = 0; thinOk && i < nOwned; ++i) {
                double const cs = eos.de2c(cells[i].density, cells[i].internal_energy,
                                           cells[i].tracers, ComputationalCell3D::tracerNames);
                double const rEff = computeCellREff(i);
                double const sigmaR = CG::speed_of_light / (3.0 * DThinVal);
                double const coupling = -std::expm1(-sigmaR * rEff);
                double const cEffExpected = std::sqrt(cs * cs + (4.0 / 9.0) * cells[i].Erad * coupling);
                double const dtExpected = cfg.volumeEmissionCoolingLimitCfl * rEff / cEffExpected;
                if (RelDiff(cells[i].dt, dtExpected) > 1e-12)
                    thinOk = false;
            }
            CheckAll(thinOk, "[" + tag + "] LocalCourant optically thin c_eff (sigma_R=c/(3D)) matches to < 1e-12");
        }

        // (ii-a) Acceleration dt_acc = sourceCfl * sqrt(2 * r_eff / |a_BH + a_rad|) with opposing cancellation
        {
            double const bhMass = 2.0e39;
            std::vector<ComputationalCell3D> cellsBh = makeGradedCells();
            std::vector<ComputationalCell3D> cellsCancel = makeGradedCells();
            std::vector<double> ErZero(nOwned, 0.0);
            std::vector<double> DInf(nOwned, std::numeric_limits<double>::infinity());
            std::vector<Vector3D> gradZero(nOwned, Vector3D(0.0, 0.0, 0.0));

            std::vector<double> ErCancel(nOwned, 0.0);
            std::vector<double> DCancel(nOwned, 1.0e-20);  // R << 1 => tilde_lambda == 1 to < 1e-15
            std::vector<Vector3D> gradCancel(nOwned, Vector3D(0.0, 0.0, 0.0));

            for (size_t i = 0; i < nOwned; ++i) {
                cellsBh[i].velocity = Vector3D(0.0, 0.0, 0.0);
                cellsCancel[i].velocity = Vector3D(0.0, 0.0, 0.0);
                Vector3D const rVec = tess.GetCellCM(i) - cfg.center;
                double const r = std::hypot(rVec.x, rVec.y, rVec.z);
                Vector3D const aBh = (rVec * (1.0 / r)) * (-(kG * bhMass / (r * r)));
                // Set gradEr = +1.5 * rho * aBh so a_rad = -gradEr / (3*rho) = -0.5 * aBh,
                // giving a_tot = a_BH + a_rad = +0.5 * a_BH (exact vector cancellation!).
                gradCancel[i] = aBh * (1.5 * cellsCancel[i].density);
                // Keep Er_vol large enough that R = 3*|gradEr|*D/(c*Er) < 1e-10 while c_eff << sqrt(a*r)
                ErCancel[i] = 1.0e10;
                cellsCancel[i].Erad = ErCancel[i] / cellsCancel[i].density;
            }

            cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::LocalCourant;
            cfg.volumeEmissionCoolingLimitBhMass = bhMass;
            cfg.volumeEmissionCoolingLimitDt = 0.0;
            ComputeStartupPerCellDt(cfg, tess, cellsBh, eos, gRank, ErZero, DInf, gradZero, false);
            ComputeStartupPerCellDt(cfg, tess, cellsCancel, eos, gRank, ErCancel, DCancel, gradCancel, false);

            bool accOk = true;
            for (size_t i = 0; accOk && i < nOwned; ++i) {
                double const rEff = computeCellREff(i);
                Vector3D const rVec = tess.GetCellCM(i) - cfg.center;
                double const r = std::hypot(rVec.x, rVec.y, rVec.z);
                double const aBhMag = kG * bhMass / (r * r);
                double const dtBhExpected =
                    cfg.volumeEmissionCoolingLimitSourceCfl * std::sqrt(2.0 * rEff / aBhMag);
                double const dtCancelExpected =
                    cfg.volumeEmissionCoolingLimitSourceCfl * std::sqrt(2.0 * rEff / (0.5 * aBhMag));
                if (RelDiff(cellsBh[i].dt, dtBhExpected) > 1e-12 ||
                    RelDiff(cellsCancel[i].dt, dtCancelExpected) > 1e-12 ||
                    RelDiff(cellsCancel[i].dt / cellsBh[i].dt, std::sqrt(2.0)) > 1e-12)
                {
                    accOk = false;
                }
            }
            CheckAll(accOk, "[" + tag + "] LocalCourant dt_acc matches exact formula & opposing a_BH+a_rad cancellation to < 1e-12");
        }

        // (ii-b) Tiny-r finite-gMag NaN-immunity (gMag ~ 6.7e302 finite, but gMag/r ~ 6.7e312 overflows)
        {
            // Pick one owned cell's CM (rank 0 is always populated in both decompositions; broadcast to all ranks).
            double centerCoords[3] = {0.0, 0.0, 0.0};
            if (gRank == 0 && nOwned > 0) {
                Vector3D const cm0 = tess.GetCellCM(0);
                centerCoords[0] = cm0.x - 1.0e-10;
                centerCoords[1] = cm0.y;
                centerCoords[2] = cm0.z;
            }
#ifdef RICH_MPI
            MPI_Bcast(centerCoords, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#endif
            Config tinyCfg = cfg;
            tinyCfg.center = Vector3D(centerCoords[0], centerCoords[1], centerCoords[2]);
            tinyCfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::LocalCourant;
            tinyCfg.volumeEmissionCoolingLimitBhMass = 1.0e290;
            tinyCfg.volumeEmissionCoolingLimitDt = 0.0;

            std::vector<ComputationalCell3D> cells = makeGradedCells();
            std::vector<double> ErTiny(nOwned, 1.0e10);
            std::vector<double> DTiny(nOwned, 1.0e-2);
            std::vector<Vector3D> gradTiny(nOwned, Vector3D(0.0, 1.0e5, 0.0));
            for (size_t i = 0; i < nOwned; ++i)
                cells[i].velocity = Vector3D(0.0, 0.0, 0.0);

            StartupDtResult const tinyRes = ComputeStartupPerCellDt(
                tinyCfg, tess, cells, eos, gRank, ErTiny, DTiny, gradTiny, false);

            bool tinyOk = std::isfinite(tinyRes.globalMinDt) && tinyRes.globalMinDt > 0.0;
            for (size_t i = 0; tinyOk && i < nOwned; ++i) {
                if (!std::isfinite(cells[i].dt) || !(cells[i].dt > 0.0))
                    tinyOk = false;
            }
            if (tinyOk && gRank == 0 && nOwned > 0) {
                Vector3D const rVec0 = tess.GetCellCM(0) - tinyCfg.center;
                double const r = std::hypot(rVec0.x, rVec0.y, rVec0.z);
                double const gMag = kG * tinyCfg.volumeEmissionCoolingLimitBhMass / (r * r);
                double const expected = tinyCfg.volumeEmissionCoolingLimitSourceCfl *
                                        std::sqrt(2.0 * computeCellREff(0) / gMag);
                if (RelDiff(cells[0].dt, expected) > 1e-12)
                    tinyOk = false;
            }
            CheckAll(tinyOk, "[" + tag + "] LocalCourant tiny-r finite-gMag avoids -gMag/r overflow NaN poisoning");
        }

        // (iii) Explicit coolingLimitDt > 0 override, negative/NaN rejection, and collective Snapshot throw
        {
            std::vector<ComputationalCell3D> cells = makeGradedCells();
            std::vector<double> ErZero(nOwned, 0.0);
            std::vector<double> DInf(nOwned, std::numeric_limits<double>::infinity());
            std::vector<Vector3D> gradZero(nOwned, Vector3D(0.0, 0.0, 0.0));

            Config overrideCfg = cfg;
            overrideCfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Auto;
            overrideCfg.volumeEmissionCoolingLimitDt = 17.25;
            StartupDtResult const ovRes = ComputeStartupPerCellDt(
                overrideCfg, tess, cells, eos, gRank, ErZero, DInf, gradZero, false);
            bool ovOk = (RelDiff(ovRes.globalMinDt, 17.25) < 1e-15) &&
                        (RelDiff(ovRes.globalMaxDt, 17.25) < 1e-15);
            for (size_t i = 0; ovOk && i < nOwned; ++i) {
                if (RelDiff(cells[i].dt, 17.25) > 1e-15)
                    ovOk = false;
            }
            CheckAll(ovOk, "[" + tag + "] Explicit coolingLimitDt > 0 overrides cells[i].dt uniformly");

            bool negThrew = false;
            try {
                overrideCfg.volumeEmissionCoolingLimitDt = -1.0;
                ComputeStartupPerCellDt(overrideCfg, tess, cells, eos, gRank, ErZero, DInf, gradZero, false);
            } catch (UniversalError const&) {
                negThrew = true;
            }
            bool nanThrew = false;
            try {
                overrideCfg.volumeEmissionCoolingLimitDt = std::numeric_limits<double>::quiet_NaN();
                ComputeStartupPerCellDt(overrideCfg, tess, cells, eos, gRank, ErZero, DInf, gradZero, false);
            } catch (UniversalError const&) {
                nanThrew = true;
            }
            CheckAll(negThrew && nanThrew,
                     "[" + tag + "] Negative or NaN coolingLimitDt is rejected");

            // Collective Snapshot throw when ONLY one cell on rank 0 has dt == 0.0
            for (size_t i = 0; i < nOwned; ++i)
                cells[i].dt = 5.0;
            if (gRank == 0 && nOwned > 0)
                cells[0].dt = 0.0;
            Config snapCfg = cfg;
            snapCfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Snapshot;
            snapCfg.volumeEmissionCoolingLimitDt = 0.0;
            bool snapThrew = false;
            try {
                ComputeStartupPerCellDt(snapCfg, tess, cells, eos, gRank, ErZero, DInf, gradZero, false);
            } catch (UniversalError const&) {
                snapThrew = true;
            }
            CheckAll(snapThrew,
                     "[" + tag + "] Explicit Snapshot mode throws collectively on all ranks when one rank has dt == 0");
        }
    }

    // 6d. ItsRung: 2:1 neighbor closure AND mirror-ghost immunity at far boundary (ix == 11)
    {
        std::vector<ComputationalCell3D> cells = makeGradedCells();
        for (auto& c : cells)
            c.velocity = Vector3D(0.0, 0.0, 0.0);
        std::vector<double> Er_vol(nOwned, 0.0);
        // Set D = +inf on all cells to simultaneously verify ItsRung NaN immunity!
        std::vector<double> D_cell(nOwned, std::numeric_limits<double>::infinity());
        std::vector<Vector3D> gradEr(nOwned, Vector3D(1.0e5, 0.0, 0.0));

        cfg.volumeEmissionCoolingLimitTimeMode = CoolingLimitTimeMode::Auto;
        cfg.volumeEmissionCoolingLimitBhMass = 0.0;
        StartupDtResult const res = ComputeStartupPerCellDt(
            cfg, tess, cells, eos, gRank, Er_vol, D_cell, gradEr, false);

        bool itsModeOk = (res.resolvedMode == CoolingLimitTimeMode::ItsRung) &&
                         std::isfinite(res.globalMinDt) && res.globalMinDt > 0.0;

        // Compute integer rungs for all owned cells and exchange across MPI to verify 2:1 closure
        std::vector<int> rung(nOwned, 0);
        bool pow2Ok = itsModeOk;
        int localFarMinRung = 1000;
        int localFarCount = 0;
        for (size_t i = 0; i < nOwned; ++i) {
            double const ratio = cells[i].dt / res.globalMinDt;
            int const k = static_cast<int>(std::llround(std::log2(ratio)));
            if (k < 0 || k > 30 || RelDiff(cells[i].dt, std::ldexp(res.globalMinDt, k)) > 1e-12)
                pow2Ok = false;
            rung[i] = k;

            // Cells at ix >= 7 are at graph distance >= 7 from ix == 0 and touch the outer box boundary.
            // With initial rung = 7 at ix >= 1, exact analytical rung is min(ix, 7) => ix == 11 MUST have rung == 7!
            int const ix = std::clamp<int>(static_cast<int>(std::floor(tess.GetMeshPoint(i).x)), 0, 11);
            int const expectedRung = std::min(ix, 7);
            if (k != expectedRung)
                pow2Ok = false;
            if (ix == 11) {
                localFarMinRung = std::min(localFarMinRung, k);
                ++localFarCount;
            }
        }

        int const ghostProto = 30;
#ifdef RICH_MPI
        MPI_exchange_data(tess, rung, true, 1, &ghostProto);
#else
        (void)ghostProto;
#endif
        bool closureOk = pow2Ok;
        std::vector<size_t> neighbors;
        for (size_t i = 0; closureOk && i < nOwned; ++i) {
            tess.GetNeighbors(i, neighbors);
            for (size_t nb : neighbors) {
                if (tess.IsPointOutsideBox(nb) || nb >= rung.size())
                    continue;
                if (std::abs(rung[i] - rung[nb]) > 1)
                    closureOk = false;
            }
        }

        int globalFarMinRung = localFarMinRung;
        int globalFarCount = localFarCount;
#ifdef RICH_MPI
        MPI_Allreduce(&localFarMinRung, &globalFarMinRung, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&localFarCount, &globalFarCount, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
        CheckAll(closureOk && globalFarCount == 9 && globalFarMinRung == 7,
                 "[" + tag + "] ItsRung enforces exact 2:1 closure and mirror ghosts do NOT pull boundary rungs down (ix=11 rung==7)");
    }
}

void TestStartupPerCellDtAllDecompositions()
{
    Vector3D const ll(0.0, 0.0, 0.0);
    Vector3D const ur(12.0, 3.0, 3.0);
    std::vector<Vector3D> const allPts = CartesianMesh(12, 3, 3, ll, ur);

    // 1. Standard balanced decomposition (Serial or MPI 1/4/8 ranks)
    {
        Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
        std::vector<Vector3D> initPts = DistributePointsInitial(allPts);
        tess.BuildParallel(initPts);
#else
        tess.Build(allPts);
#endif
        RunItsRungAndStartupChecks(tess, allPts, "balanced");
    }

#ifdef RICH_MPI
    // 2. Forced N_owned == 0 empty-rank decomposition (when gSize >= 2)
    if (gSize >= 2) {
        auto indexing = std::make_shared<const Kernelization3D::Identity<Vector3D>>();
        std::shared_ptr<HilbertConvertor3D<Vector3D>> convertor =
            std::make_shared<HilbertRectangularConvertor3D<Vector3D>>(ll, ur, 8);

        std::vector<curve_index_t> indices;
        indices.reserve(allPts.size());
        for (Vector3D const& p : allPts)
            indices.push_back(convertor->xyz2d(p));
        std::vector<curve_index_t> sorted = indices;
        std::sort(sorted.begin(), sorted.end());

        std::vector<curve_index_t> forcedBoundaries(static_cast<size_t>(gSize), 0);
        if (gSize >= 3) {
            // Rank 0 gets first half, rank gSize-1 gets second half, all middle ranks get 0 cells!
            curve_index_t const cut = sorted[sorted.size() / 2];
            forcedBoundaries.assign(static_cast<size_t>(gSize), cut);
        } else {
            // gSize == 2: put all cells on rank 0, 0 cells on rank 1!
            curve_index_t const cut = sorted.back() + 1;
            forcedBoundaries.assign(static_cast<size_t>(gSize), cut);
        }

        auto forcedLb = std::make_shared<HilbertLoadBalancer<Vector3D>>(
            convertor, indexing, forcedBoundaries);

        std::vector<Vector3D> myPts;
        for (Vector3D const& p : allPts) {
            if (forcedLb->getOwner(p) == gRank)
                myPts.push_back(p);
        }

        Voronoi3D emptyRankTess(ll, ur);
        emptyRankTess.PresetLoadBalancer(forcedLb);
        emptyRankTess.BuildParallel(myPts, std::vector<double>(myPts.size(), 1.0), true, true);

        int localEmpty = (emptyRankTess.GetPointNo() == 0) ? 1 : 0;
        int emptyRankCount = 0;
        MPI_Allreduce(&localEmpty, &emptyRankCount, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        CheckAll(emptyRankCount >= 1,
                 "Constructed MPI Voronoi3D decomposition with at least one N_owned == 0 empty rank");

        RunItsRungAndStartupChecks(emptyRankTess, allPts, "empty_rank");
    }
#endif
}

} // namespace

int main(int argc, char** argv)
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL);
    MPI_Comm_rank(MPI_COMM_WORLD, &gRank);
    MPI_Comm_size(MPI_COMM_WORLD, &gSize);
#else
    (void)argc;
    (void)argv;
#endif

    fs::path const workDir = fs::current_path() / "tmp_imc_postprocess_cell_dt_and_its_rung";
    if (gRank == 0) {
        std::error_code ec;
        fs::remove_all(workDir, ec);
        fs::create_directories(workDir, ec);
    }
    Barrier();

    try {
        TestComputationalCellDtHygiene();
        TestMpiSerializerAndExchange();
        TestSnapshotCellDtPersistence(workDir);
        TestActiveItsStampingAndCgsScaling(workDir);
        TestFluxLimitedRadiationAcceleration();
        TestStartupPerCellDtAllDecompositions();
    } catch (UniversalError const& eo) {
        std::cerr << "[rank " << gRank << "] UniversalError: " << eo.getErrorMessage() << std::endl;
        ++gFailures;
    } catch (std::exception const& ex) {
        std::cerr << "[rank " << gRank << "] std::exception: " << ex.what() << std::endl;
        ++gFailures;
    }

    int totalFailures = gFailures;
#ifdef RICH_MPI
    MPI_Allreduce(&gFailures, &totalFailures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif

    Barrier();
    if (gRank == 0) {
        std::error_code ec;
        fs::remove_all(workDir, ec);
        std::ofstream metrics("metrics.txt");
        metrics << "failures " << totalFailures << "\n";
        metrics << "mpi_size " << gSize << "\n";
        if (totalFailures == 0)
            std::cout << "ALL CHECKS PASSED" << std::endl;
        else
            std::cerr << "FAILED CHECKS: " << totalFailures << std::endl;
    }

    VOLT::Finalize();
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return totalFailures == 0 ? 0 : 1;
}
