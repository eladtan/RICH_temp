// Gravity benchmark and check: the accelerations of the FMM or of the Barnes-Hut (quadrupole) solver on a fixed mesh,
// timed over several solves and written sorted by mesh point, so runs of any rank and thread count compare.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <mpi.h>
#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/three_dimensional/FastMultipoleAcceleration3D.hpp"
#include "source/newtonian/three_dimensional/GravityAcc3D.hpp"
#include "source/utils/arguments/EnvironmentParser.hpp"
#include "mpi_utils/mpi_collectives.hpp"
#include "VOLT/Host.hpp"

namespace
{
// The points: as in the Lane-Emden benchmarks, a star (4/7), a shell at its surface (2/7) and a sparse halo
std::vector<Vector3D> StarPoints(std::size_t count, const Vector3D &ll, const Vector3D &ur, double radius)
{
    const std::size_t star = count * 4 / 7;
    const std::size_t surface = count * 2 / 7;
    std::vector<Vector3D> points = RandSphereR(star, ll, ur, 0, 1.1 * radius);
    const std::vector<Vector3D> shell = RandSphereR(surface, ll, ur, 0.8 * radius, 1.05 * radius);
    const std::vector<Vector3D> halo = RandSphereR2(count - star - surface, ll, ur, radius, 2.8 * radius);
    points.insert(points.end(), shell.begin(), shell.end());
    points.insert(points.end(), halo.begin(), halo.end());
    return points;
}

// Each owned cell's mesh point, acceleration, center of mass and mass, gathered on rank 0 and sorted by point (empty
// elsewhere)
using Row = std::array<double, 10>;
std::vector<Row> SortedRows(const Tessellation3D &tess, const std::vector<ComputationalCell3D> &cells,
                            const std::vector<Vector3D> &acc, int rank, int size)
{
    std::vector<double> local;
    for(std::size_t i = 0; i < tess.GetPointNo(); ++i)
    {
        const Vector3D &point = tess.GetMeshPoint(i);
        const Vector3D &center = tess.GetCellCM(i);
        local.insert(local.end(), {point.x, point.y, point.z, acc[i].x, acc[i].y, acc[i].z, center.x, center.y,
                                   center.z, cells[i].density * tess.GetVolume(i)});
    }
    int count = static_cast<int>(local.size());
    std::vector<int> counts(size), displacements(size, 0);
    MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    for(int r = 1; r < size; ++r)
        displacements[r] = displacements[r - 1] + counts[r - 1];
    std::vector<double> all(rank == 0 ? displacements.back() + counts.back() : 0);
    MPI_Gatherv(local.data(), count, MPI_DOUBLE, all.data(), counts.data(), displacements.data(), MPI_DOUBLE, 0,
                MPI_COMM_WORLD);
    std::vector<Row> rows(all.size() / Row().size());
    for(std::size_t i = 0; i < rows.size(); ++i)
        std::copy(all.begin() + Row().size() * i, all.begin() + Row().size() * (i + 1), rows[i].begin());
    std::sort(rows.begin(), rows.end());
    return rows;
}
}

int main(void)
{
    MPI_Init(nullptr, nullptr);
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    EnvironmentParser environment("Gravity solver benchmark");
    environment.addRequired<std::string>("RICH_OUTPUT_DIR", "directory for the accelerations");
    environment.addRequired<std::string>("GRAVITY_SOLVER", "fmm, or quad (Barnes-Hut with quadrupoles)");
    environment.addOptional<std::size_t>("GRAVITY_POINTS", 2000000, "mesh points");
    environment.addOptional<int>("GRAVITY_SOLVES", 6, "timed solves (the first one, which plans, is reported apart)");
    environment.addOptional<bool>("GRAVITY_REDISTRIBUTE", true,
                                  "FMM: solve on Hilbert-balanced gravity domains (false: on the mesh's own)");
    environment.addOptional<std::size_t>("GRAVITY_LEAF", 64, "FMM: leaf capacity");
    environment.addOptional<std::size_t>("GRAVITY_CACHE_MB", 64, "FMM: M2L operator cache budget per rank, MB");
    environment.parse();
    const std::string outputDir = environment.get<std::string>("RICH_OUTPUT_DIR");
    const std::string solverName = environment.get<std::string>("GRAVITY_SOLVER");
    const int solves = environment.get<int>("GRAVITY_SOLVES");

    const double radius = 1;
    const Vector3D ll(-2 * radius, -2 * radius, -2 * radius), ur(2 * radius, 2 * radius, 2 * radius);
    std::vector<Vector3D> points;
    if(rank == 0)
        points = StarPoints(environment.get<std::size_t>("GRAVITY_POINTS"), ll, ur, radius);
    points = MPI_Spread(points, 0, MPI_COMM_WORLD);
    Voronoi3D tess(ll, ur);
    // A rank with threads builds its mesh as one subdomain per thread
    const int buildThreads = VOLT::Threads("madvoro.build.subdomains");
    tess.SetThreadSubdomains(buildThreads > 1 ? static_cast<std::size_t>(buildThreads) : 0);
    tess.BuildParallel(points);

    // A centrally condensed density; the IDs (which the FMM needs unique) are global indices
    const std::size_t owned = tess.GetPointNo();
    std::size_t firstId = 0;
    MPI_Exscan(&owned, &firstId, 1, MPI_UNSIGNED_LONG, MPI_SUM, MPI_COMM_WORLD);
    std::vector<ComputationalCell3D> cells(owned);
    for(std::size_t i = 0; i < owned; ++i)
    {
        const double r = abs(tess.GetMeshPoint(i)) / radius;
        cells[i].density = std::exp(-4 * r * r) + 1e-5;
        cells[i].ID = firstId + i;
    }

    std::unique_ptr<Acceleration3D> solver;
    if(solverName == "fmm")
    {
        FmmGravityOptions options;
        options.expansionOrder = 3;
        options.thetaCritical = 0.9;
        options.leafCapacity = environment.get<std::size_t>("GRAVITY_LEAF");
        options.maxOperatorCacheBytes = environment.get<std::size_t>("GRAVITY_CACHE_MB") * 1024 * 1024;
        FmmDistributedOptions distributedOptions;
        distributedOptions.persistentLocalTreeTopology = true;
        distributedOptions.spatiallyRedistributeForGravity = environment.get<bool>("GRAVITY_REDISTRIBUTE");
        solver = std::make_unique<FastMultipoleAcceleration3D>(options, distributedOptions);
    }
    else if(solverName == "quad")
        solver = std::make_unique<GravityAcceleration3D>(0.7, true);
    else
        throw std::invalid_argument("GRAVITY_SOLVER must be fmm or quad");

    std::vector<Vector3D> acc;
    std::vector<double> seconds;
    for(int solve = 0; solve < solves; ++solve)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        const double start = MPI_Wtime();
        (*solver)(tess, cells, std::vector<Conserved3D>(), 0, acc);
        double elapsed = MPI_Wtime() - start;
        MPI_Allreduce(MPI_IN_PLACE, &elapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        seconds.push_back(elapsed);
    }

    const std::vector<Row> rows = SortedRows(tess, cells, acc, rank, size);
    if(rank == 0)
    {
        double mean = 0;
        for(std::size_t k = 1; k < seconds.size(); ++k)
            mean += seconds[k] / static_cast<double>(seconds.size() - 1);
        std::cout << "Gravity " << solverName << " ranks=" << size << " threads=" << VOLT::Threads("rich.gravity")
                  << " cells=" << rows.size() << " first=" << seconds.front() << " s mean=" << mean << " s min="
                  << *std::min_element(seconds.begin() + 1, seconds.end()) << " s" << std::endl;
        if(const auto *fmm = dynamic_cast<const FastMultipoleAcceleration3D *>(solver.get()))
        {
            const FmmSolveStats &stats = fmm->getLastStats();
            std::cout << "Gravity fmm rank 0 phases: build=" << stats.buildSeconds << " upward=" << stats.upwardSeconds
                      << " local=" << stats.localTraversalSeconds << " let=" << stats.letExecuteSeconds
                      << " downward=" << stats.downwardSeconds << " total=" << stats.totalSeconds << " s" << std::endl;
        }
        if(const auto *quad = dynamic_cast<const GravityAcceleration3D *>(solver.get()))
            std::cout << "Gravity quad rank 0 walks=" << quad->getLastWalkTime() << " s" << std::endl;
        std::ofstream file(outputDir + "/acc_" + solverName + ".bin", std::ios::binary);
        file.write(reinterpret_cast<const char *>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(rows[0])));
    }
    MPI_Finalize();
    return 0;
}
