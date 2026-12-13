#ifndef HOHLRAUM_BOUNDARY_HPP
#define HOHLRAUM_BOUNDARY_HPP

#include <boost/math/special_functions/pow.hpp>
#include "monte/boundary/BoundaryCondition.hpp"
#include "CMMC/src/units/units.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <vector>
#include "monte/utils/CounterRNG.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#endif
#include "newtonian/three_dimensional/computational_cell.hpp"

// Boundary condition for the hohlraum problem:
//  - x=Lx face: blackbody source at given temperature
//  - ALL boundaries: vacuum (particles escape / are removed)
template<typename T, typename Grid>
class HohlraumBoundary : public BoundaryCondition<T, Grid>
{
public:
    HohlraumBoundary(const Grid &grid, const std::vector<ComputationalCell3D> &cells,
                     double temperature, size_t Npercell);

    MonteCarloParticleStatus apply(MonteCarloParticle<T> &particle) override;

    std::vector<MonteCarloParticle<T>> generateNewBoundaryParticles(double fullDt) override;

private:
    /* An emitting face (x=Lx side, r < 0.65): its cell, the key of the cell's mesh point, its area, and its polygon
       with the bounding box of its (y, z) projection */
    struct SourceFace
    {
        size_t cellIndex;
        double area;
        std::vector<T> vertices;
        double x, lowerY, upperY, lowerZ, upperZ;
    };

    //! \brief The emitting faces of the mesh, in the order of their cells and of each cell's faces
    void FindSourceFaces();

    const std::vector<ComputationalCell3D> &cells;
    double temperature;
    size_t Npercell;
    std::uint64_t generationCall_ = 0;
    std::vector<SourceFace> sourceFaces_; // found again only when the mesh is rebuilt
    TessellationStamp sourceFacesStamp_;
};

template<typename T, typename Grid>
HohlraumBoundary<T, Grid>::HohlraumBoundary(const Grid &grid,
                                             const std::vector<ComputationalCell3D> &cells,
                                             double temperature, size_t Npercell)
    : BoundaryCondition<T, Grid>(grid), cells(cells),
      temperature(temperature), Npercell(Npercell)
{}

template<typename T, typename Grid>
MonteCarloParticleStatus HohlraumBoundary<T, Grid>::apply(MonteCarloParticle<T> &particle)
{
    // All boundaries are vacuum: remove every particle that reaches the boundary
    return MonteCarloParticleStatus::REMOVE;
}

template<typename T, typename Grid>
std::vector<MonteCarloParticle<T>> HohlraumBoundary<T, Grid>::generateNewBoundaryParticles(double fullDt)
{
    // Photons are generated in parallel. Every random draw comes from STORM's
    // counter-based RNG keyed by (call, rank, face, photon index on its face).
    const double T4 = boost::math::pow<4>(this->temperature);
    const std::uint64_t callSeed = STORM::CounterRNG::mix(0x486f686c7261756dULL ^ this->generationCall_++);
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

    // A point is sampled uniformly on a face by rejection from its (y, z) bounding box against the face polygon, so
    // it does not depend on the order a rank lists the face's vertices in
    if(this->sourceFacesStamp_.Changed(this->grid))
        this->FindSourceFaces();
    const std::vector<SourceFace> &faces = this->sourceFaces_;

    const size_t photonsPerFace = this->Npercell;
    std::vector<MonteCarloParticle<T>> newParticles(faces.size() * photonsPerFace);
    VOLT::HostParallelFor("storm.transport", newParticles.size(), [&](size_t slot)
    {
        const SourceFace &face = faces[slot / photonsPerFace];
        const std::uint64_t faceKey = STORM::CounterRNG::makeKey(callSeed, static_cast<std::uint64_t>(rank), slot / photonsPerFace);
        const std::uint64_t key = STORM::CounterRNG::makeKey(faceKey, 0, static_cast<std::uint64_t>(slot) % photonsPerFace);
        MonteCarloParticle<T> &newParticle = newParticles[static_cast<size_t>(slot)];

        // Uniform point on the (convex) face: the point is inside when it lies on
        // the same side of every edge, whichever way the vertices are ordered.
        const std::uint64_t positionKey = STORM::CounterRNG::makeKey(key, 0x504f534954494f4eULL, 0);
        const size_t vertexCount = face.vertices.size();
        double y = 0.5 * (face.lowerY + face.upperY);
        double z = 0.5 * (face.lowerZ + face.upperZ);
        for(std::uint64_t attempt = 0; attempt < 4096; ++attempt)
        {
            const double candidateY = face.lowerY + (face.upperY - face.lowerY) * STORM::CounterRNG::unitOpen(positionKey, 2 * attempt);
            const double candidateZ = face.lowerZ + (face.upperZ - face.lowerZ) * STORM::CounterRNG::unitOpen(positionKey, 2 * attempt + 1);
            bool positive = false, negative = false;
            for(size_t v = 0; v < vertexCount; ++v)
            {
                const T &a = face.vertices[v];
                const T &b = face.vertices[(v + 1) % vertexCount];
                const double cross = (b.y - a.y) * (candidateZ - a.z) - (b.z - a.z) * (candidateY - a.y);
                positive = positive or cross > 0;
                negative = negative or cross < 0;
            }
            if(not (positive and negative))
            {
                y = candidateY;
                z = candidateZ;
                break;
            }
        }
        newParticle.location = T(face.x, y, z);

        // Lambert emission into -x direction (into the hohlraum)
        double mu = std::sqrt(STORM::CounterRNG::unitOpen(key, 3));
        newParticle.velocity.x = mu;
        double _1mmu = std::sqrt(1 - mu * mu);
        double theta = 2 * M_PI * STORM::CounterRNG::unitOpen(key, 4);
        newParticle.velocity.y = _1mmu * std::cos(theta);
        newParticle.velocity.z = _1mmu * std::sin(theta);
        newParticle.velocity *= units::clight;
        newParticle.frequency = 0;
        newParticle.weight = units::sigma_sb * T4 * face.area * fullDt / this->Npercell;
        newParticle.initialWeight = newParticle.weight;
        newParticle.timeLeft = fullDt * STORM::CounterRNG::unitOpen(key, 5);
        newParticle.cellIndex = face.cellIndex;
        // Transport continues the photon's own stream; left unset, STORM would
        // key it from the rank and the ID it is given, which follow arrival order.
        newParticle.rngKey = key;
        newParticle.rngCounter = 6;

        if(this->grid.IsPointOutsideBox(newParticle.location))
        {
            const Vector3D original = newParticle.location;
            const Vector3D direction = this->grid.GetMeshPoint(newParticle.cellIndex) - original;
            double t = 1e-6;
            while(this->grid.IsPointOutsideBox(newParticle.location) && t < 1.0)
            {
                newParticle.location = original + t * direction;
                t *= 2;
            }
        }
    });

    return newParticles;
}

template<typename T, typename Grid>
void HohlraumBoundary<T, Grid>::FindSourceFaces()
{
    const size_t N = this->grid.GetPointNo();
    const auto &facePoints = this->grid.GetFacePoints();
    std::vector<std::vector<SourceFace>> cellFaces(N);
    VOLT::HostParallelFor("storm.transport", N, [&](size_t i)
    {
        const T &point = this->grid.GetMeshPoint(i);
        for(const size_t &faceIdx : this->grid.GetCellFaces(i))
        {
            const std::pair<size_t, size_t> &neighbors = this->grid.GetFaceNeighbors(faceIdx);
            size_t neighborIdx = (neighbors.first == i) ? neighbors.second : neighbors.first;
            if(neighborIdx >= N && this->grid.IsPointOutsideBox(neighborIdx))
            {
                T normal = normalize(this->grid.GetMeshPoint(neighborIdx) - point);
                // Emit only from the x=Lx face (normal pointing in +x direction)
                if(normal.x < -0.99 && std::sqrt(point.y * point.y + point.z * point.z) < 0.65)
                {
                    SourceFace face{i, this->grid.GetArea(faceIdx), {}, 0, 0, 0, 0, 0};
                    for(const size_t vertex : this->grid.GetPointsInFace(faceIdx))
                    {
                        face.vertices.push_back(facePoints[vertex]);
                    }
                    face.lowerY = face.upperY = face.vertices.front().y;
                    face.x = face.vertices.front().x;
                    face.lowerZ = face.upperZ = face.vertices.front().z;
                    for(const T &vertex : face.vertices)
                    {
                        face.x = std::min(face.x, vertex.x);
                        face.lowerY = std::min(face.lowerY, vertex.y);
                        face.upperY = std::max(face.upperY, vertex.y);
                        face.lowerZ = std::min(face.lowerZ, vertex.z);
                        face.upperZ = std::max(face.upperZ, vertex.z);
                    }
                    cellFaces[i].push_back(std::move(face));
                }
            }
        }
    });
    this->sourceFaces_.clear();
    for(std::vector<SourceFace> &faces : cellFaces)
    {
        std::move(faces.begin(), faces.end(), std::back_inserter(this->sourceFaces_));
    }
}

#endif // HOHLRAUM_BOUNDARY_HPP
