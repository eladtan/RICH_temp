#include "mpi/MPI_Particle3D_dtype.hpp"
#include "monte/wave/WaveParticle.hpp"
#include "monte/utils/CounterRNG.hpp"
#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>

Particle3D makeParticle(int rank, int slot)
{
    Particle3D p;
    const std::uint64_t tag = 1000 * (rank + 1) + slot;
    p.rank = rank;
    // Deliberately collide IDs: only the carried key/counter define the stream.
    p.id = slot == 0 ? std::numeric_limits<std::uint64_t>::max() : 7;
    p.cellID = tag;
    p.sourceCellID = tag + 100;
    p.cellIndex = slot;
    p.location = Vector3D(tag, tag + 1, tag + 2);
    p.velocity = Vector3D(1, 2, 3);
    p.timeLeft = 0.25;
    p.frequency = 2;
    p.weight = 3;
    p.initialWeight = 4;
    p.rngKey = STORM::CounterRNG::makeKey(1234, rank, tag);
    p.rngCounter = (std::uint64_t(1) << 40) + tag;
    p.radiationState.flags = 3;
    p.radiationState.pendingFlux = Vector3D(tag + 3, tag + 4, tag + 5);
    p.radiationState.bypassCellID = tag + 200;
    p.steps = 17;
    // Weight-window split product and compression clock (non-default values).
    p.splitFactor = 2.5f + static_cast<float>(slot);
    p.compressionClock = 0.375 + static_cast<double>(tag);
    p.sent = 1;
    // Packet provenance (non-default values in every byte).
    p.birthGroup = static_cast<std::uint8_t>(3 + slot);
    p.provenance0 = static_cast<std::uint8_t>(0xA5 ^ slot);
    p.provenance1 = static_cast<std::uint8_t>(0x5A ^ (slot << 1));
#ifdef MONTECARLO_POLARIZATION
    p.stokesQ = 0.125;
    p.stokesU = -0.25;
    p.polarizationBasis = Vector3D(0, 1, 0);
    p.polarizationInitialized = 1;
    p.radiationState.pendingMeanScatterings = 3.5;
#endif
#ifdef STORM_DEBUG
    p.checkedHere = 1;
    p.ghostIndex = tag;
    p.newCellValue = Vector3D(4, 5, 6);
    p.nextRank = rank;
    p.removedFromRank = 1;
    p.sentByRank = rank;
    p.lastSeen = tag;
    p.lastSeenRank = p.lastSeenRankBuf = rank;
    p.lastSeenIndex = tag;
#endif
#ifdef STORM_WITH_TRACING_HISTORY
    p.recordHistory(tag, rank, 2);
#endif
    return p;
}

// Every logical field of a particle, in bytes (not its padding): an independent list to compare the datatype against
Serializer LogicalFields(const Particle3D &p)
{
    Serializer s;
    s.insert(p.rank);
    s.insert(p.id);
    s.insert(p.cellID);
    s.insert(p.sourceCellID);
    s.insert(p.location);
    s.insert(p.velocity);
    s.insert(p.cellIndex);
    s.insert(p.timeLeft);
    s.insert(p.frequency);
    s.insert(p.weight);
    s.insert(p.initialWeight);
    s.insert(p.rngKey);
    s.insert(p.rngCounter);
    s.insert(p.radiationState.flags);
    s.insert(p.radiationState.pendingFlux);
    s.insert(p.radiationState.bypassCellID);
#ifdef MONTECARLO_POLARIZATION
    s.insert(p.stokesQ);
    s.insert(p.stokesU);
    s.insert(p.polarizationBasis);
    s.insert(p.polarizationInitialized);
    s.insert(p.radiationState.pendingMeanScatterings);
#endif
    s.insert(p.steps);
    s.insert(p.birthGroup);
    s.insert(p.provenance0);
    s.insert(p.provenance1);
    s.insert(p.splitFactor);
    s.insert(p.compressionClock);
    s.insert(p.sent);
#ifdef STORM_DEBUG
    s.insert(p.checkedHere);
    s.insert(p.ghostIndex);
    s.insert(p.newCellValue);
    s.insert(p.nextRank);
    s.insert(p.removedFromRank);
    s.insert(p.sentByRank);
    s.insert(p.lastSeen);
    s.insert(p.lastSeenRank);
    s.insert(p.lastSeenRankBuf);
    s.insert(p.lastSeenIndex);
#endif
#ifdef STORM_WITH_TRACING_HISTORY
    for(size_t h = 0; h < STORM_WITH_TRACING_HISTORY; h++)
    {
        const auto &entry = p.tracingHistory[h];
        s.insert(entry.cellIndex);
        s.insert(entry.rank);
        s.insert(entry.operation);
        s.insert(entry.step);
        s.insert(entry.reflected);
        s.insert(entry.location);
        s.insert(entry.velocity);
        s.insert(entry.preReflectLocation);
        s.insert(entry.preReflectVelocity);
    }
    s.insert(p.tracingHistoryIndex);
    s.insert(p.tracingHistoryCount);
#endif
    return s;
}

void check(const Particle3D &actual, const Particle3D &expected)
{
    const Serializer a = LogicalFields(actual), b = LogicalFields(expected);
    if(a.size() != b.size() || std::memcmp(a.getData(), b.getData(), a.size()))
        throw std::runtime_error("MPI datatype lost particle state");
    for(std::uint64_t draw = 0; draw < 16; ++draw)
        if(STORM::CounterRNG::next(actual.rngKey, actual.rngCounter + draw) !=
           STORM::CounterRNG::next(expected.rngKey, expected.rngCounter + draw))
            throw std::runtime_error("Migration changed RNG stream continuation");
}

// The provenance bytes live in the 4-byte slot between steps and splitFactor:
// they must not shift compressionClock or grow the particle.
static_assert(offsetof(STORM::Particle<Vector3D>, birthGroup) ==
                  offsetof(STORM::Particle<Vector3D>, steps) +
                      sizeof(STORM::particle_step_t) &&
              offsetof(STORM::Particle<Vector3D>, provenance1) + 1 <=
                  offsetof(STORM::Particle<Vector3D>, splitFactor) &&
              offsetof(STORM::Particle<Vector3D>, splitFactor) + sizeof(float) ==
                  offsetof(STORM::Particle<Vector3D>, compressionClock),
              "packet provenance does not fit the padding before splitFactor");

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try
    {
        if(size != 2) throw std::runtime_error("Run this regression with two MPI ranks");
        const auto dtype = MPI_has_complex_dtype<Particle3D>::getDatatype();
        MPI_Aint lower, extent;
        MPI_Type_get_extent(dtype, &lower, &extent);
        if(lower != 0 || extent != sizeof(Particle3D))
            throw std::runtime_error("Incorrect particle-array MPI stride");
        std::array<Particle3D, 3> send, receive;
        for(int i = 0; i < 3; ++i) send[i] = makeParticle(rank, i);
        for(int pass = 0; pass < 2; ++pass)
        {
            // First fresh buffers, then reuse buffers containing unrelated RNG state.
            if(pass) for(int i = 0; i < 3; ++i) receive[i] = makeParticle(rank + 10, i);
            MPI_Sendrecv(send.data(), 3, dtype, 1-rank, pass,
                         receive.data(), 3, dtype, 1-rank, pass, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for(int i = 0; i < 3; ++i) check(receive[i], makeParticle(1-rank, i));
        }
        // The wave transport's packed wire (WaveParticle + WaveParticleCold)
        // must carry the split factor, compression clock, and provenance too.
        for(int i = 0; i < 3; ++i)
        {
            Particle3D const original = makeParticle(rank, i);
            STORM::wave::WaveParticle hot;
            STORM::wave::WaveParticleCold cold;
            STORM::wave::PackParticle(original, hot, cold);
            Particle3D unpacked;
            STORM::wave::UnpackParticle(hot, cold, unpacked);
            if(unpacked.splitFactor != original.splitFactor ||
               unpacked.compressionClock != original.compressionClock)
                throw std::runtime_error("Wave packed wire lost the split factor or compression clock");
            if(unpacked.birthGroup != original.birthGroup ||
               unpacked.provenance0 != original.provenance0 ||
               unpacked.provenance1 != original.provenance1)
                throw std::runtime_error("Wave packed wire lost the packet provenance");
            // AssignCold (device-side copies) carries it too.
            STORM::wave::WaveParticleCold copied;
            STORM::wave::AssignCold(copied, cold);
            if(copied.splitFactor != cold.splitFactor ||
               copied.compressionClock != cold.compressionClock ||
               copied.birthGroup != cold.birthGroup || copied.provenance0 != cold.provenance0 ||
               copied.provenance1 != cold.provenance1)
                throw std::runtime_error("AssignCold lost the split factor, compression clock, or packet provenance");
        }
        if(rank == 0) std::cout << "Particle MPI state and RNG continuation preserved in fresh/reused buffers\n";
    }
    catch(const std::exception &e)
    {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
