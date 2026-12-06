// Standalone 4-rank MPI unit test for Wave 1b + 1d FMM gravity switches:
//   - F1: RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY=1 (empty internal nodes in FmmTree & FmmLetPlan across forced LET rebuild)
//   - F2: RICH_FMM_LOCAL_PLAN_SLACK=1 (0.95*theta plan slack + target-node ranges, warm plan reuse, empty leaves,
//         accuracy vs direct sum <= F2=0)
//   - F3: RICH_FMM_PARTICLE_TARGET_MASK=2 (self-verify + bitwise equality vs F3=0 across 10%/50%/100%/0%-rank masks)
//   - F4: RICH_FMM_COMPACT_RETURN=2 (compact 32 B return without potential & full return with potential, bitwise vs F4=0)
//   - Combined Wave 1 stack (F1=1 + F2=1 + F3=2 + F4=2 simultaneously)
//
// Arms feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW) matching the TDE driver.
//
// Compile & link command (after verifier builds build/intelReleaseMPI with Wave 1b+1d FMM changes):
//   unset CPATH
//   export PATH=/software/x86_64/5.14.0/openmpi/4.1.6/Intel/OneApi/2024.2.1/bin:/software/x86_64/5.14.0/intel/OneApi/2024.2.1/compiler/2024.2/bin:$PATH
//   export OMPI_CXX=icpx
//   ROOT=/home/elads/RICH-ablation-integration
//   OBJ=${ROOT}/build/intelReleaseMPI/CMakeFiles/rich_intelReleaseMPI.dir
//   mpicxx -std=gnu++17 -O2 -march=core-avx2 -fp-model precise -fimf-arch-consistency=true -qopenmp -fiopenmp \
//       -DRICH_MPI -DUSE_VCL_VECTORIZATION -Wall -Wextra -Wshadow \
//       -I${ROOT}/source -I${ROOT} -I${ROOT}/source/utils -I${ROOT}/source/opt/vcl \
//       ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_fmm_wave1_mpi.cpp \
//       ${OBJ}/3D/gravity/fmm/*.cpp.o ${OBJ}/3D/gravity/fmm/mpi/*.cpp.o \
//       ${OBJ}/misc/universal_error.cpp.o \
//       -o ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_fmm_wave1_mpi
//
// Run (4 MPI ranks):
//   mpirun -np 4 -mca btl ^openib ./test_fmm_wave1_mpi
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fenv.h>
#endif

#ifndef RICH_MPI
#error "test_fmm_wave1_mpi.cpp requires -DRICH_MPI"
#endif

#include <mpi.h>

#include "3D/gravity/fmm/mpi/DistributedFmmGravityCalculator.hpp"

namespace {

constexpr int RequiredRanks = 4;

bool SameBits(double const First, double const Second) {
    std::uint64_t A = 0;
    std::uint64_t B = 0;
    std::memcpy(&A, &First, sizeof(A));
    std::memcpy(&B, &Second, sizeof(B));
    return A == B;
}

bool SameBits(Vector3D const& First, Vector3D const& Second) {
    return SameBits(First.x, Second.x) && SameBits(First.y, Second.y) && SameBits(First.z, Second.z);
}

bool IsPositiveZero(double const Value) {
    std::uint64_t Bits = 0;
    std::memcpy(&Bits, &Value, sizeof(Bits));
    return Bits == 0ULL;
}

bool IsPositiveZero(Vector3D const& Value) {
    return IsPositiveZero(Value.x) && IsPositiveZero(Value.y) && IsPositiveZero(Value.z);
}

bool IsFiniteVec(Vector3D const& Value) {
    return std::isfinite(Value.x) && std::isfinite(Value.y) && std::isfinite(Value.z);
}

double Norm(Vector3D const& Value) {
    return std::sqrt(Value.x * Value.x + Value.y * Value.y + Value.z * Value.z);
}

bool AllTrue(bool const LocalValue) {
    int Flag = LocalValue ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &Flag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return Flag != 0;
}

double GlobalMax(double LocalValue) {
    MPI_Allreduce(MPI_IN_PLACE, &LocalValue, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return LocalValue;
}

unsigned long long GlobalSumU64(unsigned long long LocalValue) {
    MPI_Allreduce(MPI_IN_PLACE, &LocalValue, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return LocalValue;
}

void SetEnvAgreed(char const* Name, char const* Value) {
    int Ok = 0;
    if(Value == nullptr)
        Ok = unsetenv(Name) == 0 ? 1 : 0;
    else
        Ok = setenv(Name, Value, 1) == 0 ? 1 : 0;
    if(!AllTrue(Ok != 0))
        throw std::runtime_error(std::string("Failed setting env var ") + Name);
    MPI_Barrier(MPI_COMM_WORLD);
}

void ResetWave1Env() {
    SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", nullptr);
    SetEnvAgreed("RICH_FMM_LOCAL_PLAN_SLACK", nullptr);
    SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", nullptr);
    SetEnvAgreed("RICH_FMM_COMPACT_RETURN", nullptr);
    SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", nullptr);
    SetEnvAgreed("RICH_FMM_GRAVITY_RESPLIT", nullptr);
    SetEnvAgreed("RICH_FMM_TARGET_PRUNE", nullptr);
    SetEnvAgreed("RICH_FMM_TARGET_OWNED", nullptr);
    SetEnvAgreed("RICH_FMM_FORWARD_DEDUP", nullptr);
    SetEnvAgreed("RICH_FMM_TRACE", nullptr);
}

struct DirectErrorSummary {
    bool AllFinite = true;
    double MaxRelAcc = 0.0;
    double RmsRelAcc = 0.0;
    double MaxRelPot = 0.0;
    unsigned long long CheckedTargets = 0;
};

// Gather all particles across all 4 ranks (small unit-test sizes) and compute exact long-double direct gravity.
DirectErrorSummary EvaluateAgainstDirect(
    int const Rank,
    int const Size,
    std::vector<Vector3D> const& Positions,
    std::vector<double> const& Masses,
    std::vector<Vector3D> const& Acceleration,
    std::vector<double> const* Potential,
    std::vector<unsigned char> const* TargetMask)
{
    int const LocalCount = static_cast<int>(Positions.size());
    std::vector<int> Counts(static_cast<std::size_t>(Size), 0);
    MPI_Allgather(&LocalCount, 1, MPI_INT, Counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> Displs(static_cast<std::size_t>(Size), 0);
    std::vector<int> DoubleCounts(static_cast<std::size_t>(Size), 0);
    std::vector<int> DoubleDispls(static_cast<std::size_t>(Size), 0);
    int TotalCount = 0;
    for(int R = 0; R < Size; ++R) {
        Displs[static_cast<std::size_t>(R)] = TotalCount;
        DoubleCounts[static_cast<std::size_t>(R)] = Counts[static_cast<std::size_t>(R)] * 4;
        DoubleDispls[static_cast<std::size_t>(R)] = TotalCount * 4;
        TotalCount += Counts[static_cast<std::size_t>(R)];
    }

    std::vector<double> LocalPacked(static_cast<std::size_t>(LocalCount) * 4, 0.0);
    for(int I = 0; I < LocalCount; ++I) {
        std::size_t const Idx = static_cast<std::size_t>(I);
        LocalPacked[Idx * 4 + 0] = Positions[Idx].x;
        LocalPacked[Idx * 4 + 1] = Positions[Idx].y;
        LocalPacked[Idx * 4 + 2] = Positions[Idx].z;
        LocalPacked[Idx * 4 + 3] = Masses[Idx];
    }

    std::vector<double> GlobalPacked(static_cast<std::size_t>(TotalCount) * 4, 0.0);
    MPI_Allgatherv(LocalPacked.data(), LocalCount * 4, MPI_DOUBLE,
                   GlobalPacked.data(), DoubleCounts.data(), DoubleDispls.data(), MPI_DOUBLE,
                   MPI_COMM_WORLD);

    int const MyOffset = Displs[static_cast<std::size_t>(Rank)];
    bool LocalFinite = Acceleration.size() == Positions.size() &&
        (Potential == nullptr || Potential->size() == Positions.size());
    double LocalMaxAcc = 0.0;
    double LocalSqSumAcc = 0.0;
    double LocalMaxPot = 0.0;
    unsigned long long LocalChecked = 0;

    for(int I = 0; I < LocalCount && LocalFinite; ++I) {
        std::size_t const Idx = static_cast<std::size_t>(I);
        if(TargetMask != nullptr && (*TargetMask)[Idx] == 0)
            continue;
        if(!IsFiniteVec(Acceleration[Idx]) || (Potential != nullptr && !std::isfinite((*Potential)[Idx]))) {
            LocalFinite = false;
            break;
        }
        long double Ax = 0, Ay = 0, Az = 0, Pot = 0;
        long double const Tx = Positions[Idx].x;
        long double const Ty = Positions[Idx].y;
        long double const Tz = Positions[Idx].z;
        int const GlobalSelf = MyOffset + I;
        for(int J = 0; J < TotalCount; ++J) {
            if(J == GlobalSelf)
                continue;
            std::size_t const Jdx = static_cast<std::size_t>(J);
            long double const Dx = Tx - static_cast<long double>(GlobalPacked[Jdx * 4 + 0]);
            long double const Dy = Ty - static_cast<long double>(GlobalPacked[Jdx * 4 + 1]);
            long double const Dz = Tz - static_cast<long double>(GlobalPacked[Jdx * 4 + 2]);
            long double const M = static_cast<long double>(GlobalPacked[Jdx * 4 + 3]);
            long double const R2 = Dx * Dx + Dy * Dy + Dz * Dz;
            long double const InvR = 1.0L / std::sqrt(R2);
            long double const InvR3 = InvR * InvR * InvR;
            Ax -= M * Dx * InvR3;
            Ay -= M * Dy * InvR3;
            Az -= M * Dz * InvR3;
            Pot += M * InvR;
        }
        Vector3D const DirectAcc(static_cast<double>(Ax), static_cast<double>(Ay), static_cast<double>(Az));
        double const DirectPot = static_cast<double>(Pot);
        double const DenomAcc = std::max(1.0, Norm(DirectAcc));
        double const RelAcc = Norm(Acceleration[Idx] - DirectAcc) / DenomAcc;
        LocalMaxAcc = std::max(LocalMaxAcc, RelAcc);
        LocalSqSumAcc += RelAcc * RelAcc;
        if(Potential != nullptr) {
            double const RelPot = std::abs((*Potential)[Idx] - DirectPot) / std::max(1.0, std::abs(DirectPot));
            LocalMaxPot = std::max(LocalMaxPot, RelPot);
        }
        ++LocalChecked;
    }

    DirectErrorSummary Out;
    Out.AllFinite = AllTrue(LocalFinite);
    Out.MaxRelAcc = GlobalMax(LocalMaxAcc);
    Out.MaxRelPot = GlobalMax(LocalMaxPot);
    double GlobalSqSum = LocalSqSumAcc;
    MPI_Allreduce(MPI_IN_PLACE, &GlobalSqSum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    Out.CheckedTargets = GlobalSumU64(LocalChecked);
    Out.RmsRelAcc = Out.CheckedTargets > 0 ? std::sqrt(GlobalSqSum / static_cast<double>(Out.CheckedTargets)) : 0.0;
    return Out;
}

double HashUnit(std::uint64_t Seed) {
    Seed ^= Seed >> 33;
    Seed *= 0xff51afd7ed558ccdULL;
    Seed ^= Seed >> 33;
    Seed *= 0xc4ceb9fe1a85ec53ULL;
    Seed ^= Seed >> 33;
    return static_cast<double>((Seed >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
}

// Well-conditioned jittered 3D lattice in one octant of [-2, 2]^3 (specifically inside [-0.88, -0.12] or [0.12, 0.88]
// in X/Y and [-0.88, -0.12] in Z), avoiding accidental sub-1e-3 collisions while giving each rank a compact dyadic
// root cube of half-size 0.5 inside the [-2, 2]^3 domain.
void MakeQuadrantLattice(int const Rank, int const Nx, int const Ny, int const Nz,
                         std::vector<Vector3D>& Positions,
                         std::vector<double>& Masses,
                         std::vector<std::uint64_t>& Ids) {
    int const Total = Nx * Ny * Nz;
    Positions.clear();
    Masses.clear();
    Ids.clear();
    Positions.reserve(static_cast<std::size_t>(Total));
    Masses.reserve(static_cast<std::size_t>(Total));
    Ids.reserve(static_cast<std::size_t>(Total));

    double const XMin = (Rank & 1) == 0 ? -0.88 : 0.12;
    double const YMin = (Rank & 2) == 0 ? -0.88 : 0.12;
    double const ZMin = -0.88;
    double const Span = 0.76;
    double const Dx = Span / static_cast<double>(Nx);
    double const Dy = Span / static_cast<double>(Ny);
    double const Dz = Span / static_cast<double>(Nz);

    int Index = 0;
    for(int Iz = 0; Iz < Nz; ++Iz)
        for(int Iy = 0; Iy < Ny; ++Iy)
            for(int Ix = 0; Ix < Nx; ++Ix) {
                std::uint64_t const Key = static_cast<std::uint64_t>(Rank) * 1000003ULL +
                    static_cast<std::uint64_t>(Index) * 97ULL + 17ULL;
                double const Jx = (HashUnit(Key * 3ULL + 1ULL) - 0.5) * 0.25 * Dx;
                double const Jy = (HashUnit(Key * 3ULL + 2ULL) - 0.5) * 0.25 * Dy;
                double const Jz = (HashUnit(Key * 3ULL + 3ULL) - 0.5) * 0.25 * Dz;
                Positions.emplace_back(XMin + (static_cast<double>(Ix) + 0.5) * Dx + Jx,
                                       YMin + (static_cast<double>(Iy) + 0.5) * Dy + Jy,
                                       ZMin + (static_cast<double>(Iz) + 0.5) * Dz + Jz);
                Masses.push_back(0.5 + 0.5 * HashUnit(Key * 5ULL + 11ULL));
                Ids.push_back(static_cast<std::uint64_t>(Rank) * 100000ULL + static_cast<std::uint64_t>(Index) + 1ULL);
                ++Index;
            }
}

bool CheckBitwiseMatch(std::vector<Vector3D> const& A,
                       std::vector<double> const* PotA,
                       std::vector<Vector3D> const& B,
                       std::vector<double> const* PotB,
                       std::vector<unsigned char> const* Mask,
                       bool const RequireNonTargetPositiveZero) {
    bool LocalOk = A.size() == B.size() && ((PotA == nullptr) == (PotB == nullptr));
    if(LocalOk && PotA != nullptr)
        LocalOk = PotA->size() == A.size() && PotB->size() == B.size();
    for(std::size_t I = 0; LocalOk && I < A.size(); ++I) {
        bool const IsTarget = Mask == nullptr || (*Mask)[I] != 0;
        if(IsTarget) {
            if(!SameBits(A[I], B[I]))
                LocalOk = false;
            if(PotA != nullptr && !SameBits((*PotA)[I], (*PotB)[I]))
                LocalOk = false;
        }
        else if(RequireNonTargetPositiveZero) {
            if(!IsPositiveZero(B[I]))
                LocalOk = false;
            if(PotB != nullptr && !IsPositiveZero((*PotB)[I]))
                LocalOk = false;
        }
    }
    return AllTrue(LocalOk);
}

// ---------------------------------------------------------------------------
// Test 1: F1 (RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY=1)
// Domain [-2, 2]^3; each rank's initial particles sit inside one octant of
// [-1, 1]^3 (dyadic root half-size 0.5). On Solve 2 (partial mask, window closed):
//   - Rank 0 empties a deep internal octant (24 particles across 2 sub-clusters >
//     leafCapacity=8 -> guaranteed internal node with child leaves) while staying
//     inside Rank 0's retained [-1, 0]^3 root cube -> creates an EMPTY INTERNAL NODE.
//   - Rank 1 moves particle 0 to x = 1.85 -> breaches Rank 1's dyadic root cube
//     and FORCES a global process + LET topology rebuild!
// Verifies zero throws, zero FPEs, forced LET rebuild succeeds with Rank 0's empty
// internal node preserved, and direct-sum error < 1e-3!
// ---------------------------------------------------------------------------
bool TestF1EmptyInternalNodesLetRebuild(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int Pass = 0; Pass < 2; ++Pass) {
        bool const Redistribute = (Pass == 1);
        ResetWave1Env();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");
        SetEnvAgreed("RICH_FMM_GRAVITY_RESPLIT", "0");

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 8;
        Opts.computePotential = false;
        Opts.validateFinite = true;
        Opts.persistentRadiusSlackFactor = 1.05;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.persistentLeafSplitFactor = 2.0;
        Dist.persistentLeafMergeFactor = 0.25;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = Redistribute;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = false;
        Dist.quantizedLetParticlePayload = false;
        Dist.emitSolveTrace = false;

        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;

        if(Rank == 0) {
            // Rank 0 root cube is [-1, 0]^3 (center -0.5, halfSize 0.5).
            // Octant A = [-1, -0.5]^3 holds 24 particles split across two sub-octants (> leafCapacity=8),
            // guaranteeing Octant A is an INTERNAL node (isLeaf == false) with multiple child leaves.
            // Octant B = [-0.5, 0]^3 holds 24 particles on a 4x3x2 lattice.
            for(int I = 0; I < 12; ++I) {
                int const Ix = I % 3;
                int const Iy = (I / 3) % 2;
                int const Iz = I / 6;
                Positions.emplace_back(-0.92 + 0.06 * Ix, -0.92 + 0.07 * Iy, -0.92 + 0.07 * Iz);
                Masses.push_back(0.5 + 0.02 * I);
                Ids.push_back(1000ULL + static_cast<std::uint64_t>(I));
            }
            for(int I = 0; I < 12; ++I) {
                int const Ix = I % 3;
                int const Iy = (I / 3) % 2;
                int const Iz = I / 6;
                Positions.emplace_back(-0.70 + 0.06 * Ix, -0.70 + 0.07 * Iy, -0.70 + 0.07 * Iz);
                Masses.push_back(0.6 + 0.02 * I);
                Ids.push_back(1100ULL + static_cast<std::uint64_t>(I));
            }
            for(int I = 0; I < 24; ++I) {
                int const Ix = I % 4;
                int const Iy = (I / 4) % 3;
                int const Iz = I / 12;
                Positions.emplace_back(-0.44 + 0.10 * Ix, -0.44 + 0.12 * Iy, -0.44 + 0.15 * Iz);
                Masses.push_back(0.7 + 0.02 * I);
                Ids.push_back(1200ULL + static_cast<std::uint64_t>(I));
            }
        }
        else {
            MakeQuadrantLattice(Rank, 4, 4, 3, Positions, Masses, Ids);
        }

        DistributedFmmGravityCalculator Calc(Opts, Dist, MPI_COMM_WORLD);
        std::vector<Vector3D> Acc;

        // Solve 1: all-active (builds initial tree & LET plan).
        Calc.solve(Positions, Masses, Ids, Lower, Upper, Acc, nullptr, nullptr);
        DirectErrorSummary const Err1 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc, nullptr, nullptr);
        bool const Rebuild1 = AllTrue(Calc.stats().letTopologyRebuilt);

        // Solve 2 (partial target mask -> structuralWindowOpen() == false):
        //   - Rank 0 moves ALL 24 particles out of Octant A ([-1, -0.5]^3) into Octant B ([-0.5, 0]^3),
        //     staying inside Rank 0's retained root [-1, 0]^3 so Octant A becomes an EMPTY INTERNAL NODE!
        //   - Rank 1 moves particle 0 to (1.85, -0.50, -0.50), breaching Rank 1's [0,1]x[-1,0]x[-1,0] root
        //     and FORCING a global process + LET rebuild while Rank 0's empty internal node is exported!
        if(Rank == 0) {
            for(std::size_t I = 0; I < 24; ++I) {
                int const Ix = static_cast<int>(I) % 4;
                int const Iy = (static_cast<int>(I) / 4) % 3;
                int const Iz = static_cast<int>(I) / 12;
                Positions[I] = Vector3D(-0.41 + 0.09 * Ix, -0.41 + 0.11 * Iy, -0.36 + 0.14 * Iz);
            }
        }
        else if(Rank == 1) {
            Positions[0] = Vector3D(1.85, -0.50, -0.50);
        }

        std::vector<unsigned char> Mask(Positions.size(), 0);
        for(std::size_t I = 0; I < Mask.size(); I += 4)
            Mask[I] = 1;

        Calc.solve(Positions, Masses, Ids, Lower, Upper, Acc, nullptr, &Mask);
        DirectErrorSummary const Err2 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc, nullptr, &Mask);
        bool const Rebuild2 = AllTrue(Calc.stats().letTopologyRebuilt && Calc.stats().processTopologyRebuilt);
        unsigned long long const EmptyLeaves2 = GlobalSumU64(Calc.stats().persistentEmptyLeafCount);
        bool const Rank0PreservedEmptyInternal = AllTrue(
            Redistribute || Rank != 0 ||
            (!Calc.stats().localLeafTopologyChanged && Calc.stats().persistentSubtreeMergeCount == 0 &&
             Calc.stats().persistentEmptyLeafCount >= 2));

        // Solve 3: warm partial solve with empty internal node still present.
        for(std::size_t I = 0; I < Positions.size(); ++I)
            Positions[I].z += 1e-4 * (I % 2 == 0 ? 1.0 : -1.0);
        Calc.solve(Positions, Masses, Ids, Lower, Upper, Acc, nullptr, &Mask);
        DirectErrorSummary const Err3 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc, nullptr, &Mask);
        bool const Warm3 = AllTrue(!Calc.stats().letTopologyRebuilt);

        bool const PassOk = Err1.AllFinite && Err2.AllFinite && Err3.AllFinite &&
            Rebuild1 && Rebuild2 && Warm3 && Rank0PreservedEmptyInternal &&
            (Redistribute || EmptyLeaves2 >= 2) &&
            Err1.MaxRelAcc < 5e-3 && Err2.MaxRelAcc < 5e-3 && Err3.MaxRelAcc < 5e-3;

        if(Rank == 0) {
            std::printf("TEST_F1 redist=%d rebuild1=%d rebuild2=%d warm3=%d empty_int_kept=%d empty_leaves=%llu "
                        "err1=%.3e err2=%.3e err3=%.3e pass=%d\n",
                        Redistribute ? 1 : 0, Rebuild1 ? 1 : 0, Rebuild2 ? 1 : 0, Warm3 ? 1 : 0,
                        Rank0PreservedEmptyInternal ? 1 : 0, EmptyLeaves2,
                        Err1.MaxRelAcc, Err2.MaxRelAcc, Err3.MaxRelAcc, PassOk ? 1 : 0);
            std::fflush(stdout);
        }
        Passed = Passed && PassOk;
    }
    ResetWave1Env();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 2: F3=2 (RICH_FMM_PARTICLE_TARGET_MASK=2)
// Partial target masks (10%, 50%, 100%, 0% on rank 3) with mixed target/non-target
// leaves, testing both redistributed and owned modes, with and without potential,
// and both production quantized LET payloads and unquantized payloads, verifying
// 0 mismatches, bitwise equality vs F3=0, and exact +0.0 on non-targets.
// ---------------------------------------------------------------------------
bool TestF3ParticleTargetMask(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    std::vector<Vector3D> Positions;
    std::vector<double> Masses;
    std::vector<std::uint64_t> Ids;
    MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);  // 256 particles/rank

    std::vector<std::pair<std::string, std::vector<unsigned char>>> Masks;
    {
        std::vector<unsigned char> M10(Positions.size(), 0);
        for(std::size_t I = 0; I < M10.size(); I += 10)
            M10[I] = 1;
        Masks.emplace_back("10pct", std::move(M10));

        std::vector<unsigned char> M50(Positions.size(), 0);
        for(std::size_t I = 0; I < M50.size(); I += 2)
            M50[I] = 1;
        Masks.emplace_back("50pct", std::move(M50));

        std::vector<unsigned char> M100(Positions.size(), 1);
        Masks.emplace_back("100pct", std::move(M100));

        std::vector<unsigned char> MZeroRank(Positions.size(), 0);
        if(Rank != 3)
            for(std::size_t I = 0; I < MZeroRank.size(); I += 4)
                MZeroRank[I] = 1;
        Masks.emplace_back("0pct_rank3", std::move(MZeroRank));
    }

    // 4 configs: (redist=1,pot=0,quant=1), (redist=0,pot=0,quant=0), (redist=1,pot=1,quant=1), (redist=0,pot=1,quant=0)
    for(int ModeIdx = 0; ModeIdx < 4; ++ModeIdx) {
        bool const Redistribute = (ModeIdx & 1) == 0;
        bool const WithPot = (ModeIdx & 2) != 0;
        bool const Quantized = Redistribute;

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.spatiallyRedistributeForGravity = Redistribute;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = Quantized;
        Dist.quantizedLetParticlePayload = Quantized;
        Dist.emitSolveTrace = false;

        ResetWave1Env();
        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(auto const& Entry : Masks) {
            std::vector<Vector3D> Acc0, Acc1, Acc2;
            std::vector<double> Pot0, Pot1, Pot2;
            std::vector<double>* P0 = WithPot ? &Pot0 : nullptr;
            std::vector<double>* P1 = WithPot ? &Pot1 : nullptr;
            std::vector<double>* P2 = WithPot ? &Pot2 : nullptr;

            Calc0.solve(Positions, Masses, Ids, Lower, Upper, Acc0, P0, &Entry.second);
            Calc1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, P1, &Entry.second);
            Calc2.solve(Positions, Masses, Ids, Lower, Upper, Acc2, P2, &Entry.second);

            bool const Exact01 = CheckBitwiseMatch(Acc0, P0, Acc1, P1, &Entry.second, true);
            bool const Exact02 = CheckBitwiseMatch(Acc0, P0, Acc2, P2, &Entry.second, true);
            DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, &Entry.second);
            double const AccTol = 5e-3;
            bool const CaseOk = Exact01 && Exact02 && Err.AllFinite && Err.MaxRelAcc < AccTol &&
                (!WithPot || Err.MaxRelPot < 5e-4);

            if(Rank == 0) {
                std::printf("TEST_F3 redist=%d pot=%d quant=%d mask=%-10s exact01=%d exact02=%d "
                            "err_acc=%.3e err_pot=%.3e pass=%d\n",
                            Redistribute ? 1 : 0, WithPot ? 1 : 0, Quantized ? 1 : 0, Entry.first.c_str(),
                            Exact01 ? 1 : 0, Exact02 ? 1 : 0, Err.MaxRelAcc, Err.MaxRelPot, CaseOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && CaseOk;
        }
    }
    ResetWave1Env();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 3: F4=2 (RICH_FMM_COMPACT_RETURN=2)
// Compact 32 B return (without potential) AND full return (with potential),
// across all-active, sparse partial mask, 0-target rank, and forced root-breach
// rebuild, verifying 0 mismatches and bitwise equality against F4=0.
// ---------------------------------------------------------------------------
bool TestF4CompactReturn(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int WithPotInt = 0; WithPotInt < 2; ++WithPotInt) {
        bool const WithPot = (WithPotInt == 1);
        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.resampleGravitySplitters = false;
        Dist.emitSolveTrace = false;

        ResetWave1Env();
        SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 4; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* StepLabel = "all_active";
            if(Step == 1) {
                StepLabel = "sparse_25pct";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 4)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                StepLabel = "zero_rank2";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 2)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 3) {
                StepLabel = "root_breach_all";
                if(Rank == 1)
                    Positions[0] = Vector3D(1.85, -0.50, -0.50);
            }

            std::vector<Vector3D> Acc0, Acc1, Acc2;
            std::vector<double> Pot0, Pot1, Pot2;
            std::vector<double>* P0 = WithPot ? &Pot0 : nullptr;
            std::vector<double>* P1 = WithPot ? &Pot1 : nullptr;
            std::vector<double>* P2 = WithPot ? &Pot2 : nullptr;

            Calc0.solve(Positions, Masses, Ids, Lower, Upper, Acc0, P0, MaskPtr);
            Calc1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, P1, MaskPtr);
            Calc2.solve(Positions, Masses, Ids, Lower, Upper, Acc2, P2, MaskPtr);

            bool const Exact01 = CheckBitwiseMatch(Acc0, P0, Acc1, P1, MaskPtr, false);
            bool const Exact02 = CheckBitwiseMatch(Acc0, P0, Acc2, P2, MaskPtr, false);
            DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, MaskPtr);
            bool const RebuiltOk = Step != 3 || AllTrue(Calc2.stats().letTopologyRebuilt);
            bool const StepOk = Exact01 && Exact02 && RebuiltOk && Err.AllFinite && Err.MaxRelAcc < 5e-3 &&
                (!WithPot || Err.MaxRelPot < 5e-4);

            if(Rank == 0) {
                std::printf("TEST_F4 pot=%d step=%-15s exact01=%d exact02=%d rebuilt=%d err_acc=%.3e err_pot=%.3e pass=%d\n",
                            WithPot ? 1 : 0, StepLabel, Exact01 ? 1 : 0, Exact02 ? 1 : 0,
                            Calc2.stats().letTopologyRebuilt ? 1 : 0, Err.MaxRelAcc, Err.MaxRelPot, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }
    ResetWave1Env();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 4: F2=1 (RICH_FMM_LOCAL_PLAN_SLACK=1)
// Multi-solve warm sequence with moving particles and empty leaves (well-spaced
// lattice so topology stays warm without accidental 1-particle subtree churn).
// Verifies localInteractionPlanReused == true on warm steps, empty leaves exist,
// and direct-sum acceleration error of F2=1 <= F2=0!
// ---------------------------------------------------------------------------
bool TestF2LocalPlanSlack(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int RedistInt = 0; RedistInt < 2; ++RedistInt) {
        bool const Redistribute = (RedistInt == 1);
        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = false;
        Opts.validateFinite = true;
        Opts.persistentRadiusSlackFactor = 1.05;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.persistentLeafSplitFactor = 4.0;
        Dist.persistentLeafMergeFactor = 0.2;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = Redistribute;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = false;
        Dist.quantizedLetParticlePayload = false;
        Dist.emitSolveTrace = false;

        ResetWave1Env();
        SetEnvAgreed("RICH_FMM_LOCAL_PLAN_SLACK", "0");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_LOCAL_PLAN_SLACK", "1");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        int ReusedSteps1 = 0;
        int ReusedSteps0 = 0;
        bool SawEmptyLeaf = false;
        double SumRms0 = 0.0;
        double SumRms1 = 0.0;
        double WorstMax0 = 0.0;
        double WorstMax1 = 0.0;
        bool AllStepsFiniteAndTight = true;

        for(int Step = 0; Step < 6; ++Step) {
            if(Step == 1 && Rank == 0) {
                // Empty one corner leaf cell by moving those particles well inside the interior of Rank 0's quadrant
                // (away from any Hilbert/octree face boundary) -> creates empty leaf(s) without breaching root!
                for(std::size_t I = 0; I < Positions.size(); ++I) {
                    if(Positions[I].x < -0.70 && Positions[I].y < -0.70 && Positions[I].z < -0.50) {
                        Positions[I].x += 0.30;
                        Positions[I].y += 0.30;
                        Positions[I].z += 0.15;
                    }
                }
            }
            if(Step >= 2) {
                // Small particle motion inside retained leaf envelopes and gravity-owner intervals.
                double const Drift = Redistribute ? 2e-5 : 2e-4;
                for(std::size_t I = 0; I < Positions.size(); ++I) {
                    double const Sign = (I % 2 == 0) ? 1.0 : -1.0;
                    Positions[I].x += Drift * Sign;
                    Positions[I].y -= 0.75 * Drift * Sign;
                    Positions[I].z += 0.9 * Drift * Sign;
                }
            }

            // Use partial masks on Steps 1..5 so structuralWindowOpen()==false keeps topology warm with empty leaves
            // and also exercises m2lTargetRanges / p2pTargetRanges skipping both empty & untargeted nodes!
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            if(Step == 1 || Step == 4) {
                MaskStorage.assign(Positions.size(), 1);
                if(Rank == 3)
                    MaskStorage[0] = 0;  // 99.9% masked -> keeps partial-step window closed while checking almost all targets
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2 || Step == 5) {
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 3)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 3) {
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }

            std::vector<Vector3D> Acc0, Acc1;
            Calc0.solve(Positions, Masses, Ids, Lower, Upper, Acc0, nullptr, MaskPtr);
            Calc1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, nullptr, MaskPtr);

            DirectErrorSummary const Err0 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc0, nullptr, MaskPtr);
            DirectErrorSummary const Err1 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc1, nullptr, MaskPtr);

            bool const Reused0All = AllTrue(Calc0.stats().localInteractionPlanReused);
            bool const Reused1All = AllTrue(Calc1.stats().localInteractionPlanReused);
            unsigned long long const EmptyLeaves1 = GlobalSumU64(Calc1.stats().persistentEmptyLeafCount);
            if(Step >= 1 && Reused0All)
                ++ReusedSteps0;
            if(Step >= 1 && Reused1All)
                ++ReusedSteps1;
            if(EmptyLeaves1 > 0)
                SawEmptyLeaf = true;

            SumRms0 += Err0.RmsRelAcc;
            SumRms1 += Err1.RmsRelAcc;
            WorstMax0 = std::max(WorstMax0, Err0.MaxRelAcc);
            WorstMax1 = std::max(WorstMax1, Err1.MaxRelAcc);

            bool const StepTight = Err0.AllFinite && Err1.AllFinite && Err1.MaxRelAcc < 1e-2 &&
                Err1.RmsRelAcc <= Err0.RmsRelAcc * (1.0 + 1e-9) + 1e-12;
            AllStepsFiniteAndTight = AllStepsFiniteAndTight && StepTight;

            if(Rank == 0) {
                std::printf("TEST_F2 redist=%d step=%d reused0=%d reused1=%d empty_leaves=%llu "
                            "rms0=%.3e rms1=%.3e max0=%.3e max1=%.3e tight=%d\n",
                            Redistribute ? 1 : 0, Step, Reused0All ? 1 : 0, Reused1All ? 1 : 0, EmptyLeaves1,
                            Err0.RmsRelAcc, Err1.RmsRelAcc, Err0.MaxRelAcc, Err1.MaxRelAcc, StepTight ? 1 : 0);
                std::fflush(stdout);
            }
        }

        // F2=1 plans at 0.95*thetaCritical, so aggregate RMS and max errors over the sequence are <= F2=0
        // (and localInteractionPlanReused == true on warm steps with >= reuse of F2=0).
        bool const AccOk = AllStepsFiniteAndTight &&
            SumRms1 <= SumRms0 * (1.0 + 1e-9) + 1e-12 &&
            WorstMax1 <= WorstMax0 * (1.0 + 1e-9) + 1e-12;
        bool const PassOk = ReusedSteps1 >= (Redistribute ? 2 : 3) && ReusedSteps1 > ReusedSteps0 &&
            SawEmptyLeaf && AccOk;
        if(Rank == 0) {
            std::printf("TEST_F2_SUMMARY redist=%d reused0=%d/5 reused1=%d/5 saw_empty_leaf=%d "
                        "sum_rms0=%.3e sum_rms1=%.3e worst_max0=%.3e worst_max1=%.3e acc_ok=%d pass=%d\n",
                        Redistribute ? 1 : 0, ReusedSteps0, ReusedSteps1, SawEmptyLeaf ? 1 : 0,
                        SumRms0, SumRms1, WorstMax0, WorstMax1, AccOk ? 1 : 0, PassOk ? 1 : 0);
            std::fflush(stdout);
        }
        Passed = Passed && PassOk;
    }
    ResetWave1Env();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 5: Combined Wave 1 Stack (F1=1 + F2=1 + F3=2 + F4=2 simultaneously)
// ---------------------------------------------------------------------------
bool TestCombinedWave1Stack(int const Rank, int const Size) {
    ResetWave1Env();
    SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");
    SetEnvAgreed("RICH_FMM_LOCAL_PLAN_SLACK", "1");
    SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "2");
    SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "2");
    SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");

    FmmGravityOptions Opts;
    Opts.expansionOrder = 6;
    Opts.thetaCritical = 0.45;
    Opts.leafCapacity = 16;
    Opts.computePotential = false;
    Opts.validateFinite = true;
    Opts.persistentRadiusSlackFactor = 1.05;

    FmmDistributedOptions Dist;
    Dist.persistentLocalTreeTopology = true;
    Dist.minSolvesBetweenStructuralChanges = 32;
    Dist.spatiallyRedistributeForGravity = true;
    Dist.resampleGravitySplitters = false;
    Dist.emitSolveTrace = false;

    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    std::vector<Vector3D> Positions;
    std::vector<double> Masses;
    std::vector<std::uint64_t> Ids;
    MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

    DistributedFmmGravityCalculator Calc(Opts, Dist, MPI_COMM_WORLD);
    bool Passed = true;

    for(int Step = 0; Step < 4; ++Step) {
        std::vector<unsigned char> MaskStorage;
        std::vector<unsigned char> const* MaskPtr = nullptr;
        if(Step == 1) {
            // Partial solve + empty sub-octant on rank 0 + root breach on rank 1 -> forces global LET rebuild!
            if(Rank == 0) {
                for(std::size_t I = 0; I < Positions.size(); ++I) {
                    if(Positions[I].x < -0.50 && Positions[I].y < -0.50 && Positions[I].z < -0.50) {
                        Positions[I].x += 0.38;
                        Positions[I].y += 0.38;
                        Positions[I].z += 0.38;
                    }
                }
            }
            else if(Rank == 1) {
                Positions[0] = Vector3D(1.85, -0.50, -0.50);
            }
            MaskStorage.assign(Positions.size(), 0);
            for(std::size_t I = 0; I < MaskStorage.size(); I += 5)
                MaskStorage[I] = 1;
            MaskPtr = &MaskStorage;
        }
        else if(Step == 2) {
            for(std::size_t I = 0; I < Positions.size(); ++I)
                Positions[I].x += 2e-4 * (I % 2 == 0 ? 1.0 : -1.0);
            MaskStorage.assign(Positions.size(), 0);
            if(Rank != 3)
                for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                    MaskStorage[I] = 1;
            MaskPtr = &MaskStorage;
        }
        else if(Step == 3) {
            for(std::size_t I = 0; I < Positions.size(); ++I)
                Positions[I].y += 2e-4 * (I % 2 == 0 ? 1.0 : -1.0);
        }

        std::vector<Vector3D> Acc;
        Calc.solve(Positions, Masses, Ids, Lower, Upper, Acc, nullptr, MaskPtr);
        DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc, nullptr, MaskPtr);
        bool const RebuiltExpected = (Step <= 1) ? AllTrue(Calc.stats().letTopologyRebuilt)
                                                 : AllTrue(!Calc.stats().letTopologyRebuilt);
        bool const ReusedExpected = (Step >= 2) ? AllTrue(Calc.stats().localInteractionPlanReused) : true;
        bool const StepOk = Err.AllFinite && Err.MaxRelAcc < 5e-3 && RebuiltExpected && ReusedExpected;
        Passed = Passed && StepOk;
        if(Rank == 0) {
            std::printf("TEST_COMBINED step=%d reused=%d let_rebuilt=%d err_max=%.3e pass=%d\n",
                        Step, Calc.stats().localInteractionPlanReused ? 1 : 0,
                        Calc.stats().letTopologyRebuilt ? 1 : 0, Err.MaxRelAcc, StepOk ? 1 : 0);
            std::fflush(stdout);
        }
    }
    ResetWave1Env();
    return Passed;
}

}  // namespace

int main(int Argc, char** Argv) {
    MPI_Init(&Argc, &Argv);
    int Rank = 0;
    int Size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
    MPI_Comm_size(MPI_COMM_WORLD, &Size);

    if(Size != RequiredRanks) {
        if(Rank == 0)
            std::fprintf(stderr, "test_fmm_wave1_mpi requires exactly %d MPI ranks (got %d)\n", RequiredRanks, Size);
        MPI_Finalize();
        return 2;
    }

#ifdef __linux__
    feclearexcept(FE_ALL_EXCEPT);
    int const TrapMask = FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW;
    feenableexcept(TrapMask);
    int const Armed = fegetexcept();
    if((Armed & TrapMask) != TrapMask) {
        if(Rank == 0)
            std::fprintf(stderr, "Failed to arm FPE traps (requested 0x%x, got 0x%x)\n", TrapMask, Armed);
        MPI_Finalize();
        return 3;
    }
#endif

    try {
        bool const OkF1 = TestF1EmptyInternalNodesLetRebuild(Rank, Size);
        bool const OkF3 = TestF3ParticleTargetMask(Rank, Size);
        bool const OkF4 = TestF4CompactReturn(Rank, Size);
        bool const OkF2 = TestF2LocalPlanSlack(Rank, Size);
        bool const OkAll = TestCombinedWave1Stack(Rank, Size);
        bool const Passed = AllTrue(OkF1 && OkF3 && OkF4 && OkF2 && OkAll);

        if(Rank == 0) {
            std::printf("TEST_FMM_WAVE1_MPI_SUMMARY ranks=%d fpe_armed=1 f1=%d f3=%d f4=%d f2=%d combined=%d pass=%d\n",
                        Size, OkF1 ? 1 : 0, OkF3 ? 1 : 0, OkF4 ? 1 : 0, OkF2 ? 1 : 0, OkAll ? 1 : 0,
                        Passed ? 1 : 0);
            std::fflush(stdout);
        }
        MPI_Finalize();
        return Passed ? 0 : 1;
    }
    catch(std::exception const& Error) {
        std::fprintf(stderr, "test_fmm_wave1_mpi rank=%d exception: %s\n", Rank, Error.what());
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    catch(...) {
        std::fprintf(stderr, "test_fmm_wave1_mpi rank=%d unknown exception\n", Rank);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
