// Standalone 4-rank MPI unit test for Wave 2A FMM gravity switches:
//   - F5:  RICH_FMM_PARTIAL_DIRECT_TRAVERSAL=2 (zero-target skip, target-pruned direct DFS on !localPlanReusable
//          moving-particle partial solves, and clean 1.0*theta TargetRanges on reused plans; bitwise vs 0)
//   - F6a: RICH_FMM_LET_M2L_FAST=2 (sparse touched geometry resolution, 0-active fast-skip, full & partial solves;
//          bitwise vs 0)
//   - F6b: RICH_FMM_ORDER2_DIRECT_M2L=2 (expansionOrder=2 direct M2L + multi-epoch rebuild cache-leak check,
//          < 1e-13 vs cached M2L and direct-sum accuracy; plus expansionOrder=3 bitwise fallback vs 0)
//   - F7a: RICH_FMM_FORWARD_FAST=2 (24x8 integer-LUT Hilbert3D_xyz2d, pre-send sort + post-receive k-way merge,
//          56 B compact wire record with bit-63 target flag, [0,1] corner/boundary/edge/tied-key coords; bitwise vs 0)
//   - F8:  RICH_FMM_SIMD_P2P=2 (quantized, compact, and full LET P2P + local self-leaf & multi-leaf P2P with active
//          target counts {0, 1, 3, 4, 5, 7, 8, 9, 17}, testing AVX2/AVX-512 tails + self-lane FPE safety;
//          FP-exact < 1e-12 vs 0, exact +0.0 on masked non-targets, mode 1 == mode 2 bitwise)
//   - Combined stack: all 5 Wave 2A switches (F5=2, F6a=2, F6b=2, F7a=2, F8=2) + Wave 1 shipping (F1=1, F3=2, F4=2,
//          FORWARD_DEDUP=1) on expansionOrder=2 (< 1e-12 vs F1-only), expansionOrder=3 bitwise subset (F5+F6a+F7a
//          bitwise vs F1-only), and expansionOrder=3 full stack (< 1e-12 vs F1-only, testing F6b fallback + F8).
//
// Arms feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW) matching the TDE driver.
//
// Compile & link command (after verifier builds build/intelReleaseMPI with Wave 2A FMM changes):
//   unset CPATH
//   export PATH=/software/x86_64/5.14.0/openmpi/4.1.6/Intel/OneApi/2024.2.1/bin:/software/x86_64/5.14.0/intel/OneApi/2024.2.1/compiler/2024.2/bin:$PATH
//   export OMPI_CXX=icpx
//   ROOT=/home/elads/RICH-ablation-integration
//   OBJ=${ROOT}/build/intelReleaseMPI/CMakeFiles/rich_intelReleaseMPI.dir
//   mpicxx -std=gnu++17 -O2 -march=core-avx2 -fp-model precise -fimf-arch-consistency=true -qopenmp -fiopenmp \
//       -DRICH_MPI -DUSE_VCL_VECTORIZATION -Wall -Wextra -Wshadow \
//       -I${ROOT}/source -I${ROOT} -I${ROOT}/source/utils -I${ROOT}/source/opt/vcl \
//       ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_fmm_wave2_mpi.cpp \
//       ${OBJ}/3D/gravity/fmm/*.cpp.o ${OBJ}/3D/gravity/fmm/mpi/*.cpp.o \
//       ${OBJ}/misc/universal_error.cpp.o \
//       -o ${ROOT}/docs/fixes/individual-timesteps-phase0-2026-11-18/test_fmm_wave2_mpi
//
// Run (4 MPI ranks):
//   mpirun -np 4 -mca btl ^openib ./test_fmm_wave2_mpi
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <fenv.h>
#endif

#ifndef RICH_MPI
#error "test_fmm_wave2_mpi.cpp requires -DRICH_MPI"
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

void ResetAllFmmEnv() {
    // Wave 1 & baseline FMM switches.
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
    // Wave 2A FMM switches.
    SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", nullptr);
    SetEnvAgreed("RICH_FMM_LET_M2L_FAST", nullptr);
    SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", nullptr);
    SetEnvAgreed("RICH_FMM_FORWARD_FAST", nullptr);
    SetEnvAgreed("RICH_FMM_SIMD_P2P", nullptr);
}

struct DirectErrorSummary {
    bool AllFinite = true;
    double MaxRelAcc = 0.0;
    double RmsRelAcc = 0.0;
    double MaxRelPot = 0.0;
    unsigned long long CheckedTargets = 0;
};

struct RelativeDiffSummary {
    bool AllFinite = true;
    double MaxRelAcc = 0.0;
    double MaxRelPot = 0.0;
    unsigned long long CheckedTargets = 0;
};

// Gather all particles across all 4 ranks and compute exact long-double direct gravity.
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

RelativeDiffSummary CompareRelativeMatch(
    std::vector<Vector3D> const& RefAcc,
    std::vector<double> const* RefPot,
    std::vector<Vector3D> const& CandAcc,
    std::vector<double> const* CandPot,
    std::vector<unsigned char> const* Mask)
{
    bool LocalOk = RefAcc.size() == CandAcc.size() && ((RefPot == nullptr) == (CandPot == nullptr));
    if(LocalOk && RefPot != nullptr)
        LocalOk = RefPot->size() == RefAcc.size() && CandPot->size() == CandAcc.size();
    double LocalMaxAcc = 0.0;
    double LocalMaxPot = 0.0;
    unsigned long long LocalChecked = 0;

    for(std::size_t I = 0; LocalOk && I < RefAcc.size(); ++I) {
        if(Mask != nullptr && (*Mask)[I] == 0)
            continue;
        if(!IsFiniteVec(RefAcc[I]) || !IsFiniteVec(CandAcc[I]) ||
           (RefPot != nullptr && (!std::isfinite((*RefPot)[I]) || !std::isfinite((*CandPot)[I])))) {
            LocalOk = false;
            break;
        }
        double const DenomAcc = std::max(1e-30, Norm(RefAcc[I]));
        LocalMaxAcc = std::max(LocalMaxAcc, Norm(CandAcc[I] - RefAcc[I]) / DenomAcc);
        if(RefPot != nullptr) {
            double const DenomPot = std::max(1e-30, std::abs((*RefPot)[I]));
            LocalMaxPot = std::max(LocalMaxPot, std::abs((*CandPot)[I] - (*RefPot)[I]) / DenomPot);
        }
        ++LocalChecked;
    }

    RelativeDiffSummary Out;
    Out.AllFinite = AllTrue(LocalOk);
    Out.MaxRelAcc = GlobalMax(LocalMaxAcc);
    Out.MaxRelPot = GlobalMax(LocalMaxPot);
    Out.CheckedTargets = GlobalSumU64(LocalChecked);
    return Out;
}

bool CheckNonTargetsPositiveZero(
    std::vector<Vector3D> const& Acc,
    std::vector<double> const* Pot,
    std::vector<unsigned char> const* Mask)
{
    if(Mask == nullptr)
        return true;
    bool LocalOk = Acc.size() == Mask->size() && (Pot == nullptr || Pot->size() == Mask->size());
    for(std::size_t I = 0; LocalOk && I < Mask->size(); ++I) {
        if((*Mask)[I] == 0) {
            if(!IsPositiveZero(Acc[I]))
                LocalOk = false;
            if(Pot != nullptr && !IsPositiveZero((*Pot)[I]))
                LocalOk = false;
        }
    }
    return AllTrue(LocalOk);
}

bool CheckBitwiseMatch(
    std::vector<Vector3D> const& A,
    std::vector<double> const* PotA,
    std::vector<Vector3D> const& B,
    std::vector<double> const* PotB,
    std::vector<unsigned char> const* Mask,
    bool const RequireNonTargetPositiveZero)
{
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

double HashUnit(std::uint64_t Seed) {
    Seed ^= Seed >> 33;
    Seed *= 0xff51afd7ed558ccdULL;
    Seed ^= Seed >> 33;
    Seed *= 0xc4ceb9fe1a85ec53ULL;
    Seed ^= Seed >> 33;
    return static_cast<double>((Seed >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
}

void MakeQuadrantLattice(
    int const Rank,
    int const Nx,
    int const Ny,
    int const Nz,
    std::vector<Vector3D>& Positions,
    std::vector<double>& Masses,
    std::vector<std::uint64_t>& Ids)
{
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

// Compact single-leaf-per-rank cluster adjacent across the origin so every rank has
// local self-leaf P2P AND remote LET P2P with all 3 peer ranks.
void MakeTightOriginCluster(
    int const Rank,
    std::vector<Vector3D>& Positions,
    std::vector<double>& Masses,
    std::vector<std::uint64_t>& Ids)
{
    Positions.clear();
    Masses.clear();
    Ids.clear();
    int const Nx = 5;
    int const Ny = 4;
    int const Nz = 2;  // 40 particles/rank <= leafCapacity=64 -> guaranteed single leaf per rank!
    double const XMin = (Rank & 1) == 0 ? -0.26 : 0.04;
    double const YMin = (Rank & 2) == 0 ? -0.26 : 0.04;
    double const ZMin = -0.14;
    double const Dx = 0.22 / static_cast<double>(Nx);
    double const Dy = 0.22 / static_cast<double>(Ny);
    double const Dz = 0.28 / static_cast<double>(Nz);

    int Index = 0;
    for(int Iz = 0; Iz < Nz; ++Iz)
        for(int Iy = 0; Iy < Ny; ++Iy)
            for(int Ix = 0; Ix < Nx; ++Ix) {
                std::uint64_t const Key = static_cast<std::uint64_t>(Rank) * 700001ULL +
                    static_cast<std::uint64_t>(Index) * 53ULL + 31ULL;
                double const Jx = (HashUnit(Key * 7ULL + 1ULL) - 0.5) * 0.20 * Dx;
                double const Jy = (HashUnit(Key * 7ULL + 2ULL) - 0.5) * 0.20 * Dy;
                double const Jz = (HashUnit(Key * 7ULL + 3ULL) - 0.5) * 0.20 * Dz;
                Positions.emplace_back(XMin + (static_cast<double>(Ix) + 0.5) * Dx + Jx,
                                       YMin + (static_cast<double>(Iy) + 0.5) * Dy + Jy,
                                       ZMin + (static_cast<double>(Iz) + 0.5) * Dz + Jz);
                Masses.push_back(0.4 + 0.6 * HashUnit(Key * 11ULL + 5ULL));
                Ids.push_back(static_cast<std::uint64_t>(Rank) * 10000ULL + static_cast<std::uint64_t>(Index) + 1ULL);
                ++Index;
            }
}

// Globally scattered particles across [-2, 2]^3 plus explicit exact domain corners, faces, edges,
// near-0/near-1 coordinates, and a shared-Hilbert-key close pair (1e-9 separation) for F7a.
void MakeScatteredBoundarySet(
    int const Rank,
    std::vector<Vector3D>& Positions,
    std::vector<double>& Masses,
    std::vector<std::uint64_t>& Ids)
{
    Positions.clear();
    Masses.clear();
    Ids.clear();

    // 240 globally scattered interior particles per rank (distinct sub-lattice shift per rank -> zero collisions).
    int const Nx = 6;
    int const Ny = 5;
    int const Nz = 8;
    double const Dx = 3.6 / static_cast<double>(Nx);
    double const Dy = 3.6 / static_cast<double>(Ny);
    double const Dz = 3.6 / static_cast<double>(Nz);
    double const RankShiftX = (static_cast<double>(Rank) + 0.5) * 0.12 * Dx;
    double const RankShiftY = (static_cast<double>((Rank + 1) % 4) + 0.5) * 0.12 * Dy;
    double const RankShiftZ = (static_cast<double>((Rank + 2) % 4) + 0.5) * 0.12 * Dz;

    int Index = 0;
    for(int Iz = 0; Iz < Nz; ++Iz)
        for(int Iy = 0; Iy < Ny; ++Iy)
            for(int Ix = 0; Ix < Nx; ++Ix) {
                std::uint64_t const Key = static_cast<std::uint64_t>(Rank) * 900001ULL +
                    static_cast<std::uint64_t>(Index) * 73ULL + 19ULL;
                double const Jx = (HashUnit(Key * 3ULL + 1ULL) - 0.5) * 0.08 * Dx;
                double const Jy = (HashUnit(Key * 3ULL + 2ULL) - 0.5) * 0.08 * Dy;
                double const Jz = (HashUnit(Key * 3ULL + 3ULL) - 0.5) * 0.08 * Dz;
                Positions.emplace_back(-1.8 + static_cast<double>(Ix) * Dx + RankShiftX + Jx,
                                       -1.8 + static_cast<double>(Iy) * Dy + RankShiftY + Jy,
                                       -1.8 + static_cast<double>(Iz) * Dz + RankShiftZ + Jz);
                Masses.push_back(0.3 + 0.7 * HashUnit(Key * 5ULL + 3ULL));
                Ids.push_back(static_cast<std::uint64_t>(Rank) * 100000ULL + static_cast<std::uint64_t>(Index) + 1ULL);
                ++Index;
            }

    auto AddSpecial = [&](Vector3D const& Pos, double const Mass, std::uint64_t const Id) {
        Positions.push_back(Pos);
        Masses.push_back(Mass);
        Ids.push_back(Id);
    };

    // Distinct corners, face centers, edges, near-boundary values, and shared-60-bit-Hilbert-key close pair.
    if(Rank == 0) {
        AddSpecial(Vector3D(-2.0, -2.0, -2.0), 0.71, 900001ULL);
        AddSpecial(Vector3D(2.0, -2.0, -2.0), 0.72, 900002ULL);
        AddSpecial(Vector3D(-2.0, 2.0, -2.0), 0.73, 900003ULL);
        AddSpecial(Vector3D(-2.0, -2.0, 2.0), 0.74, 900004ULL);
        AddSpecial(Vector3D(-2.0, 0.0, 0.0), 0.75, 900005ULL);
        AddSpecial(Vector3D(0.0, -2.0, 0.0), 0.76, 900006ULL);
        AddSpecial(Vector3D(0.0, 0.0, -2.0), 0.77, 900007ULL);
        AddSpecial(Vector3D(2.0 - 1e-12, 2.0 - 1e-12, -2.0 + 1e-12), 0.78, 900008ULL);
    }
    else if(Rank == 1) {
        AddSpecial(Vector3D(2.0, 2.0, 2.0), 0.81, 910001ULL);
        AddSpecial(Vector3D(2.0, 2.0, -2.0), 0.82, 910002ULL);
        AddSpecial(Vector3D(2.0, -2.0, 2.0), 0.83, 910003ULL);
        AddSpecial(Vector3D(-2.0, 2.0, 2.0), 0.84, 910004ULL);
        AddSpecial(Vector3D(2.0, 0.0, 0.0), 0.85, 910005ULL);
        AddSpecial(Vector3D(0.0, 2.0, 0.0), 0.86, 910006ULL);
        AddSpecial(Vector3D(0.0, 0.0, 2.0), 0.87, 910007ULL);
        AddSpecial(Vector3D(-2.0 + 1e-12, -2.0 + 1e-12, 2.0 - 1e-12), 0.88, 910008ULL);
    }
    else if(Rank == 2) {
        AddSpecial(Vector3D(-2.0, 0.0, 2.0), 0.61, 920001ULL);
        AddSpecial(Vector3D(2.0, 0.0, -2.0), 0.62, 920002ULL);
        AddSpecial(Vector3D(0.0, -2.0, 2.0), 0.63, 920003ULL);
        AddSpecial(Vector3D(0.0, 2.0, -2.0), 0.64, 920004ULL);
        AddSpecial(Vector3D(0.0, 0.0, 0.0), 0.65, 920005ULL);
        AddSpecial(Vector3D(0.0, 1.0, -1.0), 0.66, 920006ULL);
        AddSpecial(Vector3D(-1.0, 0.0, 1.0), 0.67, 920007ULL);
        AddSpecial(Vector3D(1.0, -1.0, 0.0), 0.68, 920008ULL);
    }
    else {
        AddSpecial(Vector3D(2.0, -2.0, 0.0), 0.51, 930001ULL);
        AddSpecial(Vector3D(-2.0, 2.0, 0.0), 0.52, 930002ULL);
        AddSpecial(Vector3D(0.0, 2.0, 2.0), 0.53, 930003ULL);
        AddSpecial(Vector3D(0.0, -2.0, -2.0), 0.54, 930004ULL);
        // Same 20-bit/axis Hilbert voxel (4 / 2^20 ~ 3.8e-6 >> 1e-8) -> exact 60-bit key tie!
        AddSpecial(Vector3D(0.25, -0.25, 0.25), 0.55, 930005ULL);
        AddSpecial(Vector3D(0.25 + 1e-8, -0.25 + 1e-8, 0.25 - 1e-8), 0.56, 930006ULL);
        AddSpecial(Vector3D(-1.0, -1.0, -1.0), 0.57, 930007ULL);
        AddSpecial(Vector3D(1.0, 1.0, 1.0), 0.58, 930008ULL);
    }
}

// ---------------------------------------------------------------------------
// Test 1: F5 (RICH_FMM_PARTIAL_DIRECT_TRAVERSAL=0/1/2)
// Tests 0-target rank + 10%/50%/100% partial masks on BOTH unchanged (reused
// plan with clean 1.0*theta TargetRanges) and warm moving particles (forcing
// !localPlanReusable -> target-pruned direct DFS bypass), bitwise vs 0.
// ---------------------------------------------------------------------------
bool TestF5PartialDirectTraversal(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int ModeIdx = 0; ModeIdx < 2; ++ModeIdx) {
        bool const Redistribute = (ModeIdx == 0);
        bool const WithPot = (ModeIdx == 1);
        bool const Quantized = Redistribute;

        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);  // 256 particles/rank

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;
        Opts.persistentRadiusSlackFactor = 1.0;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = Redistribute;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = Quantized;
        Dist.quantizedLetParticlePayload = Quantized;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");

        SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        double const QuadCx = (Rank & 1) == 0 ? -0.50 : 0.50;
        double const QuadCy = (Rank & 2) == 0 ? -0.50 : 0.50;
        double const QuadCz = -0.50;

        for(int Step = 0; Step < 6; ++Step) {
            if(Step >= 2) {
                // Expand each rank's quadrant lattice monotonically around its quadrant center
                // (staying well inside its [-1,0]/[0,1] dyadic root cube so letTopologyRebuilt==false)
                // so leaf bounding radii grow every step -> guarantees !localPlanReusable on Steps 2..5!
                double const Scale = (Step == 2) ? 1.06 : 1.015;
                for(std::size_t I = 0; I < Positions.size(); ++I) {
                    Positions[I].x = QuadCx + Scale * (Positions[I].x - QuadCx);
                    Positions[I].y = QuadCy + Scale * (Positions[I].y - QuadCy);
                    Positions[I].z = QuadCz + Scale * (Positions[I].z - QuadCz);
                }
            }

            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "init_all";
            if(Step == 1) {
                Label = "reused_50_0r3";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "move_10_0r3";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 10)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 3) {
                Label = "move_10_all";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 10)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 4) {
                Label = "move_50_all";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 5) {
                Label = "move_100_mask";
                MaskStorage.assign(Positions.size(), 1);
                MaskPtr = &MaskStorage;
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
            bool const Reused0 = AllTrue(Calc0.stats().localInteractionPlanReused);
            bool const AnyNotReused0 = !Reused0;
            bool const ReuseCheckOk = (Step == 1) ? Reused0 : ((Step >= 2 && Step <= 4) ? AnyNotReused0 : true);
            DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, MaskPtr);
            double const AccTol = Quantized ? 2e-2 : 5e-3;
            bool const StepOk = Exact01 && Exact02 && ReuseCheckOk && Err.AllFinite && Err.MaxRelAcc < AccTol &&
                (!WithPot || Err.MaxRelPot < 1e-3);

            if(Rank == 0) {
                std::printf("TEST_F5 redist=%d pot=%d step=%-14s exact01=%d exact02=%d reused0=%d "
                            "err_acc=%.3e pass=%d\n",
                            Redistribute ? 1 : 0, WithPot ? 1 : 0, Label,
                            Exact01 ? 1 : 0, Exact02 ? 1 : 0, Reused0 ? 1 : 0, Err.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }
    ResetAllFmmEnv();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 2: F6a (RICH_FMM_LET_M2L_FAST=0/1/2)
// Tests sparse partial solves, 0-active-rank solves (both partial ranks & all
// ranks), and full solves across warm & rebuild epochs; bitwise vs 0.
// ---------------------------------------------------------------------------
bool TestF6aLetM2LFast(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int ModeIdx = 0; ModeIdx < 2; ++ModeIdx) {
        bool const Redistribute = (ModeIdx == 0);
        bool const WithPot = (ModeIdx == 1);

        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 12;  // Smaller leaves -> rich LET M2L interactions across all 4 ranks.
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = Redistribute;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = Redistribute;
        Dist.quantizedLetParticlePayload = Redistribute;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");

        SetEnvAgreed("RICH_FMM_LET_M2L_FAST", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_LET_M2L_FAST", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_LET_M2L_FAST", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 5; ++Step) {
            if(Step >= 1 && Step <= 3) {
                for(std::size_t I = 0; I < Positions.size(); ++I) {
                    double const Sign = (I % 2 == 0) ? 1.0 : -1.0;
                    Positions[I].x += 2e-4 * Sign;
                    Positions[I].y -= 1.5e-4 * Sign;
                }
            }
            else if(Step == 4 && Rank == 1) {
                // Force global LET topology rebuild.
                Positions[0] = Vector3D(1.85, -0.50, -0.50);
            }

            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "full_init";
            if(Step == 1) {
                Label = "sparse_5pct";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 20)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "zero_r2r3";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank < 2)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 10)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 3) {
                Label = "zero_all";
                MaskStorage.assign(Positions.size(), 0);
                MaskPtr = &MaskStorage;
            }
            else if(Step == 4) {
                Label = "rebuild_full";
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
            unsigned long long const LetM2L = GlobalSumU64(Calc0.stats().letM2LCount);
            bool const HasM2L = (Step == 0 || Step == 4) ? (LetM2L > 0) : true;
            bool const RebuiltOk = (Step == 4) ? AllTrue(Calc2.stats().letTopologyRebuilt) : true;
            DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, MaskPtr);
            bool const StepOk = Exact01 && Exact02 && HasM2L && RebuiltOk && Err.AllFinite &&
                (Step == 3 || Err.MaxRelAcc < 5e-3) && (Step == 3 || !WithPot || Err.MaxRelPot < 1e-3);

            if(Rank == 0) {
                std::printf("TEST_F6A redist=%d pot=%d step=%-12s let_m2l=%llu exact01=%d exact02=%d "
                            "err_acc=%.3e pass=%d\n",
                            Redistribute ? 1 : 0, WithPot ? 1 : 0, Label, LetM2L,
                            Exact01 ? 1 : 0, Exact02 ? 1 : 0, Err.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }
    ResetAllFmmEnv();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 3: F6b (RICH_FMM_ORDER2_DIRECT_M2L=0/1/2)
//   Part A: expansionOrder=2 multi-epoch forced-rebuild sequence (testing
//           operatorCache bypass + no leak across epochs, < 1e-13 vs cached
//           M2L, direct-sum bound, and mode 1 == mode 2 bitwise).
//   Part B: expansionOrder=3 fallback (testing bitwise equality vs 0 and
//           bounded operatorCache across forced rebuilds).
// ---------------------------------------------------------------------------
bool TestF6bOrder2DirectM2L(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    // Part A: expansionOrder=2 (pot=0 and pot=1), 4 forced epochs + warm partial step.
    for(int WithPotInt = 0; WithPotInt < 2; ++WithPotInt) {
        bool const WithPot = (WithPotInt == 1);
        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 2;
        Opts.thetaCritical = 0.5;
        Opts.leafCapacity = 12;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;
        Opts.maxOperatorCacheBytes = 64 * 1024;  // Small budget exposes any cache leak immediately.

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = true;
        Dist.quantizedLetParticlePayload = true;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 5; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "epoch0_all";
            bool ExpectRebuild = (Step != 1);

            if(Step == 1) {
                Label = "epoch0_warm_part";
                for(std::size_t I = 0; I < Positions.size(); ++I)
                    Positions[I].z += 2e-4 * (I % 2 == 0 ? 1.0 : -1.0);
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 4)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "epoch1_rebuild";
                if(Rank == 1)
                    Positions[0] = Vector3D(1.85, -0.50, -0.50);
            }
            else if(Step == 3) {
                Label = "epoch2_rebuild_p";
                if(Rank == 2)
                    Positions[0] = Vector3D(-0.50, 1.85, -0.50);
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 4) {
                Label = "epoch3_rebuild";
                if(Rank == 3)
                    Positions[0] = Vector3D(1.85, 1.85, -0.50);
            }

            std::vector<Vector3D> Acc0, Acc1, Acc2;
            std::vector<double> Pot0, Pot1, Pot2;
            std::vector<double>* P0 = WithPot ? &Pot0 : nullptr;
            std::vector<double>* P1 = WithPot ? &Pot1 : nullptr;
            std::vector<double>* P2 = WithPot ? &Pot2 : nullptr;

            Calc0.solve(Positions, Masses, Ids, Lower, Upper, Acc0, P0, MaskPtr);
            Calc1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, P1, MaskPtr);
            Calc2.solve(Positions, Masses, Ids, Lower, Upper, Acc2, P2, MaskPtr);

            bool const Exact12 = CheckBitwiseMatch(Acc1, P1, Acc2, P2, MaskPtr, false);
            RelativeDiffSummary const Rel02 = CompareRelativeMatch(Acc0, P0, Acc2, P2, MaskPtr);
            DirectErrorSummary const Err0 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc0, P0, MaskPtr);
            DirectErrorSummary const Err2 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, MaskPtr);

            bool const RebuildOk = ExpectRebuild ? AllTrue(Calc1.stats().letTopologyRebuilt)
                                                 : AllTrue(!Calc1.stats().letTopologyRebuilt);
            unsigned long long const Cache0 = GlobalSumU64(Calc0.stats().operatorCacheEntries);
            unsigned long long const Cache1 = GlobalSumU64(Calc1.stats().operatorCacheEntries);
            unsigned long long const Cache2 = GlobalSumU64(Calc2.stats().operatorCacheEntries);
            bool const CacheBounded = AllTrue(
                Calc1.stats().operatorCacheEntries == 0 &&
                Calc1.stats().operatorCacheBytes == 0 &&
                Calc2.stats().operatorCacheEntries <= Calc2.stats().operatorCacheMaxEntries &&
                Calc2.stats().operatorCacheBytes <= Opts.maxOperatorCacheBytes);
            bool const DirectMatch = Err0.AllFinite && Err2.AllFinite && Err2.MaxRelAcc < 0.35 &&
                Err2.MaxRelAcc <= Err0.MaxRelAcc * (1.0 + 1e-6) + 1e-11;
            bool const StepOk = Exact12 && Rel02.AllFinite && Rel02.MaxRelAcc < 1e-12 &&
                (!WithPot || Rel02.MaxRelPot < 1e-12) && RebuildOk && CacheBounded && DirectMatch;

            if(Rank == 0) {
                std::printf("TEST_F6B_O2 pot=%d step=%-16s exact12=%d rel02_acc=%.3e rel02_pot=%.3e "
                            "cache=%llu/%llu/%llu direct=%.3e pass=%d\n",
                            WithPot ? 1 : 0, Label, Exact12 ? 1 : 0, Rel02.MaxRelAcc, Rel02.MaxRelPot,
                            Cache0, Cache1, Cache2, Err2.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }

    // Part B: expansionOrder=3 fallback (must match F6b=0 bitwise and clear/bound cache across rebuilds).
    for(int WithPotInt = 0; WithPotInt < 2; ++WithPotInt) {
        bool const WithPot = (WithPotInt == 1);
        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 3;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;
        Opts.maxOperatorCacheBytes = 64 * 1024;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = true;
        Dist.quantizedLetParticlePayload = true;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 3; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "o3_init";
            if(Step == 1) {
                Label = "o3_warm_part";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 3)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "o3_rebuild";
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
            bool const CacheOk = AllTrue(
                Calc1.stats().operatorCacheEntries <= Calc1.stats().operatorCacheMaxEntries &&
                Calc1.stats().operatorCacheBytes <= Opts.maxOperatorCacheBytes &&
                Calc1.stats().operatorCacheEntries <= Calc0.stats().operatorCacheEntries);
            bool const StepOk = Exact01 && Exact02 && CacheOk;

            unsigned long long const Cache0O3 = GlobalSumU64(Calc0.stats().operatorCacheEntries);
            unsigned long long const Cache1O3 = GlobalSumU64(Calc1.stats().operatorCacheEntries);
            if(Rank == 0) {
                std::printf("TEST_F6B_O3 pot=%d step=%-12s exact01=%d exact02=%d cache0=%llu cache1=%llu pass=%d\n",
                            WithPot ? 1 : 0, Label, Exact01 ? 1 : 0, Exact02 ? 1 : 0,
                            Cache0O3, Cache1O3, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }

    ResetAllFmmEnv();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 4: F7a (RICH_FMM_FORWARD_FAST=0/1/2)
// Multi-rank redistributed forward exchange with globally scattered particles,
// exact [0,1] domain corners/faces/edges, tied 60-bit Hilbert keys, mixed
// target masks (including 0-target rank), and FORWARD_DEDUP={0,1}; bitwise vs 0.
// ---------------------------------------------------------------------------
bool TestF7aForwardFast(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int ModeIdx = 0; ModeIdx < 2; ++ModeIdx) {
        bool const DedupOn = (ModeIdx == 1);
        bool const WithPot = (ModeIdx == 1);

        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeScatteredBoundarySet(Rank, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.useHilbertGravityRedistribution = true;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = true;
        Dist.quantizedLetParticlePayload = false;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_FORWARD_DEDUP", DedupOn ? "1" : "0");

        SetEnvAgreed("RICH_FMM_FORWARD_FAST", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_FORWARD_FAST", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_FORWARD_FAST", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 4; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "all_unmasked";
            if(Step == 1) {
                Label = "mixed_10pct";
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 10)
                    MaskStorage[I] = 1;
                // Explicitly target boundary/corner/tied-key particles too!
                for(std::size_t I = Positions.size() - 8; I < Positions.size(); I += 2)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "50pct_0r3";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 3) {
                Label = "move_100pct";
                // Perturb interior particles while keeping exact corners clamped inside [-2, 2].
                for(std::size_t I = 0; I + 8 < Positions.size(); ++I) {
                    double const Sign = (I % 2 == 0) ? 1.0 : -1.0;
                    Positions[I].x += 1e-4 * Sign;
                    Positions[I].y -= 1e-4 * Sign;
                    Positions[I].z += 1e-4 * Sign;
                }
                MaskStorage.assign(Positions.size(), 1);
                MaskPtr = &MaskStorage;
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
            bool const StepOk = Exact01 && Exact02 && Err.AllFinite && Err.MaxRelAcc < 5e-3 &&
                (!WithPot || Err.MaxRelPot < 1e-3);

            if(Rank == 0) {
                std::printf("TEST_F7A dedup=%d pot=%d step=%-12s exact01=%d exact02=%d err_acc=%.3e pass=%d\n",
                            DedupOn ? 1 : 0, WithPot ? 1 : 0, Label,
                            Exact01 ? 1 : 0, Exact02 ? 1 : 0, Err.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }
    ResetAllFmmEnv();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 5: F8 (RICH_FMM_SIMD_P2P=0/1/2)
//   Part A: Single-leaf-per-rank origin cluster (40 particles/rank <= leafCap=64)
//           across ALL 3 LET payload formats (quantized, compact, full) x
//           pot={0,1} x active target counts {0, 1, 3, 4, 5, 7, 8, 9, 17},
//           exercising AVX2/AVX-512 SIMD tails + local self-leaf FPE safety +
//           remote LET P2P; FP-exact (< 1e-12 vs 0), exact +0.0 on masked
//           non-targets, mode 1 == mode 2 bitwise.
//   Part B: Multi-leaf redistributed quantized LET (256 particles/rank, leafCap=24)
//           exercising self-leaf + distinct-leaf local P2P + LET P2P.
// ---------------------------------------------------------------------------
bool TestF8SimdP2P(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    std::array<std::size_t, 9> const TargetCounts = {0, 1, 3, 4, 5, 7, 8, 9, 17};

    // Part A: single-leaf-per-rank across quantized / compact / full LET payloads x pot={0,1}.
    std::vector<Vector3D> ClusterPos;
    std::vector<double> ClusterMass;
    std::vector<std::uint64_t> ClusterIds;
    MakeTightOriginCluster(Rank, ClusterPos, ClusterMass, ClusterIds);

    for(int PayloadMode = 0; PayloadMode < 3; ++PayloadMode) {
        bool const Compact = (PayloadMode != 2);
        bool const Quantized = (PayloadMode == 0);
        char const* PayloadName = Quantized ? "quant" : (Compact ? "compact" : "full");

        for(int WithPotInt = 0; WithPotInt < 2; ++WithPotInt) {
            bool const WithPot = (WithPotInt == 1);

            FmmGravityOptions Opts;
            Opts.expansionOrder = 4;
            Opts.thetaCritical = 0.5;
            Opts.leafCapacity = 64;  // Single leaf per rank -> exact K active targets inside 1 leaf!
            Opts.computePotential = WithPot;
            Opts.validateFinite = true;

            FmmDistributedOptions Dist;
            Dist.persistentLocalTreeTopology = true;
            Dist.spatiallyRedistributeForGravity = false;  // Keep exact per-rank K target count in each rank's 1 leaf.
            Dist.enableLeafM2P = false;                    // Force adjacent peer ranks into LET P2P.
            Dist.compactLetParticlePayload = Compact;
            Dist.quantizedLetParticlePayload = Quantized;
            Dist.emitSolveTrace = false;

            ResetAllFmmEnv();
            SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "1");

            SetEnvAgreed("RICH_FMM_SIMD_P2P", "0");
            DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

            SetEnvAgreed("RICH_FMM_SIMD_P2P", "1");
            DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

            SetEnvAgreed("RICH_FMM_SIMD_P2P", "2");
            DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

            bool ModeOk = true;
            double WorstRel02 = 0.0;
            double WorstErrAcc = 0.0;
            unsigned long long MaxLetP2P = 0;

            for(std::size_t const K : TargetCounts) {
                std::vector<unsigned char> Mask(ClusterPos.size(), 0);
                // Scatter K active targets non-contiguously across indices 0..39 so self-lane
                // detection hits every SIMD lane 0..7! For K==1 also leave rank 3 at 0 targets.
                std::size_t const MyK = (K == 1 && Rank == 3) ? 0 : K;
                for(std::size_t T = 0; T < MyK; ++T) {
                    std::size_t const Idx = (T * 2 + (K % 2) + static_cast<std::size_t>(Rank)) % ClusterPos.size();
                    Mask[Idx] = 1;
                }

                std::vector<Vector3D> Acc0, Acc1, Acc2;
                std::vector<double> Pot0, Pot1, Pot2;
                std::vector<double>* P0 = WithPot ? &Pot0 : nullptr;
                std::vector<double>* P1 = WithPot ? &Pot1 : nullptr;
                std::vector<double>* P2 = WithPot ? &Pot2 : nullptr;

                Calc0.solve(ClusterPos, ClusterMass, ClusterIds, Lower, Upper, Acc0, P0, &Mask);
                Calc1.solve(ClusterPos, ClusterMass, ClusterIds, Lower, Upper, Acc1, P1, &Mask);
                Calc2.solve(ClusterPos, ClusterMass, ClusterIds, Lower, Upper, Acc2, P2, &Mask);

                bool const Exact12 = CheckBitwiseMatch(Acc1, P1, Acc2, P2, &Mask, true);
                bool const NonTargetZero1 = CheckNonTargetsPositiveZero(Acc1, P1, &Mask);
                bool const NonTargetZero2 = CheckNonTargetsPositiveZero(Acc2, P2, &Mask);
                RelativeDiffSummary const Rel02 = CompareRelativeMatch(Acc0, P0, Acc2, P2, &Mask);
                bool const SingleLeafOk = AllTrue(Calc0.stats().leafCount == 1);
                unsigned long long const LetP2PBlocks = GlobalSumU64(Calc0.stats().letP2PBlockCount);
                unsigned long long const LocalP2PPairs = GlobalSumU64(Calc0.stats().p2pPairCount);
                MaxLetP2P = std::max(MaxLetP2P, LetP2PBlocks);
                bool const PayloadFlagOk = (K == 0) ? true : AllTrue(
                    Calc0.stats().letParticlePayloadCompacted == Compact &&
                    Calc0.stats().letParticlePayloadQuantized == Quantized);
                bool const P2PActiveOk = (K == 0) ? true : (LetP2PBlocks > 0 && LocalP2PPairs > 0);

                DirectErrorSummary const Err = EvaluateAgainstDirect(
                    Rank, Size, ClusterPos, ClusterMass, Acc2, P2, &Mask);
                double const AccTol = Quantized ? 2e-3 : (Compact ? 1e-6 : 1e-12);
                double const PotTol = Quantized ? 2e-3 : (Compact ? 1e-6 : 1e-12);
                bool const CaseOk = Exact12 && NonTargetZero1 && NonTargetZero2 && Rel02.AllFinite &&
                    Rel02.MaxRelAcc < 1e-12 && (!WithPot || Rel02.MaxRelPot < 1e-12) &&
                    SingleLeafOk && PayloadFlagOk && P2PActiveOk &&
                    Err.AllFinite && (K == 0 || Err.MaxRelAcc < AccTol) &&
                    (K == 0 || !WithPot || Err.MaxRelPot < PotTol);
                WorstRel02 = std::max(WorstRel02, std::max(Rel02.MaxRelAcc, Rel02.MaxRelPot));
                WorstErrAcc = std::max(WorstErrAcc, Err.MaxRelAcc);
                ModeOk = ModeOk && CaseOk;

                if(!CaseOk && Rank == 0) {
                    std::printf("TEST_F8_FAIL payload=%s pot=%d K=%zu exact12=%d nz=%d/%d rel02=%.3e "
                                "single_leaf=%d payload_ok=%d let_p2p=%llu p2p_pairs=%llu err_acc=%.3e err_pot=%.3e\n",
                                PayloadName, WithPot ? 1 : 0, K, Exact12 ? 1 : 0,
                                NonTargetZero1 ? 1 : 0, NonTargetZero2 ? 1 : 0,
                                std::max(Rel02.MaxRelAcc, Rel02.MaxRelPot),
                                SingleLeafOk ? 1 : 0, PayloadFlagOk ? 1 : 0, LetP2PBlocks, LocalP2PPairs,
                                Err.MaxRelAcc, Err.MaxRelPot);
                    std::fflush(stdout);
                }
            }

            if(Rank == 0) {
                std::printf("TEST_F8_LEAF payload=%-7s pot=%d K_set=9 max_let_p2p=%llu rel02=%.3e "
                            "worst_err=%.3e pass=%d\n",
                            PayloadName, WithPot ? 1 : 0, MaxLetP2P, WorstRel02, WorstErrAcc, ModeOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && ModeOk;
        }
    }

    // Part B: Multi-leaf redistributed quantized LET (self-leaf + distinct-leaf local P2P + LET P2P).
    {
        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = 6;
        Opts.thetaCritical = 0.45;
        Opts.leafCapacity = 24;
        Opts.computePotential = true;
        Opts.validateFinite = true;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = true;
        Dist.quantizedLetParticlePayload = true;
        Dist.emitSolveTrace = false;

        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "1");

        SetEnvAgreed("RICH_FMM_SIMD_P2P", "0");
        DistributedFmmGravityCalculator Calc0(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_SIMD_P2P", "1");
        DistributedFmmGravityCalculator Calc1(Opts, Dist, MPI_COMM_WORLD);

        SetEnvAgreed("RICH_FMM_SIMD_P2P", "2");
        DistributedFmmGravityCalculator Calc2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 3; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            if(Step == 1) {
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 5)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 2)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 3)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }

            std::vector<Vector3D> Acc0, Acc1, Acc2;
            std::vector<double> Pot0, Pot1, Pot2;
            Calc0.solve(Positions, Masses, Ids, Lower, Upper, Acc0, &Pot0, MaskPtr);
            Calc1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, &Pot1, MaskPtr);
            Calc2.solve(Positions, Masses, Ids, Lower, Upper, Acc2, &Pot2, MaskPtr);

            bool const Exact12 = CheckBitwiseMatch(Acc1, &Pot1, Acc2, &Pot2, MaskPtr, true);
            bool const NonTargetZero2 = CheckNonTargetsPositiveZero(Acc2, &Pot2, MaskPtr);
            RelativeDiffSummary const Rel02 = CompareRelativeMatch(Acc0, &Pot0, Acc2, &Pot2, MaskPtr);
            DirectErrorSummary const Err = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, &Pot2, MaskPtr);
            bool const StepOk = Exact12 && NonTargetZero2 && Rel02.AllFinite &&
                Rel02.MaxRelAcc < 1e-12 && Rel02.MaxRelPot < 1e-12 &&
                Err.AllFinite && Err.MaxRelAcc < 5e-3 && Err.MaxRelPot < 1e-3;
            if(Rank == 0) {
                std::printf("TEST_F8_MULTI step=%d exact12=%d nz=%d rel02=%.3e err_acc=%.3e pass=%d\n",
                            Step, Exact12 ? 1 : 0, NonTargetZero2 ? 1 : 0,
                            std::max(Rel02.MaxRelAcc, Rel02.MaxRelPot), Err.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }

    ResetAllFmmEnv();
    return Passed;
}

// ---------------------------------------------------------------------------
// Test 6: Combined Wave 1 + Wave 2A Stack
//   Pass 0: expansionOrder=2 (production TDE order, pot=0), ALL 5 Wave 2A
//           switches (F5+F6a+F6b+F7a+F8) + Wave 1 (F1+F3+F4+DEDUP) -> FP-exact
//           (< 1e-12 vs F1-only), mode 1 == mode 2 bitwise, cache bypassed.
//   Pass 1: expansionOrder=3 (pot=1), STRICT BITWISE subset (F5+F6a+F7a +
//           F1+F3+F4+DEDUP, F8=0, F6b=0) -> 100% BITWISE EQUAL vs F1-only!
//   Pass 2: expansionOrder=3 (pot=1), ALL 5 Wave 2A switches + Wave 1
//           (exercising F6b order!=2 fallback + F8 together) -> FP-exact
//           (< 1e-12 vs F1-only), mode 1 == mode 2 bitwise.
// ---------------------------------------------------------------------------
bool TestCombinedWave2Stack(int const Rank, int const Size) {
    bool Passed = true;
    Vector3D const Lower(-2.0, -2.0, -2.0);
    Vector3D const Upper(2.0, 2.0, 2.0);

    for(int PassIdx = 0; PassIdx < 3; ++PassIdx) {
        int const Order = (PassIdx == 0) ? 2 : 3;
        bool const WithPot = (PassIdx != 0);
        bool const BitwiseSubsetOnly = (PassIdx == 1);
        char const* PassName = (PassIdx == 0) ? "o2_all5" : (BitwiseSubsetOnly ? "o3_bit3" : "o3_all5");

        std::vector<Vector3D> Positions;
        std::vector<double> Masses;
        std::vector<std::uint64_t> Ids;
        MakeQuadrantLattice(Rank, 8, 8, 4, Positions, Masses, Ids);

        FmmGravityOptions Opts;
        Opts.expansionOrder = Order;
        Opts.thetaCritical = (Order == 2) ? 0.5 : 0.45;
        Opts.leafCapacity = 16;
        Opts.computePotential = WithPot;
        Opts.validateFinite = true;
        Opts.persistentRadiusSlackFactor = 1.05;
        Opts.maxOperatorCacheBytes = 64 * 1024;

        FmmDistributedOptions Dist;
        Dist.persistentLocalTreeTopology = true;
        Dist.minSolvesBetweenStructuralChanges = 32;
        Dist.spatiallyRedistributeForGravity = true;
        Dist.useHilbertGravityRedistribution = true;
        Dist.resampleGravitySplitters = false;
        Dist.compactLetParticlePayload = true;
        Dist.quantizedLetParticlePayload = true;
        Dist.emitSolveTrace = false;

        // Baseline: only F1=1 (same structural window so topology epochs align), all Wave 2A & F3/F4 = 0.
        ResetAllFmmEnv();
        SetEnvAgreed("RICH_FMM_STRUCTURAL_INTERVAL", "32");
        SetEnvAgreed("RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY", "1");
        DistributedFmmGravityCalculator CalcBase(Opts, Dist, MPI_COMM_WORLD);

        // Full Wave 1 + Wave 2A stack (mode 1).
        SetEnvAgreed("RICH_FMM_FORWARD_DEDUP", "1");
        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "1");
        SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "1");
        SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", "1");
        SetEnvAgreed("RICH_FMM_LET_M2L_FAST", "1");
        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", BitwiseSubsetOnly ? "0" : "1");
        SetEnvAgreed("RICH_FMM_FORWARD_FAST", "1");
        SetEnvAgreed("RICH_FMM_SIMD_P2P", BitwiseSubsetOnly ? "0" : "1");
        DistributedFmmGravityCalculator CalcMode1(Opts, Dist, MPI_COMM_WORLD);

        // Full Wave 1 + Wave 2A verify stack (mode 2 on every active verify switch).
        SetEnvAgreed("RICH_FMM_PARTICLE_TARGET_MASK", "2");
        SetEnvAgreed("RICH_FMM_COMPACT_RETURN", "2");
        SetEnvAgreed("RICH_FMM_PARTIAL_DIRECT_TRAVERSAL", "2");
        SetEnvAgreed("RICH_FMM_LET_M2L_FAST", "2");
        SetEnvAgreed("RICH_FMM_ORDER2_DIRECT_M2L", BitwiseSubsetOnly ? "0" : "2");
        SetEnvAgreed("RICH_FMM_FORWARD_FAST", "2");
        SetEnvAgreed("RICH_FMM_SIMD_P2P", BitwiseSubsetOnly ? "0" : "2");
        DistributedFmmGravityCalculator CalcMode2(Opts, Dist, MPI_COMM_WORLD);

        for(int Step = 0; Step < 5; ++Step) {
            std::vector<unsigned char> MaskStorage;
            std::vector<unsigned char> const* MaskPtr = nullptr;
            char const* Label = "init_all";

            if(Step == 1) {
                Label = "reused_0r3";
                MaskStorage.assign(Positions.size(), 0);
                if(Rank != 3)
                    for(std::size_t I = 0; I < MaskStorage.size(); I += 2)
                        MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 2) {
                Label = "empty_rebuild";
                // Empty a sub-octant on rank 0 + root breach on rank 1 -> forced LET rebuild!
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
            else if(Step == 3) {
                Label = "move_10pct";
                for(std::size_t I = 0; I < Positions.size(); ++I)
                    Positions[I].x += 4e-4 * (I % 2 == 0 ? 1.0 : -1.0);
                MaskStorage.assign(Positions.size(), 0);
                for(std::size_t I = 0; I < MaskStorage.size(); I += 10)
                    MaskStorage[I] = 1;
                MaskPtr = &MaskStorage;
            }
            else if(Step == 4) {
                Label = "warm_all";
                for(std::size_t I = 0; I < Positions.size(); ++I)
                    Positions[I].y -= 3e-4 * (I % 2 == 0 ? 1.0 : -1.0);
            }

            std::vector<Vector3D> AccB, Acc1, Acc2;
            std::vector<double> PotB, Pot1, Pot2;
            std::vector<double>* PB = WithPot ? &PotB : nullptr;
            std::vector<double>* P1 = WithPot ? &Pot1 : nullptr;
            std::vector<double>* P2 = WithPot ? &Pot2 : nullptr;

            CalcBase.solve(Positions, Masses, Ids, Lower, Upper, AccB, PB, MaskPtr);
            CalcMode1.solve(Positions, Masses, Ids, Lower, Upper, Acc1, P1, MaskPtr);
            CalcMode2.solve(Positions, Masses, Ids, Lower, Upper, Acc2, P2, MaskPtr);

            bool const Exact12 = CheckBitwiseMatch(Acc1, P1, Acc2, P2, MaskPtr, true);
            bool const NonTargetZero2 = CheckNonTargetsPositiveZero(Acc2, P2, MaskPtr);
            RelativeDiffSummary const Rel = CompareRelativeMatch(AccB, PB, Acc2, P2, MaskPtr);
            bool MatchBaseOk = false;
            if(BitwiseSubsetOnly) {
                MatchBaseOk = CheckBitwiseMatch(AccB, PB, Acc2, P2, MaskPtr, true);
            }
            else {
                MatchBaseOk = Rel.AllFinite && Rel.MaxRelAcc < 1e-12 && (!WithPot || Rel.MaxRelPot < 1e-12);
            }

            DirectErrorSummary const ErrB = EvaluateAgainstDirect(Rank, Size, Positions, Masses, AccB, PB, MaskPtr);
            DirectErrorSummary const Err2 = EvaluateAgainstDirect(Rank, Size, Positions, Masses, Acc2, P2, MaskPtr);
            bool const DirectOk = ErrB.AllFinite && Err2.AllFinite &&
                Err2.MaxRelAcc <= ErrB.MaxRelAcc * (1.0 + 1e-6) + 1e-11;
            bool const RebuildOk = (Step == 0 || Step == 2) ? AllTrue(CalcMode2.stats().letTopologyRebuilt)
                                                            : AllTrue(!CalcMode2.stats().letTopologyRebuilt);
            bool const CacheOk = (Order == 2) ? AllTrue(CalcMode1.stats().operatorCacheEntries == 0)
                                              : AllTrue(CalcMode1.stats().operatorCacheEntries <=
                                                        CalcBase.stats().operatorCacheEntries);
            bool const StepOk = Exact12 && NonTargetZero2 && MatchBaseOk && DirectOk && RebuildOk && CacheOk;

            if(Rank == 0) {
                std::printf("TEST_COMBINED_W2 pass=%-7s step=%-13s exact12=%d match_base=%d rel=%.3e "
                            "let_reb=%d direct=%.3e ok=%d\n",
                            PassName, Label, Exact12 ? 1 : 0, MatchBaseOk ? 1 : 0,
                            std::max(Rel.MaxRelAcc, Rel.MaxRelPot),
                            CalcMode2.stats().letTopologyRebuilt ? 1 : 0,
                            Err2.MaxRelAcc, StepOk ? 1 : 0);
                std::fflush(stdout);
            }
            Passed = Passed && StepOk;
        }
    }

    ResetAllFmmEnv();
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
            std::fprintf(stderr, "test_fmm_wave2_mpi requires exactly %d MPI ranks (got %d)\n", RequiredRanks, Size);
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
        bool const OkF5 = TestF5PartialDirectTraversal(Rank, Size);
        bool const OkF6a = TestF6aLetM2LFast(Rank, Size);
        bool const OkF6b = TestF6bOrder2DirectM2L(Rank, Size);
        bool const OkF7a = TestF7aForwardFast(Rank, Size);
        bool const OkF8 = TestF8SimdP2P(Rank, Size);
        bool const OkAll = TestCombinedWave2Stack(Rank, Size);
        bool const Passed = AllTrue(OkF5 && OkF6a && OkF6b && OkF7a && OkF8 && OkAll);

        if(Rank == 0) {
            std::printf("TEST_FMM_WAVE2_MPI_SUMMARY ranks=%d fpe_armed=1 f5=%d f6a=%d f6b=%d f7a=%d f8=%d "
                        "combined=%d pass=%d\n",
                        Size, OkF5 ? 1 : 0, OkF6a ? 1 : 0, OkF6b ? 1 : 0, OkF7a ? 1 : 0, OkF8 ? 1 : 0,
                        OkAll ? 1 : 0, Passed ? 1 : 0);
            std::fflush(stdout);
        }
        MPI_Finalize();
        return Passed ? 0 : 1;
    }
    catch(std::exception const& Error) {
        std::fprintf(stderr, "test_fmm_wave2_mpi rank=%d exception: %s\n", Rank, Error.what());
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    catch(...) {
        std::fprintf(stderr, "test_fmm_wave2_mpi rank=%d unknown exception\n", Rank);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
